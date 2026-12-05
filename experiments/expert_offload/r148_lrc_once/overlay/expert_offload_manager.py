# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, replace
from functools import partial
from itertools import takewhile
from typing import TYPE_CHECKING, cast

import torch
from vllm.logger import logger

from moe_conditional_runtime import ConditionalMoeGraph
from group_planning import DecodeGroups, plan_groups, plan_transfers

from .expert_offload_config import validate_expert_offload_layer
from .expert_offload_utils import ExpertMapBuffer, ExpertWeightView, PreparedExpertTensor
from .expert_weight_transfer import TorchExpertTransfer
from .lrc_policy import LRCExpertCachePolicy

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

ACL_MEMCPY_DEVICE_TO_HOST = 2
EXPERTS_PER_HOST_CHUNK = 32
# Reserve H2D savings for the extra eager MoE invocation, remap and stream fence.
# This initial A5 margin also leaves any savings from avoided D2D copies uncounted.
DECODE_SPLIT_MIN_H2D_SAVINGS_BYTES = 64 * 1024**2


@dataclass(frozen=True)
class DecodeSplitPlan:
    cut: int
    first_slots: tuple[int, ...]
    first_loads: tuple[tuple[int, int], ...]
    first_policy: LRCExpertCachePolicy
    second_routes: list[int]
    second_experts: set[int]


def _find_decode_split(routed_ids: list[int], top_k: int, capacity: int) -> int | None:
    """Find a feasible contiguous cut as close to an even split as possible."""
    rows = len(routed_ids) // top_k
    mid = rows // 2
    left = len(set(routed_ids[: mid * top_k]))
    right = len(set(routed_ids[mid * top_k :]))
    if left <= capacity and right <= capacity:
        return mid
    if left > capacity and right > capacity:
        return None

    # Shorten the overflowing half. The other half only grows, so stop as
    # soon as it can no longer fit. This also rules out any two-way split.
    if left > capacity:
        for cut in range(mid - 1, 0, -1):
            offset = cut * top_k
            if len(set(routed_ids[offset:])) > capacity:
                break
            if len(set(routed_ids[:offset])) <= capacity:
                return cut
    else:
        for cut in range(mid + 1, rows):
            offset = cut * top_k
            if len(set(routed_ids[:offset])) > capacity:
                break
            if len(set(routed_ids[offset:])) <= capacity:
                return cut
    return None


class MXFPExpertAdapter:
    """Reuse native MXFP post-processing for bounded expert chunks."""

    tensor_names: tuple[str, ...] = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    output_names: tuple[str, ...] = tensor_names

    def __init__(self, layer, quant_scheme):
        self.quant_scheme = quant_scheme
        self.activation = layer.activation

    def load_experts(self, host_store, expert_ids, device) -> dict[str, torch.Tensor]:
        expert_indices = torch.tensor(expert_ids, dtype=torch.long, device="cpu")
        temporary_layer = torch.nn.Module()
        temporary_layer.activation = self.activation
        for name in self.tensor_names:
            # One bounded chunk, never all layers' experts on the NPU.
            checkpoint_tensor = host_store.tensors[name].index_select(0, expert_indices).to(device)
            setattr(temporary_layer, name, torch.nn.Parameter(checkpoint_tensor, requires_grad=False))
        self.quant_scheme.process_weights_after_loading(temporary_layer)
        return {name: getattr(temporary_layer, name).detach() for name in self.output_names}

    def allocate_weights(self, host_store, num_experts, device) -> dict[str, torch.Tensor]:
        """Allocate once through the native scheme using a bounded raw prototype."""
        if not host_store.prepared:
            return self.load_experts(host_store, range(num_experts), device)
        temporary_layer = torch.nn.Module()
        temporary_layer.activation = self.activation
        for name in self.tensor_names:
            prototype = host_store.prototypes[name]
            checkpoint_tensor = prototype.expand(num_experts, *prototype.shape[1:]).contiguous().to(device)
            setattr(temporary_layer, name, torch.nn.Parameter(checkpoint_tensor, requires_grad=False))
        self.quant_scheme.process_weights_after_loading(temporary_layer)
        return {name: getattr(temporary_layer, name).detach() for name in self.output_names}


class HostExpertStore:
    """Owned checkpoint tensors and prepared physical bytes."""

    def __init__(self, layer, names: tuple[str, ...]):
        self.names = names
        self.num_experts = layer.local_num_experts
        self.tensors: dict[str, torch.Tensor] = {}
        self.prepared: dict[str, PreparedExpertTensor] = {}
        self.prototypes: dict[str, torch.Tensor] = {}

    def copy_from_layer(self, layer, *, pin_memory: bool = True) -> None:
        for name in self.names:
            tensor = getattr(layer, name).detach()
            # Own the CPU bytes independently of the checkpoint mmap.
            self.tensors[name] = tensor.pin_memory() if pin_memory else tensor.clone()

    def convert_to_native_layout(self, adapter, device) -> None:
        """Convert each expert once, retaining its complete physical storage on CPU.

        Only one conversion bundle is live on the NPU. Physical copies bypass
        ND interpretation of NZ padding and preserve packed scale strides.
        Raw checkpoint tensors are retired after the complete layer succeeds.
        """
        import acl  # type: ignore[import-not-found]
        import torch_npu

        prepared = {}
        for expert_id in range(self.num_experts):
            expert_weights = adapter.load_experts(self, (expert_id,), device)
            # Loading only: complete format conversion before reading its storage.
            torch.npu.current_stream(device).synchronize()
            for name, tensor in expert_weights.items():
                # Include native padding in weights and packed scale storage.
                expert_bytes = int(torch_npu.get_storage_size(tensor)) * tensor.element_size()
                if expert_id == 0:
                    # The host allocator rounds large pinned allocations up to a
                    # power of two. Splitting 288 experts into 32-expert chunks
                    # avoids reserving space for 512 experts in every GLM layer.
                    host_chunks = tuple(
                        torch.empty(
                            (min(EXPERTS_PER_HOST_CHUNK, self.num_experts - start), expert_bytes),
                            dtype=torch.uint8,
                            device="cpu",
                            pin_memory=True,
                        )
                        for start in range(0, self.num_experts, EXPERTS_PER_HOST_CHUNK)
                    )
                    prepared[name] = PreparedExpertTensor(
                        data=host_chunks[0],
                        expert_bytes=expert_bytes,
                        extra_data=host_chunks[1:],
                    )
                # ACL reads the storage as bytes, never interpreting NZ as ND.
                chunk, row = prepared[name].source_chunk(expert_id)
                error = acl.rt.memcpy(
                    chunk[row].data_ptr(),
                    expert_bytes,
                    tensor.untyped_storage().data_ptr(),
                    expert_bytes,
                    ACL_MEMCPY_DEVICE_TO_HOST,
                )
                if error:
                    raise RuntimeError(f"expert preparation device-to-host copy failed: ACL error {error}")
            del tensor, expert_weights
        # A single raw expert is sufficient to allocate a full pool through the
        # exact quantization scheme, including native semantic dtype metadata.
        self.prototypes = {name: tensor[:1].clone() for name, tensor in self.tensors.items()}
        self.prepared = prepared
        self.tensors.clear()


class LayerOffloadBinding:
    """Constructed with its target layer; the runner adopts it after loading."""

    def __init__(self, layer, quant_scheme, expert_offload_config):
        validate_expert_offload_layer(expert_offload_config, layer.local_num_experts, layer.top_k)
        if layer.moe_config.is_sequence_parallel or layer.moe_config.has_bias:
            raise ValueError(
                "expert offload has no slot transfer/dispatch support for sequence-parallel or biased experts"
            )
        self.layer_name = layer.layer_name
        self.num_experts = layer.local_num_experts
        self.num_slots = expert_offload_config.num_device_experts
        self.top_k = layer.top_k
        self.device = torch.device(layer.moe_config.device)
        self.adapter = MXFPExpertAdapter(layer, quant_scheme)
        self.host_store = HostExpertStore(layer, self.adapter.tensor_names)
        self.slot_to_expert: tuple[int, ...]
        self.resident_valid = True
        self.lrc_policy = LRCExpertCachePolicy(self.num_experts) if expert_offload_config.cache_policy_enabled else None
        self.manager: ExpertOffloadManager | None = None
        self.resident: dict[str, torch.Tensor] = {}
        self.expert_weight_bytes = 0
        self.mapping: ExpertMapBuffer | None = None
        self.topk_ids_cpu: torch.Tensor
        self._pending_grouped_graph_routes: tuple[set[int], list[int]] | None = None
        self._prefetch_enabled = os.environ.get("MOE_GRAPH_PREFETCH") == "prefetch"
        from collections import deque
        self.graph_batch_queue = deque()
        self._prefetch_first_experts = None
        self._prefetch_plan = None
        self.combined_eager = False

    def initialize_storage(self, layer) -> None:
        self.host_store.copy_from_layer(layer, pin_memory=self.device.type == "npu")
        self.resident = self.adapter.load_experts(self.host_store, range(self.num_slots), self.device)
        if self.device.type == "npu":
            torch.npu.current_stream(self.device).synchronize()
            self.host_store.convert_to_native_layout(self.adapter, self.device)
            self.expert_weight_bytes = sum(weight.expert_bytes for weight in self.host_store.prepared.values())
        self.mapping = ExpertMapBuffer(self.num_experts, self.device)
        # Capturable descriptors reserve room for both resident groups.
        self.topk_ids_cpu = torch.empty(
            2 * self.num_slots, dtype=torch.int32, device="cpu", pin_memory=self.device.type == "npu"
        )
        # Preserve Parameter objects and their loader metadata.
        for name, tensor in self.resident.items():
            getattr(layer, name).data = tensor
        self.slot_to_expert = tuple(range(self.num_slots))

    def prepare(self, layer, topk_ids, *, allow_decode_split: bool = False):
        # Loading attaches the manager and creates the map before any forward.
        manager = cast(ExpertOffloadManager, self.manager)
        mapping = cast(ExpertMapBuffer, self.mapping)
        if self.device.type == "npu" and torch.npu.is_current_stream_capturing():
            return (
                ExpertWeightView(layer, self.resident),
                self.prepare_graph(topk_ids),
                manager.get_comm(self, layer.moe_config, self.num_slots),
            )
        if not manager.has_prefill:
            # Only resident selection needs routes on the CPU; prefill loads all experts.
            routed_ids = topk_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1).tolist()
            meta = getattr(manager, "route_meta", (0, None))
            audit = getattr(manager, "observation_audit", None)
            if audit is not None:
                audit.enter(self, "eager", routed_ids, meta)
            self.observe_batch(routed_ids, meta[0])
            selected_expert_ids = set(routed_ids)
            if len(selected_expert_ids) <= self.num_slots:
                # The blocking route D2H above also fences the previous use of this host map.
                slot_to_expert, expert_loads = self.plan_expert_loads(selected_expert_ids, routed_ids)
                self.load_resident(slot_to_expert, expert_loads)
                return (
                    ExpertWeightView(layer, self.resident),
                    mapping.remap(topk_ids),
                    manager.get_comm(self, layer.moe_config, self.num_slots),
                )
            if self.combined_eager and allow_decode_split and manager.lrc_active and self.lrc_policy is not None:
                if self not in manager.full_pool.owners:
                    grouped = plan_groups(self, routed_ids)
                    if grouped is not None:
                        return grouped
                    manager.dedup_graph_counts["eager_h2d_pool_fallbacks"] += 1
                else:
                    manager.dedup_graph_counts["eager_full_pool_hits"] += 1
            if (
                not self.combined_eager
                and allow_decode_split
                and manager.lrc_active
                and self.lrc_policy is not None
                and self not in manager.full_pool.owners
                and len(selected_expert_ids) <= 2 * self.num_slots
            ):
                split = self._plan_decode_split(routed_ids, self.lrc_policy)
                if split is not None:
                    return split
        # Prefill, cached whole layers, and decode splits that cannot save enough
        # host traffic all use the whole-layer pool.
        return (
            ExpertWeightView(layer, manager.full_pool.load_layer(self)),
            topk_ids,
            manager.get_comm(self, layer.moe_config, self.num_experts),
        )

    def observe_batch(self, routes, real_rows):
        if self.manager.lrc_active and self.lrc_policy is not None and real_rows:
            length = real_rows * self.top_k
            if length > len(routes):
                raise ValueError(f"Missing real route rows: {real_rows}, {len(routes)}")
            self.lrc_policy.observe(routes if length == len(routes) else routes[:length], self.top_k)

    def plan_expert_loads(
        self, selected_expert_ids: set[int], routed_ids: list[int] | None = None
    ) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
        policy = self.lrc_policy if cast(ExpertOffloadManager, self.manager).lrc_active else None
        return self._plan_expert_loads(selected_expert_ids, routed_ids, policy)

    def _plan_expert_loads(
        self,
        selected_expert_ids: set[int],
        routed_ids: list[int] | None,
        policy: LRCExpertCachePolicy | None,
        resident_slots=None,
    ) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
        if not self.resident_valid:
            raise RuntimeError(f"Expert residency is invalid for {self.layer_name}")
        current = self.slot_to_expert if resident_slots is None else resident_slots
        slot_to_expert = list(current)
        missing_expert_ids = sorted(selected_expert_ids - set(slot_to_expert))
        if not missing_expert_ids:
            return current, ()
        if policy is not None:
            replaceable_slots = policy.choose_slots(slot_to_expert, selected_expert_ids, len(missing_expert_ids))
        else:
            replaceable_slots = [
                slot for slot, expert_id in enumerate(slot_to_expert) if expert_id not in selected_expert_ids
            ]
        if len(replaceable_slots) < len(missing_expert_ids):
            raise RuntimeError(f"Insufficient safe resident slots for {self.layer_name}")
        expert_loads = tuple(zip(missing_expert_ids, replaceable_slots))
        for expert_id, slot in expert_loads:
            slot_to_expert[slot] = expert_id
        return tuple(slot_to_expert), expert_loads

    def _plan_decode_split(self, routed_ids: list[int], policy: LRCExpertCachePolicy) -> DecodeSplitPlan | None:
        cut = _find_decode_split(routed_ids, self.top_k, self.num_slots)
        if cut is None:
            return None
        offset = cut * self.top_k
        first_routes, second_routes = routed_ids[:offset], routed_ids[offset:]
        first_policy = policy.fork()
        first_slots, first_loads = self._plan_expert_loads(set(first_routes), first_routes, first_policy)
        second_experts = set(second_routes)
        split_loads = len(first_loads) + len(second_experts.difference(first_slots))
        pool_loads = self.num_experts - self.num_slots
        if (pool_loads - split_loads) * self.expert_weight_bytes < DECODE_SPLIT_MIN_H2D_SAVINGS_BYTES:
            return None
        return DecodeSplitPlan(cut, first_slots, first_loads, first_policy, second_routes, second_experts)

    def load_resident(self, slot_to_expert, expert_loads) -> None:
        """Update slots and their map after every weight/scale copy completes."""
        try:
            TorchExpertTransfer.copy_experts(self.adapter, self.host_store, self.resident, expert_loads, self.device)
            cast(ExpertMapBuffer, self.mapping).update(slot_to_expert)
        except Exception:
            self.resident_valid = False
            raise
        self.slot_to_expert = slot_to_expert

    @torch.inference_mode()
    def update_graph(self, num_topk_ids) -> None:
        try:
            manager = cast(ExpertOffloadManager, self.manager)
            # Each graph supplies its own fixed length; unused tail entries are stale.
            routed_ids = self.topk_ids_cpu[:num_topk_ids].tolist()
            meta = self.graph_batch_queue.popleft() if self.graph_batch_queue else (0, None)
            audit = getattr(manager, "observation_audit", None)
            if audit is not None:
                audit.enter(self, "graph", routed_ids, meta)
            self.observe_batch(routed_ids, meta[0])
            slot_to_expert, expert_loads = self.plan_expert_loads(set(routed_ids), routed_ids)
            # Report threads have their own current device/stream state.
            torch.npu.set_device(self.device)
            with torch.npu.stream(manager.graph_load_stream):
                self.load_resident(slot_to_expert, expert_loads)
        except Exception:
            # torch_npu reports and clears callback exceptions. Do not let the
            # graph continue with partially overwritten weights and an old map.
            logger.exception("Expert offload graph callback failed for %s; terminating worker", self.layer_name)
            os._exit(1)

    def stage_grouped_graph_routes(self, topk_ids):
        flat_ids = topk_ids.reshape(-1).to(self.topk_ids_cpu.dtype)
        self.topk_ids_cpu[:flat_ids.numel()].copy_(flat_ids, non_blocking=True)

    def start_group_prefetch(self):
        if not self._prefetch_enabled:
            return
        if self._prefetch_plan is not None:
            raise RuntimeError("Unconsumed expert prefetch")
        selected, routes = self._pending_grouped_graph_routes
        # Plan exactly once, using the serial LRC policy and its original eviction order.
        slots, loads = self._second_transfer or self.plan_expert_loads(selected, routes)
        self._second_transfer = None
        first_experts = self._prefetch_first_experts
        early, late = [], []
        for load in loads:
            old_expert = self.slot_to_expert[load[1]]
            (late if old_expert in first_experts else early).append(load)
        self._prefetch_first_experts = None
        stream = self.manager.graph_load_stream
        if early:
            # Explicit stream submits asynchronously. The second callback fences it.
            TorchExpertTransfer.copy_experts(
                self.adapter, self.host_store, self.resident, early, self.device, stream=stream
            )
        self._prefetch_plan = slots, late, len(early)
        counts = self.manager.dedup_graph_counts
        counts["early_bytes"] += len(early) * self.expert_weight_bytes
        counts["early_experts"] += len(early)
        counts["late_experts"] += len(late)
        counts["layers_with_early"] += bool(early)

    def prepare_grouped_graph(self, topk_ids, total_routes, cut_routes, second):
        torch.npu._launch_host_func(
            torch.npu.current_stream(self.device),
            self.update_grouped_graph,
            (total_routes, cut_routes, second),
        )
        return cast(ExpertMapBuffer, self.mapping).remap(topk_ids)

    @torch.inference_mode()
    def update_grouped_graph(self, args) -> None:
        total_routes, cut_routes, second = args
        manager = cast(ExpertOffloadManager, self.manager)
        try:
            first_plan = None
            if second:
                pending = self._pending_grouped_graph_routes
                self._pending_grouped_graph_routes = None
                if pending is None:
                    raise RuntimeError("Overflow subgraph ran after a fit decision")
                manager.dedup_graph_counts["conditional_second_group_calls"] += 1
                selected, routes = pending
            else:
                if self._pending_grouped_graph_routes is not None:
                    raise RuntimeError("Previous graph did not complete the second expert group")
                routes = self.topk_ids_cpu[:total_routes].tolist()
                meta = self.graph_batch_queue.popleft() if self.graph_batch_queue else (0, None)
                audit = getattr(manager, "observation_audit", None)
                if audit is not None:
                    audit.enter(self, "graph", routes, meta)
                self.observe_batch(routes, meta[0])
                selected = set(routes)
                if len(selected) <= self.num_slots:
                    manager.dedup_graph_counts["layers_fit"] += 1
                else:
                    first_routes, second_routes = routes[:cut_routes], routes[cut_routes:]
                    self._pending_grouped_graph_routes = set(second_routes), second_routes
                    routes, selected = first_routes, set(first_routes)
                    if self.manager.lrc_active and self.lrc_policy is not None:
                        first_plan, self._second_transfer = plan_transfers(
                            self, (selected, self._pending_grouped_graph_routes[0]))
                    else:
                        first_plan = self._second_transfer = None
                    if self._prefetch_enabled:
                        self._prefetch_first_experts = selected
                    manager.dedup_graph_counts["layers_overflow"] += 1

            torch.npu.set_device(self.device)
            early_count = 0
            if second and self._prefetch_enabled:
                slots, loads, early_count = self._prefetch_plan
                self._prefetch_plan = None
                if early_count and manager.graph_load_stream.query():
                    manager.dedup_graph_counts["early_ready_layers"] += 1
                    manager.dedup_graph_counts["early_ready_experts"] += early_count
                # Late copies are submitted to the same stream and load_resident
                # drains it before publishing. With no late copies, fence explicitly.
                if early_count and not loads:
                    manager.graph_load_stream.synchronize()
            elif second:
                slots, loads = self._second_transfer or self.plan_expert_loads(selected, routes)
                self._second_transfer = None
            else:
                slots, loads = first_plan or self.plan_expert_loads(selected, routes)
            if second and (loads or early_count):
                manager.dedup_graph_counts["second_group_layers_with_loads"] += 1
                manager.dedup_graph_counts["second_group_experts_loaded"] += len(loads) + early_count
            with torch.npu.stream(manager.graph_load_stream):
                self.load_resident(slots, loads)
        except Exception:
            logger.exception("Grouped expert graph callback failed for %s", self.layer_name)
            os._exit(1)

    def prepare_graph(self, topk_ids):
        num_topk_ids = topk_ids.numel()
        # Convert on the device so D2H writes directly into pinned storage.
        self.topk_ids_cpu[:num_topk_ids].copy_(topk_ids.reshape(-1).to(self.topk_ids_cpu.dtype), non_blocking=True)
        torch.npu._launch_host_func(torch.npu.current_stream(self.device), self.update_graph, num_topk_ids)
        return cast(ExpertMapBuffer, self.mapping).remap(topk_ids)


class FullExpertPool:
    """Reuse two full-layer buffers, prefetching on a separate stream."""

    def __init__(self):
        self.tensors: dict[str, torch.Tensor] = {}
        self.buffers: list[dict[str, torch.Tensor]] = []
        self.owners: list[LayerOffloadBinding | None] = []
        self.bindings: list[LayerOffloadBinding] = []
        self.load_stream = None
        self.compute_stream = None
        self.inflight = False
        self.has_prefill = True
        self.graph_residency_pending = False

    def allocate(self, bindings) -> None:
        self.bindings = list(bindings)
        first_binding, *remaining_bindings = self.bindings
        expert_layout = self._expert_layout(first_binding)
        for binding in remaining_bindings:
            if self._expert_layout(binding) != expert_layout:
                raise ValueError(
                    "expert offload requires identical expert layouts for the shared full pool; "
                    f"{binding.layer_name} differs from {first_binding.layer_name}"
                )
        # Allocate in the scheme's native format, including scale strides.
        self.buffers = [
            first_binding.adapter.allocate_weights(
                first_binding.host_store, first_binding.num_experts, first_binding.device
            )
            for _ in range(2)
        ]
        self.tensors = self.buffers[0]
        if first_binding.device.type == "npu":
            self.load_stream = torch.npu.Stream(device=first_binding.device)
        self.owners = [None] * len(self.buffers)

    @staticmethod
    def _expert_layout(binding):
        if binding.device.type == "npu":
            import torch_npu

        return (
            binding.num_experts,
            binding.adapter.quant_scheme.quant_type,
            {
                name: (
                    tuple(tensor.shape[1:]),
                    tuple(tensor.stride()),
                    tensor.dtype,
                    torch_npu.get_npu_format(tensor) if binding.device.type == "npu" else None,
                    binding.host_store.prepared[name].expert_bytes if binding.host_store.prepared else None,
                )
                for name, tensor in binding.resident.items()
            },
        )

    def set_batch_phase(self, has_prefill):
        if not has_prefill:
            # Decode can replace resident bytes that a look-ahead copy still reads.
            self.drain()
        self.has_prefill = has_prefill

    def drain(self):
        if self.inflight:
            self.load_stream.synchronize()
            self.inflight = False

    def load_layer(self, binding):
        if binding.device.type == "npu":
            # Join graph callbacks before reading their resident bytes and slot map.
            if binding.manager.graph_streams and self.graph_residency_pending:
                torch.npu.synchronize(binding.device)
                self.graph_residency_pending = False
            compute = torch.npu.current_stream(binding.device)
            if self.compute_stream is not None and self.compute_stream != compute:
                compute.wait_stream(self.compute_stream)
            if self.inflight:
                compute.wait_stream(self.load_stream)
            self.compute_stream = compute

        index = self.bindings.index(binding)
        slot = index % len(self.buffers)
        self._load(binding, slot)
        following = index + 1
        if self.load_stream is not None and self.has_prefill and following < len(self.bindings):
            # Snapshot past computation before the caller submits this layer's
            # MoE. Load the next layer into the other buffer concurrently.
            if self.owners[1 - slot] is not self.bindings[following]:
                self.load_stream.wait_stream(self.compute_stream)
                self.inflight = True
                self._load(self.bindings[following], 1 - slot, stream=self.load_stream)
        return self.buffers[slot]

    def _load(self, binding, slot, *, stream=None):
        if not binding.resident_valid:
            raise RuntimeError(f"Expert residency is invalid for {binding.layer_name}")
        if self.owners[slot] is binding:
            return
        resident_ids = set(binding.slot_to_expert)
        host_loads = tuple(
            (expert_id, expert_id) for expert_id in range(binding.num_experts) if expert_id not in resident_ids
        )
        # Invalidate before submission: even a partial transfer destroys the old layer.
        self.owners[slot] = None
        TorchExpertTransfer.copy_experts(
            binding.adapter,
            binding.host_store,
            self.buffers[slot],
            host_loads,
            binding.device,
            resident_weights=binding.resident,
            resident_loads=tuple(enumerate(binding.slot_to_expert)),
            stream=stream,
        )
        self.owners[slot] = binding


class ExpertOffloadManager:
    """Own expert storage and transfers for serialized MRV2 eager/graph execution."""

    def __init__(self):
        self.bindings: dict[str, LayerOffloadBinding] = {}
        self.full_pool = FullExpertPool()
        self.comm_methods = {}
        self.graph_load_stream = None
        self.graph_streams = set()
        self.lrc_pending = False
        self.lrc_active = False

    @property
    def has_prefill(self):
        return self.full_pool.has_prefill

    @has_prefill.setter
    def has_prefill(self, value):
        self.full_pool.set_batch_phase(value)

    def capture_stream(self, _desc):
        # Use the actual NPU stream rather than torch_cuda_wrapper's CUDA cache.
        stream = torch.npu.current_stream(self.device)
        if stream not in self.graph_streams:
            torch.npu._subscribe_report(stream)
            self.graph_streams.add(stream)
        return stream

    def unsubscribe_graph_streams(self) -> None:
        torch.npu.synchronize()
        for stream in self.graph_streams:
            torch.npu._unsubscribe_report(stream)
        self.graph_streams.clear()

    def _supports_graph_descriptor(self, desc) -> bool:
        """Bound distinct routes by the padded size, including dummy/padding rows."""
        return (
            bool(self.bindings)
            and desc.uniform_token_count is not None
            and desc.uniform_token_count > 0
            and desc.num_tokens % desc.uniform_token_count == 0
            and all(
                0 < ((desc.num_tokens + 1) // 2) * binding.top_k <= binding.num_slots
                for binding in self.bindings.values()
            )
        )

    def prepare_graph_capture(self, graph_manager, needs_capture) -> None:
        # Capture and dispatch must use the same padded descriptor capacity.
        graph_manager._capture_descs = {
            mode: [desc for desc in descs if self._supports_graph_descriptor(desc)]
            for mode, descs in graph_manager._capture_descs.items()
        }
        graph_manager._candidates = {
            key: [desc for desc in descs if self._supports_graph_descriptor(desc)]
            for key, descs in graph_manager._candidates.items()
        }
        # Main also dispatches uniform decode through a request-indexed table.
        # Capacity excludes a suffix; keep the surviving indices unchanged.
        if hasattr(graph_manager, "_decode_descs"):
            graph_manager._decode_descs = {
                key: list(takewhile(self._supports_graph_descriptor, descs))
                for key, descs in graph_manager._decode_descs.items()
            }
        if needs_capture():
            self.device = graph_manager.device
            self.graph_load_stream = torch.npu.Stream(device=graph_manager.device)
            self.conditional_moe_graph = ConditionalMoeGraph(self)
            graph_manager._capture_stream = self.capture_stream
            graph_manager.capture = partial(self.capture, graph_manager.capture)
            graph_manager.run_fullgraph = partial(self.run_fullgraph, graph_manager.run_fullgraph)

    def run_fullgraph(self, replay_fn, desc, *args, **kwargs):
        for binding in self.bindings.values():
            binding.graph_batch_queue.append(getattr(self, "route_meta", (0, None)))
        self.dedup_graph_counts[f"replays_{desc.num_tokens}"] += 1
        # A prompt tail can replay a decode graph even when has_prefill is True.
        self.full_pool.drain()
        self.full_pool.graph_residency_pending = True
        return replay_fn(desc, *args, **kwargs)

    def capture(self, capture_fn, *args, **kwargs):
        self.has_prefill = False
        self.full_pool.graph_residency_pending = True
        return capture_fn(*args, **kwargs)

    def initialize(self, model) -> None:
        self.dedup_graph_counts: Counter[str] = Counter()
        self.bindings = {
            binding.layer_name: binding
            for layer in model.modules()
            if (binding := getattr(layer, "_expert_offload_binding", None)) is not None
        }
        for binding in self.bindings.values():
            binding.manager = self
        self.lrc_pending = any(binding.lrc_policy is not None for binding in self.bindings.values())
        self.full_pool.allocate(self.bindings.values())

    def start_live_routing(self) -> None:
        if not self.lrc_pending:
            return
        device = next(iter(self.bindings.values())).device
        # Finish startup graph callbacks before collecting real routing history.
        if device.type == "npu":
            torch.npu.synchronize(device)
        self.lrc_active = True
        self.lrc_pending = False

    def get_comm(self, binding, moe_config, num_physical_experts):
        # Lazy import avoids an initialization cycle with quantization and routed experts.
        from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl

        comm_key = (binding.layer_name, num_physical_experts)
        if comm_key not in self.comm_methods:
            execution_moe_config = replace(
                moe_config, num_experts=num_physical_experts, num_local_experts=num_physical_experts
            )
            self.comm_methods[comm_key] = AllGatherCommImpl(execution_moe_config)
        return self.comm_methods[comm_key]


def initialize_expert_offload(runner: NPUModelRunner) -> None:
    """Attach the manager and account for the shared pool after native loading."""
    expert_offload_manager = ExpertOffloadManager()
    memory_allocated_before = torch.npu.memory_allocated(runner.device)
    expert_offload_manager.initialize(runner.model)
    runner.model._expert_offload_manager = expert_offload_manager
    # The shared pool is allocated after the parent's loading profiler.
    runner.model_memory_usage += torch.npu.memory_allocated(runner.device) - memory_allocated_before
