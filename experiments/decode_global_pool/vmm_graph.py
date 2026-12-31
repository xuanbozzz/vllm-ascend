# SPDX-License-Identifier: Apache-2.0
"""Shared VMM weights for eager decode and single-worker graph replay."""

from __future__ import annotations

import torch

from .expert_weight_transfer import LocalExpertCopyPlan, TorchExpertTransfer
from .vmm_storage import VMMExpertStorage


def supports_vmm_layers(bindings) -> bool:
    first = next(iter(bindings))
    # The split between private and shared pages must match for every layer.
    if not all(
        b.num_slots == first.num_slots and b.device.type == "npu" and not b.adapter.quant_scheme.use_expert_weight_list
        for b in bindings
    ):
        return False
    import acl  # type: ignore[import-not-found]
    import torch_npu

    return all(
        callable(getattr(acl.rt, name, None))
        for name in (
            "mem_get_allocation_granularity",
            "malloc_physical",
            "reserve_mem_address",
            "map_mem",
            "unmap_mem",
            "free_physical",
            "release_mem_address",
        )
    ) and all(
        callable(getattr(getattr(torch_npu, "_C", None), name, None))
        for name in ("_construct_storage_from_data_pointer", "_construct_NPU_Tensor_From_Storage_And_Metadata")
    )


class VMMWeights:
    """Share the first prefill buffer with private resident prefixes."""

    def __init__(self, manager, layers, *, graph: bool):
        self.probe = None
        self.manager = manager
        # Prefill alternates buffers starting at 0. Only an even layer count
        # leaves the final layer in buffer 1, outside the shared scratch pages.
        self.last = next(reversed(layers)) if graph and len(layers) % 2 == 0 else None
        first = next(iter(layers))
        torch.npu.synchronize(first.device)
        torch.npu.empty_cache()
        # The model config can carry an unindexed "npu". ACL physical
        # allocations and native tensors must use the actual indexed device.
        device = next(iter(first.resident.values())).device
        _, _, fields = manager.full_pool.validate_layouts(layers)
        self.storage = VMMExpertStorage(device, fields)
        self.views: dict = {}
        self.copy_plans: dict = {}
        self.prefill: dict[str, torch.Tensor] = {}
        try:
            self.prefill = self.storage.bind(first)
            for i, (b, layer) in enumerate(layers.items()):
                if b is self.last:
                    break
                self.views[b] = self.storage.bind(b, layer)
                self.copy_plans[b] = LocalExpertCopyPlan(b.host_store, self.views[b])
                if i % 4 == 3:
                    torch.npu.empty_cache()
            torch.npu.empty_cache()
        except BaseException:
            self.close()
            raise

    def close(self):
        self.copy_plans.clear()
        self.views.clear()
        self.prefill.clear()
        self.storage.close()

    @staticmethod
    def _observe(b, routes, n):
        scores = None
        if b.topk_weights_cpu is not None:
            scores = b.topk_weights_cpu[: n * b.top_k].view(n, b.top_k).tolist()
        return b.lrc.observe(0, routes[:n], scores)

    def update(self, b, rows):
        # The parent stream has already retired the previous MoE before its
        # successor can reuse these physical pages. Publish only after H2D.
        pool = self.manager.full_pool
        n = int(b.observation_tokens_cpu[0])
        if self.probe is not None:
            self.probe.graph(b, rows, n)
        routes = b.topk_ids_cpu[: rows * b.top_k].view(rows, b.top_k).tolist()
        selected = set().union(*routes)
        # Borrow admission uses the history through the preceding replay. Fit
        # still observes first because its victim selection uses this batch.
        fixed_last = b is self.last and not getattr(self, "share_last", False)
        global_only = getattr(self, "global_only", False) and not fixed_last
        defer_observe = n and not global_only and not fixed_last and len(selected) > b.num_slots
        if global_only:
            # Padded rows execute but only real rows count as observed routes.
            observed = (selected if n == rows else set().union(*routes[:n])) if n else None
        else:
            observed = self._observe(b, routes, n) if n and not defer_observe else None
        torch.npu.set_device(b.device)
        stream = self.manager.graph_load_stream
        with torch.npu.stream(stream):
            if fixed_last:
                # The fixed final layer always reads the second full buffer.
                # Keep the Prefill hit, including during repeated Decode steps.
                host_loads = pool._load(b, 1, stream=stream)
                if host_loads:
                    stream.synchronize()
                b.record_cache_stats(observed, b.slot_to_expert, host_loads, full_pool=True)
                return
            self.load(
                b, selected, stream, replay=True, observed=observed, deferred=(routes, n) if defer_observe else None
            )

    def load(self, b, selected, stream, *, replay=False, observed=None, deferred=None):
        """Eager copies, remap and GMM share one stream. Only callbacks need a fence."""
        slots, fill, borrowed = self.plan(b, selected)
        if borrowed:
            self.manager.full_pool.owners[0] = None
        src_borrow, src_fill = borrowed, fill
        observer = self.probe
        direct = ()
        if observer is not None:
            src_borrow, src_fill, direct = observer.plan(b, selected, borrowed, fill, replay, stream)
            if direct or observer.tuned:
                # Only loads that actually landed in L1 replace residents.
                current = list(b.slot_to_expert)
                for expert, slot in (*src_fill, *observer.promotions):
                    current[slot] = expert
                slots = tuple(current)
        # Start the borrowed copies while the host prepares the resident descriptors.
        for loads in (src_borrow, src_fill):
            if not loads:
                continue
            TorchExpertTransfer.copy_experts(
                b.adapter,
                b.host_store,
                self.views[b],
                loads,
                b.device,
                stream=stream,
                copy_plan=self.copy_plans[b],
            )
        if observer is not None:
            observer.after_copy(b, stream)
        if deferred is not None:
            # Both batches are enqueued. Observe while DMA is running.
            observed = self._observe(b, *deferred)
        if replay and (borrowed or fill):
            stream.synchronize()
        b.record_cache_stats(observed if replay else selected, b.slot_to_expert, len(src_borrow) + len(src_fill))
        b.slot_to_expert = slots
        if direct or (observer is not None and observer.tuned):
            b.mapping.update_sparse(slots, src_borrow, direct)
        else:
            b.mapping.update(slots + tuple(e for e, _ in borrowed))
        if observer is not None and observer.verify:
            observer.verify_mapping(b, selected, direct, stream)

    @staticmethod
    def plan(b, selected):
        if len(selected) <= b.num_slots:
            slots, fill = b.plan_expert_loads(selected)
            return slots, fill, ()

        # Keep hits and admit the hottest misses into unused resident slots.
        slots = list(b.slot_to_expert)
        missing = sorted(selected.difference(slots))
        free = [i for i, expert in enumerate(slots) if expert not in selected]
        if free:
            # Stable ties prefer lower IDs. Restore address order within each batch.
            missing.sort(key=lambda expert: b.lrc.hotness(0, expert), reverse=True)
            missing = sorted(missing[: len(free)]) + sorted(missing[len(free) :])
        fill = tuple(zip(missing[: len(free)], free, strict=True))
        for expert, slot in fill:
            slots[slot] = expert
        borrowed = tuple((expert, i) for i, expert in enumerate(missing[len(free) :], start=b.num_slots))
        return tuple(slots), fill, borrowed
