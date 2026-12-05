# SPDX-License-Identifier: Apache-2.0
"""MoE quantization extension owned entirely by expert offload."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import DecodeGroups, DecodeSplitPlan
from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import TorchExpertTransfer
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import ExpertWeightView
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.quant_type import QuantType

if TYPE_CHECKING:
    from vllm_ascend.ascend_config import ExpertOffloadConfig
    from vllm_ascend.distributed.expert_transfer.expert_offload_manager import LayerOffloadBinding
    from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult


class ExpertOffloadMoEMethod(AscendFusedMoEMethod):
    """Reuse native weight creation and execution with bounded expert storage."""

    # Prevent the loader from moving the complete CPU layer to the NPU.
    requires_device_loading: bool = False

    def __init__(self, native_method, moe_config, expert_offload_config: ExpertOffloadConfig) -> None:
        if not isinstance(native_method, AscendFusedMoEMethod):
            raise ValueError(
                "selected quantization method does not support expert offload; "
                "a supported Ascend quantized routed-expert scheme is required"
            )
        if native_method.quant_method.quant_type not in (QuantType.W4A8MXFP, QuantType.W8A8MXFP):
            raise ValueError(
                f"expert offload supports only W4A8-MXFP and W8A8-MXFP; got {native_method.quant_method.quant_type}"
            )
        super().__init__(native_method.quant_method, moe_config)
        self.expert_offload_config = expert_offload_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer._expert_offload_binding.initialize_storage(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts=None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> FusedExpertsResult:
        original_comm = _EXTRA_CTX.moe_comm_method
        binding = layer._expert_offload_binding
        try:
            if (
                topk_ids.numel() > binding.num_slots
                and binding.device.type == "npu"
                and torch.npu.is_current_stream_capturing()
            ):
                if shared_experts is not None or shared_experts_input is not None or layer.dynamic_eplb:
                    raise ValueError("Grouped graph experiment requires separate shared experts and static routing")
                if get_ascend_config().multistream_overlap_shared_expert:
                    raise ValueError("Conditional MoE graph requires shared-expert overlap to be disabled")
                return self._apply_conditional_graph(binding, layer, x, topk_weights, topk_ids)
            prepared = binding.prepare(
                layer, topk_ids, allow_decode_split=shared_experts is None and shared_experts_input is None
            )
            if isinstance(prepared, DecodeGroups):
                return self._apply_decode_groups(binding, prepared, layer, x, topk_weights, topk_ids)
            if isinstance(prepared, DecodeSplitPlan):
                return self._apply_decode_split(binding, prepared, layer, x, topk_weights, topk_ids)
            execution_layer, physical_topk_ids, execution_comm = prepared
            _EXTRA_CTX.moe_comm_method = execution_comm
            return super().apply(
                layer=execution_layer,
                x=x,
                topk_weights=topk_weights,
                topk_ids=physical_topk_ids,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )
        finally:
            _EXTRA_CTX.moe_comm_method = original_comm

    def _apply_conditional_graph(
        self,
        binding: LayerOffloadBinding,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> FusedExpertsResult:
        manager, mapping = binding.manager, binding.mapping
        assert manager is not None and mapping is not None
        conditional = manager.conditional_moe_graph
        _EXTRA_CTX.moe_comm_method = manager.get_comm(binding, layer.moe_config, binding.num_slots)
        cut = x.shape[0] // 2
        total_routes, cut_routes = topk_ids.numel(), cut * binding.top_k
        if max(cut_routes, total_routes - cut_routes) > binding.num_slots:
            raise ValueError("Graph group exceeds the resident expert capacity")

        # Both branches write into the same tensor owned by the parent graph.
        output = torch.empty_like(x, memory_format=torch.contiguous_format)
        first_rows, second_rows = slice(0, cut), slice(cut, None)
        groups = [
            (x[rows], topk_weights[rows], topk_ids[rows], output[rows], rows)
            for rows in (first_rows, second_rows)
        ]
        binding.stage_grouped_graph_routes(topk_ids)
        overflow, fit = conditional.register(binding, total_routes, cut_routes)
        with conditional.capture_branch(fit):
            result = super().apply(ExpertWeightView(layer, binding.resident), x, topk_weights, mapping.remap(topk_ids))
            if result.routed_out.dtype != output.dtype or result.routed_out.shape != output.shape:
                raise RuntimeError("Unexpected routed expert output shape or dtype")
            output.copy_(result.routed_out)
            output_result = replace(result, routed_out=output, expert_tokens=None)
            del result
        with conditional.capture_branch(overflow):
            for index, (hidden, weights, route_ids, destination, rows) in enumerate(groups):
                view = ExpertWeightView(layer, binding.resident)
                if layer.ascend_pertoken_scale is not None:
                    view.ascend_pertoken_scale = layer.ascend_pertoken_scale[rows]
                if layer.ascend_mc2_mask is not None:
                    view.ascend_mc2_mask = layer.ascend_mc2_mask[rows]
                if index == 0:
                    ids = mapping.remap(route_ids)
                else:
                    ids = binding.prepare_grouped_graph(route_ids, total_routes, cut_routes, True)
                result = super().apply(view, hidden, weights, ids)
                destination.copy_(result.routed_out)
                del result, ids
        return output_result

    def _apply_decode_groups(self, binding, plan, layer, x, topk_weights, topk_ids):
        manager = binding.manager
        counts = manager.dedup_graph_counts
        counts[f"eager_groups_{len(plan.ends)}"] += 1
        counts["eager_segments"] += len(plan.ends)
        _EXTRA_CTX.moe_comm_method = manager.get_comm(binding, layer.moe_config, binding.num_slots)
        compute = torch.npu.current_stream(binding.device)
        if manager.graph_load_stream is None:
            manager.graph_load_stream = torch.npu.Stream(device=binding.device)
        transfer = manager.graph_load_stream
        groups = []
        start = 0
        for end in plan.ends:
            routes = plan.routes[start * binding.top_k:end * binding.top_k]
            groups.append((slice(start, end), routes, set(routes)))
            start = end
        _, first_routes, first_experts = groups[0]
        slots, loads = binding.plan_expert_loads(first_experts, first_routes)
        binding.load_resident(slots, loads)
        results = []
        try:
            for index, (rows, _, selected) in enumerate(groups):
                has_next = index + 1 < len(groups)
                if has_next:
                    _, next_routes, next_experts = groups[index + 1]
                    next_slots, next_loads = binding.plan_expert_loads(next_experts, next_routes)
                    early, late = [], []
                    for load in next_loads:
                        (late if slots[load[1]] in selected else early).append(load)
                    counts["eager_early_experts"] += len(early)
                    counts["eager_late_experts"] += len(late)
                    counts["eager_early_bytes"] += len(early) * binding.expert_weight_bytes
                    if early:
                        counts["eager_early_transitions"] += 1
                        TorchExpertTransfer.copy_experts(binding.adapter, binding.host_store, binding.resident,
                                                         early, binding.device, stream=transfer)
                view = ExpertWeightView(layer, binding.resident)
                if layer.ascend_pertoken_scale is not None:
                    view.ascend_pertoken_scale = layer.ascend_pertoken_scale[rows]
                if layer.ascend_mc2_mask is not None:
                    view.ascend_mc2_mask = layer.ascend_mc2_mask[rows]
                ids = binding.mapping.remap(topk_ids[rows])
                results.append(super().apply(view, x[rows], topk_weights[rows], ids))
                if has_next:
                    # Fence both old slot reads and the asynchronous upload of the pinned map.
                    compute.synchronize()
                    if early:
                        if transfer.query():
                            counts["eager_early_ready_transitions"] += 1
                        transfer.synchronize()
                    binding.load_resident(next_slots, late)
                    slots = next_slots
            return replace(results[-1], routed_out=torch.cat([r.routed_out for r in results], dim=0),
                           before_dispatch_evt=results[0].before_dispatch_evt,
                           shared_activation_overlap_start_evt=results[0].shared_activation_overlap_start_evt)
        except Exception:
            binding.resident_valid = False
            transfer.synchronize()
            raise

    def _apply_decode_split(
        self,
        binding: LayerOffloadBinding,
        plan: DecodeSplitPlan,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> FusedExpertsResult:
        manager, mapping = binding.manager, binding.mapping
        assert manager is not None and mapping is not None
        _EXTRA_CTX.moe_comm_method = manager.get_comm(binding, layer.moe_config, binding.num_slots)
        # Use distinct views for per-row metadata while sharing resident weights.
        first_view = ExpertWeightView(layer, binding.resident)
        second_view = ExpertWeightView(layer, binding.resident)
        cut = plan.cut
        if layer.ascend_pertoken_scale is not None:
            first_view.ascend_pertoken_scale = layer.ascend_pertoken_scale[:cut]
            second_view.ascend_pertoken_scale = layer.ascend_pertoken_scale[cut:]
        if layer.ascend_mc2_mask is not None:
            first_view.ascend_mc2_mask = layer.ascend_mc2_mask[:cut]
            second_view.ascend_mc2_mask = layer.ascend_mc2_mask[cut:]

        binding.load_resident(plan.first_slots, plan.first_loads)
        binding.lrc_policy = plan.first_policy
        first = super().apply(first_view, x[:cut], topk_weights[:cut], mapping.remap(topk_ids[:cut]))

        next_slots, next_loads = binding.plan_expert_loads(plan.second_experts, plan.second_routes)
        if next_loads:
            if binding.device.type == "npu":
                # The first group's kernels and async map upload must finish
                # reading both resident weights and the pinned host map.
                torch.npu.current_stream(binding.device).synchronize()
            binding.load_resident(next_slots, next_loads)
        second = super().apply(second_view, x[cut:], topk_weights[cut:], mapping.remap(topk_ids[cut:]))
        return replace(
            second,
            routed_out=torch.cat((first.routed_out, second.routed_out), dim=0),
            before_dispatch_evt=first.before_dispatch_evt,
            shared_activation_overlap_start_evt=first.shared_activation_overlap_start_evt,
        )
