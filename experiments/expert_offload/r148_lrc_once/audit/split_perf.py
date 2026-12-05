"""Run a single-NPU, two-way eager MoE experiment on live routes."""

from collections import Counter
import os

import torch

from lrc_audit import LRCAuditWorker
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import _find_decode_split
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import get_manager
from vllm_ascend.distributed.expert_transfer.lrc_policy import LRCExpertCachePolicy


class SplitPerfWorker(LRCAuditWorker):
    def split_perf(self, action, enabled=False):
        runner = self.model_runner
        manager = get_manager(runner.model)
        torch.npu.synchronize(runner.device)
        if action == "install":
            self._install_split_perf(manager)
            return len(manager.bindings)
        if action == "reset":
            manager.full_pool.drain()
            manager.full_pool.owners[:] = [None] * len(manager.full_pool.owners)
            manager.full_pool.graph_residency_pending = False
            for binding in manager.bindings.values():
                initial = tuple(range(binding.num_slots))
                loads = tuple((expert, expert) for expert, prior in enumerate(binding.slot_to_expert) if expert != prior)
                binding.load_resident(initial, loads)
                binding.lrc_policy = LRCExpertCachePolicy(binding.num_experts)
            torch.npu.synchronize(runner.device)
            return None
        if action == "observe_begin":
            from observe_audit import ObserveAudit
            manager.observation_audit = ObserveAudit(manager)
            return True
        if action == "observe_end":
            summary = manager.observation_audit.summary()
            manager.observation_audit = None
            return summary
        if action == "start":
            self._split_perf_counts.clear()
            self._split_enabled = enabled
            for b in manager.bindings.values():
                b.combined_eager = enabled and os.environ.get("MOE_GRAPH_PREFETCH") == "prefetch"
            return None
        if action == "snapshot":
            self._split_enabled = False
            return dict(self._split_perf_counts)
        raise ValueError(action)

    def _install_split_perf(self, manager):
        assert len(manager.bindings) == 43
        assert all(b.num_slots in (84, 126) and b.top_k == 6 for b in manager.bindings.values())
        counts = self._split_perf_counts = Counter()
        self._split_enabled = False
        full_pool = manager.full_pool
        old_pool_load_layer = full_pool.load_layer
        old_pool_load = full_pool._load

        def load_layer(binding):
            if not manager.has_prefill:
                counts["decode_pool_calls"] += 1
                counts["decode_pool_hits"] += binding in full_pool.owners
            return old_pool_load_layer(binding)

        def pool_load(binding, slot, *, stream=None):
            if full_pool.owners[slot] is not binding:
                phase = "prefill_or_mixed" if manager.has_prefill else "decode"
                weight_bytes = binding.expert_weight_bytes
                counts[f"{phase}_pool_loads"] += 1
                counts[f"{phase}_pool_h2d_bytes"] += weight_bytes * (binding.num_experts - binding.num_slots)
                counts[f"{phase}_pool_d2d_bytes"] += weight_bytes * binding.num_slots
            return old_pool_load(binding, slot, stream=stream)

        full_pool.load_layer = load_layer
        full_pool._load = pool_load

        for binding in manager.bindings.values():
            choose = binding._plan_decode_split
            load_resident = binding.load_resident

            def observe_plan(routes, policy, _binding=binding, _choose=choose):
                if not self._split_enabled:
                    return None
                rows = len(routes) // _binding.top_k
                plan = _choose(routes, policy)
                if plan is not None:
                    counts["split_layers"] += 1
                    counts["split_cut_adjusted"] += plan.cut != rows // 2
                elif _find_decode_split(routes, _binding.top_k, _binding.num_slots) is None:
                    counts["split_unfit"] += 1
                else:
                    counts["split_insufficient_savings"] += 1
                return plan

            def observe_load(slots, loads, _binding=binding, _load=load_resident):
                counts["resident_h2d_bytes"] += len(loads) * _binding.expert_weight_bytes
                return _load(slots, loads)

            binding._plan_decode_split = observe_plan
            binding.load_resident = observe_load


    def graph_dedup_stats(self, reset=False):
        runner = self.model_runner
        torch.npu.synchronize(runner.device)
        counts = get_manager(runner.model).dedup_graph_counts
        result = dict(counts)
        if reset:
            counts.clear()
        return result

    def install_directed_probe(self):
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX
        from vllm_ascend.distributed.expert_transfer.expert_offload_method import ExpertOffloadMoEMethod
        from vllm_ascend.distributed.expert_transfer.expert_offload_utils import ExpertWeightView
        from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod

        self._split_enabled = True
        result = self._directed_result = {}
        original = ExpertOffloadMoEMethod.apply

        def checked(method, layer, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
            b = layer._expert_offload_binding
            manager = b.manager
            args = (shared_experts, shared_experts_input)
            if (result or manager.has_prefill or torch.npu.is_current_stream_capturing()
                    or min(topk_ids.numel(), b.num_experts) <= 2 * b.num_slots
                    or b in manager.full_pool.owners or any(arg is not None for arg in args)):
                return original(method, layer, x, topk_weights, topk_ids, *args)
            routes = (torch.arange(topk_ids.numel(), device=x.device) % b.num_experts).to(topk_ids.dtype).view_as(topk_ids)
            before = manager.dedup_graph_counts.copy()
            observed = original(method, layer, x, topk_weights, routes, *args)
            saved = _EXTRA_CTX.moe_comm_method
            try:
                torch.npu.current_stream(b.device).synchronize()
                view = ExpertWeightView(layer, manager.full_pool.load_layer(b))
                _EXTRA_CTX.moe_comm_method = manager.get_comm(b, layer.moe_config, b.num_experts)
                reference = AscendFusedMoEMethod.apply(method, view, x, topk_weights, routes)
                torch.testing.assert_close(observed.routed_out, reference.routed_out, rtol=0.005, atol=0.005)
                max_abs = (observed.routed_out.float() - reference.routed_out.float()).abs().max().item()
            finally:
                _EXTRA_CTX.moe_comm_method = saved
            again = original(method, layer, x, topk_weights, routes, *args)
            torch.testing.assert_close(again.routed_out, reference.routed_out, rtol=0, atol=0)
            delta = manager.dedup_graph_counts - before
            result.update(passed=True, rows=x.shape[0], unique=min(topk_ids.numel(), b.num_experts),
                          max_abs=max_abs, capacity=b.num_slots, counters=dict(delta), full_pool_hit=True)
            return observed

        ExpertOffloadMoEMethod.apply = checked

    def directed_probe_result(self):
        return self._directed_result
