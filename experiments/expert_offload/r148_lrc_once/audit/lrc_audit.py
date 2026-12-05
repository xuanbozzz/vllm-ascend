"""Observe the existing expert planner from a benchmark-only worker extension."""
from functools import wraps
from time import perf_counter_ns

import torch

from vllm_ascend.distributed.expert_transfer.expert_offload_utils import get_manager

TRACE_LIMIT = 36


class LRCAuditWorker:
    def lrc_audit(self, action):
        manager = get_manager(self.model_runner.model)
        assert manager is not None and manager.bindings
        torch.npu.synchronize(self.model_runner.device)
        if action == "install":
            self._lrc_audit_state = {"record": False, "layers": {}}
            for name, binding in manager.bindings.items():
                self._install_lrc_plan_audit(name, binding)
            return {"layers": len(manager.bindings), "lrc_pending": manager.lrc_pending}
        state = self._lrc_audit_state
        if action == "begin_trace":
            state["record"] = True
            return None
        if action == "end_trace":
            state["record"] = False
            traces = {}
            for name, layer in state["layers"].items():
                traces[name] = {key: layer[key] for key in ("initial", "routes", "top_k", "expert_bytes")}
            return traces
        if action == "snapshot":
            return {
                "active": manager.lrc_active,
                "layers": {
                    name: {
                        **layer["stats"],
                        "history_rows": manager.bindings[name].lrc_policy.step
                        if manager.bindings[name].lrc_policy is not None else 0,
                    }
                    for name, layer in state["layers"].items()
                },
            }
        raise ValueError(f"Unknown LRC audit action: {action}")

    def _install_lrc_plan_audit(self, name, binding):
        state = self._lrc_audit_state
        stats = dict(calls=0, hits=0, misses=0, h2d_bytes=0, route_rows=0, planning_ns=0)
        expert_bytes = sum(t.expert_bytes for t in binding.host_store.prepared.values())
        observation = dict(stats=stats, initial=None, routes=[], top_k=binding.top_k, expert_bytes=expert_bytes)
        state["layers"][name] = observation
        plan = binding.plan_expert_loads

        @wraps(plan)
        def observed_plan(selected, routed_ids=None):
            before = binding.slot_to_expert
            start = perf_counter_ns()
            slots, loads = plan(selected, routed_ids)
            stats["planning_ns"] += perf_counter_ns() - start
            stats["calls"] += 1
            stats["hits"] += len(selected) - len(loads)
            stats["misses"] += len(loads)
            stats["h2d_bytes"] += expert_bytes * len(loads)
            if routed_ids is not None:
                stats["route_rows"] += len(routed_ids) // binding.top_k
                if state["record"] and len(observation["routes"]) < TRACE_LIMIT:
                    if observation["initial"] is None:
                        observation["initial"] = before
                    observation["routes"].append(routed_ids)
            return slots, loads

        binding.plan_expert_loads = observed_plan
