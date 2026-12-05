"""Contiguous eager MoE grouping with an LRC prefetch-aware tie break."""
from dataclasses import dataclass


@dataclass(frozen=True)
class DecodeGroups:
    routes: list[int]
    ends: tuple[int, ...]


def greedy_group_ends(routes, top_k, slots):
    if not routes or len(routes) % top_k or not 0 < top_k <= slots:
        raise ValueError("Invalid routes or resident capacity")
    ends = []
    selected = set()
    for offset in range(0, len(routes), top_k):
        row = set(routes[offset:offset + top_k])
        if len(selected | row) > slots:
            ends.append(offset // top_k)
            selected.clear()
        selected.update(row)
    return ends + [len(routes) // top_k]


def _balanced_cut(routes, top_k, capacity, start, original, end):
    midpoint = (start + end) // 2
    step = 1 if midpoint < original else -1
    for cut in range(midpoint, original, step):
        if (len(set(routes[start * top_k:cut * top_k])) <= capacity
                and len(set(routes[cut * top_k:end * top_k])) <= capacity):
            return cut
    return original


def plan_groups(binding, routes):
    k = binding.top_k
    ends = greedy_group_ends(routes, k, binding.num_slots)
    resident = binding.slot_to_expert
    history = binding.lrc_policy
    start = 0
    for group in range(len(ends) - 1):
        original, end = ends[group:group + 2]
        balanced = _balanced_cut(routes, k, binding.num_slots, start, original, end)
        best = None
        for cut in dict.fromkeys((original, balanced)):
            first, second = routes[start * k:cut * k], routes[cut * k:end * k]
            first_set = set(first)
            policy = history.fork()
            slots, loads = binding._plan_expert_loads(first_set, first, policy, resident)
            _, next_loads = binding._plan_expert_loads(set(second), second, policy.fork(), slots)
            late = sum(slots[slot] in first_set for _, slot in next_loads)
            key = (len(loads) + late, len(loads) + len(next_loads), abs(cut * 2 - start - end))
            if best is None or key < best[0]:
                best = (key, cut, slots, policy)
        _, chosen, resident, history = best
        ends[group] = chosen
        start = chosen
    return DecodeGroups(routes, tuple(ends))
