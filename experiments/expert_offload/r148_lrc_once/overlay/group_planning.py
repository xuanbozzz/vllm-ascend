"""Contiguous eager MoE grouping with an LRC prefetch-aware tie break."""
from dataclasses import dataclass


@dataclass(frozen=True)
class DecodeGroups:
    routes: list[int]
    ends: tuple[int, ...]
    transfers: tuple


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


def plan_transfers(binding, groups):
    """Place each whole group, breaking farthest-next-use ties by the batch LRC state."""
    # A group owns all its experts until its computation finishes.
    uses = {}
    for group_id, required in reversed(list(enumerate(groups))):
        for expert in required:
            uses.setdefault(expert, []).append(group_id)
    layout = list(binding.slot_to_expert)
    plans = []
    scores = {}
    never = len(groups)
    policy = binding.lrc_policy
    def heat(slot):
        expert = layout[slot]
        if expert not in scores:
            scores[expert] = policy._victim_key(expert)
        return scores[expert]
    for group_id, required in enumerate(groups):
        for expert in required:
            uses[expert].pop()
        missing = sorted(required.difference(layout))
        buckets = {}
        for slot, expert in enumerate(layout):
            if expert not in required:
                future = uses.get(expert)
                distance = future[-1] if future else never
                buckets.setdefault(distance, []).append(slot)
        chosen = []
        for distance in sorted(buckets, reverse=True):
            remaining = len(missing) - len(chosen)
            if not remaining:
                break
            candidates = buckets[distance]
            if len(candidates) > remaining:
                candidates = sorted(candidates, key=heat)[:remaining]
            chosen.extend(candidates)
        if len(chosen) != len(missing):
            raise ValueError("A token group exceeds resident capacity")
        loads = tuple(zip(missing, chosen))
        for expert, slot in loads:
            layout[slot] = expert
        plans.append((tuple(layout), loads))
    return tuple(plans)


def plan_groups(binding, routes):
    k = binding.top_k
    ends = tuple(greedy_group_ends(routes, k, binding.num_slots))
    starts = (0,) + ends[:-1]
    sets = [set(routes[a*k:b*k]) for a,b in zip(starts, ends)]
    transfers = plan_transfers(binding, sets)
    if len(ends) * binding.num_slots >= binding.num_experts - binding.num_slots:
        if sum(len(loads) for _, loads in transfers) >= binding.num_experts - binding.num_slots:
            return None
    return DecodeGroups(routes, ends, transfers)
