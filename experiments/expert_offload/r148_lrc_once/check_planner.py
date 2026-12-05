"""Check group transfers against all legal cache layouts on small random inputs."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import random
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent / "overlay"))
from group_planning import plan_transfers


def minimum_loads(groups, initial):
    @lru_cache(None)
    def search(index, resident):
        if index == len(groups):
            return 0
        required = groups[index]
        previous = set(resident)
        extra_slots = len(initial) - len(required)
        return len(required - previous) + min(
            search(index + 1, tuple(sorted(required.union(keep))))
            for keep in combinations(previous - required, extra_slots)
        )

    return search(0, initial)


def check():
    rng = random.Random(84)
    experts = tuple(range(8))
    for count in range(1, 6):
        for _ in range(120):
            groups = [set(rng.sample(experts, rng.randint(1, 4))) for _ in range(count)]
            initial = tuple(rng.sample(experts, 4))
            binding = SimpleNamespace(
                slot_to_expert=initial, lrc_policy=SimpleNamespace(_victim_key=lambda expert: expert)
            )
            layout = list(initial)
            loads = 0
            for required, (result, transfers) in zip(groups, plan_transfers(binding, groups), strict=True):
                for expert, slot in transfers:
                    layout[slot] = expert
                assert tuple(layout) == result and len(set(layout)) == 4
                assert required.issubset(layout)
                loads += len(transfers)
            assert loads == minimum_loads(groups, initial)


if __name__ == "__main__":
    check()
    print("Passed 600 group-transfer cases")
