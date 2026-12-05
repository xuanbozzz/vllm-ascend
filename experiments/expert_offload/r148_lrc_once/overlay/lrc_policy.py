# SPDX-License-Identifier: Apache-2.0
"""Host-side expert eviction based on local routing history."""

from collections import deque
from collections.abc import Sequence
from copy import copy
from heapq import nsmallest

RECENT_WINDOW = 32
EMA_BETA = 0.9
RECENT_WEIGHT = 1.0
EMA_WEIGHT = 0.5
AGE_WEIGHT = 0.01


class LRCExpertCachePolicy:
    """Track executed logical routes and rank resident experts for eviction."""

    def __init__(self, num_experts: int):
        self.num_experts = num_experts
        self.recent_rows: deque[tuple[int, ...]] = deque()
        self.frequency = [0] * num_experts
        self.ema = [0.0] * num_experts
        self.last_used = [0] * num_experts
        self.step = 0

    def fork(self) -> "LRCExpertCachePolicy":
        """Preview a transfer plan without advancing live routing history."""
        policy = copy(self)
        policy.recent_rows = self.recent_rows.copy()
        policy.frequency = self.frequency.copy()
        policy.ema = self.ema.copy()
        policy.last_used = self.last_used.copy()
        return policy

    def observe(self, routed_ids: Sequence[int], top_k: int) -> None:
        if top_k < 1 or len(routed_ids) % top_k or any(not 0 <= expert < self.num_experts for expert in routed_ids):
            raise ValueError("LRC requires valid logical expert IDs in complete top-k rows")
        for start in range(0, len(routed_ids), top_k):
            row = tuple(routed_ids[start : start + top_k])
            self.step += 1
            if len(self.recent_rows) == RECENT_WINDOW:
                for expert in self.recent_rows.popleft():
                    self.frequency[expert] -= 1
            self.recent_rows.append(row)
            for expert in row:
                self.frequency[expert] += 1
            for expert in dict.fromkeys(row):
                elapsed = self.step - self.last_used[expert]
                self.ema[expert] = self.ema[expert] * EMA_BETA**elapsed + (1 - EMA_BETA)
                self.last_used[expert] = self.step

    def _victim_key(self, expert: int) -> tuple[float, int, int]:
        # Store the EMA at the last hit and account for intervening misses lazily.
        last_used = self.last_used[expert]
        age = self.step - last_used if last_used else 0
        heat = RECENT_WEIGHT * self.frequency[expert] + EMA_WEIGHT * self.ema[expert] * EMA_BETA**age - AGE_WEIGHT * age
        return heat, last_used, expert

    def choose_slots(self, resident: Sequence[int], protected: set[int], count: int) -> list[int]:
        available = (slot for slot, expert in enumerate(resident) if expert not in protected)
        return nsmallest(count, available, key=lambda slot: self._victim_key(resident[slot]))
