# SPDX-License-Identifier: Apache-2.0
"""Host-side ownership of the shared tail of the first VMM prefill buffer."""

from __future__ import annotations

from heapq import heapify, heappop, heappush
from typing import NamedTuple


class HotPlan(NamedTuple):
    loads: list[tuple[int, int]]  # Host expert -> nonresident slot.
    fills: list[tuple[int, int]]  # Host expert -> resident slot.
    demotions: list[tuple[int, int]]  # Resident slot -> shared slot, before fills.
    hits: list[tuple[int, int]]  # Expert -> existing shared slot, read in place.


class DecodeHotCache:
    """Keep private residents per layer and share unused scratch across layers."""

    def __init__(self, layers, num_experts: int, start: int):
        self.layers = {binding: i for i, binding in enumerate(layers)}
        self.num_experts = num_experts
        self.start = start
        self.scores = [[0.0] * num_experts for _ in self.layers]
        self.scale = 1.0
        self.positions: dict[int, int] = {}
        self.values: dict[int, float] = {}
        self.heap: list[tuple[float, int]] = []
        self.clear()

    def clear(self) -> None:
        # Prefill destroys shared bytes, but not per-layer routing history.
        self.positions.clear()
        self.values.clear()
        self.heap.clear()
        self.free = list(range(self.num_experts - 1, self.start - 1, -1))
        self.profile: tuple[float, float] | None = None

    def _rebuild(self) -> None:
        self.heap = [(v, k) for k, v in self.values.items()]
        heapify(self.heap)

    def _advance(self, decay: float) -> None:
        # One common multiplier makes decay O(1) across all layers.
        self.scale /= decay
        if self.scale > 1e60:
            for row in self.scores:
                for expert, score in enumerate(row):
                    row[expert] = score / self.scale
            self.values = {k: v / self.scale for k, v in self.values.items()}
            self._rebuild()
            self.scale = 1.0

    def _take(self, score: float | None = None) -> int | None:
        if self.free:
            return self.free.pop()
        # Active hits have been removed from values. Discard stale priorities.
        while self.heap and self.values.get(self.heap[0][1]) != self.heap[0][0]:
            heappop(self.heap)
        if score is not None and (not self.heap or score <= self.heap[0][0]):
            return None
        _, key = heappop(self.heap)
        del self.values[key]
        return self.positions.pop(key)

    def plan(self, binding, selected: set[int], rows: int) -> HotPlan:
        index = self.layers[binding]
        if self.profile is None:
            # Use the initial graph width throughout a batch, including its tail.
            self.profile = (0.825, 0.35) if rows == 6 else (0.95, 0.05)
        decay, margin = self.profile
        if index == 0:
            self._advance(decay)
        scores = self.scores[index]
        for expert in selected:
            scores[expert] += self.scale
        residents = binding.slot_to_expert
        base = index * self.num_experts
        missing = sorted(selected.difference(residents))
        hits = []
        cold = []
        for expert in missing:
            key = base + expert
            if key in self.positions:
                hits.append((expert, self.positions.pop(key)))
                del self.values[key]
            else:
                cold.append(expert)

        available = [i for i, expert in enumerate(residents) if expert not in selected]
        available.sort(key=lambda i: scores[residents[i]], reverse=True)
        fills, bypass = [], []
        candidates: list[tuple[float, int, int | None]] = []
        for expert in sorted(cold, key=scores.__getitem__, reverse=True):
            if available and scores[expert] > scores[residents[available[-1]]] + margin * self.scale:
                slot = available.pop()
                fills.append((expert, slot))
                victim = residents[slot]
                if scores[victim] >= 0.8 * self.scale:
                    candidates.append((scores[victim], victim, slot))
            else:
                # Every cold request just gained one unit, above the 0.8 cutoff.
                candidates.append((scores[expert], expert, None))

        loads: list[tuple[int, int]] = []
        demotions, pending = [], []
        for score, expert, source in sorted(candidates, reverse=True):
            dest = self._take(score)
            if dest is None:
                if source is None:
                    bypass.append(expert)
                continue
            pending.append((expert, dest))
            if source is None:
                loads.append((expert, dest))
            else:
                demotions.append((source, dest))

        # Reserve all overflow rows before returning any for the next layer.
        scratch = []
        for offset, expert in enumerate(sorted(bypass), len(residents)):
            dest = offset if offset < self.start else self._take()
            assert dest is not None
            scratch.append((expert, dest))
        self.free.extend(slot for _, slot in scratch if slot >= self.start)
        for expert, slot in pending + hits:
            key = base + expert
            self.positions[key] = slot
            self.values[key] = scores[expert]
            heappush(self.heap, (scores[expert], key))
        if len(self.heap) > 2 * self.num_experts:
            self._rebuild()
        return HotPlan(scratch + loads, sorted(fills), demotions, hits)
