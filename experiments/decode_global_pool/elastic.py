from heapq import heapify, heappop, heappush

from tail_cache import Victims


class Elastic(Victims):
    """Keep frequently reused experts in L1. Stream one-offs through scratch."""

    def __init__(self, beta=0.90, margin=0.5, promote=True, tail_min=1.1, promote_gap=1.5, start=64):
        assert 64 <= start <= 192
        super().__init__(start)
        self.beta = beta
        self.margin = margin
        self.promote = promote
        self.tail_min = tail_min
        self.promote_gap = promote_gap

    def advance(self):
        self.scale /= self.beta
        # All scores share a scale, including those for other layers.
        if self.scale > 1e60:
            factor = self.scale
            for row in self.rank:
                for e, v in enumerate(row):
                    row[e] = v / factor
            self.value = {k: score / factor for k, score in self.value.items()}
            self.heap = [(score, k) for k, score in self.value.items()]
            heapify(self.heap)
            self.scale = 1.0

    def schedule(self, layer, selected, residents):
        if layer == 0:
            self.advance()
        row, unit = self.rank[layer], self.scale
        for e in selected:
            row[e] += unit
        base = layer * 384
        pos, value, heap = self.pos, self.value, self.heap
        missing = sorted(selected.difference(residents))
        # Pin every active tail slot before any admission decision. Removing
        # its score invalidates old heap entries until the whole plan is built.
        hits = {}
        for e in missing:
            key = base + e
            if key in pos:
                hits[e] = pos.pop(key)
                del value[key]

        available = [j for j, e in enumerate(residents) if e not in selected]
        available.sort(key=lambda j: row[residents[j]], reverse=True)
        ranked = sorted(missing, key=row.__getitem__, reverse=True)
        fill, promotions, reads, candidates, bypass = [], [], [], [], []
        for e in ranked:
            src = hits.get(e)
            if available and (src is None or self.promote):
                j = available[-1]
                victim = residents[j]
                # Promote only if reuse outweighs the old resident's score.
                # Do not spend a D2D on a first-touch or near-tied hit.
                gap = self.margin if src is None else self.promote_gap
                threshold = row[victim] + gap * unit
                if row[e] > threshold and (src is None or row[e] > 1.5 * unit):
                    available.pop()
                    if src is None:
                        fill.append((e, j))
                    else:
                        promotions.append((e, j))
                        reads.append((hits.pop(e), j))
                    if row[victim] >= self.tail_min * unit:
                        candidates.append((row[victim], victim, j))
                    continue
            if src is None:
                if row[e] >= self.tail_min * unit:
                    candidates.append((row[e], e, None))
                else:
                    bypass.append(e)

        # Strongest proposals go first. A direct host load into an admitted
        # tail slot needs no scratch-to-tail copy. Only evictions require D2D.
        before, admitted, pending = [], [], []
        for score, e, old_slot in sorted(candidates, reverse=True):
            if self.free:
                dest = self.free.pop()
            else:
                while heap and value.get(heap[0][1]) != heap[0][0]:
                    heappop(heap)
                if not heap or score <= heap[0][0]:
                    if old_slot is None:
                        bypass.append(e)
                    continue
                _, key = heappop(heap)
                dest = pos.pop(key)
                del value[key]
            key = base + e
            pending.append((key, dest, score))
            if old_slot is None:
                admitted.append((e, dest))
            else:
                before.append((old_slot, dest))

        # The first 16 scratch rows never overlap persistent storage. Borrow
        # extra slots on demand, never stealing an active or pending row.
        bypass.sort()
        capacity = self.start - 48
        scratch = [(e, j) for j, e in enumerate(bypass[:capacity], 48)]
        for e in bypass[capacity:]:
            if self.free:
                dest = self.free.pop()
            else:
                while heap and value.get(heap[0][1]) != heap[0][0]:
                    heappop(heap)
                _, key = heappop(heap)
                dest = pos.pop(key)
                del value[key]
            scratch.append((e, dest))
        # These temporary rows can be reused after this layer's GMM2 retires.
        self.free.extend(j for _, j in scratch[capacity:])
        for key, dest, score in pending:
            pos[key], value[key] = dest, score
            heappush(heap, (score, key))
        for e, slot in hits.items():
            key = base + e
            pos[key], value[key] = slot, row[e]
            heappush(heap, (row[e], key))
        # Freed promotion sources are safe for a subsequent layer only.
        self.free.extend(src for src, _ in reads)
        if len(heap) > 768:
            self.heap = [(v, k) for k, v in value.items()]
            heapify(self.heap)
        return scratch + admitted, sorted(fill), before, list(hits.items()), promotions, reads
