"""Fixed L1 order, shared victim cache in Prefill A. No weights move on the host."""

from heapq import heapify, heappop, heappush


class Victims:
    def __init__(self, start=192):
        self.start = start
        self.rank = [[0.0] * 384 for _ in range(39)]
        self.scale = 1.0
        self.clear()

    def clear(self):
        self.pos = {}
        self.value = {}
        self.free = list(range(383, self.start - 1, -1))
        self.heap = []

    def plan(self, layer, selected, residents, borrowed, fill, direct=False):
        # Equivalent to step EMA, up to a common scale (short benchmark).
        if layer == 0:
            self.scale /= 0.97
        row = self.rank[layer]
        for e in selected:
            row[e] += self.scale
        base = layer * 384
        pos = self.pos
        val = self.value
        stash = {}
        hits = []
        freed = []
        reuse = []
        cold_b = []
        cold_f = []
        for loads, miss in ((fill, cold_f), (borrowed, cold_b)):
            for e, j in loads:
                key = base + e
                src = pos.pop(key, None)
                if src is None:
                    miss.append((e, j))
                else:
                    del val[key]
                    # A moves data. B publishes (expert, physical slot) instead.
                    hits.append((e, src) if direct else (src, j))
                    if not direct and j < 48:
                        freed.append(src)
                    else:
                        reuse.append((key, src, row[e]))
        # Protect all hit sources until their D2D reads are issued. Destination slots
        # can be reassigned more than once during planning; only the winner is copied.
        heap = self.heap
        free = self.free
        # Hits have been detached from the eviction heap. Only real L1
        # replacements may demote their old owners. Restore hits after admission.
        for group in (cold_f if direct else fill, cold_b):
            for e, j in group:
                victim = residents[j] if j < 48 else e
                score = row[victim]
                if score == 0:
                    continue
                key = base + victim
                if free:
                    dest = free.pop()
                else:
                    while heap and val.get(heap[0][1]) != heap[0][0]:
                        heappop(heap)
                    if not heap or score <= heap[0][0]:
                        continue
                    _, old = heappop(heap)
                    dest = pos.pop(old)
                    del val[old]
                pos[key] = dest
                val[key] = score
                heappush(heap, (score, key))
                stash[dest] = j
        free.extend(freed)
        for key, slot, score in reuse:
            pos[key] = slot
            val[key] = score
            heappush(heap, (score, key))
        if len(heap) > 768:
            self.heap = [(v, k) for k, v in val.items()]
            heapify(self.heap)
        before = [(j, d) for d, j in stash.items() if j < 48]
        after = [(j, d) for d, j in stash.items() if j >= 48]
        assert len(pos) + len(free) == 384 - self.start
        return cold_b, cold_f, before, hits, after


class Selective(Victims):
    """Keep frequently reused experts in L1. Stream one-offs through scratch."""

    def __init__(self, beta=0.90, margin=0.5, promote=True, tail_min=1.1, promote_gap=1.5):
        super().__init__()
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
        before, admitted = [], []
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
            pos[key], value[key] = dest, score
            heappush(heap, (score, key))
            if old_slot is None:
                admitted.append((e, dest))
            else:
                before.append((old_slot, dest))

        for e, slot in hits.items():
            key = base + e
            pos[key], value[key] = slot, row[e]
            heappush(heap, (row[e], key))
        # Freed promotion sources are safe for a subsequent layer only.
        self.free.extend(src for src, _ in reads)
        if len(heap) > 768:
            self.heap = [(v, k) for k, v in value.items()]
            heapify(self.heap)
        assert len(bypass) <= self.start - 48
        scratch = [(e, j) for j, e in enumerate(sorted(bypass), 48)]
        return scratch + admitted, sorted(fill), before, list(hits.items()), promotions, reads
