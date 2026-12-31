"""Experimental no-promotion global policy. Slot numbers are physical row addresses."""

from heapq import heapify, heappop, heappush


class Pool:
    def __init__(self, bs, beta, share_last=False):
        self.share_last = share_last
        self.beta = beta
        self.scale = 1.0
        self.scores = [[0.0] * 384 for _ in bs]
        self.pos = {i * 384 + e: 384 + 48 * i + j for i, b in enumerate(bs) for j, e in enumerate(b.slot_to_expert)}
        self.capacity = len(self.pos)
        self.dirty = True
        self.failed = False
        self.prefill()

    def private(self, j):
        return 384 <= j < 384 + self.capacity

    def transfers(self):
        # Stable order: score first, then keep residents, then smaller global ID.
        incoming = sorted(((-self.cur[k], k, j) for k, j in self.pos.items() if not self.private(j)))
        victims = sorted(((self.cur[k], -k, j) for k, j in self.pos.items() if self.private(j)))
        moves = []
        for (neg, k, src), (cold, key, dst) in zip(incoming, victims):
            if -neg <= cold:
                break
            moves.append((k, src, -key, dst))
        return moves

    def prefill(self, once=False, keep=False, copy=None):
        if self.failed:
            raise RuntimeError("incomplete cache transfer; reinitialize")
        if once and not self.dirty:
            return None
        survivors = {k: v for k, v in self.pos.items() if self.private(v)}
        moves = self.transfers() if keep and len(self.pos) > self.capacity else []
        for k, src, victim, dst in moves:
            old = survivors.pop(victim)
            assert old == dst
            survivors[k] = dst
        assert len(survivors) == self.capacity == len(set(survivors.values()))
        if moves:
            # After a partially completed DMA neither directory is trustworthy.
            self.failed = True
            copy(moves)
        self.pos = survivors
        self.cur = {k: self.scores[k // 384][k % 384] for k in self.pos}
        end = 384 + self.capacity
        self.free = list(range(end + 383, end - 1, -1)) if self.share_last else []
        self.free.extend(range(383, 15, -1))
        self.heap = [(v, k) for k, v in self.cur.items()]
        heapify(self.heap)
        self.dirty = False
        self.failed = False
        return moves

    def pop_cold(self):
        q = self.heap
        while q:
            val, k = heappop(q)
            if self.cur.get(k) == val:
                del self.cur[k]
                return self.pos.pop(k)
        raise RuntimeError("pool exhausted")

    def plan(self, idx, active):
        if self.failed:
            raise RuntimeError("incomplete cache transfer; reinitialize")
        self.dirty = True
        if idx == 0:
            self.scale /= self.beta
            if self.scale > 1e60:
                for row in self.scores:
                    for j, v in enumerate(row):
                        row[j] = v / self.scale
                self.cur = {k: v / self.scale for k, v in self.cur.items()}
                self.heap = [(v, k) for k, v in self.cur.items()]
                heapify(self.heap)
                self.scale = 1.0
        row = self.scores[idx]
        base = idx * 384
        pin = []
        loads = []
        mapping = {}
        misses = []
        for e in active:
            row[e] += self.scale
            key = base + e
            j = self.pos.get(key)
            if j is None:
                misses.append(e)
            else:
                mapping[e] = j
                del self.cur[key]
                pin.append((e, j))
        # Select globally across layers. Protect all hits until every miss has a slot.
        misses.sort(key=lambda e: (row[e], e), reverse=True)
        q = self.heap
        spare = 0
        for e in misses:
            if self.free:
                j = self.free.pop()
            else:
                while q and self.cur.get(q[0][1]) != q[0][0]:
                    heappop(q)
                if spare < 16 and row[e] <= q[0][0]:
                    j = spare
                    spare += 1
                else:
                    j = self.pop_cold()
            loads.append((e, j))
            mapping[e] = j
            if j >= 16:
                pin.append((e, j))
        for e, j in pin:
            key = base + e
            self.pos[key] = j
            self.cur[key] = row[e]
            heappush(q, (row[e], key))
        if len(q) > 5000:
            self.heap = [(v, k) for k, v in self.cur.items()]
            heapify(self.heap)
        return loads, mapping
