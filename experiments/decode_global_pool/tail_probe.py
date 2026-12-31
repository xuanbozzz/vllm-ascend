import hashlib
import json
import os
from array import array
from collections import Counter
from pathlib import Path

from tail_cache import Selective, Victims


class Probe:
    def __init__(self, vmm):
        import acl

        self.copy = acl.rt.memcpy_async
        self.vmm = vmm
        self.pool = vmm.manager.full_pool
        self.bs = self.pool.bindings
        self.ids = {b: i for i, b in enumerate(self.bs)}
        self.root = Path(os.environ["EXP_ROOT"])
        self.tag = ""
        self.cache = Victims()
        self.out = None
        self.stats = Counter()
        self.tuned = False
        self.promotions = ()
        self.trace = None
        self.can_promote = "promotions" in vmm.load.__code__.co_names
        print("[TUNE] promotion support", self.can_promote, flush=True)
        self.verify = False
        self.buf = None
        self.post = []
        self.sel = None
        self.fields = {b: vmm.copy_plans[b].fields for b in vmm.views}
        assert len(self.bs) == 40 and len(self.fields) == 39 and vmm.last is self.bs[-1]
        grain = vmm.storage.grain
        for b, fields in self.fields.items():
            assert b.num_slots == 48 and b.num_experts == 384
            assert len(fields) == 4
            for size, dst, _ in fields:
                assert ((48 * size + grain - 1) // grain) * grain <= 64 * size
                assert len(dst) == 384
        self.unit = sum(f[0] for f in next(iter(self.fields.values())))
        print("[TAIL] checked storage", grain, self.unit, len(self.fields), flush=True)

    def clear(self):
        self.stats["discard"] += len(self.cache.pos)
        self.cache.clear()

    def prefill(self, tag):
        self.clear()
        if tag != self.tag:
            if self.out is not None:
                self.out.close()
            if tag[1] == "W":
                import torch

                dev = self.bs[0].device
                torch.npu.synchronize(dev)
                self.pool.owners[:] = [None, None]
                slots = tuple(range(48))
                for b in self.bs:
                    b.lrc.layer_states[0] = b.lrc._new_state()
                    b.load_resident(slots, tuple(enumerate(slots)))
                torch.npu.synchronize(dev)
            self.tag = tag
            self.tuned = tag[0] in "ABC"
            if self.trace is not None:
                self.trace.close()
            self.trace = (self.root / (tag + ".routes")).open("x", buffering=1) if "trace" in tag else None
            if self.tuned:
                options = json.loads((self.root / "policy.json").read_text())
                assert self.can_promote or not options.get("promote", True)
                self.cache = Selective(**options)
                print("[TUNE]", tag, options, flush=True)
            else:
                self.cache = Victims()
            self.verify = "check" in tag
            if self.verify and self.buf is None:
                import ctypes

                import torch

                self.memcmp = ctypes.CDLL(None).memcmp
                self.memcmp.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
                self.buf = torch.empty(self.unit, dtype=torch.uint8, pin_memory=True)
            self.seen = set()
            self.stats = Counter()
            self.hist = Counter()
            self.calls = Counter()
            self.route = hashlib.sha256()
            self.slots = hashlib.sha256()
            self.out = (self.root / (tag + ".jsonl")).open("x", buffering=1)
            self.sel = None
            self.ix = 0
            self.post = []
            print("[TAIL] begin", tag, "tuned", self.tuned, flush=True)
        self.stats["prefill"] += 1

    def replay(self, desc):
        self.calls[int(getattr(desc, "num_tokens", -1))] += 1

    def graph(self, b, rows, n):
        self.sel = b
        if self.ids[b] == 0:
            self.hist[rows] += 1
            if n != rows:
                self.stats["padded"] += 1

    def moves(self, b, stream, pairs):
        if not pairs:
            return
        cp = self.copy
        st = stream.npu_stream
        for size, ptrs, _ in self.fields[b]:
            for i, j in pairs:
                rc = cp(ptrs[j], size, ptrs[i], size, 3, st)
                if rc:
                    raise RuntimeError(f"tail D2D error {rc}")

    def plan(self, b, selected, borrowed, fill, replay, stream):
        self.post = []
        self.check_hits = []
        self.check_cold = []
        self.promotions = ()
        if not replay or len(selected) > 144:
            self.clear()
            self.stats["fallback"] += 1
            return borrowed, fill, ()
        i = self.ids[b]
        if self.tuned:
            cb, cf, before, hits, self.promotions, reads = self.cache.schedule(i, selected, b.slot_to_expert)
            after = ()
        else:
            cb, cf, before, hits, after = self.cache.plan(i, selected, b.slot_to_expert, borrowed, fill, True)
            reads = ()
        if before or after or hits or cb or reads:
            self.pool.owners[0] = None
        self.moves(b, stream, before)
        self.moves(b, stream, reads)
        if self.verify:
            self.check_hits = [*hits, *self.promotions]
            self.check_cold = [*cb[:1], *cf[:1]]
        self.post = after
        s = self.stats
        s["demote"] += len(before)
        s["store_scratch"] += len(after)
        s["move_back"] += len(reads)
        s["direct"] += len(hits)
        s["tail_hits"] += len(hits) + len(reads)
        if self.trace is not None:
            print(
                json.dumps(
                    [
                        i,
                        sorted(selected),
                        b.slot_to_expert,
                        len(cb) + len(cf),
                        len(before) + len(after) + len(reads),
                        s["prefill"],
                    ],
                    separators=(",", ":"),
                ),
                file=self.trace,
            )
        return cb, cf, hits

    def verify_mapping(self, b, selected, direct, stream):
        # Diagnostic requests only. Copy raw NZ bytes including padding and
        # scales from the published slot, using the independent load stream.
        m = b.mapping._host_array
        slots = [int(m[e]) for e in selected]
        assert len(set(slots)) == len(slots) and all(0 <= j < 384 for j in slots)
        assert all(m[e] == j for j, e in enumerate(b.slot_to_expert))
        self.stats["map_checks"] += len(slots)
        for e, j in self.check_hits + self.check_cold:
            assert e in selected and m[e] == j
            if j >= 192:
                assert 192 <= j < 384 and self.cache.pos[self.ids[b] * 384 + e] == j
            else:
                assert 0 <= j < 192
            self.seen.add(j)
            self.stats["unique_slots"] = len(self.seen)
            offset = 0
            for size, ptrs, _ in self.fields[b]:
                rc = self.copy(self.buf.data_ptr() + offset, size, ptrs[j], size, 2, stream.npu_stream)
                if rc:
                    raise RuntimeError(f"verify D2H {rc}")
                offset += size
            stream.synchronize()
            offset = 0
            for size, _, host in self.fields[b]:
                if self.memcmp(self.buf.data_ptr() + offset, host[e], size):
                    raise RuntimeError(f"weight mismatch {self.ids[b]} {e} {j} {offset}")
                offset += size
            if (e, j) in self.check_hits:
                self.stats["bytes_checked"] += offset
                self.stats["hits_checked"] += 1
            else:
                self.stats["cold_checked"] += 1

    def after_copy(self, b, stream):
        if self.post:
            self.moves(b, stream, self.post)
            self.post = []

    def record(self, b, observed, previous, loads, full):
        graph = self.sel is b
        self.sel = None
        if observed is None:
            self.stats["no_observe"] += 1
            return
        i = self.ids[b]
        s = self.stats
        if i != self.ix:
            s["bad_order"] += 1
        self.ix = (i + 1) % 40
        s["graph" if graph else "eager"] += 1
        s["active"] += len(observed)
        s["h2d"] += loads
        if full:
            s["full"] += 1
            s["last_loads"] += loads
            s["expected"] += loads
        else:
            s["expected"] += len(observed.difference(previous))
        self.route.update(array("H", [i, len(observed), *sorted(observed)]))
        self.slots.update(array("H", previous))
        if i == 39:
            s["steps"] += 1
            self.out.write(
                json.dumps(
                    dict(
                        s,
                        unit=self.unit,
                        cache=len(self.cache.pos),
                        hist=self.hist,
                        calls=self.calls,
                        route=self.route.hexdigest(),
                        slots=self.slots.hexdigest(),
                    )
                )
                + "\n"
            )
