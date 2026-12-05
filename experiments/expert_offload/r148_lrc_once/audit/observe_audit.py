"""Count actual policy calls against independently enumerated model batches and layers."""
from collections import Counter
from threading import local

class ObserveAudit:
    def __init__(self, manager):
        self.index = {b:i for i,b in enumerate(manager.bindings.values())}
        self.steps = []
        self.local = local()
        cls = type(next(iter(self.index)).lrc_policy)
        original = cls.observe
        def counted(policy, ids, k):
            item = getattr(self.local, "active", None)
            if item is not None:
                b, state, expected = item
                if policy is b.lrc_policy:
                    offset = state[1]
                    state[0] += 1
                    state[1] += len(ids)
                    if ids != expected[offset:offset+len(ids)]:
                        state[2] = False
                else:
                    state[3] += 1
            return original(policy, ids, k)
        cls.observe = counted

    def step(self, rows):
        record = [rows, None, [[0,0,True,0,0] for _ in self.index]]
        self.steps.append(record)
        return record

    def enter(self, b, mode, ids, meta):
        real_rows, step = meta
        self.local.active = None
        if step is None:
            return
        assert step[1] in (None,mode)
        step[1] = mode
        state = step[2][self.index[b]]
        state[4] += 1
        self.local.active = b, state, ids[:real_rows*b.top_k]

    def summary(self):
        counts = {}
        samples = []
        layers = [Counter() for _ in self.index]
        modes = Counter()
        rows_total = 0
        for i,(rows, mode, entries) in enumerate(self.steps):
            mode = mode or "unknown"
            modes[mode] += 1
            rows_total += rows
            hist = counts.setdefault(mode,Counter())
            for layer,(calls,n,order,previews,entries_seen) in enumerate(entries):
                valid = calls==1 and n==rows*6 and order and entries_seen==1
                hist["layer_steps"] += 1
                hist["calls_"+str(calls)] += 1
                hist["preview_calls"] += previews
                hist["correct_once"] += valid
                hist["entry_errors"] += entries_seen!=1
                hist["row_or_order_errors"] += n!=rows*6 or not order
                layers[layer]["steps"] += 1
                layers[layer]["correct_once"] += valid
                if not valid and len(samples)<8:
                    samples.append([i,layer,mode,rows,calls,n//6,entries_seen])
        return dict(steps=dict(modes),real_rows=rows_total,by_mode=counts,per_layer=layers,examples=samples)
