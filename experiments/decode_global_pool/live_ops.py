"""Experimental graph comparison harness for a single isolated worker."""

import ctypes as ct
import json
import os
import time
import traceback
from collections import Counter
from pathlib import Path

import acl
import elastic
import numpy as np
import tail_probe
import torch
import torch_npu
from pool_live import Pool

from vllm_ascend.compilation import acl_graph as ag
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import LayerOffloadBinding
from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import LocalExpertCopyPlan

root = Path(os.environ["EXP_ROOT"])
names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
sizes = (11796480, 737280, 5898240, 368640)
lib = ct.CDLL(str(root / "libboth.so"))
for op in (lib.first, lib.second):
    op.argtypes = [ct.c_void_p] * 8 + [ct.c_uint32] * 3
    op.restype = None


def log(*args):
    print("[P3]", *args, flush=True)


def send(d, s, n, direction, st):
    rc = acl.rt.memcpy_async(d, n, s, n, direction, st)
    if rc:
        raise RuntimeError(f"copy error {direction}: {rc}")


class Live:
    def __init__(self, m):
        self.m = m
        self.capture_key = None
        self.share_last = False
        self.split = False
        self.pending = None
        self.cap = False
        self.current = "A"
        self.mode = "A"
        self.pool = None
        self.calls = Counter()
        self.checked = 0

    def ready(self):
        self.v = self.m.vmm
        self.fp = self.m.full_pool
        self.bs = list(self.fp.bindings)
        self.ids = {b: i for i, b in enumerate(self.bs)}
        assert len(self.bs) == 40 and len(self.v.views) == 39 and self.v.last is self.bs[-1]
        self.dev = next(iter(self.v.prefill.values())).device
        self.cores = torch.npu.get_device_properties(self.dev).cube_core_num
        assert self.cores == 28
        self.directory = []
        self.tables = []
        self.base_ptrs = {}
        self.sources = {}
        for n, size in zip(names, sizes):
            addrs = [self.v.prefill[n].data_ptr() + j * size for j in range(384)]
            for b in self.bs:
                assert b.host_store.prepared[n].expert_bytes == size
                assert b.resident[n].untyped_storage().nbytes() == 48 * size
                addrs.extend(b.resident[n].data_ptr() + j * size for j in range(48))
            addrs.extend(self.fp.buffers[1][n].data_ptr() + j * size for j in range(384))
            for b in self.bs[:-1]:
                # Temporary rows can straddle a private page in each VMM view.
                addrs.extend(self.v.views[b][n].data_ptr() + j * size for j in range(48, 64))
            assert len(addrs) == 3312 and len(set(addrs[:2688])) == 2688
            self.directory.append(addrs)
            self.tables.append(torch.tensor(addrs, dtype=torch.int64, device=self.dev))
        self.full_dst = {}
        for j, buf in enumerate(self.fp.buffers):
            self.full_dst[j] = [buf[n].data_ptr() for n in names]
        self.maps = {}
        for i, b in enumerate(self.bs):
            plan = LocalExpertCopyPlan(b.host_store, b.resident)
            fields = dict(zip(b.resident, plan.fields))
            self.sources[b] = [fields[n][2] for n in names]
            h = torch.zeros(384, dtype=torch.int32, pin_memory=True)
            d = torch.zeros(384, dtype=torch.int32, device=self.dev)
            lut = np.arange(384, dtype=np.int32)
            lut[:48] = np.arange(384 + 48 * i, 384 + 48 * (i + 1))
            if b is not self.v.last:
                lut[48:64] = np.arange(2688 + 16 * i, 2688 + 16 * (i + 1))
            self.maps[b] = (h, d, h.numpy(), lut)
            view = self.fp.buffers[1] if b is self.v.last else self.v.views[b]
            self.base_ptrs[view["w13_weight"].data_ptr()] = (b, 0)
            self.base_ptrs[view["w2_weight"].data_ptr()] = (b, 1)
            if b is self.v.last:
                continue
            old = b.mapping.remap

            def remap(topk_ids, h=h, d=d, original=old):
                if self.cap and torch.npu.is_current_stream_capturing():
                    d.copy_(h, non_blocking=True)
                    return topk_ids
                return original(topk_ids)

            b.mapping.remap = remap
        self.buf = torch.empty(max(sizes), dtype=torch.uint8, pin_memory=True)
        self.memcmp = ct.CDLL(None).memcmp
        self.memcmp.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
        self.original_update = self.v.update
        self.original_observe = self.v._observe
        self.oldload = self.v.load
        self.v.load = self.load
        self.oldfull = self.fp._load
        self.fp._load = self.full
        self.oldprepare = LayerOffloadBinding.prepare
        rt = self

        def guard(binding, *a, **kw):
            if (
                binding.manager is rt.m
                and rt.mode == "C"
                and not rt.m.has_prefill
                and not torch.npu.is_current_stream_capturing()
            ):
                # Holding stale private ownership through an eager fallback is unsafe.
                raise RuntimeError("unexpected eager decode in global test")
            return rt.oldprepare(binding, *a, **kw)

        LayerOffloadBinding.prepare = guard
        torch.npu.synchronize(self.dev)
        log("pool ready", len(self.maps), len(self.base_ptrs), self.cores)

    def call(self, *args, **kw):
        weight = kw.get("weight")
        if not self.cap or not weight or len(weight) != 1 or not torch.npu.is_current_stream_capturing():
            return self.oldop(*args, **kw)
        pair = self.base_ptrs.get(weight[0].data_ptr())
        if pair is None:
            return self.oldop(*args, **kw)
        b, j = pair
        if b is self.v.last:
            if self.capture_key == "B":
                return self.oldop(*args, **kw)
            # The last layer already uses logical IDs and bypasses remap().
            if j == 0:
                h, d, _, _ = self.maps[b]
                d.copy_(h, non_blocking=True)
        if j == 1 and self.capture_key == "D":
            torch.npu._launch_host_func(torch.npu.current_stream(self.dev), self.wait_w2, self.ids[b])
        a = kw["x"][0]
        scale = kw["per_token_scale"][0]
        counts = kw["group_list"]
        typ = kw["group_list_type"]
        assert counts.numel() == 384 and typ in (0, 1)
        assert a.ndim == 2 and a.shape[1] == (2304 if j else 5120)
        assert kw["output_dtype"] == torch.bfloat16
        assert a.is_contiguous() and scale.is_contiguous() and counts.is_contiguous()
        if not self.calls[j]:
            log("first kernel", j, a.shape, a.dtype, scale.shape, scale.dtype, counts.shape, counts.dtype, typ)
        if typ == 0:
            counts = torch.cat([counts[:1], counts[1:] - counts[:-1]])
        counts = counts.to(torch.int64)
        out = torch.empty((a.shape[0], 5120 if j else 4608), dtype=torch.bfloat16, device=self.dev)
        op = lib.second if j else lib.first
        op(
            torch.npu.current_stream(self.dev).npu_stream,
            a.data_ptr(),
            self.tables[2 * j].data_ptr(),
            scale.data_ptr(),
            self.tables[2 * j + 1].data_ptr(),
            counts.data_ptr(),
            self.maps[b][1].data_ptr(),
            out.data_ptr(),
            384,
            self.cores,
            256,
        )
        self.calls[j] += 1
        return [out]

    def graph_key(self):
        if self.capture_key:
            return self.capture_key
        if self.mode == "A":
            return "A"
        return "D" if self.split else ("P" if self.share_last else "B")

    def wait_w2(self, idx):
        # Runs on the parent stream after GMM1, before GMM2 reads either field.
        try:
            if not self.split or self.pending != idx:
                raise RuntimeError(f"unpaired W2 fence {idx=} pending={self.pending}")
            torch.npu.set_device(self.dev)
            start = time.perf_counter_ns()
            self.m.graph_load_stream.synchronize()
            stats = self.v.probe.stats
            stats["w2_wait_ns"] += time.perf_counter_ns() - start
            stats["w2_done"] += 1
            if self.verify:
                b, selected, loaded = self.check_w2
                self.verify_rows(b, selected, loaded, self.m.graph_load_stream)
                self.check_w2 = None
                if b is self.v.last:
                    with (root / (self.v.probe.tag + ".fence")).open("a") as audit:
                        print(stats["w2_issued"], stats["w2_done"], self.checked, stats["checked_buffer1"], file=audit)
            self.pending = None
        except BaseException:
            traceback.print_exc()
            os._exit(1)

    def configure(self, tag):
        cfg = json.loads((root / "variant.json").read_text())
        self.v.global_only = self.mode == "C" and cfg["skip"]
        self.share_last = self.mode == "C" and cfg["share_last"]
        self.split = self.share_last and cfg["split"]
        self.v.share_last = self.share_last
        assert self.pending is None
        if self.pool is not None:
            assert self.pool.share_last == self.share_last
        self.once = cfg["once"]
        self.keep = cfg["keep"]
        assert self.once or not self.keep
        self.profile = "prof" in tag
        self.v.update = self.original_update
        self.v._observe = self.original_observe
        if self.profile:
            self.perf = (root / (tag + ".perf")).open("x", buffering=131072)
            self.v.update = self.timed_update
            self.v._observe = self.timed_observe
        log("config", tag, cfg)

    def timed_observe(self, *args):
        start = time.perf_counter_ns()
        result = self.original_observe(*args)
        self.obs_ns += time.perf_counter_ns() - start
        return result

    def timed_update(self, b, rows):
        self.obs_ns = self.plan_ns = self.send_ns = self.wait_ns = 0
        t = time.perf_counter_ns()
        self.original_update(b, rows)
        elapsed = time.perf_counter_ns() - t
        routes = b.topk_ids_cpu[: rows * b.top_k].tolist()
        print(
            json.dumps(
                [
                    self.v.probe.stats["prefill"],
                    self.ids[b],
                    int(b.observation_tokens_cpu[0]),
                    elapsed,
                    self.obs_ns,
                    self.plan_ns,
                    self.send_ns,
                    self.wait_ns,
                    routes,
                ]
            ),
            file=self.perf,
        )
        if b is self.v.last:
            self.perf.flush()

    def relocate(self, moves):
        st = torch.npu.current_stream(self.dev)
        start = time.perf_counter_ns()
        for k, size in enumerate(sizes):
            ptrs = self.directory[k]
            for key, src, victim, dst in moves:
                send(ptrs[dst], ptrs[src], size, 3, st.npu_stream)
        st.synchronize()
        stats = self.v.probe.stats
        stats["migration_ns"] += time.perf_counter_ns() - start
        stats["moved"] += len(moves)
        if self.verify:
            for key, src, _, dst in moves:
                i, e = divmod(key, 384)
                for k, size in enumerate(sizes):
                    send(self.buf.data_ptr(), self.directory[k][dst], size, 2, st.npu_stream)
                    st.synchronize()
                    if self.memcmp(self.buf.data_ptr(), self.sources[self.bs[i]][k][e], size):
                        raise RuntimeError(f"bad migration {i=} {e=} {dst=} {k=}")
                stats["verified_moves"] += 1

    def reclaim(self):
        if self.once and not self.pool.dirty:
            return
        was_dirty = self.pool.dirty
        t = time.perf_counter_ns()
        self.pool.prefill(self.once, self.keep, self.relocate)
        elapsed = time.perf_counter_ns() - t
        stats = self.v.probe.stats
        stats["rebuilds"] += 1
        stats["reclaim_ns"] += elapsed
        if was_dirty:
            stats["dp"] += 1

    def enter(self, pr, tag):
        if tag == pr.tag:
            return
        if len(tag) < 3 or tag[:2] not in ("CW", "CC") or not tag.isalnum():
            raise ValueError("Expected a unique CW or CC tag with an alphanumeric suffix")
        torch.npu.synchronize(self.dev)
        self.mode = tag[0]
        self.checked = 0
        if tag[1] == "W":
            self.pool = None
        else:
            assert (self.mode == "C") == (self.pool is not None)
        self.verify = "verify" in tag
        self.configure(tag)
        log("select", tag, self.mode)

    def verify_rows(self, b, selected, loaded, st):
        # Read one hit and one miss per layer on the short validation traces.
        if not self.verify:
            return
        hit = selected - set(loaded)
        keys = ([min(hit)] if hit else []) + ([min(loaded)] if loaded else [])
        for e in keys:
            j = int(self.maps[b][2][e])
            for k, size in enumerate(sizes):
                send(self.buf.data_ptr(), self.directory[k][j], size, 2, st.npu_stream)
                st.synchronize()
                if self.memcmp(self.buf.data_ptr(), self.sources[b][k][e], size):
                    raise RuntimeError(f"bad contents layer={self.ids[b]} expert={e} slot={j} field={k}")
            if j >= 2304:
                self.v.probe.stats["checked_buffer1"] += 1
            self.checked += 1
        self.v.probe.stats["checked"] = self.checked

    def load(self, b, selected, stream, *, replay=False, observed=None, deferred=None):
        pr = self.v.probe
        h, d, v, lut = self.maps[b]
        if self.mode != "C":
            if replay and pr and self.verify:
                prev = set(b.slot_to_expert)
            self.oldload(b, selected, stream, replay=replay, observed=observed, deferred=deferred)
            if replay and self.mode == "B":
                np.take(lut, b.mapping._host_array, out=v)
                if self.verify:
                    self.verify_rows(b, selected, selected - prev, stream)
            return
        assert replay and self.pool is not None and len(selected) <= 144
        if self.profile:
            t0 = time.perf_counter_ns()
        if self.pending is not None:
            raise RuntimeError("previous layer has unfinished W2")
        misses, mapping = self.pool.plan(self.ids[b], selected)
        if self.profile:
            t1 = time.perf_counter_ns()
        self.fp.owners[0] = None
        if self.share_last:
            self.fp.owners[1] = None
        for k, size in enumerate(sizes):
            if self.split and k == 2 and misses:
                # Publish W13 and its scale before returning to the parent.
                stream.synchronize()
            src, dst = self.sources[b][k], self.directory[k]
            for e, j in misses:
                send(dst[j], src[e], size, 1, stream.npu_stream)
        if self.profile:
            t2 = time.perf_counter_ns()
        if deferred is not None:
            observed = self.v._observe(b, *deferred)
        v.fill(0)
        for e, j in mapping.items():
            v[e] = j
        if self.profile:
            t3 = time.perf_counter_ns()
        if self.split:
            self.pending = self.ids[b]
            pr.stats["w2_issued"] += 1
        elif misses:
            stream.synchronize()
        if self.profile:
            self.plan_ns = t1 - t0
            self.send_ns = t2 - t1
            self.wait_ns = time.perf_counter_ns() - t3
        if self.verify:
            loaded = [e for e, j in misses]
            if self.split:
                self.check_w2 = b, selected, loaded
            else:
                self.verify_rows(b, selected, loaded, stream)
        pr.stats["global_hits"] += len(selected) - len(misses)
        pr.stats["global_active"] += len(selected)
        pr.stats["global_cache"] = len(self.pool.pos)
        previous = b.slot_to_expert
        if self.v.global_only and b.cache_stats_log_interval:
            previous = tuple(selected.difference(e for e, _ in misses))
        b.record_cache_stats(observed, previous, len(misses))

    def full(self, b, slot, *, stream=None):
        if self.mode != "C" or self.pool is None:
            return self.oldfull(b, slot, stream=stream)
        if self.fp.owners[slot] is b:
            return 0
        self.fp.owners[slot] = None
        if slot == 0:
            self.reclaim()
        # On prefill no old private slot can be assumed to hold its original owner.
        base = self.ids[b] * 384
        hits = [(e, self.pool.pos[base + e]) for e in range(384) if base + e in self.pool.pos]
        missing = [e for e in range(384) if base + e not in self.pool.pos]
        st = stream if stream is not None else torch.npu.current_stream(self.dev)
        if self.fp.has_prefill:
            self.v.probe.stats["p_h2d"] += len(missing)
            self.v.probe.stats["p_d2d"] += len(hits)
        assert all(self.pool.private(j) for _, j in hits)
        for k, size in enumerate(sizes):
            src = self.sources[b][k]
            dst = self.full_dst[slot][k]
            for e in missing:
                send(dst + e * size, src[e], size, 1, st.npu_stream)
            for e, j in hits:
                send(dst + e * size, self.directory[k][j], size, 3, st.npu_stream)
        if self.verify and self.fp.has_prefill:
            # Independent source check for one P hit and one P miss per layer.
            for e in ([hits[0][0]] if hits else []) + missing[:1]:
                for k, size in enumerate(sizes):
                    send(self.buf.data_ptr(), self.full_dst[slot][k] + e * size, size, 2, st.npu_stream)
                    st.synchronize()
                    if self.memcmp(self.buf.data_ptr(), self.sources[b][k][e], size):
                        raise RuntimeError("bad prefill row")
                self.v.probe.stats["verified_prefill"] += 1
        if stream is None:
            st.synchronize()
        self.fp.owners[slot] = b
        return len(missing)

    def bind_graphs(self, gm):
        original = gm.capture
        run = gm.run_fullgraph
        versions = {}

        def save(key):
            versions[key] = (gm.graphs, ag._graph_params, gm.hidden_states, getattr(gm, "aux_hidden_states", None))
            log("captured", key, len(gm.graphs), dict(self.calls))

        def select(key):
            gm.graphs, ag._graph_params, gm.hidden_states, aux = versions[key]
            if aux is not None:
                gm.aux_hidden_states = aux
            self.current = key

        def capture(*a, **kw):
            if getattr(gm, "_capture_mem_samples", None) is not None:
                return original(*a, **kw)
            self.cap = False
            result = original(*a, **kw)
            torch.npu.synchronize(self.dev)
            save("A")
            self.oldop = torch_npu.npu_grouped_matmul
            self.cap = True
            torch_npu.npu_grouped_matmul = self.call
            try:
                for key in ("B", "P", "D"):
                    gm.graphs = {}
                    gm._graphs_captured = False
                    ag._graph_params = None
                    ag.set_graph_params(gm.capture_sizes)
                    self.calls.clear()
                    self.capture_key = key
                    original(*a, **kw)
                    torch.npu.synchronize(self.dev)
                    save(key)
                    expected = len(gm.graphs) * (39 if key == "B" else 40)
                    assert self.calls[0] == self.calls[1] == expected and expected > 0, (self.calls, expected)
                    assert set(versions["A"][0]) == set(gm.graphs)
            finally:
                torch_npu.npu_grouped_matmul = self.oldop
                self.cap = False
                self.capture_key = None
                select("A")
            return result

        def replay(*a, **kw):
            key = self.graph_key()
            if key != self.current:
                torch.npu.synchronize(self.dev)
                select(key)
                log("switched", key, self.mode)
            return run(*a, **kw)

        gm.capture = capture
        gm.run_fullgraph = replay
        release = gm.release_graphs

        def drop():
            torch.npu.synchronize(self.dev)
            versions.clear()
            return release()

        gm.release_graphs = drop


def install(m, runner):
    rt = Live(m)
    m.p3 = rt
    model = runner.get_model()
    core = getattr(model, "language_model", model).model
    get_events = core._get_engram_external_events

    def per_graph_events(key, *, prime):
        # All graph variants have the same padded sizes. Each captured
        # wait must be paired with its own Engram producer event.
        version = rt.graph_key()
        return get_events((version, key), prime=prime)

    core._get_engram_external_events = per_graph_events
    orig_init = m.initialize

    def init(*a, **kw):
        ret = orig_init(*a, **kw)
        rt.ready()
        return ret

    m.initialize = init
    prepare = m.prepare_graph_capture

    def prep(gm, need):
        prepare(gm, need)
        if need():
            rt.bind_graphs(gm)
            log("bound graph capture")

    m.prepare_graph_capture = prep
    tail_probe.Selective = elastic.Elastic
    old_prefill = tail_probe.Probe.prefill

    def prefill(pr, tag):
        rt.enter(pr, tag)
        old_prefill(pr, tag)
        assert pr.tuned and isinstance(pr.cache, elastic.Elastic)
        if rt.mode == "C":
            if rt.pool is None:
                rt.pool = Pool(rt.bs, pr.cache.beta, rt.share_last)
            rt.reclaim()

    tail_probe.Probe.prefill = prefill
    log("installed")
