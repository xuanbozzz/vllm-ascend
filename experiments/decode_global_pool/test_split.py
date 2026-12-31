"""Exercise the real host callbacks without loading the NPU libraries."""

import ctypes
import importlib
import os
import sys
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from pool_live import Pool


def load_callbacks():
    base = "vllm_ascend.distributed.expert_transfer"
    stubs = {
        name: Mock()
        for name in (
            "acl",
            "torch",
            "torch_npu",
            "vllm_ascend.compilation",
            base + ".expert_offload_manager",
            base + ".expert_weight_transfer",
        )
    }
    with patch.dict(sys.modules, stubs), patch.dict(os.environ, EXP_ROOT="."), patch.object(ctypes, "CDLL"):
        return importlib.import_module("live_ops")


class SplitTest(unittest.TestCase):
    def setUp(self):
        self.events = []
        mod = load_callbacks()
        mod.send = lambda dest, src, size, direction, stream: self.events.append(src)
        self.stream = SimpleNamespace(npu_stream=0, synchronize=lambda: self.events.append("wait"))
        rt = self.rt = mod.Live(SimpleNamespace(graph_load_stream=self.stream))
        rt.pool = Pool([SimpleNamespace(slot_to_expert=range(48)) for _ in range(40)], 0.95, True)
        rt.mode, rt.dev, rt.split, rt.share_last = "C", 0, True, True
        rt.profile = rt.verify = False
        rt.v = SimpleNamespace(probe=SimpleNamespace(stats=Counter()), global_only=True)
        rt.fp = SimpleNamespace(owners=[0, 1])
        self.layer = b = Mock(slot_to_expert=tuple(range(48)), cache_stats_log_interval=0)
        rt.ids = {b: 39}
        rt.sources = {b: [{99: name} for name in mod.names]}
        rt.directory = [range(2688)] * 4
        self.slots = np.zeros(384, dtype=np.int32)
        rt.maps = {b: (None, None, self.slots, None)}

    def submit(self):
        self.rt.load(self.layer, {0, 99}, self.stream, replay=True)

    def test_split(self):
        self.submit()
        self.assertEqual(self.events, ["w13_weight", "w13_weight_scale", "wait", "w2_weight", "w2_weight_scale"])
        self.assertEqual(self.rt.fp.owners, [None, None])
        self.assertEqual(self.slots[99], self.rt.pool.pos[39 * 384 + 99])
        with self.assertRaisesRegex(RuntimeError, "unfinished W2"):
            self.submit()
        self.rt.wait_w2(39)
        self.assertEqual(self.events[-1], "wait")
        self.assertIsNone(self.rt.pending)
        self.events.clear()
        self.submit()
        self.assertEqual(self.events, [])
        self.rt.wait_w2(39)
        self.assertEqual(self.rt.v.probe.stats["w2_done"], 2)

    def test_unsplit(self):
        self.rt.split = False
        self.submit()
        self.assertEqual(self.events, ["w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale", "wait"])
        self.assertIsNone(self.rt.pending)


if __name__ == "__main__":
    unittest.main()
