import random
import unittest
from types import SimpleNamespace

from pool_live import Pool
from reference_pool import Pool as Original

bs = [SimpleNamespace(slot_to_expert=range(48)) for _ in range(40)]


class Tests(unittest.TestCase):
    def check(self, p, physical):
        expected = set(sorted(p.pos, key=lambda k: (-p.cur[k], p.pos[k] < 384, k))[:1920])

        def transfer(moves):
            for key, src, victim, dst in moves:
                assert physical[src] == key and physical[dst] == victim
                assert 16 <= src < 384 <= dst < 2304
                physical[dst] = key

        m = p.prefill(True, True, transfer)
        self.assertEqual(set(p.pos), expected)
        self.assertTrue(all(physical[j] == k for k, j in p.pos.items()))
        self.assertIsNone(p.prefill(True, True, transfer))
        return len(m)

    def test_boundary(self):
        for n, score in [(0, 1), (17, 1), (368, 1), (368, 0)]:
            p = Pool(bs, 0.95)
            for i in range(n):
                k = 39 * 384 + 100 + i % 284 if i < 284 else 38 * 384 + 100 + i - 284
                p.pos[k] = 16 + i
                p.cur[k] = p.scores[k // 384][k % 384] = score
            p.dirty = True
            self.assertEqual(self.check(p, {j: k for k, j in p.pos.items()}), n if score else 0)

    def test_replay(self):
        for beta in [0.825, 0.95]:
            a, p, h = Original(bs, beta), Pool(bs, beta), Pool(bs, beta)
            ph = {j: k for k, j in h.pos.items()}
            rng = random.Random(731)
            for step in range(750):
                for i in range(39):
                    active = set(rng.sample(range(384), rng.choice([6, 24, 50, 144])))
                    self.assertEqual(a.plan(i, active), p.plan(i, active))
                    loads, m = h.plan(i, active)
                    for e, j in loads:
                        ph[j] = i * 384 + e
                    self.assertEqual(set(m), active)
                    self.assertTrue(all(ph[j] == 384 * i + e for e, j in m.items()))
                if step % 67 == 1:
                    a.prefill()
                    p.prefill(True)
                    self.assertEqual(a.pos, p.pos)
                    self.check(h, ph)

    def test_both_buffers(self):
        for keep in (False, True):
            self.check_both_buffers(keep)

    def check_both_buffers(self, keep):
        p = Pool(bs, 0.95, True)
        rng = random.Random(1231)
        ph = {j: k for k, j in p.pos.items()}

        def transfer(moves):
            for k, src, victim, dst in moves:
                assert not p.private(src) and p.private(dst)
                assert ph[src] == k and ph[dst] == victim
                ph[dst] = k

        for rep in range(4):
            self.assertEqual(len(p.free), 752)
            self.assertEqual(len(p.pos), 1920)
            for _ in range(12):
                for i in range(40):
                    active = set(rng.sample(range(384), rng.choice([6, 72, 144])))
                    loads, m = p.plan(i, active)
                    for e, j in loads:
                        self.assertTrue(0 <= j < 2688)
                        ph[j] = 384 * i + e
                    self.assertEqual(set(m), active)
                    self.assertEqual(len(set(m.values())), len(active))
                    self.assertTrue(all(ph[j] == 384 * i + e for e, j in m.items()))
            self.assertEqual(set(p.pos.values()), set(range(16, 2688)))
            self.assertTrue(any(k // 384 == 39 for k in p.pos))
            p.prefill(True, keep, transfer)
            self.assertEqual(set(p.pos.values()), set(range(384, 2304)))
            self.assertTrue(all(ph[j] == k for k, j in p.pos.items()))
            self.assertIsNone(p.prefill(True, keep, transfer))
            ph = {j: k for j, k in ph.items() if p.private(j)}

    def test_failure(self):
        p = Pool(bs, 0.95)
        p.plan(0, {52})
        with self.assertRaises(OSError):
            p.prefill(True, True, lambda m: (_ for _ in ()).throw(OSError()))
        with self.assertRaises(RuntimeError):
            p.plan(1, {1})
        with self.assertRaises(RuntimeError):
            p.prefill()


if __name__ == "__main__":
    unittest.main()
