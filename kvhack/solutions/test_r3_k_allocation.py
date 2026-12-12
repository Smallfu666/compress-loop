"""CPU unit tests for the r3 K-allocation probe. Explicitly invoked, not part of kvhack/tests:

    cd kvhack && python solutions/test_r3_k_allocation.py

Synthetic data only; the pinned artifacts are not touched.  The tests pin the probe's fidelity
to v10's actual quantiser semantics (imported from solutions/v10.py at the base commit) and the
RoPE pair-block algebra the ceiling and the weight assembly rest on.
"""
import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r3_k_allocation_probe as p3  # noqa: E402

try:
    import v10  # solutions/v10.py at the base commit
except ImportError:
    v10 = None


def rand_spd(n, gen):
    a = torch.randn(n, n, generator=gen, dtype=torch.float64)
    return a @ a.T + n * torch.eye(n, dtype=torch.float64)


class TestRopePairAlgebra(unittest.TestCase):
    def test_rope_roundtrip_and_v10_convention(self):
        gen = torch.Generator().manual_seed(1)
        x = torch.randn(50, 128, generator=gen, dtype=torch.float64)
        ang = p3.angles(torch.arange(50) + 7)
        cos, sin = ang.cos(), ang.sin()
        fwd = p3.rope_rows(x, cos, sin)
        back = p3.rope_rows(fwd, cos, sin, inverse=True)
        self.assertTrue(torch.allclose(back, x, atol=1e-12))
        if v10 is not None:  # the probe's rope matches v10's own (halves, not interleaved)
            vc = v10.rope_cos_sin(57, 128, torch.device("cpu"))
            xv = torch.randn(57, 3, 128, generator=gen, dtype=torch.float64)
            got = v10.rope(xv, vc[0].to(torch.float64), vc[1].to(torch.float64))
            want = p3.rope_rows(xv.reshape(-1, 128),
                                p3.angles(torch.arange(57)).cos().repeat_interleave(3, 0),
                                p3.angles(torch.arange(57)).sin().repeat_interleave(3, 0))
            # v10 broadcasts [n, 1, dim/2] against [n, heads, dim]; repeat the head axis
            # v10 builds its tables in float32, so agree to float32 angle precision
            self.assertTrue(torch.allclose(got.reshape(-1, 128), want, atol=2e-5))

    def test_position_sum_weight_matches_brute_force(self):
        gen = torch.Generator().manual_seed(2)
        S = rand_spd(128, gen)
        pos = torch.tensor([0, 1, 2, 5, 17, 100, 999, 4095])
        brute = p3.brute_position_sum_weight(S, pos)
        fast = p3.position_sum_weight(S, p3.rotation_coeffs(pos))
        self.assertLess(float((brute - fast).norm() / brute.norm()), 1e-12)

    def test_position_sum_weight_is_rotation_covariant(self):
        # sum_p R' S R with S = I must be n*I (rotations are orthogonal)
        pos = torch.arange(0, 200, 7)
        W = p3.position_sum_weight(torch.eye(128, dtype=torch.float64), p3.rotation_coeffs(pos))
        self.assertTrue(torch.allclose(W, len(pos) * torch.eye(128, dtype=torch.float64), atol=1e-9))

    def test_pair_view_indexing(self):
        S = torch.arange(128 * 128, dtype=torch.float64).reshape(128, 128)
        Sb = p3.pair_view(S)
        for (i, a, j, b) in [(0, 0, 0, 0), (3, 1, 5, 0), (63, 1, 63, 1), (10, 0, 40, 1)]:
            self.assertEqual(Sb[i, a, j, b].item(), S[64 * a + i, 64 * b + j].item())


class TestV10Fidelity(unittest.TestCase):
    def test_group_rule_matches_v10_groups(self):
        gen = torch.Generator().manual_seed(3)
        var = (torch.rand(8, 128, generator=gen) * 100).double()
        step, tstep = 1.6, 0.8
        comp = v10.KVCompressor if v10 is not None else None
        if comp is None:
            self.skipTest("v10 not importable")
        bare = object.__new__(comp)
        cb, gb, ct, gt = comp._groups(bare, var, step, tstep, 0)
        for h in range(var.shape[0]):
            coded, group = p3.group_index(var[h].clamp_min(1e-24).sqrt(), step)
            self.assertTrue(torch.equal(coded, cb[h]))
            self.assertTrue(torch.equal(group, gb[h].long()))
            coded_t, group_t = p3.group_index(var[h].clamp_min(1e-24).sqrt(), tstep)
            self.assertTrue(torch.equal(coded_t, ct[h]))
            self.assertTrue(torch.equal(group_t, gt[h].long()))

    def test_quantize_matches_v10_default_path(self):
        gen = torch.Generator().manual_seed(4)
        y = torch.randn(64, 128, generator=gen, dtype=torch.float64) * 3
        step = torch.full((128,), 0.8, dtype=torch.float64)
        mine = p3.quantize(y, step)
        if v10 is None:
            self.skipTest("v10 not importable")
        bare = object.__new__(v10.KVCompressor)
        bare.rnd, bare.round_cut = 0.5, 0.5
        theirs = bare._quantize(y / step[None, :], torch.ones(64, dtype=torch.bool))
        self.assertTrue(torch.equal(mine, theirs))

    def test_dropped_column_decodes_to_zero(self):
        gen = torch.Generator().manual_seed(5)
        y = torch.randn(32, 128, generator=gen, dtype=torch.float64) * 0.01  # tiny spread
        v = y.pow(2).mean(0).sqrt()
        step = torch.full((128,), 8.0, dtype=torch.float64)  # v/step << 1/4: everything drops
        err, coded, _ = p3.realized_err(y, step, v)
        self.assertFalse(coded.any())
        self.assertTrue(torch.allclose(err, -y))


class TestSearchAndAccounting(unittest.TestCase):
    def test_column_entropy_matches_exact_entropy(self):
        gen = torch.Generator().manual_seed(6)
        q = torch.randint(-30, 30, (500, 16), generator=gen)
        fast = p3.column_entropy_bits(q)
        for c in range(q.shape[1]):
            self.assertAlmostEqual(float(fast[c]), p3.entropy_bits(q[:, c]), places=9)

    def test_entropy_bits_empty_and_uniform(self):
        self.assertEqual(p3.entropy_bits(torch.zeros(0, dtype=torch.long)), 0.0)
        q = torch.zeros(100, dtype=torch.long)
        self.assertEqual(p3.entropy_bits(q), 0.0)
        q = torch.randint(0, 4, (10000,), generator=torch.Generator().manual_seed(7))
        self.assertAlmostEqual(p3.entropy_bits(q), 2.0, delta=0.02)

    def test_lagrangian_choice_is_monotone_in_lam(self):
        gen = torch.Generator().manual_seed(8)
        dist = torch.rand(4, 128, 10, generator=gen)
        rate = torch.rand(4, 128, 10, generator=gen) * 100
        grid = torch.logspace(-3, 7, 10, base=2.0)
        total = lambda lam: float(
            rate.gather(-1, (dist + lam * rate).argmin(-1)[..., None]).sum())
        self.assertGreater(total(1e-6), total(1e6))
        self.assertGreater(total(1.0), total(100.0))

    def test_fp16_step_table_bytes(self):
        self.assertEqual(p3.META_BYTES_B, 36 * 8 * 128 * 2)
        self.assertEqual(p3.META_BYTES_B, 73728)


class TestUnitDomain(unittest.TestCase):
    def _unit(self, gen, n=600, seed_sigma=True):
        # synthetic capture: base-domain rows with a random covariance, then forward RoPE
        L = torch.linalg.cholesky(rand_spd(128, gen) * 0.05)
        base = torch.randn(n, 128, generator=gen, dtype=torch.float64) @ L.T
        ang = p3.angles(torch.arange(n))
        post = p3.rope_rows(base, ang.cos(), ang.sin())
        sq = rand_spd(128, gen) if seed_sigma else torch.eye(128)
        pos_b = torch.arange(p3.SINK, n - p3.TAIL)
        pos_t = torch.arange(n - p3.TAIL, n)
        ang_c = p3.angles(torch.arange(p3.SINK, n))
        return p3.Unit(post, sq, p3.rotation_coeffs(pos_b), p3.rotation_coeffs(pos_t),
                       ang_c.cos(), ang_c.sin()), base

    def test_unit_reconstruction_roundtrip(self):
        gen = torch.Generator().manual_seed(9)
        u, base = self._unit(gen)
        # y @ B.T * s + mu reconstructs the RoPE-removed rows
        rec = u.y @ u.B.T * u.s + u.mu
        want = base[p3.SINK:]
        self.assertTrue(torch.allclose(rec, want, atol=1e-8))

    def test_basis_is_orthonormal_klt(self):
        gen = torch.Generator().manual_seed(10)
        u, _ = self._unit(gen)
        self.assertTrue(torch.allclose(u.B.T @ u.B, torch.eye(128, dtype=torch.float64), atol=1e-9))
        self.assertTrue(torch.allclose(u.v ** 2, (u.y ** 2).mean(0), atol=1e-8))
        self.assertTrue(bool((u.v[:-1] >= u.v[1:] - 1e-9).all()))  # descending spreads

    def test_exact_distortion_matches_explicit_per_row_sum(self):
        gen = torch.Generator().manual_seed(11)
        u, _ = self._unit(gen)
        err = torch.randn(u.y.shape[0], 128, generator=gen, dtype=torch.float64) * 0.1
        fast = u.exact_distortion(err)
        # explicit: delta = s * err @ B'; u_row = R(p) delta; sum u' Sigma_q u
        delta = err @ u.B.T * u.s
        urow = p3.rope_rows(delta, u.cos_all, u.sin_all)
        want = float(torch.einsum("ri,ij,rj->", urow, u.Mq @ u.Mq.T, urow))
        self.assertAlmostEqual(fast, want, delta=abs(fast) * 1e-10 + 1e-9)

    def test_identity_weight_gives_energy(self):
        # with Sigma_q = I, the proxy is exactly the post-RoPE error energy sum |R(p) delta|^2
        gen = torch.Generator().manual_seed(12)
        u, _ = self._unit(gen, seed_sigma=False)
        err = torch.randn(u.y.shape[0], 128, generator=gen, dtype=torch.float64) * 0.3
        got = u.exact_distortion(err)
        delta = err @ u.B.T * u.s
        want = float((delta * delta).sum())
        self.assertAlmostEqual(got, want, delta=want * 1e-9)

    def test_separable_model_matches_exact_distortion(self):
        # the search's internal model (Gsum row-summed, mean err^2 per column, no row-count
        # factor) must approximate the exact quadratic form on independent errors: this pins
        # the Gsum einsum orientation and the absence of a spurious row-count factor
        gen = torch.Generator().manual_seed(13)
        u, _ = self._unit(gen)
        err = torch.randn(u.y.shape[0], 128, generator=gen, dtype=torch.float64) * 0.2
        exact = u.exact_distortion(err)
        sep = float((u.s ** 2 * (u.Gsum_b * (err[:u.n_b] ** 2).mean(0)
                                 + u.Gsum_t * (err[u.n_b:] ** 2).mean(0))).sum())
        self.assertLess(abs(sep / exact - 1.0), 0.15)  # cross-term noise only


if __name__ == "__main__":
    unittest.main(verbosity=2)
