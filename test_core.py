"""Unit tests (plain asserts; run with `python tests/test_core.py` or `pytest`)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evolving_kl_pce import BrickFE, EvolvingKL, SparsePCE, covariance, rel_err


def test_proposition1_frobenius_and_projection():
    """Eckart-Young (any rank-M Psi) and Ky Fan (orthogonal projectors) statements of Proposition 1."""
    rng = np.random.default_rng(0); n, M = 40, 5
    A = rng.standard_normal((n, n)); C = A @ A.T
    w, V = np.linalg.eigh(C); w, V = w[::-1], V[:, ::-1]
    C_evo = (V[:, :M] * w[:M]) @ V[:, :M].T
    for _ in range(200):
        Psi = rng.standard_normal((n, M)) * rng.uniform(0.1, 10, M)       # arbitrary rank-M factor, arbitrary scaling
        assert np.linalg.norm(C - C_evo) <= np.linalg.norm(C - Psi @ Psi.T) + 1e-9      # (a) Frobenius: holds for ANY Psi
        Q, _ = np.linalg.qr(rng.standard_normal((n, M))); P = Q @ Q.T
        assert np.trace(C) - np.trace(P @ C) >= w[M:].sum() - 1e-9                       # (b) MSE of projection >= sum_{i>M} lambda_i
    assert abs((np.trace(C) - np.trace(C_evo)) - w[M:].sum()) < 1e-8                      # equality for the leading eigenspace


def test_old_trace_statement_is_false_for_arbitrary_psi():
    """Counter-example to the original wording (trace inequality for arbitrary Psi): scaling Psi up breaks it."""
    rng = np.random.default_rng(1); n, M = 30, 4
    A = rng.standard_normal((n, n)); C = A @ A.T
    w, V = np.linalg.eigh(C); w, V = w[::-1], V[:, ::-1]
    C_evo = (V[:, :M] * w[:M]) @ V[:, :M].T
    Psi = 1e3 * rng.standard_normal((n, M))
    assert np.trace(C - C_evo) > np.trace(C - Psi @ Psi.T)           # the old claim "<=" fails


def test_pce_recovers_polynomial_and_sobol():
    """y = xi1 + 2 xi2 + xi1 xi2  ->  Var = 6, S1 = (1/6, 4/6, 0), ST = (2/6, 5/6, 0), group{1,2}: first-order = 1."""
    rng = np.random.default_rng(2); X = rng.standard_normal((400, 3)); y = X[:, 0] + 2 * X[:, 1] + X[:, 0] * X[:, 1] + 3.0
    for sparse in (False, True):
        m = SparsePCE(3, p=3, q=1.0, sparse=sparse).fit(X, y)
        mean, var = m.moments(); S1, ST = m.sobol()
        assert abs(mean - 3.0) < 1e-8 and abs(var - 6.0) < 1e-8
        assert np.allclose(S1, [1 / 6, 4 / 6, 0], atol=1e-8) and np.allclose(ST, [2 / 6, 5 / 6, 0], atol=1e-8)
        first, total = m.sobol_group([0, 1]); assert abs(first - 1) < 1e-8 and abs(total - 1) < 1e-8
        assert rel_err(y, m.predict(X)) < 1e-12


def test_uniform_shrinkage_is_stress_free():
    """With a spatially uniform eigenstrain and symmetry rollers the brick expands freely: zero stress."""
    fe = BrickFE(8, dose_width=1e6)
    peak, _ = fe.solve(np.full(fe.ne, 1e4), 1e-3)
    assert abs(peak) < 1e-6


def test_procrustes_alignment_fixes_degenerate_modes():
    fe = BrickFE(16); times = [0, 15, 30, 45]
    sign_only = EvolvingKL(fe.xc, times, 10); proc = EvolvingKL(fe.xc, times, 10, degenerate_tol=1e-8)
    ov = lambda kl: min(np.abs(np.sum(kl.phi[a] * kl.phi[b], 0)).min() for a, b in zip(times[:-1], times[1:]))
    assert ov(proc) > 0.95 and ov(sign_only) < 0.2


def test_covariance_matrix_is_symmetric_psd():
    fe = BrickFE(8)
    for kernel in ("se", "m32", "exp"):
        C = covariance(fe.xc, 30, kernel); assert np.allclose(C, C.T) and np.linalg.eigvalsh(C).min() > -1e-9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("passed:", name)
