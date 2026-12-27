"""Unit tests for the 3-D solver BrickFE3D (run:  python tests/test_3d.py  from the repository root)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evolving_kl_pce import BrickFE, BrickFE3D, EvolvingKL, SparsePCE   # noqa: E402


def test_element_stiffness_symmetric_and_rigid_body():
    fe = BrickFE3D(3)
    assert np.allclose(fe.Ke0, fe.Ke0.T)
    # a rigid translation and a small rigid rotation produce no strain energy
    coords = np.array(fe._NODE_SIGNS) * 0.5 * np.array(fe.h)
    for u in (np.tile([1.0, -2.0, 0.5], 8),
              np.cross(np.array([0.0, 0.0, 1e-3]), coords).ravel()):
        assert abs(u @ fe.Ke0 @ u) < 1e-9 * np.abs(np.diag(fe.Ke0)).max()
    # 6 rigid-body modes -> 6 zero eigenvalues
    assert np.sum(np.linalg.eigvalsh(fe.Ke0) < 1e-9 * np.linalg.eigvalsh(fe.Ke0).max()) == 6


def test_uniform_eigenstrain_is_stress_free():
    fe = BrickFE3D(5)
    fe.dose[:] = 1.0
    peak, energy = fe.solve(np.full(fe.ne, 1e4), 1e-3)           # scale E * eps = 10 MPa
    assert abs(peak) < 1e-8 and energy < 1e-20


def test_thin_slab_approaches_plane_stress():
    n, rg = 12, np.random.default_rng(3)
    fe2 = BrickFE(n)
    E2 = 1e4 * np.exp(0.25 * np.sin(3 * fe2.xc[:, 0]) + 0.2 * np.cos(4 * fe2.xc[:, 1]) + 0.1 * rg.standard_normal(fe2.ne))
    ref = fe2.solve(E2, 2e-3)
    diffs = []
    for Lz in (0.1, 0.02):
        r3 = BrickFE3D(n, nz=1, Lz=Lz, axial_drop=0.0).solve(E2, 2e-3)
        diffs.append(abs(r3[0] / ref[0] - 1))
        assert abs(r3[1] / Lz / ref[1] - 1) < 0.01                  # strain-energy density
    assert diffs[1] < diffs[0] and diffs[1] < 0.02                  # error shrinks with thickness


def test_pipeline_runs_in_3d():
    fe = BrickFE3D(5)
    kl = EvolvingKL(fe.xc, [0, 30, 45], 6)
    rg = np.random.default_rng(0)
    X = rg.standard_normal((60, 6))
    y = np.array([fe.solve(kl.field(x, 45), 1e-3)[0] for x in X])
    assert np.all(np.isfinite(y)) and y.std() > 0
    SparsePCE(6, 2, 1.0).fit(X, np.log(y)).predict(X)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
