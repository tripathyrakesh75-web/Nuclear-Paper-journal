"""
run_experiments5.py  -  three-dimensional check of the evolving-KL / sparse-PCE conclusions
===========================================================================================

The benchmarks of the other scripts are 2-D plane-stress models. This script repeats the key
experiments on a 3-D finite-element model (``BrickFE3D``: one octant of a brick, trilinear
hexahedra, rollers on the three symmetry planes, shrinkage eigenstrain with a Gaussian in-plane
peak and a mild axial fall-off). The ageing law, kernel and workflow are unchanged; the random
field is now a 3-D field on the 10 x 10 x 10 element mesh.

  V  validation of the 3-D solver: uniform eigenstrain gives zero stress; a thin slab reproduces the
     2-D plane-stress solution; mesh sensitivity (KL modes extended to other meshes by the Nystroem formula)
  S  std of peak stress: full-rank field vs evolving KL vs frozen KL (t = 0 basis, amplitudes rescaled),
     for M = 10, 20, 30 modes at t = 30 and 45 yr. All samples of one time share their germs (paired):
     the first 30 germs of the full-rank field are the germs of the truncated models, the remaining
     germs are independent. Bootstrap 95 % intervals are paired too.
  P  sparse-PCE accuracy (M = 20 germs), Sobol' indices and a failure probability at t = 30 and 45 yr
  F  frozen vs evolving basis through surrogates: a sparse PCE is fitted to the peak stress of each model
     (same germs, M = 20) and the standard deviations are read from 10^6 surrogate samples. This removes most of
     the Monte-Carlo noise of part S, whose paired design is weak in 3-D because modes rotate inside the
     degenerate triplets of the cube

Usage:  python run_experiments5.py [--quick] [--outdir DIR] [--parts V,S,P]
Each part writes results5_<part>.json, so the parts can run in parallel processes
(full run: S about 12 min, P about 10 min, V about 3 min, F about 8 min on one core each).
"""
import argparse
import json
import os
import time
import warnings

import numpy as np

from evolving_kl_pce import (AgeingParams, BrickFE, BrickFE3D, EvolvingKL, FrozenKL, SparsePCE,
                             cross_covariance, nystrom_field_factor, rel_err)

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--outdir", default=".")
ap.add_argument("--parts", default="V,S,P,F")
args = ap.parse_args()
os.makedirs(args.outdir, exist_ok=True)
Q = args.quick
PARTS = args.parts.split(",")
tic0 = time.time()
log = lambda *a: print(f"[{time.time() - tic0:6.0f}s]", *a, flush=True)

N_ELEM = 10                                   # elements per side of the production 3-D mesh
KT = [0, 15, 30, 45]                          # times of the KL eigenpairs [yr]
M_LIST = [10, 20, 30]
fe = BrickFE3D(N_ELEM)
log(f"3-D mesh {N_ELEM}^3: {fe.ne} elements, {fe.n_free} free dofs")
kl = EvolvingKL(fe.xc, KT, max(M_LIST))       # sign-only alignment, as in the 2-D per-time studies
variance_captured = {str(M): {str(t): float(kl.truncate(M).captured[t]) for t in KT} for M in M_LIST}
log("variance captured", variance_captured)


def save(part, obj):
    with open(os.path.join(args.outdir, f"results5_{part}.json"), "w") as f:
        json.dump(obj, f, indent=1)


def boot_ratio(num, den, B=400, seed=1):
    """Paired bootstrap 95 % interval of std(num) / std(den) (same resampled indices for both)."""
    rg = np.random.default_rng(seed)
    n = len(num)
    vals = []
    for _ in range(B):
        i = rg.integers(0, n, n)
        vals.append(num[i].std() / den[i].std())
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return p, max(centre - half, 0.0), centre + half


# ===================================================================================== V
if "V" in PARTS:
    V = {}
    # (1) uniform shrinkage on a uniform body supported by symmetry rollers is stress free
    fe_u = BrickFE3D(6)
    fe_u.dose[:] = 1.0
    V["uniform_eigenstrain_peak_stress_MPa"] = float(fe_u.solve(np.full(fe_u.ne, 1e4), 1e-3)[0])   # scale E*eps = 10 MPa
    log("V uniform eigenstrain", V["uniform_eigenstrain_peak_stress_MPa"])

    # (2) thin-slab limit: a slab of thickness Lz with a z-independent field should approach the 2-D plane-stress solution
    rg = np.random.default_rng(3)
    n = 16
    fe2 = BrickFE(n)
    X, Y = fe2.xc[:, 0], fe2.xc[:, 1]
    E2 = 1e4 * np.exp(0.25 * np.sin(3 * X) + 0.2 * np.cos(4 * Y) + 0.1 * rg.standard_normal(fe2.ne))
    ref = fe2.solve(E2, 2e-3)
    thin = {}
    for Lz in (0.1, 0.05, 0.02, 0.01):
        fe3 = BrickFE3D(n, nz=1, Lz=Lz, axial_drop=0.0)
        r3 = fe3.solve(E2, 2e-3)
        thin[str(Lz)] = dict(peak_3d=float(r3[0]), rel_diff_peak=float(r3[0] / ref[0] - 1),
                             energy_density_ratio=float(r3[1] / Lz / ref[1]))
    V["thin_slab_vs_2d_plane_stress"] = dict(peak_2d=float(ref[0]), n=n, runs=thin)
    log("V thin slab", thin)

    # (3) mesh sensitivity: KL modes of the 10^3 mesh extended to other meshes by the Nystroem formula (t = 45 yr)
    t, M = 45, 20
    kl_m = kl.truncate(M)
    n_real = 12 if Q else 40
    xi_set = np.random.default_rng(77).standard_normal((n_real, M))
    mesh = {}
    for nm in ([6, 8, 10] if Q else [6, 8, 10, 12, 14]):
        fe_n = BrickFE3D(nm)
        factor = nystrom_field_factor(cross_covariance(fe_n.xc, fe.xc, t), kl_m.phi[t], kl_m.lam[t])
        q = np.array([fe_n.solve(np.exp(AgeingParams.mu(t) + factor @ x), AgeingParams.shrink(t))[0] for x in xi_set])
        mesh[str(nm)] = dict(mean=float(q.mean()), std=float(q.std()), values=q.tolist())
        log("V mesh", nm, round(q.mean(), 3), round(q.std(), 3))
    ref_key = max(mesh, key=int)
    ref_vals = np.array(mesh[ref_key]["values"])
    for nm, e in mesh.items():
        v = np.array(e.pop("values"))
        e["rel_mean_diff_vs_finest"] = float(v.mean() / ref_vals.mean() - 1)
        e["corr_vs_finest"] = float(np.corrcoef(v, ref_vals)[0, 1])
    V["mesh"] = dict(reference_mesh=int(ref_key), n_realisations=n_real, t=t, M=M, runs=mesh)
    V["variance_captured"] = variance_captured
    save("V", V)

# ===================================================================================== S
if "S" in PARTS:
    NS = 40 if Q else 300
    S = {"n_samples": NS, "variance_captured": variance_captured, "runs": {}}
    for t in (30, 45):
        rg = np.random.default_rng(3100 + t)
        n_all = fe.ne
        shrink = AgeingParams.shrink(t)
        xi30 = rg.standard_normal((NS, max(M_LIST)))
        xi_rest = rg.standard_normal((NS, n_all - max(M_LIST)))
        # full-rank factor: aligned leading modes (same labelling as the truncated models), then the rest of the spectrum
        vals, vecs = kl.eigh_full[t]
        vecs, vals = vecs[:, ::-1], vals[::-1]
        factor = vecs * np.sqrt(np.clip(vals, 0, None))
        factor[:, :max(M_LIST)] = kl.phi[t] * np.sqrt(kl.lam[t])
        xi_full = np.hstack([xi30, xi_rest])
        q_full = np.array([fe.solve(np.exp(AgeingParams.mu(t) + factor @ x), shrink)[0] for x in xi_full])
        ratio = AgeingParams.sigma(t) / AgeingParams.sigma(0)
        S["runs"][str(t)] = {"std_full": float(q_full.std()), "mean_full": float(q_full.mean())}
        for M in M_LIST:
            klM = kl.truncate(M)
            q_evo = np.array([fe.solve(klM.field(x[:M], t), shrink)[0] for x in xi30])
            q_fro = np.array([fe.solve(np.exp(AgeingParams.mu(t) + klM.phi[0] @ (np.sqrt(klM.lam[0]) * ratio * x[:M])), shrink)[0]
                              for x in xi30])
            frozen = FrozenKL(klM, 0)
            S["runs"][str(t)][str(M)] = dict(
                captured=float(klM.captured[t]), cov_err_evolving=float(frozen.cov_error_evolving(t)),
                cov_err_frozen=float(frozen.cov_error_best_frozen(t)),
                std_evo_ratio=float(q_evo.std() / q_full.std()), std_evo_ratio_ci=boot_ratio(q_evo, q_full),
                std_fro_ratio=float(q_fro.std() / q_full.std()), std_fro_ratio_ci=boot_ratio(q_fro, q_full),
                fro_over_evo=float(q_fro.std() / q_evo.std()), fro_over_evo_ci=boot_ratio(q_fro, q_evo))
            log("S", t, M, {k: (np.round(v, 3).tolist() if not isinstance(v, dict) else v)
                            for k, v in S["runs"][str(t)][str(M)].items() if k.startswith(("std", "fro", "cap"))})
        save("S", S)

# ===================================================================================== P
if "P" in PARTS:
    M = 20
    klP = kl.truncate(M)
    N_TR, N_TE = (100, 100) if Q else (600, 500)
    P = {"M": M, "n_test": N_TE, "runs": {}}
    for t in (30, 45):
        rg = np.random.default_rng(5200 + t)
        Xtr, Xte = rg.standard_normal((N_TR, M)), rg.standard_normal((N_TE, M))
        shrink = AgeingParams.shrink(t)
        ytr = np.array([fe.solve(klP.field(x, t), shrink)[0] for x in Xtr])
        yte = np.array([fe.solve(klP.field(x, t), shrink)[0] for x in Xte])
        y_c = float(np.quantile(yte, 0.9))                     # threshold at the empirical 90 % quantile of the test runs
        big = np.random.default_rng(6).standard_normal((1_000_000, M))
        entry = {"y_c": y_c, "mean_fe": float(yte.mean()), "std_fe": float(yte.std())}
        for n_tr in sorted({N_TR // 2, N_TR}):
            model = SparsePCE(M, 4, .75).fit(Xtr[:n_tr], np.log(ytr[:n_tr]))
            pred = np.exp(model.predict(Xte))
            S1, ST = model.sobol()
            k = int((yte > y_c).sum())
            pf_mc, lo, hi = wilson(k, N_TE)
            entry[str(n_tr)] = dict(err=float(rel_err(yte, pred)), n_active=int(len(model.active)),
                                    pf_pce=float((np.exp(model.predict(big)) > y_c).mean()),
                                    pf_mc=pf_mc, pf_mc_ci=[lo, hi], ST_top=[(int(i) + 1, float(ST[i])) for i in np.argsort(-ST)[:4]],
                                    ST_mode1=float(ST[0]))
            log("P", t, n_tr, {k_: v for k_, v in entry[str(n_tr)].items() if k_ in ("err", "n_active", "pf_pce", "pf_mc")})
        P["runs"][str(t)] = entry
        save("P", P)

# ===================================================================================== F
if "F" in PARTS:
    M = 20
    klF = kl.truncate(M)
    N_TR, REPS = (60, 1) if Q else (500, 2)
    big = np.random.default_rng(6).standard_normal((1_000_000, M))
    F = {"M": M, "n_train": N_TR, "runs": {}}
    for t in (30, 45):
        shrink = AgeingParams.shrink(t)
        ratio = AgeingParams.sigma(t) / AgeingParams.sigma(0)
        reps = []
        F["runs"][str(t)] = reps
        for r in range(REPS):
            X = np.random.default_rng(7000 + 10 * t + r).standard_normal((N_TR, M))
            y_evo = np.array([fe.solve(klF.field(x, t), shrink)[0] for x in X])
            y_fro = np.array([fe.solve(np.exp(AgeingParams.mu(t) + klF.phi[0] @ (np.sqrt(klF.lam[0]) * ratio * x)), shrink)[0]
                              for x in X])
            m_evo = SparsePCE(M, 4, .75).fit(X, np.log(y_evo))
            m_fro = SparsePCE(M, 4, .75).fit(X, np.log(y_fro))
            s_evo, s_fro = np.exp(m_evo.predict(big)).std(), np.exp(m_fro.predict(big)).std()
            reps.append(dict(std_evo=float(s_evo), std_fro=float(s_fro), fro_over_evo=float(s_fro / s_evo),
                             mean_evo=float(np.exp(m_evo.predict(big)).mean()), mean_fro=float(np.exp(m_fro.predict(big)).mean()),
                             loo_rmse_log_evo=float(np.sqrt(m_evo.loo)), loo_rmse_log_fro=float(np.sqrt(m_fro.loo)),
                             std_train_evo=float(y_evo.std()), std_train_fro=float(y_fro.std())))
            log("F", t, r, {k: round(v, 4) for k, v in reps[-1].items() if k in ("std_evo", "std_fro", "fro_over_evo")})
            save("F", F)
log("done")
