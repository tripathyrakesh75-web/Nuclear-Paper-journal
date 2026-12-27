"""
run_experiments7.py  -  mesh convergence of benchmark B and identifiability of l
===============================================================================

  V  mesh convergence of the bored brick (benchmark B). The 17 % change of the mean peak stress between the
     24x24 and 48x48 meshes is split into two parts: the finite-element error for one and the same field
     (the field is held fixed on the coarse grid and copied to the fine elements), and the effect of the
     field being resolved better on a finer grid (Nystrom extension of the coarse KL modes). Meshes 24, 48, 96.
  R  can the correlation length be found from data at all?  Synthetic "NDE" measurements of ln E at n points
     of a field with known l and sigma and a 5 % measurement error; maximum-likelihood estimate of (l, sigma). This shows how l(t) could be
     identified in an application and how many measurements are needed. It says nothing about the real
     trend of l(t), only whether the trend could be detected.

Usage:  python run_experiments7.py [--quick] [--outdir DIR] [--parts V,R]
"""
import argparse
import json
import os
import time
import warnings

import numpy as np
from scipy.optimize import minimize

from evolving_kl_pce import (AgeingParams, BrickFE, EvolvingKL, covariance, cross_covariance,
                             nystrom_field_factor)

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--outdir", default=".")
ap.add_argument("--parts", default="V,R")
args = ap.parse_args()
PARTS, Q = args.parts.split(","), args.quick
os.makedirs(args.outdir, exist_ok=True)
tic0 = time.time()
KT = [0, 15, 30, 45]


def log(*msg):
    print(f"[{time.time() - tic0:6.0f}s]", *msg, flush=True)


def save(part, obj):
    with open(os.path.join(args.outdir, f"results7_{part}.json"), "w") as f:
        json.dump(obj, f, indent=1)


# ---------------------------------------------------------------------------------------------
if "V" in PARTS:
    t, M = 45, 10
    N = 40 if Q else 1000
    meshes = (24, 48) if Q else (24, 48, 96)
    kw = dict(bore_radius=0.2, dose_center=(0, 0), dose_width=0.4)
    fe0 = BrickFE(24, **kw)
    kl = EvolvingKL(fe0.xc, KT, M)
    xi = np.random.default_rng(9801).standard_normal((N, M))        # the same germs as the test set of part G of run_experiments6.py
    f_coarse = kl.phi[t] * np.sqrt(kl.lam[t])               # field factor on the 24 x 24 elements
    out = {"t": t, "N": N, "meshes": list(meshes)}
    for n in meshes:
        fe = BrickFE(n, **kw)
        # element of the coarse grid that contains each fine element
        ix = np.minimum((fe.xc[:, 0] * 24).astype(int), 23)
        iy = np.minimum((fe.xc[:, 1] * 24).astype(int), 23)
        parent = iy * 24 + ix
        f_stair = f_coarse[parent]                           # same field, copied to the fine elements
        f_smooth = (f_coarse if n == 24 else
                    nystrom_field_factor(cross_covariance(fe.xc, fe0.xc, t), kl.phi[t], kl.lam[t]))
        mu, shr = AgeingParams.mu(t), AgeingParams.shrink(t)
        det = float(fe.solve(np.full(fe.ne, np.exp(mu)), shr)[0])
        row = dict(deterministic=det)
        for name, F in (("staircase", f_stair), ("smooth", f_smooth)):
            y = np.array([fe.solve(np.exp(mu + F @ x), shr)[0] for x in xi])
            row[name] = dict(mean=float(y.mean()), std=float(y.std()), cov=float(y.std() / y.mean()),
                             y=[float(v) for v in y])
            log("V", n, name, row[name]["mean"], row[name]["cov"])
        out[str(n)] = row
    # paired differences with respect to the finest mesh
    nf = str(meshes[-1])
    for n in meshes[:-1]:
        for name in ("staircase", "smooth"):
            a, b = np.array(out[str(n)][name]["y"]), np.array(out[nf][name]["y"])
            out[str(n)][name]["rel_diff_to_finest"] = float((a / b - 1).mean())
    save("V", out)

# ---------------------------------------------------------------------------------------------
if "R" in PARTS:
    fe = BrickFE(24)
    rng = np.random.default_rng(7200)
    reps = 20 if Q else 150
    NOISE = 0.05                                             # std of the measurement error of ln E
    out = {}
    for ell_true in (0.8, 0.4):
        sig_true = 0.3
        d_all = np.linalg.norm(fe.xc[:, None] - fe.xc[None], axis=2)
        C_all = sig_true ** 2 * np.exp(-(d_all / ell_true) ** 2) + 1e-8 * np.eye(fe.ne)
        L = np.linalg.cholesky(C_all)
        res = {}
        for n_pts in (25, 50, 100, 200):
            est = []
            for r in range(reps):
                z = L @ rng.standard_normal(fe.ne)
                idx = rng.choice(fe.ne, n_pts, replace=False)
                d = d_all[np.ix_(idx, idx)]
                zz = z[idx] + NOISE * rng.standard_normal(n_pts)      # measurement scatter

                def nll(p):                                  # p = (log l, log sigma), mean known to be zero
                    l, s = np.exp(p)
                    C = s ** 2 * np.exp(-(d / l) ** 2) + NOISE ** 2 * np.eye(n_pts)
                    try:
                        c = np.linalg.cholesky(C)
                    except np.linalg.LinAlgError:
                        return 1e10
                    a = np.linalg.solve(c, zz)
                    return 0.5 * a @ a + np.log(np.diag(c)).sum()

                best = min((minimize(nll, np.log([l0, 0.3]), method="Nelder-Mead") for l0 in (0.2, 0.5, 1.0)),
                           key=lambda o: o.fun)
                est.append(np.exp(best.x))
            est = np.array(est)
            res[str(n_pts)] = dict(ell_median=float(np.median(est[:, 0])),
                                   ell_p05=float(np.percentile(est[:, 0], 5)),
                                   ell_p95=float(np.percentile(est[:, 0], 95)),
                                   sigma_median=float(np.median(est[:, 1])))
            log("R", ell_true, n_pts, res[str(n_pts)])
        out[str(ell_true)] = res
    save("R", out)
log("done")
