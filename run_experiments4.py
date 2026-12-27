"""
run_experiments4.py  -  temporal coupling, finer-mesh surrogate and group sensitivities
=======================================================================================
  C1  implied cross-time correlation of the ageing field under the shared-germ construction
      (sign-only alignment vs Procrustes alignment of degenerate eigenspaces)
  C2  effect of the alignment on the joint behaviour of the QoI at two times (marginals unchanged)
  C3  benchmark B on a 48x48 mesh (KL basis extended by the Nystrom formula): surrogate accuracy and Sobol'
  C4  group Sobol' indices for the (near-)degenerate pairs, sign-only vs Procrustes

Usage:  python run_experiments4.py [--quick] [--outdir DIR]       (full run ~6 min on one core)

Sample sizes differ between sections on purpose, to match their cost: C2 only needs FE solves
(N = 1000, or 150 with --quick), whereas C3 and C4 also fit a PCE per case (300 training runs, or
100 with --quick; C3 also uses 1000 test runs). C4 draws new training germs for every time t, so
comparisons are paired between sign-only and Procrustes at a given t, not across times.
"""
import argparse, json, os, time, warnings
import numpy as np
from scipy.stats import ks_2samp
from evolving_kl_pce import (AgeingParams, BrickFE, EvolvingKL, SparsePCE, cross_covariance,
                             nystrom_field_factor, rel_err)
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--outdir", default=".")
args = ap.parse_args(); os.makedirs(args.outdir, exist_ok=True); Q = args.quick
tic0 = time.time(); log = lambda *a: print(f"[{time.time()-tic0:5.0f}s]", *a, flush=True)
M, KT = 10, [0, 15, 30, 45]
feA = BrickFE(24); res = {}
kl_sign = EvolvingKL(feA.xc, KT, M)
kl_proc = EvolvingKL(feA.xc, KT, M, degenerate_tol=1e-8)

# ---- C1: implied pointwise correlation corr(H(x,t_a), H(x,t_b)) averaged over the domain ----------
def implied_corr(kl, ta, tb):
    """Pointwise correlation corr(H(x, t_a), H(x, t_b)) averaged over the domain, as IMPLIED BY THE TRUNCATED
    M-mode model with shared germs (truncated covariance and variance, not those of the full field)."""
    La, Lb = kl.phi[ta] * np.sqrt(kl.lam[ta]), kl.phi[tb] * np.sqrt(kl.lam[tb])      # H_t = L_t xi
    cov = np.sum(La * Lb, axis=1); va, vb = np.sum(La ** 2, axis=1), np.sum(Lb ** 2, axis=1)
    return float(np.mean(cov / np.sqrt(va * vb)))
pairs = [(0, 15), (15, 30), (30, 45), (0, 45)]
res["C1_implied_corr"] = {f"{a}-{b}": dict(sign_only=implied_corr(kl_sign, a, b), procrustes=implied_corr(kl_proc, a, b)) for a, b in pairs}
log("C1", res["C1_implied_corr"])

# ---- C2: joint behaviour of the QoI across time -------------------------------------------------------
# Interpret the joint-exceedance numbers only if the marginals really agree (ks_marginal_pvalue not small);
# otherwise a shifted marginal, not the temporal coupling, would drive the difference.
N = 150 if Q else 1000
XI = np.random.default_rng(404).standard_normal((N, M))
Y = {}
for name, kl in [("sign_only", kl_sign), ("procrustes", kl_proc)]:
    Y[name] = {t: np.array([feA.solve(kl.field(x, t), AgeingParams.shrink(t))[0] for x in XI]) for t in (30, 45)}
c2 = {"ks_marginal_pvalue": {str(t): float(ks_2samp(Y["sign_only"][t], Y["procrustes"][t]).pvalue) for t in (30, 45)}}
ref30, ref45 = (np.quantile(Y["sign_only"][t], .9) for t in (30, 45))     # common thresholds: the sign-only marginals
for name in Y:
    y30, y45 = Y[name][30], Y[name][45]
    q30, q45 = np.quantile(y30, .9), np.quantile(y45, .9)               # each model's own 90 % quantiles (as in the paper)
    c2[name] = dict(corr_log=float(np.corrcoef(np.log(y30), np.log(y45))[0, 1]),
                    joint_exceed_90=float(np.mean((y30 > q30) & (y45 > q45))),
                    joint_exceed_90_common_threshold=float(np.mean((y30 > ref30) & (y45 > ref45))))
res["C2_joint_qoi"] = c2; log("C2", c2)

# ---- C3: benchmark B on a 48x48 mesh, KL basis extended with the Nystrom formula --------------------
cfgB = dict(bore_radius=0.2, dose_center=(0, 0), dose_width=0.4)
fe48 = BrickFE(48, **cfgB); fe24 = BrickFE(24, **cfgB)
c3 = {}
for t in (30, 45):
    # (n_e_48, M) field factor sqrt(lam) * phi_new on the fine mesh (Nystrom: phi_new = C_cross phi / lam)
    field_factor48 = nystrom_field_factor(cross_covariance(fe48.xc, feA.xc, t), kl_sign.phi[t], kl_sign.lam[t])
    rng = np.random.default_rng(700 + t); Ntr, Nte = (100, 150) if Q else (300, 1000)
    Xtr, Xte = rng.standard_normal((Ntr, M)), rng.standard_normal((Nte, M))
    out = {}
    for label, fe, field in [("n48", fe48, lambda x: np.exp(AgeingParams.mu(t) + field_factor48 @ x)), ("n24", fe24, lambda x: kl_sign.field(x, t))]:
        ytr = np.array([fe.solve(field(x), AgeingParams.shrink(t))[0] for x in Xtr]); yte = np.array([fe.solve(field(x), AgeingParams.shrink(t))[0] for x in Xte])
        m = SparsePCE(M, 4, .75).fit(Xtr, np.log(ytr)); S1, ST = m.sobol()
        out[label] = dict(err=float(rel_err(yte, np.exp(m.predict(Xte)))), nact=int(len(m.active)), mean=float(yte.mean()), std=float(yte.std()),
                          cv=float(yte.std() / yte.mean()), ST=ST.tolist())   # cv = coefficient of variation of the QoI
    c3[str(t)] = out; log("C3", t, {k: (v["err"], round(v["mean"], 2), round(v["cv"], 3)) for k, v in out.items()})
res["C3_B_mesh48"] = c3

# ---- C4: group Sobol' indices (benchmark B, n=24): sign-only vs Procrustes -----------------------------
feB24 = fe24; c4 = {}   # the 24x24 bored brick (benchmark B)
for t in (15, 30, 45):
    rng = np.random.default_rng(900 + t); Ntr = 100 if Q else 300; Xtr = rng.standard_normal((Ntr, M))
    row = {}
    for name, kl in [("sign_only", kl_sign), ("procrustes", kl_proc)]:
        ytr = np.array([feB24.solve(kl.field(x, t), AgeingParams.shrink(t))[0] for x in Xtr])
        m = SparsePCE(M, 4, .75).fit(Xtr, np.log(ytr)); _, ST = m.sobol()
        # Individual ST_mode2 / ST_mode3 are not rotation invariant inside the (near-)degenerate pair 2-3; they are
        # shown only to make that point. The group indices (group_23_*, group_78_total, group_910_total) are the
        # meaningful statistics.
        row[name] = dict(ST_mode2=float(ST[1]), ST_mode3=float(ST[2]), group_23_first=m.sobol_group([1, 2])[0], group_23_total=m.sobol_group([1, 2])[1],
                         group_78_total=m.sobol_group([6, 7])[1], group_910_total=m.sobol_group([8, 9])[1], mode1_total=float(ST[0]))
    c4[str(t)] = row; log("C4", t, {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in row.items()})
res["C4_group_sobol"] = c4
with open(os.path.join(args.outdir, "results4.json"), "w") as f:
    json.dump(res, f, indent=1)
log("done")
