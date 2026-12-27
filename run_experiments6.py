"""
run_experiments6.py  -  additional analyses for the revised paper
=================================================================

Everything here uses the same library, benchmarks and ageing law as the earlier scripts. Each part writes
its own results6_<part>.json, so the parts can run in separate processes.

  C  control for the frozen-basis comparison: keep the t = 0 mode shapes but update the covariance in
     three steps (one global scale / one variance per mode / the full covariance projected on the frozen
     subspace) and compare with the evolving basis. Separates the effect of a fixed basis from the effect of
     a covariance that is not updated.
  P  what the log-PCE gives for the *original* response: moments and Sobol' indices of Y = exp(ln Y fit),
     against the analytic numbers for ln Y, a direct PCE of Y and FE test runs.
  H  PCE hyper-parameters (degree p, hyperbolic q): leave-one-out error used for the selection against
     the error on independent runs.
  M  number of KL modes needed for 90 / 95 / 99 % of the variance, as a function of age (2-D and 3-D).
  L  frozen-basis bias against the final correlation length l(T): how much does the "halving" matter?
  S  symmetry: whole 2-D section without symmetry planes and an independent random field everywhere,
     against the quarter model of the paper.
  I  influence maps d(peak stress)/d(ln E) at the mean state and the linearised variance g' C g; used to
     explain why a shorter correlation length lowers the output variability and why the solid and the
     bored brick weight the modes differently.
  T  brute-force Monte Carlo reference for the failure probability (benchmark A, 30 yr) next to the
     sparse PCE.
  G  what the mesh dependence of the bored brick does to its failure probability.

Usage:  python run_experiments6.py [--quick] [--outdir DIR] [--parts C,P,H,M,L,S,I,T,G]
(full run on one core: C ~8 min, P ~2, H ~6, M <1, L ~5, S ~10, I <1, T ~20, G ~2)
"""
import argparse
import json
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from evolving_kl_pce import (AgeingParams, BrickFE, BrickFE3D, EvolvingKL, SparsePCE, covariance,
                             cross_covariance, nystrom_field_factor, rel_err)

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--outdir", default=".")
ap.add_argument("--parts", default="C,P,H,M,L,S,I,T,G")
args = ap.parse_args()
PARTS, Q = args.parts.split(","), args.quick
os.makedirs(args.outdir, exist_ok=True)
tic0 = time.time()
KT = [0, 15, 30, 45]


def log(*msg):
    print(f"[{time.time() - tic0:6.0f}s]", *msg, flush=True)


def save(part, obj):
    with open(os.path.join(args.outdir, f"results6_{part}.json"), "w") as f:
        json.dump(obj, f, indent=1)


def boot_ratio(num, den, B=400, seed=1):
    """Paired bootstrap 95 % interval of std(num) / std(den)."""
    rg = np.random.default_rng(seed)
    n = len(num)
    r = []
    for _ in range(B):
        i = rg.integers(0, n, n)
        r.append(num[i].std() / den[i].std())
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return p, max(c - h, 0.0), c + h


def clopper_pearson(k, n, a=0.05):
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


BENCH = {
    "A": dict(fe=BrickFE(24), yc=8.0, kw={}),
    "B": dict(fe=BrickFE(24, bore_radius=0.2, dose_center=(0, 0), dose_width=0.4), yc=14.0,
              kw=dict(bore_radius=0.2, dose_center=(0, 0), dose_width=0.4)),
}


def peak(fe, factor, mu, shrink, X):
    """Peak stress for each germ row of X, field = exp(mu + factor @ x)."""
    return np.array([fe.solve(np.exp(mu + factor @ x), shrink)[0] for x in X])


def full_factor(kl, t):
    w, V = kl.eigh_full[t]
    return V * np.sqrt(np.clip(w, 0, None))


def basis_variants(kl, M, t):
    """Field factors F (n_e x M) with ln E - mu = F xi for the four ways of using M modes at age t.

    evolving  : the modes of C(t) itself
    rescaled  : t = 0 modes and eigenvalues, one global factor sigma(t)/sigma(0)  (the baseline of the paper)
    diag      : t = 0 modes, but each mode gets the variance that C(t) really has in that direction
    projected : t = 0 modes with the full covariance P' C(t) P of C(t) inside that subspace
    """
    P = kl.phi[0][:, :M]
    C = kl.cov[t]
    ratio = AgeingParams.sigma(t) / AgeingParams.sigma(0)
    S = P.T @ C @ P                                     # M x M covariance of the amplitudes
    w, V = np.linalg.eigh(S)
    return {
        "evolving": kl.phi[t][:, :M] * np.sqrt(kl.lam[t][:M]),
        "rescaled": P * np.sqrt(kl.lam[0][:M]) * ratio,
        "diag": P * np.sqrt(np.diag(S)),
        "projected": P @ (V * np.sqrt(np.clip(w, 0, None))),
    }


# ====================================================================================== C
if "C" in PARTS:
    N_FULL, N_VAR = (150, 150) if Q else (2000, 1500)
    out = {"n_full": N_FULL, "n_variant": N_VAR}
    for name in (["A"] if Q else ["A", "B"]):
        fe = BENCH[name]["fe"]
        kl20 = EvolvingKL(fe.xc, KT, 20)
        out[name] = {}
        for t in (30, 45):
            mu, shrink = AgeingParams.mu(t), AgeingParams.shrink(t)
            F_full = full_factor(kl20, t)
            Xf = np.random.default_rng(8100 + t).standard_normal((N_FULL, F_full.shape[1]))
            q_full = peak(fe, F_full, mu, shrink, Xf)
            rec = {"full": dict(mean=float(q_full.mean()), std=float(q_full.std()))}
            for M in ([10] if Q else [4, 6, 10, 20]):
                kl = kl20.truncate(M)
                Fs = basis_variants(kl, M, t)
                X = np.random.default_rng(8200 + t + 7 * M).standard_normal((N_VAR, M))     # shared by the variants
                q = {k: peak(fe, F, mu, shrink, X) for k, F in Fs.items()}
                C = kl.cov[t]
                r = {}
                for k, F in Fs.items():
                    r[k] = dict(std_ratio=float(q[k].std() / q_full.std()), mean_ratio=float(q[k].mean() / q_full.mean()),
                                cov_err=float(np.linalg.norm(C - F @ F.T) / np.linalg.norm(C)),
                                captured=float(np.trace(F @ F.T) / np.trace(C)))
                    if k != "evolving":
                        r[k]["vs_evolving"] = float(q[k].std() / q["evolving"].std())
                        r[k]["vs_evolving_ci"] = boot_ratio(q[k], q["evolving"])
                rec[str(M)] = r
                log("C", name, t, M, {k: round(v["std_ratio"], 3) for k, v in r.items()})
            out[name][str(t)] = rec
        save("C", out)

# ====================================================================================== P
if "P" in PARTS:
    N_TR, N_TE, N_SOB, N_BIG, REPS = (80, 200, 20000, 100000, 1) if Q else (300, 1500, 100000, 1000000, 5)
    M = 10
    out = {"N_train": N_TR, "N_test": N_TE, "n_sobol": N_SOB}

    def pick_freeze(f, n, M, seed):
        """Jansen estimators of first-order and total Sobol' indices of f(xi), xi ~ N(0, I_M)."""
        rg = np.random.default_rng(seed)
        A, B = rg.standard_normal((n, M)), rg.standard_normal((n, M))
        fA, fB = f(A), f(B)
        V = np.var(np.r_[fA, fB])
        S1, ST = np.zeros(M), np.zeros(M)
        for i in range(M):
            ABi = A.copy()
            ABi[:, i] = B[:, i]
            fAB = f(ABi)
            S1[i] = 1 - 0.5 * np.mean((fB - fAB) ** 2) / V
            ST[i] = 0.5 * np.mean((fA - fAB) ** 2) / V
        return S1, ST

    for name in (["A"] if Q else ["A", "B"]):
        fe = BENCH[name]["fe"]
        kl = EvolvingKL(fe.xc, KT, M)
        out[name] = {}
        for t in ([45] if Q else [30, 45]):
            run = lambda X: np.array([fe.solve(kl.field(x, t), AgeingParams.shrink(t))[0] for x in X])
            X_te = np.random.default_rng(8300 + t).standard_normal((N_TE, M))
            y_te = run(X_te)
            ref = dict(mean_Y=float(y_te.mean()), std_Y=float(y_te.std()), mean_lnY=float(np.log(y_te).mean()),
                       std_lnY=float(np.log(y_te).std()))
            big = np.random.default_rng(8400).standard_normal((N_BIG, M))
            reps = []
            for r in range(REPS):
                X = np.random.default_rng(8500 + 31 * t + r).standard_normal((N_TR, M))
                y = run(X)
                m_log = SparsePCE(M, 4, .75).fit(X, np.log(y))
                m_dir = SparsePCE(M, 4, .75).fit(X, y)
                c0, var_ln = m_log.moments()
                ys = np.exp(m_log.predict(big))
                f_Y = lambda Z: np.exp(m_log.predict(Z))
                f_L = lambda Z: m_log.predict(Z)
                S1_Y, ST_Y = pick_freeze(f_Y, N_SOB, M, 5)
                S1_Lnum, ST_Lnum = pick_freeze(f_L, N_SOB, M, 5)          # sanity check of the estimator
                S1_L, ST_L = m_log.sobol()
                S1_D, ST_D = m_dir.sobol()
                mean_dir, var_dir = m_dir.moments()
                reps.append(dict(
                    mean_lnY=float(c0), std_lnY=float(np.sqrt(var_ln)),
                    mean_Y_samples=float(ys.mean()), std_Y_samples=float(ys.std()),
                    mean_Y_lognormal=float(np.exp(c0 + var_ln / 2)), std_Y_lognormal=float(np.exp(c0 + var_ln / 2) * np.sqrt(np.exp(var_ln) - 1)),
                    mean_Y_direct=float(mean_dir), std_Y_direct=float(np.sqrt(var_dir)),
                    err_Y_logfit=float(rel_err(y_te, np.exp(m_log.predict(X_te)))),
                    err_Y_directfit=float(rel_err(y_te, m_dir.predict(X_te))),
                    S1_lnY=S1_L.tolist(), ST_lnY=ST_L.tolist(), S1_lnY_numeric=S1_Lnum.tolist(), ST_lnY_numeric=ST_Lnum.tolist(),
                    S1_Y=S1_Y.tolist(), ST_Y=ST_Y.tolist(), S1_Y_direct=S1_D.tolist(), ST_Y_direct=ST_D.tolist()))
                log("P", name, t, r, dict(mean=round(ys.mean(), 3), std=round(ys.std(), 3), ref_std=round(ref["std_Y"], 3),
                                          ST1_lnY=round(ST_L[0], 3), ST1_Y=round(ST_Y[0], 3)))
            out[name][str(t)] = dict(reference=ref, reps=reps)
        save("P", out)

# ====================================================================================== H
if "H" in PARTS:
    N_TR, N_TE, REPS = (80, 200, 1) if Q else (300, 1000, 5)
    M = 10
    grid = [(2, 1.0), (3, 1.0), (3, 0.75), (4, 0.5), (4, 0.75), (4, 1.0), (5, 0.5), (5, 0.75), (5, 1.0)] if not Q else [(3, 0.75), (4, 0.75)]
    out = {"N_train": N_TR, "N_test": N_TE, "grid": grid, "M": M}
    for name in (["A"] if Q else ["A", "B"]):
        fe = BENCH[name]["fe"]
        kl = EvolvingKL(fe.xc, KT, M)
        out[name] = {}
        for t in ([45] if Q else [30, 45]):
            run = lambda X: np.array([fe.solve(kl.field(x, t), AgeingParams.shrink(t))[0] for x in X])
            X_te = np.random.default_rng(8600 + t).standard_normal((N_TE, M))
            y_te = run(X_te)
            trains = []
            for r in range(REPS):
                X = np.random.default_rng(8700 + 31 * t + r).standard_normal((N_TR, M))
                trains.append((X, run(X)))
            res = {}
            for (p, q) in grid:
                rows = []
                for X, y in trains:
                    m = SparsePCE(M, p, q).fit(X, np.log(y))
                    ly = np.log(y)
                    lte = np.log(y_te)
                    rows.append(dict(n_candidates=int(len(m.alphas)), n_active=int(len(m.active)),
                                     eps_loo=float(m.loo / ly.var()),
                                     eps_test_ln=float(np.mean((lte - m.predict(X_te)) ** 2) / lte.var()),
                                     eps_test_Y=float(rel_err(y_te, np.exp(m.predict(X_te))))))
                res[f"p{p}_q{q}"] = rows
                log("H", name, t, p, q, {k: float(np.mean([r_[k] for r_ in rows])) for k in ("n_active", "eps_loo", "eps_test_ln", "eps_test_Y")})
            out[name][str(t)] = res
        save("H", out)

# ====================================================================================== M
if "M" in PARTS:
    out = {}
    xc2, xc3 = BrickFE(24).xc, BrickFE3D(10).xc
    for label, xc in (("2D_24x24", xc2), ("3D_10x10x10", xc3)):
        out[label] = {}
        for kern in ["se", "m32"]:
            rows = {}
            for t in range(0, 50, 5):
                lam = np.sort(np.linalg.eigvalsh(covariance(xc, t, kern)))[::-1]
                share = np.cumsum(lam) / lam.sum()
                rows[str(t)] = dict(M90=int(np.searchsorted(share, .90) + 1), M95=int(np.searchsorted(share, .95) + 1),
                                    M99=int(np.searchsorted(share, .99) + 1), captured_M10=float(share[9]), captured_M20=float(share[19]),
                                    captured_M30=float(share[29]), ell=float(AgeingParams.ell(t)))
            out[label][kern] = rows
            log("M", label, kern, {t: (r["M95"], r["M99"]) for t, r in rows.items() if int(t) in (0, 15, 30, 45)})
    save("M", out)

# ====================================================================================== L
if "L" in PARTS:
    N_FULL, N_VAR = (150, 150) if Q else (1500, 1200)
    fe = BENCH["A"]["fe"]
    t = 45
    out = {"t": t, "ell0": AgeingParams.ell0, "runs": {}}
    old = AgeingParams.ell1
    try:
        for ell1 in ([0.4] if Q else [0.8, 0.6, 0.4, 0.3, 0.2]):
            AgeingParams.ell1 = ell1
            kl30 = EvolvingKL(fe.xc, KT, 30)
            mu, shrink = AgeingParams.mu(t), AgeingParams.shrink(t)
            Ff = full_factor(kl30, t)
            q_full = peak(fe, Ff, mu, shrink, np.random.default_rng(8800).standard_normal((N_FULL, Ff.shape[1])))
            rec = {"full_std": float(q_full.std())}
            for M in ([10] if Q else [10, 20, 30]):
                kl = kl30.truncate(M)
                Fs = basis_variants(kl, M, t)
                X = np.random.default_rng(8900 + M).standard_normal((N_VAR, M))
                q = {k: peak(fe, Fs[k], mu, shrink, X) for k in ("evolving", "rescaled", "projected")}
                rec[str(M)] = dict(captured=float(kl.captured[t]),
                                   **{k + "_ratio": float(v.std() / q_full.std()) for k, v in q.items()},
                                   rescaled_over_evolving=float(q["rescaled"].std() / q["evolving"].std()),
                                   rescaled_over_evolving_ci=boot_ratio(q["rescaled"], q["evolving"]))
            out["runs"][str(ell1)] = rec
            log("L", ell1, {M: round(rec[M]["rescaled_over_evolving"], 3) for M in rec if M != "full_std"})
    finally:
        AgeingParams.ell1 = old
    save("L", out)

# ====================================================================================== S
class FullBrickFE(BrickFE):
    """The whole brick section [-1, 1]^2 without symmetry planes.

    n_half elements per quarter side, so the element size equals that of BrickFE(n_half). Dose map and bore are
    the mirror images of the quarter model's. Only the three rigid-body motions are removed (one corner fixed,
    the other bottom corner fixed in y); the eigenstrain load is self-equilibrated, so this does not affect the
    stresses. A mirror-symmetric field must reproduce the quarter model exactly; part S checks that.
    """

    def __init__(self, n_half=24, nu=0.2, dose_width=0.2, bore_radius=0.0, dose_center=(0.5, 0.5)):
        super().__init__(n=2 * n_half, nu=nu)
        self.n_half = n_half
        self.xc = 2 * self.xc - 1                                   # physical coordinates, quarter side = 1
        h = 1.0 / n_half
        col = np.minimum((np.abs(self.xc[:, 0]) / h).astype(int), n_half - 1)
        row = np.minimum((np.abs(self.xc[:, 1]) / h).astype(int), n_half - 1)
        self.quarter_index = row * n_half + col                     # quarter element that mirrors onto each element
        xa = np.abs(self.xc)
        r2 = (xa[:, 0] - dose_center[0]) ** 2 + (xa[:, 1] - dose_center[1]) ** 2
        self.dose = np.exp(-r2 / (2 * dose_width ** 2))
        self.void = np.linalg.norm(self.xc, axis=1) < bore_radius
        self.solid = ~self.void
        side = 2 * n_half + 1
        fixed = np.array([0, 1, 2 * (side - 1) + 1])                # node 0: both dofs; bottom-right node: y only
        self.free = np.setdiff1d(np.arange(self.ndof), fixed)


if "S" in PARTS:
    N_FULL_RUN, N_KL_RUN, N_CHECK = (100, 100, 5) if Q else (1000, 800, 20)
    out = {}
    eigh_cache = {}
    for name in (["A"] if Q else ["A", "B"]):
        cfg = BENCH[name]
        quarter = cfg["fe"]
        full = FullBrickFE(24, **cfg["kw"])
        out[name] = {"yc": cfg["yc"]}
        # (1) validation: mirror-symmetric field on the full section gives the quarter-model stress
        kl_q = EvolvingKL(quarter.xc, KT, 10)
        t = 45
        diffs = []
        for x in np.random.default_rng(9000).standard_normal((N_CHECK, 10)):
            Eq = kl_q.field(x, t)
            diffs.append(abs(quarter.solve(Eq, AgeingParams.shrink(t))[0] - full.solve(Eq[full.quarter_index], AgeingParams.shrink(t))[0]))
        out[name]["mirror_check_max_abs_diff_MPa"] = float(max(diffs))
        log("S", name, "mirror check", out[name]["mirror_check_max_abs_diff_MPa"])
        # (2) quarter model (symmetric field) against whole section (independent field)
        kl_full = EvolvingKL(full.xc, [0, 30, 45], 30, eigh_cache=eigh_cache)
        for t in (30, 45):
            mu, shrink = AgeingParams.mu(t), AgeingParams.shrink(t)
            Fq = full_factor(EvolvingKL(quarter.xc, KT, 10), t)
            q_quarter = peak(quarter, Fq, mu, shrink, np.random.default_rng(9100 + t).standard_normal((N_FULL_RUN, Fq.shape[1])))
            Ff = full_factor(kl_full, t)
            Xf = np.random.default_rng(9200 + t).standard_normal((N_FULL_RUN, Ff.shape[1]))
            q_full = np.empty(N_FULL_RUN)
            quadrant = np.zeros(4)                                   # where the peak stress sits (full section)
            for i, x in enumerate(Xf):
                E = np.exp(mu + Ff @ x)
                sig = full.solve(E, shrink, return_map=True)
                sig = np.where(full.solid, sig, -np.inf)
                j = int(np.argmax(sig))
                q_full[i] = sig[j]
                quadrant[int(full.xc[j, 0] > 0) + 2 * int(full.xc[j, 1] > 0)] += 1
            yc = cfg["yc"]
            rec = dict(quarter=dict(mean=float(q_quarter.mean()), std=float(q_quarter.std()), q90=float(np.percentile(q_quarter, 90)),
                                    pf=wilson(int((q_quarter > yc).sum()), N_FULL_RUN)),
                       full_independent=dict(mean=float(q_full.mean()), std=float(q_full.std()), q90=float(np.percentile(q_full, 90)),
                                             pf=wilson(int((q_full > yc).sum()), N_FULL_RUN), peak_quadrant_share=(quadrant / quadrant.sum()).tolist()))
            # (3) evolving vs frozen basis on the whole section, M = 30 modes
            kl30 = kl_full
            M = 30
            P0 = kl30.phi[0][:, :M]
            Fe_ = kl30.phi[t][:, :M] * np.sqrt(kl30.lam[t][:M])
            Fr_ = P0 * np.sqrt(kl30.lam[0][:M]) * AgeingParams.sigma(t) / AgeingParams.sigma(0)
            X = np.random.default_rng(9300 + t).standard_normal((N_KL_RUN, M))
            qe, qr = peak(full, Fe_, mu, shrink, X), peak(full, Fr_, mu, shrink, X)
            rec["full_section_M30"] = dict(captured=float(kl30.captured[t]), evolving_ratio=float(qe.std() / q_full.std()),
                                           rescaled_ratio=float(qr.std() / q_full.std()), rescaled_over_evolving=float(qr.std() / qe.std()),
                                           rescaled_over_evolving_ci=boot_ratio(qr, qe))
            out[name][str(t)] = rec
            log("S", name, t, {k: (round(v["mean"], 2), round(v["std"], 2)) for k, v in rec.items() if "mean" in v}, rec["full_section_M30"])
        save("S", out)

# ====================================================================================== I
if "I" in PARTS:
    out = {}
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for ax, name in zip(axs, ["A", "B"]):
        fe = BENCH[name]["fe"]
        kl = EvolvingKL(fe.xc, KT, 20)
        out[name] = {}
        for t in (15, 30, 45):
            E0 = np.full(fe.ne, np.exp(AgeingParams.mu(t)))
            shrink, d = AgeingParams.shrink(t), 0.02
            s0 = np.where(fe.solid, fe.solve(E0, shrink, return_map=True), -np.inf)
            peak_set = np.nonzero(s0 >= s0.max() * (1 - 1e-6))[0]       # tied elements (symmetry) are averaged
            g = np.zeros(fe.ne)
            for e in np.nonzero(fe.solid)[0]:
                Ep, Em = E0.copy(), E0.copy()
                Ep[e] *= np.exp(d)
                Em[e] *= np.exp(-d)
                g[e] = (fe.solve(Ep, shrink, return_map=True)[peak_set].mean() - fe.solve(Em, shrink, return_map=True)[peak_set].mean()) / (2 * d)
            C = kl.cov[t]
            var_lin = float(g @ C @ g)
            coef = kl.phi[t].T @ g                                      # g' phi_i
            share = kl.lam[t] * coef ** 2 / var_lin                     # linearised variance share of each mode
            ratio = AgeingParams.sigma(t) / AgeingParams.sigma(0)
            P0 = kl.phi[0][:, :10]
            var_frozen = float(ratio ** 2 * np.sum(kl.lam[0][:10] * (P0.T @ g) ** 2))
            var_evo10 = float(np.sum(kl.lam[t][:10] * coef[:10] ** 2))
            out[name][str(t)] = dict(peak_elements=len(peak_set), mean_peak=float(s0.max()), std_lin=float(np.sqrt(var_lin)),
                                     frozen10_over_full=float(np.sqrt(var_frozen / var_lin)), evolving10_over_full=float(np.sqrt(var_evo10 / var_lin)),
                                     share_mode1=float(share[0]), share_modes23=float(share[1:3].sum()), share_first3=float(share[:3].sum()),
                                     share_first10=float(share[:10].sum()), share_first20=float(share.sum()),
                                     sum_abs_g=float(np.abs(g).sum()), centroid_g=[float(v) for v in (np.abs(g)[:, None] * fe.xc).sum(0) / np.abs(g).sum()])
            log("I", name, t, {k: round(v, 3) for k, v in out[name][str(t)].items() if isinstance(v, float)})
            if t == 45:
                n = fe.n
                im = ax.imshow(g.reshape(n, n), origin="lower", extent=(0, 1, 0, 1), cmap="RdBu_r",
                               vmin=-np.abs(g).max(), vmax=np.abs(g).max())
                ax.set_title(f"{name}: d(peak stress)/d ln E, 45 yr [MPa]", fontsize=7)
                fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig_influence.png"), dpi=200, bbox_inches="tight")
    save("I", out)

# ====================================================================================== T
if "T" in PARTS:
    N_MC, N_TR_SETS = (4000, 1) if Q else (200000, 3)
    YC = [8.0, 9.0, 10.0, 11.0, 12.0]
    fe, t, M = BENCH["A"]["fe"], 30, 10
    kl = EvolvingKL(fe.xc, KT, M)
    shrink = AgeingParams.shrink(t)
    run = lambda X: np.array([fe.solve(kl.field(x, t), shrink)[0] for x in X])
    out = {"t": t, "n_mc": N_MC, "yc": YC}
    # brute-force Monte Carlo with the same truncated model, in chunks so the partial result is kept
    q = []
    chunk = 10000 if not Q else 2000
    for c in range(N_MC // chunk):
        q.append(run(np.random.default_rng(9500 + c).standard_normal((chunk, M))))
        if (c + 1) % 5 == 0 or c + 1 == N_MC // chunk:
            qq = np.concatenate(q)
            out["mc"] = {str(y): dict(k=int((qq > y).sum()), n=int(len(qq)), pf=float((qq > y).mean()),
                                      ci=clopper_pearson(int((qq > y).sum()), len(qq))) for y in YC}
            save("T", out)
            log("T mc", len(qq), {y: out["mc"][str(y)]["k"] for y in YC})
    # sparse PCE trained on 300 or 800 runs (independent training sets), evaluated on 4e6 surrogate samples
    out["pce"] = {}
    for N in ([300, 800] if not Q else [100]):
        out["pce"][str(N)] = []
        for s in range(N_TR_SETS):
            X = np.random.default_rng(9600 + 10 * s + N).standard_normal((N, M))
            m = SparsePCE(M, 4, .75).fit(X, np.log(run(X)))
            counts = np.zeros(len(YC))
            n_s = 0
            for c in range(8 if not Q else 2):
                Z = np.random.default_rng(9700 + c).standard_normal((500000, M))
                ys = np.exp(m.predict(Z))
                counts += np.array([(ys > y).sum() for y in YC])
                n_s += len(Z)
            out["pce"][str(N)].append(dict(n_samples=n_s, pf=(counts / n_s).tolist(), n_active=int(len(m.active))))
            log("T pce", N, s, (counts / n_s).tolist())
    save("T", out)

# ====================================================================================== G
if "G" in PARTS:
    N_TR, N_TE = (60, 100) if Q else (300, 1000)
    t, M = 45, 10
    cfg = BENCH["B"]
    fe24 = cfg["fe"]
    kl24 = EvolvingKL(fe24.xc, KT, M)
    out = {"t": t}
    X_tr = np.random.default_rng(9800).standard_normal((N_TR, M))
    X_te = np.random.default_rng(9801).standard_normal((N_TE, M))
    big = np.random.default_rng(9802).standard_normal((500000, M))
    thresholds = [12.0, 14.0, 16.0, 18.0]
    for n in (24, 48):
        fe = BrickFE(n, **cfg["kw"])
        factor = nystrom_field_factor(cross_covariance(fe.xc, fe24.xc, t), kl24.phi[t], kl24.lam[t]) if n != 24 else kl24.phi[t] * np.sqrt(kl24.lam[t])
        run = lambda X: np.array([fe.solve(np.exp(AgeingParams.mu(t) + factor @ x), AgeingParams.shrink(t))[0] for x in X])
        y_tr, y_te = run(X_tr), run(X_te)
        m = SparsePCE(M, 4, .75).fit(X_tr, np.log(y_tr))
        ys = np.exp(m.predict(big))
        out[str(n)] = dict(mean=float(y_te.mean()), std=float(y_te.std()), cov=float(y_te.std() / y_te.mean()),
                           pce_err=float(rel_err(y_te, np.exp(m.predict(X_te)))),
                           pf_pce={str(y): float((ys > y).mean()) for y in thresholds},
                           pf_mc={str(y): wilson(int((y_te > y).sum()), N_TE) for y in thresholds},
                           quantile_90=float(np.percentile(y_te, 90)), median=float(np.median(y_te)))
        log("G", n, out[str(n)]["mean"], out[str(n)]["pf_pce"])
    save("G", out)

log("done")
