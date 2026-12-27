"""
run_experiments.py  -  main experiments for benchmark A (solid graphite brick)
==============================================================================

Produces (see README for the mapping to the paper):
  * variance captured and covariance error of evolving vs frozen KL bases
  * effect of the input representation on the peak-stress statistics (full rank / evolving / frozen)
  * sparse-PCE accuracy and convergence with the number of FE runs (vs full least-squares PCE)
  * moments, Sobol' indices and failure probabilities from a 300-run surrogate
  * figures fig_fields, fig_kl, fig_scatter, fig_convergence, fig_sobol, fig_pf and results.json

Usage
-----
    python run_experiments.py                 # full run, about 5 minutes on one CPU core
    python run_experiments.py --quick         # ~1 minute smoke run with small sample sizes
    python run_experiments.py --outdir results

The random seed is fixed, so the full run reproduces the numbers in the paper
(up to tiny differences caused by different BLAS / library versions).

Design notes
------------
* Section (b) draws independent germs for the full-rank, evolving and frozen models (each is an
  i.i.d. sample of its own model; we compare distributions, not realisations). Experiments 3 and 4
  use paired draws instead, because they compare the two models realisation by realisation.
* The independent test set of section (c) is shared by every error reported here (convergence
  study, energy error and the main surrogate). It is never used for fitting or model selection.
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evolving_kl_pce import (AgeingParams, BrickFE, EvolvingKL, FrozenKL, SparsePCE,
                             multi_indices, rel_err)

# ----------------------------------------------------------------------------- settings ------
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--quick", action="store_true", help="small sample sizes (smoke test, numbers differ from paper)")
parser.add_argument("--outdir", default=".", help="folder for results.json and figures")
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
out = lambda name: os.path.join(args.outdir, name)

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150})
rng = np.random.default_rng(2026)          # single seeded generator; order of use matters!

# Colour range of the E-field panels in fig_fields [GPa]; tuned for the default AgeingParams,
# adjust if you change the ageing law.
FIELD_VMIN, FIELD_VMAX = 5, 14

M = 10                                     # number of KL modes / PCE germs
SIGMA_C = 8.0                              # critical peak stress [MPa] (illustrative)
KL_TIMES = [0, 15, 30, 45]                 # times at which KL eigenpairs are computed [yr]
TIMES = [15, 30, 45]                       # assessment times (t = 0 is degenerate: zero load)

if args.quick:
    NTRAIN, NTEST, NFULL, NS_CONV, NMAIN = 150, 300, 100, [50, 100, 150], 100
else:
    NTRAIN, NTEST, NFULL, NS_CONV, NMAIN = 800, 2000, 800, [50, 100, 200, 400, 800], 300

fe = BrickFE(24)
kl = EvolvingKL(fe.xc, KL_TIMES, M=M)
results = {"M": M, "sigma_c": SIGMA_C}


def wilson_interval(k, n, z=1.96):
    """Wilson 95 % confidence interval for a binomial proportion k / n."""
    p = k / n
    centre = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return p, max(centre - half, 0), centre + half


def peak_stress(E_field, t):
    return fe.solve(E_field, AgeingParams.shrink(t))[0]


# ===== (a) variance captured and covariance error: evolving vs frozen KL ====================
frozen = FrozenKL(kl, t0=0)
results["captured"] = {str(t): float(kl.captured[t]) for t in KL_TIMES}
results["cov_err_evolving"] = {str(t): float(frozen.cov_error_evolving(t)) for t in KL_TIMES}
results["cov_err_frozen"] = {str(t): float(frozen.cov_error_best_frozen(t)) for t in KL_TIMES}

# ===== (b) effect of the input representation on peak-stress statistics ======================
#   truth proxy = full-rank field (all eigenmodes); compared with evolving and frozen KL (M modes)
truncation = {}
for t in TIMES:
    eigvals, eigvecs = kl.eigh_full[t]                  # full eigen-decomposition cached by EvolvingKL
    full_factor = eigvecs * np.sqrt(np.clip(eigvals, 0, None))
    q_full = np.array([peak_stress(np.exp(AgeingParams.mu(t) + full_factor @ rng.standard_normal(len(eigvals))), t)
                       for _ in range(NFULL)])
    q_evolving = np.array([peak_stress(kl.field(rng.standard_normal(M), t), t) for _ in range(NFULL)])
    amplitude_ratio = AgeingParams.sigma(t) / AgeingParams.sigma(0)   # frozen basis: rescale amplitudes only
    q_frozen = np.array([peak_stress(np.exp(AgeingParams.mu(t) + kl.phi[0] @ (np.sqrt(kl.lam[0]) * amplitude_ratio
                                                                              * rng.standard_normal(M))), t)
                         for _ in range(NFULL)])
    truncation[str(t)] = {
        name: dict(mean=float(q.mean()), std=float(q.std()), p95=float(np.percentile(q, 95)),
                   pf=float((q > SIGMA_C).mean()))
        for name, q in [("full", q_full), ("evolving_KL", q_evolving), ("frozen_KL", q_frozen)]}
results["truncation"] = truncation

# ===== (c) FE data sets (training pool and independent test set) at each time ================
# (timing includes the first call's warm-up; negligible over ~2800 solves per time)
data, solve_times = {}, []
for t in TIMES:
    X_train = rng.standard_normal((NTRAIN, M))
    X_test = rng.standard_normal((NTEST, M))
    start = time.time()
    Y_train = np.array([fe.solve(kl.field(x, t), AgeingParams.shrink(t)) for x in X_train])   # columns: stress, energy
    Y_test = np.array([fe.solve(kl.field(x, t), AgeingParams.shrink(t)) for x in X_test])
    solve_times.append((time.time() - start) / (NTRAIN + NTEST))
    data[t] = (X_train, Y_train, X_test, Y_test)
results["fe_time_per_run_s"] = float(np.mean(solve_times))

# ===== (d) PCE accuracy and convergence with the number of FE runs ==========================
convergence = {str(t): {"sparse": [], "full_p3": [], "sparse_log": [], "nactive": []} for t in TIMES}
for t in TIMES:
    X_train, Y_train, X_test, Y_test = data[t]
    for N in NS_CONV:
        direct = SparsePCE(M, p=4, q=0.75).fit(X_train[:N], Y_train[:N, 0])
        convergence[str(t)]["sparse"].append(float(rel_err(Y_test[:, 0], direct.predict(X_test))))
        convergence[str(t)]["nactive"].append(int(len(direct.active)))
        in_log = SparsePCE(M, p=4, q=0.75).fit(X_train[:N], np.log(Y_train[:N, 0]))
        convergence[str(t)]["sparse_log"].append(float(rel_err(Y_test[:, 0], np.exp(in_log.predict(X_test)))))
        full = SparsePCE(M, p=3, q=1.0, sparse=False)        # full total-degree-3 least squares
        enough_data = N >= 2 * len(full.alphas)              # rule of thumb: N >= 2 x number of terms
        convergence[str(t)]["full_p3"].append(
            float(rel_err(Y_test[:, 0], full.fit(X_train[:N], Y_train[:N, 0]).predict(X_test))) if enough_data else None)
results["convergence_peak_stress"], results["Ns"] = convergence, NS_CONV
results["n_terms_full_p3"] = int(len(multi_indices(M, 3)))
results["n_terms_candidate_sparse"] = int(len(multi_indices(M, 4, .75)))

energy_error = {}                                              # smooth second QoI: strain energy
for t in TIMES:
    X_train, Y_train, X_test, Y_test = data[t]
    model = SparsePCE(M, p=4, q=0.75).fit(X_train[:NMAIN], Y_train[:NMAIN, 1])
    energy_error[str(t)] = float(rel_err(Y_test[:, 1], model.predict(X_test)))
results["energy_err"], results["energy_err_n_train"] = energy_error, NMAIN   # NMAIN = 300 in the full run

# ===== (e) main surrogate: moments, Sobol' indices, failure probability ======================
main, models = {}, {}
surrogate_samples = rng.standard_normal((1_000_000, M))
for t in TIMES:
    X_train, Y_train, X_test, Y_test = data[t]
    model = SparsePCE(M, p=4, q=0.75).fit(X_train[:NMAIN], np.log(Y_train[:NMAIN, 0]))   # fit ln(stress)
    models[t] = model
    prediction = np.exp(model.predict(X_test))
    S_first, S_total = model.sobol()
    k = int((Y_test[:, 0] > SIGMA_C).sum())
    pf_mc, pf_lo, pf_hi = wilson_interval(k, NTEST)
    main[str(t)] = dict(
        err=float(rel_err(Y_test[:, 0], prediction)), n_active=int(len(model.active)),
        mean_fe=float(Y_test[:, 0].mean()), std_fe=float(Y_test[:, 0].std()),
        mean_pce=float(prediction.mean()), std_pce=float(prediction.std()),
        pf_mc=pf_mc, pf_mc_lo=pf_lo, pf_mc_hi=pf_hi,
        pf_pce=float((np.exp(model.predict(surrogate_samples)) > SIGMA_C).mean()),
        S1=S_first.tolist(), ST=S_total.tolist())
results["main"] = main

# ===== (f) how many plain-MC runs would a 10 % coefficient of variation on P_f need? =========
# NB: this uses the PCE estimate of P_f at t = 45 yr (the FE Monte Carlo estimate is too coarse here)
p45 = main["45"]["pf_pce"]
results["mc_runs_for_10pct_cov_at_pf45_pce"] = float((1 - p45) / (p45 * 0.1 ** 2)) if p45 > 0 else None
with open(out("results.json"), "w") as f:
    json.dump(results, f, indent=1)

# ================================== figures ==================================================
n = fe.n
fig, axes = plt.subplots(1, 4, figsize=(9, 2.3))
xi = rng.standard_normal(M)
for ax, t in zip(axes, KL_TIMES):
    image = ax.imshow(kl.field(xi, t).reshape(n, n) / 1e3, origin="lower", extent=[0, 1, 0, 1],
                      vmin=FIELD_VMIN, vmax=FIELD_VMAX, cmap="viridis")
    ax.set_title(f"t = {t} yr"); ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.grid(False)
fig.colorbar(image, ax=axes, label="E [GPa]", shrink=.85)
fig.savefig(out("fig_fields.png"), bbox_inches="tight"); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
for t in KL_TIMES:
    spectrum = np.sort(np.linalg.eigvalsh(kl.cov[t]))[::-1][:30]
    axes[0].semilogy(np.arange(1, 31), spectrum, label=f"t={t}")
axes[0].set_xlabel("mode i"); axes[0].set_ylabel(r"$\lambda_i(t)$"); axes[0].legend()
axes[1].plot(KL_TIMES, [frozen.cov_error_evolving(t) for t in KL_TIMES], "o-", label="evolving KL")
axes[1].plot(KL_TIMES, [frozen.cov_error_best_frozen(t) for t in KL_TIMES], "s--", label="frozen KL (t=0 basis)")
axes[1].set_xlabel("t [yr]"); axes[1].set_ylabel("rel. covariance error"); axes[1].legend()
fig.tight_layout(); fig.savefig(out("fig_kl.png"), bbox_inches="tight"); plt.close()

fig, axes = plt.subplots(1, 3, figsize=(9, 2.8))
for ax, t in zip(axes, TIMES):
    _, _, X_test, Y_test = data[t]
    prediction = np.exp(models[t].predict(X_test))
    ax.plot(Y_test[:, 0], prediction, ".", ms=2, alpha=.4)
    lim = [Y_test[:, 0].min(), Y_test[:, 0].max()]
    ax.plot(lim, lim, "k-", lw=.8)
    ax.axvline(SIGMA_C, color="r", ls=":", lw=.8); ax.axhline(SIGMA_C, color="r", ls=":", lw=.8)
    ax.set_title(f"t={t} yr, $\\epsilon$={main[str(t)]['err']:.3f}")
    ax.set_xlabel("FE peak stress [MPa]"); ax.set_ylabel("PCE [MPa]")
fig.tight_layout(); fig.savefig(out("fig_scatter.png"), bbox_inches="tight"); plt.close()

fig, ax = plt.subplots(figsize=(4.2, 3))
for t, colour in zip(TIMES, ["C0", "C1", "C2"]):
    ax.loglog(NS_CONV, convergence[str(t)]["sparse_log"], "o-", color=colour, label=f"sparse (log-PCE) t={t}")
    ax.loglog(NS_CONV, convergence[str(t)]["sparse"], "^:", color=colour, alpha=.6, label=f"sparse (direct) t={t}")
    pairs = [(n_, e) for n_, e in zip(NS_CONV, convergence[str(t)]["full_p3"]) if e is not None]
    if pairs:
        ax.loglog(*zip(*pairs), "s--", color=colour, alpha=.6, label=f"full OLS p=3 t={t}")
ax.set_xlabel("FE training runs N"); ax.set_ylabel("relative test error"); ax.legend(fontsize=5.5, ncol=1)
fig.savefig(out("fig_convergence.png"), bbox_inches="tight"); plt.close()

fig, axes = plt.subplots(1, 3, figsize=(9, 2.5), sharey=True)
for ax, t in zip(axes, TIMES):
    width, idx = .38, np.arange(1, M + 1)
    ax.bar(idx - width / 2, main[str(t)]["S1"], width, label="$S_i$")
    ax.bar(idx + width / 2, main[str(t)]["ST"], width, label="$S_i^T$")
    ax.set_title(f"t={t} yr"); ax.set_xlabel("KL mode i"); ax.set_xticks(idx)
axes[0].set_ylabel("Sobol' index"); axes[0].legend()
fig.tight_layout(); fig.savefig(out("fig_sobol.png"), bbox_inches="tight"); plt.close()

fig, ax = plt.subplots(figsize=(4, 2.8))
err_low = [main[str(t)]["pf_mc"] - main[str(t)]["pf_mc_lo"] for t in TIMES]
err_high = [main[str(t)]["pf_mc_hi"] - main[str(t)]["pf_mc"] for t in TIMES]
ax.errorbar(TIMES, [main[str(t)]["pf_mc"] for t in TIMES], yerr=[err_low, err_high], fmt="o", capsize=3,
            label=f"FE Monte Carlo (n={NTEST}, 95% CI)")
ax.plot(TIMES, [main[str(t)]["pf_pce"] for t in TIMES], "s--", label=r"PCE ($10^6$ samples)")
ax.set_yscale("symlog", linthresh=1e-3)
ax.set_xlabel("t [yr]"); ax.set_ylabel(r"$P(\sigma_{1,\max}>\sigma_c)$"); ax.legend(fontsize=7)
fig.savefig(out("fig_pf.png"), bbox_inches="tight"); plt.close()

# ================================== console summary =========================================
print(f"FE time per run: {results['fe_time_per_run_s'] * 1e3:.1f} ms")
print("Variance captured (evolving KL):", {t: round(v, 3) for t, v in results["captured"].items()})
for t in TIMES:
    m = main[str(t)]
    print(f"t={t:2d} yr  PCE error {m['err']:.2e}  active terms {m['n_active']:3d}  "
          f"Pf: MC {m['pf_mc']:.4f} (CI {m['pf_mc_lo']:.4f}-{m['pf_mc_hi']:.4f})  PCE {m['pf_pce']:.4f}")
print(f"Results written to: {os.path.abspath(args.outdir)}")
