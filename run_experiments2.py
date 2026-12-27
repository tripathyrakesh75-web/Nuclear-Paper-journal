"""
run_experiments2.py  -  extended experiments for the journal manuscript
=======================================================================

  E1  replicated surrogate accuracy on benchmark A (solid brick) and B (bored brick),
      sparse PCE versus a Gaussian-process (GP) baseline
  E2  sensitivity to the number of KL modes M and to the covariance kernel
      (evolving vs frozen basis, benchmark A, t = 45 yr)
  E3  tail probability at t = 30 yr: global sparse PCE vs a simple adaptive enrichment,
      against a 20 000-run Monte Carlo reference (benchmark A)
  E4  full workflow on benchmark B: accuracy, failure probability, Sobol' indices

Writes results2.json and figures fig_rep, fig_M, fig_tail, fig_sobolB.

Notes
-----
* The GP in E1 is a deliberately simple baseline: ARD Matern-5/2, no optimiser restarts, broad
  length-scale bounds (with M = 10 and N = 300 the length scales of weakly influential germs sometimes reach
  the upper bound of 1e3, most often at t = 15 yr).
  Its small WhiteKernel is there for numerical stability (the FE output is deterministic), not
  to model noise. Read the PCE-vs-GP comparison with that in mind.
* The "adaptive" design in E3 is intentionally simple: every round it draws a fresh pool of
  20 000 candidates and takes the 30 closest to the threshold. It does not reuse earlier pools or
  de-duplicate points, so the absence of an advantage over the global design is specific to this simple scheme
  and says nothing about adaptive designs in general.

Usage
-----
    python run_experiments2.py                # full run, about 10 minutes on one CPU core
    python run_experiments2.py --quick        # about 1 minute, small samples (numbers differ from paper)
    python run_experiments2.py --outdir results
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
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import ConstantKernel as CK, Matern, WhiteKernel

from evolving_kl_pce import (AgeingParams, BrickFE, EvolvingKL, FrozenKL, SparsePCE, rel_err)

warnings.filterwarnings("ignore")      # silence sklearn convergence warnings in GP hyper-parameter fits

# ----------------------------------------------------------------------------- settings ------
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--quick", action="store_true", help="small sample sizes (smoke test, numbers differ from paper)")
parser.add_argument("--outdir", default=".", help="folder for results2.json and figures")
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
out = lambda name: os.path.join(args.outdir, name)

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150})
M, TIMES, KL_TIMES = 10, [15, 30, 45], [0, 15, 30, 45]

if args.quick:
    N_REPLICATES, N_TRAIN, N_TEST, N_SAMPLES_E2, N_REF_E3, N_TEST_E4 = 2, 150, 200, 200, 2000, 300
else:
    N_REPLICATES, N_TRAIN, N_TEST, N_SAMPLES_E2, N_REF_E3, N_TEST_E4 = 5, 300, 1000, 1500, 20000, 3000

start_time = time.time()      # set before the FE models are built so the log includes their set-up time

# Two benchmarks: A = solid brick, B = brick with a quarter bore at the origin (stress concentration).
BENCHMARKS = {
    "A": dict(fe=BrickFE(24), critical_stress=8.0),
    # critical stresses are illustrative thresholds (not derived from data); the resulting P_f is in E4
    "B": dict(fe=BrickFE(24, bore_radius=0.2, dose_center=(0, 0), dose_width=0.4), critical_stress=14.0),
}
results = {"M": M}


def log(*message):
    print(f"[{time.time() - start_time:6.0f}s]", *message, flush=True)


def run_solver(fe, kl, germs, t):
    """Run the FE model for every germ vector (rows of ``germs``); returns (n, 2) [stress, energy]."""
    return np.array([fe.solve(kl.field(x, t), AgeingParams.shrink(t)) for x in germs])


def fit_gp(X, y):
    """Gaussian-process baseline: ARD Matern-5/2 kernel with a small noise term."""
    kernel = (CK(1.0) * Matern(length_scale=np.full(X.shape[1], 3.0), length_scale_bounds=(0.3, 1e3), nu=2.5)
              + WhiteKernel(1e-6, (1e-10, 1e-2)))
    return GPR(kernel, normalize_y=True, n_restarts_optimizer=0).fit(X, y)


# ===== E1: replicated accuracy, sparse PCE vs GP, both benchmarks ===========================
replication = {}
for name, cfg in BENCHMARKS.items():
    fe = cfg["fe"]
    kl = EvolvingKL(fe.xc, KL_TIMES, M)
    results[f"captured_{name}"] = {str(t): float(kl.captured[t]) for t in KL_TIMES}
    replication[name] = {}
    for t in TIMES:
        rec = {"pce": [], "gp": [], "t_pce": [], "t_gp": [], "nact": []}
        for seed in range(N_REPLICATES):
            rng = np.random.default_rng(100 * seed + t)
            X_train, X_test = rng.standard_normal((N_TRAIN, M)), rng.standard_normal((N_TEST, M))
            y_train, y_test = run_solver(fe, kl, X_train, t)[:, 0], run_solver(fe, kl, X_test, t)[:, 0]

            tic = time.time()
            pce = SparsePCE(M, 4, .75).fit(X_train, np.log(y_train))
            rec["t_pce"].append(time.time() - tic)
            rec["pce"].append(float(rel_err(y_test, np.exp(pce.predict(X_test)))))
            rec["nact"].append(int(len(pce.active)))

            tic = time.time()
            gp = fit_gp(X_train, np.log(y_train))
            rec["t_gp"].append(time.time() - tic)
            rec["gp"].append(float(rel_err(y_test, np.exp(gp.predict(X_test)))))
        replication[name][str(t)] = rec
        log("E1", name, t, "PCE", np.mean(rec["pce"]).round(5), "GP", np.mean(rec["gp"]).round(5),
            f"| fit time PCE {np.mean(rec['t_pce']):.2f}s, GP {np.mean(rec['t_gp']):.2f}s")   # also stored in results2.json
results["E1"] = replication

# ===== E2: number of modes and kernel (benchmark A, t = 45 yr) ==============================
fe, t = BENCHMARKS["A"]["fe"], 45
sensitivity = {}
for kernel in ["se", "m32"]:
    kl_ref = EvolvingKL(fe.xc, KL_TIMES, 20, kernel)
    eigvals, eigvecs = kl_ref.eigh_full[t]
    full_factor = eigvecs * np.sqrt(np.clip(eigvals, 0, None))        # full-rank sampling factor
    rng = np.random.default_rng(7)
    q_full = np.array([fe.solve(np.exp(AgeingParams.mu(t) + full_factor @ rng.standard_normal(len(eigvals))),
                                AgeingParams.shrink(t))[0] for _ in range(N_SAMPLES_E2)])
    sensitivity[kernel] = {"full": dict(mean=float(q_full.mean()), std=float(q_full.std()),
                                        p95=float(np.percentile(q_full, 95)))}
    for Mk in [4, 6, 8, 10, 14, 20]:
        kl = kl_ref.truncate(Mk)             # modes are nested: slice the M = 20 decomposition
        q_evolving = np.array([fe.solve(kl.field(rng.standard_normal(Mk), t), AgeingParams.shrink(t))[0]
                               for _ in range(N_SAMPLES_E2)])
        ratio = AgeingParams.sigma(t) / AgeingParams.sigma(0)         # frozen basis: amplitude rescaling only
        q_frozen = np.array([fe.solve(np.exp(AgeingParams.mu(t) + kl.phi[0] @ (np.sqrt(kl.lam[0]) * ratio
                                                                                 * rng.standard_normal(Mk))),
                                      AgeingParams.shrink(t))[0] for _ in range(N_SAMPLES_E2)])
        frozen = FrozenKL(kl, 0)
        sensitivity[kernel][str(Mk)] = dict(
            captured=float(kl.captured[t]),
            cov_evo=float(frozen.cov_error_evolving(t)), cov_fro=float(frozen.cov_error_best_frozen(t)),
            evo=dict(mean=float(q_evolving.mean()), std=float(q_evolving.std()), p95=float(np.percentile(q_evolving, 95))),
            fro=dict(mean=float(q_frozen.mean()), std=float(q_frozen.std()), p95=float(np.percentile(q_frozen, 95))))
        log("E2", kernel, Mk, round(kl.captured[t], 3), "std evolving/frozen/full",
            round(q_evolving.std(), 3), round(q_frozen.std(), 3), round(q_full.std(), 3))
results["E2"] = sensitivity

# ===== E3: tail probability at t = 30 yr (benchmark A) ======================================
fe = BENCHMARKS["A"]["fe"]
kl = EvolvingKL(fe.xc, KL_TIMES, M)
t = 30
rng = np.random.default_rng(99)
X_ref = rng.standard_normal((N_REF_E3, M))
y_ref = run_solver(fe, kl, X_ref, t)[:, 0]                              # large Monte Carlo reference
log("E3 reference done")
surrogate_samples = np.random.default_rng(5).standard_normal((500_000, M))
tail = {}
for y_c in [8.0, 9.0]:
    events = int((y_ref > y_c).sum())
    pf_ref = events / N_REF_E3
    if events < 100:
        log(f"WARNING: only {events} exceedances in the {N_REF_E3}-run reference for y_c={y_c}; "
            f"the reference P_f is noisy (CoV ~ {1 / np.sqrt(max(events, 1)):.0%})")
    entry = {"mc_ref": pf_ref, "mc_events": events,
             "mc_cov": float(np.sqrt((1 - pf_ref) / events)) if events else None,
             "global": [], "adaptive": []}
    for seed in range(5):
        rng = np.random.default_rng(1000 + seed)
        X_train = rng.standard_normal((300, M))
        y_train = run_solver(fe, kl, X_train, t)[:, 0]

        # (i) global design: 300 random runs
        global_model = SparsePCE(M, 4, .75).fit(X_train, np.log(y_train))
        entry["global"].append(float((np.exp(global_model.predict(surrogate_samples)) > y_c).mean()))

        # (ii) adaptive design: 150 random runs, then 5 rounds of 30 extra runs placed where the
        #      current surrogate prediction is closest to the critical value (same total budget)
        X, y = X_train[:150], y_train[:150]
        for _ in range(5):
            model = SparsePCE(M, 4, .75).fit(X, np.log(y))
            candidates = rng.standard_normal((20000, M))
            distance = np.abs(model.predict(candidates) - np.log(y_c))
            new_points = candidates[np.argsort(distance)[:30]]
            X = np.vstack([X, new_points])
            y = np.concatenate([y, run_solver(fe, kl, new_points, t)[:, 0]])
        adaptive_model = SparsePCE(M, 4, .75).fit(X, np.log(y))
        entry["adaptive"].append(float((np.exp(adaptive_model.predict(surrogate_samples)) > y_c).mean()))
    tail[str(y_c)] = entry
    log("E3", y_c, entry["mc_ref"], np.round(entry["global"], 4), np.round(entry["adaptive"], 4))
results["E3"] = tail

# ===== E4: full workflow on benchmark B ======================================================
fe, y_c = BENCHMARKS["B"]["fe"], BENCHMARKS["B"]["critical_stress"]
kl = EvolvingKL(fe.xc, KL_TIMES, M)
surrogate_samples_b = np.random.default_rng(3).standard_normal((1_000_000, M))
workflow_b = {}
for t in TIMES:
    rng = np.random.default_rng(55 + t)
    X_train, X_test = rng.standard_normal((300, M)), rng.standard_normal((N_TEST_E4, M))
    y_train, y_test = run_solver(fe, kl, X_train, t)[:, 0], run_solver(fe, kl, X_test, t)[:, 0]
    model = SparsePCE(M, 4, .75).fit(X_train, np.log(y_train))
    S_first, S_total = model.sobol()
    failures = int((y_test > y_c).sum())
    workflow_b[str(t)] = dict(
        err=float(rel_err(y_test, np.exp(model.predict(X_test)))),
        pf_mc=failures / len(y_test), pf_mc_events=failures,
        pf_mc_zero=failures == 0,        # True: no failures seen, so pf_mc = 0 only says P_f is small
        pf_pce=float((np.exp(model.predict(surrogate_samples_b)) > y_c).mean()),
        mean=float(y_test.mean()), std=float(y_test.std()),
        S1=S_first.tolist(), ST=S_total.tolist(), nact=int(len(model.active)))
    log("E4", t, workflow_b[str(t)]["err"], workflow_b[str(t)]["pf_mc"], workflow_b[str(t)]["pf_pce"])
results["E4"] = workflow_b
results["sigma_c"] = {name: cfg["critical_stress"] for name, cfg in BENCHMARKS.items()}
with open(out("results2.json"), "w") as f:
    json.dump(results, f, indent=1)

# ================================== figures ==================================================
fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
for ax, name in zip(axes, "AB"):
    x, width = np.arange(3), .38
    ax.bar(x - width / 2, [np.mean(replication[name][str(t)]["pce"]) for t in TIMES], width,
           yerr=[np.std(replication[name][str(t)]["pce"]) for t in TIMES], capsize=2, label="sparse PCE")
    ax.bar(x + width / 2, [np.mean(replication[name][str(t)]["gp"]) for t in TIMES], width,
           yerr=[np.std(replication[name][str(t)]["gp"]) for t in TIMES], capsize=2, label="GP (Matern-5/2 ARD)")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([f"{t} yr" for t in TIMES]); ax.set_title(f"Benchmark {name}")
axes[0].set_ylabel(f"relative test error\n(mean $\\pm$ 1 s.d. over {N_REPLICATES} replicates)"); axes[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(out("fig_rep.png"), bbox_inches="tight"); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
Ms = [4, 6, 8, 10, 14, 20]
for kernel, linestyle in [("se", "-"), ("m32", "--")]:
    reference_std = sensitivity[kernel]["full"]["std"]
    axes[0].plot(Ms, [sensitivity[kernel][str(m)]["evo"]["std"] / reference_std for m in Ms], "o" + linestyle, label=f"evolving, {kernel}")
    axes[0].plot(Ms, [sensitivity[kernel][str(m)]["fro"]["std"] / reference_std for m in Ms], "s" + linestyle, alpha=.6, label=f"frozen, {kernel}")
    axes[1].semilogy(Ms, [sensitivity[kernel][str(m)]["cov_evo"] for m in Ms], "o" + linestyle, label=f"evolving, {kernel}")
    axes[1].semilogy(Ms, [sensitivity[kernel][str(m)]["cov_fro"] for m in Ms], "s" + linestyle, alpha=.6, label=f"frozen, {kernel}")
axes[0].axhline(1, color="k", lw=.7)
axes[0].set_xlabel("KL modes M"); axes[0].set_ylabel("std of $\\sigma_{1,max}$ / full-rank std"); axes[0].legend(fontsize=6)
axes[1].set_xlabel("KL modes M"); axes[1].set_ylabel("rel. covariance error")
fig.tight_layout(); fig.savefig(out("fig_M.png"), bbox_inches="tight"); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
for ax, y_c_key in zip(axes, ["8.0", "9.0"]):
    entry = tail[y_c_key]
    ax.axhline(entry["mc_ref"], color="k", label=f"MC ref ({N_REF_E3} runs)")
    ax.plot(range(5), entry["global"], "o", label="global PCE (300 runs)")
    ax.plot(range(5), entry["adaptive"], "s", label="adaptive PCE (300 runs)")
    ax.set_title(f"$\\sigma_c$={y_c_key} MPa, t=30 yr"); ax.set_xlabel("replicate"); ax.set_ylabel("$P_f$"); ax.set_xticks(range(5))
axes[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig(out("fig_tail.png"), bbox_inches="tight"); plt.close()

fig, axes = plt.subplots(1, 3, figsize=(9, 2.5), sharey=True)
for ax, t in zip(axes, TIMES):
    width, idx = .38, np.arange(1, M + 1)
    ax.bar(idx - width / 2, workflow_b[str(t)]["S1"], width, label="$S_i$")
    ax.bar(idx + width / 2, workflow_b[str(t)]["ST"], width, label="$S_i^T$")
    ax.set_title(f"B, t={t} yr"); ax.set_xlabel("KL mode"); ax.set_xticks(idx)
axes[0].legend()
fig.tight_layout(); fig.savefig(out("fig_sobolB.png"), bbox_inches="tight"); plt.close()
log("done; results written to", os.path.abspath(args.outdir))
