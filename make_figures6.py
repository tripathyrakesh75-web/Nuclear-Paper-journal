"""Figures for the paper: fig_bias.png (basis vs covariance control and correlation-length scenario) and
fig_pf_mc.png (failure probability: brute-force MC, subset simulation, sparse PCE).

Usage:  python make_figures6.py RESULTS6_DIR RESULTS6_SYM_DIR OUTDIR   (the T part lives in the second one)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d6, d6s, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.size": 7.5, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 200})
load = lambda name: json.load(open(os.path.join(d6, name)))

# ---- bias decomposition and correlation-length scenario ----------------------------------
C, L = load("results6_C.json"), load("results6_L.json")
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.35))
Ms = sorted(int(k) for k in C["A"]["45"] if k != "full")
style = {"rescaled": ("s-", "frozen modes, rescaled (baseline)"), "diag": ("^--", "frozen modes, per-mode variance updated"),
         "projected": ("v--", "frozen subspace, full covariance updated"), "evolving": ("o-", "evolving basis")}
for k, (fmt, lab) in style.items():
    ax[0].plot(Ms, [C["A"]["45"][str(M)][k]["std_ratio"] for M in Ms], fmt, label=lab, ms=3.5)
ax[0].axhline(1, color="k", lw=.7)
ax[0].set_xlabel("KL modes $M$"); ax[0].set_ylabel("std of peak stress / full-rank std")
ax[0].set_title("(a) benchmark A, 45 yr", fontsize=7.5); ax[0].legend(fontsize=5.8, loc="lower right")
ells = sorted(L["runs"], key=float, reverse=True)
x = [float(e) / L["ell0"] for e in ells]
for M, fmt in [("10", "o-"), ("20", "s-"), ("30", "^-")]:
    y = [L["runs"][e][M]["rescaled_over_evolving"] for e in ells]
    lo = [L["runs"][e][M]["rescaled_over_evolving_ci"][0] for e in ells]
    hi = [L["runs"][e][M]["rescaled_over_evolving_ci"][1] for e in ells]
    ax[1].errorbar(x, y, yerr=[np.array(y) - lo, np.array(hi) - y], fmt=fmt, ms=3.5, capsize=2, label=f"$M={M}$")
ax[1].axhline(1, color="k", lw=.7); ax[1].invert_xaxis()
ax[1].set_xlabel(r"$\ell(T)/\ell(0)$"); ax[1].set_ylabel("std ratio, frozen (rescaled) / evolving")
ax[1].set_title("(b) correlation-length scenario, 45 yr", fontsize=7.5); ax[1].legend(fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig_bias.png"), bbox_inches="tight"); plt.close()

# ---- failure probability --------------------------------------------------------------------
T = json.load(open(os.path.join(d6s, "results6_T.json")))
# subset-simulation means are the values from the subset-simulation runs of run_experiments3.py, mean of 5 runs
SUS = {9.0: 1.29e-3, 10.0: 1.73e-4, 11.0: 2.69e-5, 12.0: 3.07e-6}
yc = [float(y) for y in T["yc"]]
fig, ax = plt.subplots(figsize=(3.45, 2.5))
mc = [T["mc"][str(y)] for y in T["yc"]]
ax.errorbar(yc, [m["pf"] for m in mc], yerr=[[m["pf"] - m["ci"][0] for m in mc], [m["ci"][1] - m["pf"] for m in mc]],
            fmt="ks", ms=4, capsize=2, label=f"brute-force MC ({T['n_mc']:,} runs)")
ys = sorted(SUS)
ax.plot(ys, [SUS[y] for y in ys], "o--", color="C1", ms=4, label="subset simulation (5 runs)")
for N, c in (("300", "C0"), ("800", "C2")):
    ax.plot(yc, [np.mean([r["pf"][i] for r in T["pce"][N]]) for i in range(len(yc))], "x-", color=c, ms=4, label=f"sparse PCE, $N={N}$")
ax.set_yscale("log"); ax.set_xlabel("$y_c$ [MPa]"); ax.set_ylabel("$P_f$ (A, 30 yr)"); ax.legend(fontsize=5.8)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig_pf_mc.png"), bbox_inches="tight"); plt.close()
