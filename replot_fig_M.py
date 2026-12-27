"""Re-draw fig_M.png (truncation-order study) from results2.json, adding the +/-2 standard-error band of the
full-rank reference (n samples -> relative s.e. of a standard deviation ~ 1/sqrt(2n)).

Usage:  python replot_fig_M.py [results2.json] [fig_M.png] [n_reference_samples]

``n_reference_samples`` is the number of full-rank samples behind the reference std (N_SAMPLES_E2 in
run_experiments2.py: 1500 in the full run, the default here; 200 with --quick). It is not stored in the JSON.
The list of KL modes M is read from the JSON, so it follows run_experiments2.py automatically."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else "results2.json"
dst = sys.argv[2] if len(sys.argv) > 2 else "fig_M.png"
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1500

with open(src) as f:
    e2 = json.load(f)["E2"]
Ms = sorted(int(k) for k in e2["se"] if k != "full")        # e.g. [4, 6, 8, 10, 14, 20]

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150})
fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
band = 2 / np.sqrt(2 * n)
ax[0].axhspan(1 - band, 1 + band, color="gray", alpha=.2, label="$\\pm2$ s.e. of the reference")
for kern, ls in [("se", "-"), ("m32", "--")]:
    ref = e2[kern]["full"]["std"]
    ax[0].plot(Ms, [e2[kern][str(m)]["evo"]["std"] / ref for m in Ms], "o" + ls, label=f"evolving, {kern}")
    ax[0].plot(Ms, [e2[kern][str(m)]["fro"]["std"] / ref for m in Ms], "s" + ls, alpha=.6, label=f"frozen, {kern}")
    ax[1].semilogy(Ms, [e2[kern][str(m)]["cov_evo"] for m in Ms], "o" + ls, label=f"evolving, {kern}")
    ax[1].semilogy(Ms, [e2[kern][str(m)]["cov_fro"] for m in Ms], "s" + ls, alpha=.6, label=f"frozen, {kern}")
ax[0].axhline(1, color="k", lw=.7)
ax[0].set_xlabel("KL modes M"); ax[0].set_ylabel("std of $\\sigma_{1,max}$ / full-rank std"); ax[0].legend(fontsize=5.5)
ax[1].set_xlabel("KL modes M"); ax[1].set_ylabel("rel. covariance error")
fig.tight_layout(); fig.savefig(dst, bbox_inches="tight")
