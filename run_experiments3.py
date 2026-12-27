"""
run_experiments3.py  -  further experiments on the evolving-KL method
=======================================================================
  R1  sensitivity of the evolving-vs-frozen conclusion to the assumed ageing law
  R2  eigenvalue gaps and mode-alignment diagnostics of the evolving KL
  R3  cost of updating the KL basis (dense eigh vs sparse eigsh vs randomized) vs FE cost
  R4  mesh sensitivity of the peak-stress QoI
  R5  dose uncertainty as an extra random input
  R6  tail probabilities 1e-3 ... 1e-5: subset-simulation reference vs sparse PCE

Usage:  python run_experiments3.py [--quick] [--outdir DIR]       (full run: ~20 min on one core)
"""
import argparse, json, os, time, warnings
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse.linalg as spla
from scipy.stats import norm
from evolving_kl_pce import (AgeingParams, BrickFE, EvolvingKL, FrozenKL, SparsePCE, covariance,
                             cross_covariance, nystrom_field_factor, rel_err)

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--outdir", default=".")
args = ap.parse_args(); os.makedirs(args.outdir, exist_ok=True); out = lambda f: os.path.join(args.outdir, f)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150})
Q = args.quick
NS_LAWS, N_SUS, N_REP_SUS = (150, 150, 2) if Q else (1200, 800, 5)
M, KT = 10, [0, 15, 30, 45]
t0_clock = time.time()
log = lambda *a: print(f"[{time.time() - t0_clock:6.0f}s]", *a, flush=True)
res = {}
feA = BrickFE(24)


def save_partial():
    """Write everything collected so far. Called after every section and, in the slow loops
    (R1 laws, R5 times, R6 thresholds), after every iteration, so an interrupted run keeps the finished work."""
    with open(out("results3_partial.json"), "w") as f:
        json.dump(res, f, indent=1)


def boot_ratio(num, den, B=300, seed=1):
    """bootstrap 95 % interval of std(num)/std(den) (paired resampling of the same indices).

    The seed is the same for every law on purpose, so the bootstrap intervals are comparable across laws."""
    rg = np.random.default_rng(seed); n = len(num); vals = []
    for _ in range(B):
        i = rg.integers(0, n, n); vals.append(num[i].std() / den[i].std())
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ===================== R1: ageing-law sensitivity (benchmark A, t = 45 yr) ==============
# Each law is a shape function s(u), u = t/T in [0,1]; sigma and/or ell move from their t=0 to t=T value along s(u).
logistic = lambda u: 1 / (1 + np.exp(-10 * (u - 0.6)))
lg0, lg1 = logistic(0.0), logistic(1.0)
def sigmoidal(u):
    return (logistic(u) - lg0) / (lg1 - lg0)


LAWS = {  # name: (shape for sigma, shape for ell)
    "linear (baseline)": (lambda u: u, lambda u: u),
    "convex (late change)": (lambda u: u ** 2, lambda u: u ** 2),
    "concave (early change)": (lambda u: np.sqrt(u), lambda u: np.sqrt(u)),
    "sigmoidal (turnaround-like)": (sigmoidal, sigmoidal),
    "variance only (ell fixed)": (lambda u: u, lambda u: 0 * u),
    "length only (sigma fixed)": (lambda u: 0 * u, lambda u: u),
}
laws_out = {}
res["R1_laws"] = laws_out                       # filled in place, so save_partial() keeps finished laws
try:
    for name, (ss, se) in LAWS.items():
        AgeingParams.sigma_shape, AgeingParams.ell_shape = staticmethod(ss), staticmethod(se)
        kl = EvolvingKL(feA.xc, KT, M)
        laws_out[name] = {}
        for t in [30, 45]:
            eigvals, eigvecs = kl.eigh_full[t]; LF = eigvecs * np.sqrt(np.clip(eigvals, 0, None))
            rng = np.random.default_rng(31)
            shrink = AgeingParams.shrink(t)
            qf = np.array([feA.solve(np.exp(AgeingParams.mu(t) + LF @ rng.standard_normal(len(eigvals))), shrink)[0] for _ in range(NS_LAWS)])
            XI = rng.standard_normal((NS_LAWS, M))                      # the SAME germs drive evolving and frozen fields (paired)
            qe = np.array([feA.solve(kl.field(x, t), shrink)[0] for x in XI])
            ratio = AgeingParams.sigma(t) / AgeingParams.sigma(0)
            qz = np.array([feA.solve(np.exp(AgeingParams.mu(t) + kl.phi[0] @ (np.sqrt(kl.lam[0]) * ratio * x)), shrink)[0] for x in XI])
            fz = FrozenKL(kl, 0)
            laws_out[name][str(t)] = dict(sigma=float(AgeingParams.sigma(t)), ell=float(AgeingParams.ell(t)), captured=float(kl.captured[t]),
                              cov_evo=float(fz.cov_error_evolving(t)), cov_fro=float(fz.cov_error_best_frozen(t)), std_full=float(qf.std()),
                              std_evo_ratio=float(qe.std() / qf.std()), std_fro_ratio=float(qz.std() / qf.std()),
                              fro_over_evo=float(qz.std() / qe.std()), fro_over_evo_ci=boot_ratio(qz, qe))
            log("R1", name, t, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in laws_out[name][str(t)].items() if k in ("sigma", "ell", "std_evo_ratio", "std_fro_ratio", "fro_over_evo", "fro_over_evo_ci")})
        save_partial()
finally:
    AgeingParams.sigma_shape = AgeingParams.ell_shape = None   # always restore the baseline law
save_partial()

# ===================== R2: eigenvalue gaps and alignment diagnostics ===================
eigh_cache = {}      # one eigen-decomposition per time, shared by the four configurations below
def diagnostics(times, tol=None):
    kl = EvolvingKL(feA.xc, times, 14, degenerate_tol=tol, eigh_cache=eigh_cache)   # 14 modes so that the gap after mode M is also visible
    rows = {}
    for k in range(1, len(times)):
        ta, tb = times[k - 1], times[k]
        P0, P1 = kl.phi[ta], kl.phi[tb]
        # mode_overlap = |<phi_i(t_k), phi_i(t_{k-1})>| of the aligned modes. A sign flip only changes the sign of this
        # inner product, so with sign-only alignment the absolute value equals |raw overlap| exactly: it is not close to 1
        # by construction. It is small (~1e-2 or less) when a mode has rotated inside a degenerate eigenspace, which sign
        # alignment cannot repair. With Procrustes alignment the same quantity measures the overlap after the rotation.
        overlap = np.abs(np.sum(P0 * P1, axis=0))[:M]
        # raw_overlap is the SIGNED inner product of the eigenvectors exactly as the eigen-solver returned them (before
        # any alignment); it additionally shows which modes had their sign flipped (negative entries).
        raw_overlap = np.sum(kl.phi_raw[ta] * kl.phi_raw[tb], axis=0)[:M]
        # subspace alignment: smallest singular value of P0^T P1 (first M modes) -> 1 means identical subspaces
        sub = np.linalg.svd(P0[:, :M].T @ P1[:, :M], compute_uv=False).min()
        rows[f"{ta}->{tb}"] = dict(mode_overlap=overlap.tolist(), raw_overlap=raw_overlap.tolist(),
                                   min_subspace_cos=float(sub))
    gaps = {str(t): ((kl.lam[t][:-1] - kl.lam[t][1:]) / kl.lam[t][:-1]).tolist() for t in times}
    return rows, gaps
coarse, gaps_c = diagnostics([0, 15, 30, 45])
fine, gaps_f = diagnostics(list(range(0, 46, 5)))
coarse_p, _ = diagnostics([0, 15, 30, 45], tol=1e-8)
fine_p, _ = diagnostics(list(range(0, 46, 5)), tol=1e-8)
res["R2"] = dict(coarse_15yr=coarse, fine_5yr=fine, coarse_15yr_procrustes=coarse_p, fine_5yr_procrustes=fine_p, rel_gaps_coarse=gaps_c)
save_partial()
for lab, d in [("sign only, 15 yr", coarse), ("sign only, 5 yr", fine), ("Procrustes, 15 yr", coarse_p), ("Procrustes, 5 yr", fine_p)]:
    log("R2", lab, "min per-mode |overlap|", np.round(np.min([v["mode_overlap"] for v in d.values()], axis=0), 3).tolist(),
        "min |raw overlap|", np.round(np.min(np.abs([v["raw_overlap"] for v in d.values()]), axis=0), 3).tolist(),
        "min subspace cos", round(min(v["min_subspace_cos"] for v in d.values()), 4))

# ===================== R3: cost of the basis update =====================================
# Randomized range finder with oversampling p = 10 and q = 2 power iterations. On these smooth-kernel covariance matrices
# it already reproduces the leading eigenvalues to ~1e-13 relative (see err_rand in results3.json). The timings show
# that at these sizes (n_elements <= 4096) it is no faster than eigsh by a large margin; its advantage should only be
# expected for much larger meshes, which were not tested.
def randomized_eig(C, k, p=10, q=2, seed=0):
    rng = np.random.default_rng(seed); Y = C @ rng.standard_normal((C.shape[0], k + p))
    for _ in range(q): Y = C @ (C.T @ Y)
    Qm, _ = np.linalg.qr(Y); B = Qm.T @ C @ Qm; w, V = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:k]; return w[idx], Qm @ V[:, idx]
cost = []
for n in ([16, 24] if Q else [24, 36, 48, 64]):
    fe_n = BrickFE(n); C = covariance(fe_n.xc, 45)
    tic = time.time(); w, V = np.linalg.eigh(C); t_dense = time.time() - tic
    tic = time.time(); w2, V2 = spla.eigsh(C, k=M, which="LA"); t_eigsh = time.time() - tic   # eigsh returns ascending order
    tic = time.time(); w3, V3 = randomized_eig(C, M); t_rand = time.time() - tic
    xi = np.random.default_rng(0).standard_normal(M); E = np.exp(np.log(1e4) + V[:, ::-1][:, :M] @ (np.sqrt(w[::-1][:M]) * xi))
    tic = time.time(); [fe_n.solve(E, 1e-3) for _ in range(3)]; t_fe = (time.time() - tic) / 3
    cost.append(dict(n=n, ne=n * n, t_eigh=t_dense, t_eigsh=t_eigsh, t_randomized=t_rand, t_fe_solve=t_fe,
                     err_eigsh=float(np.max(np.abs(np.sort(w2)[::-1] - w[::-1][:M]) / w[::-1][:M])),   # both sides sorted largest first
                     err_rand=float(np.max(np.abs(np.sort(w3)[::-1] - w[::-1][:M]) / w[::-1][:M]))))
    log("R3", cost[-1])
res["R3_cost"] = cost
save_partial()

# ===================== R4: mesh sensitivity of peak stress ===============================
# Same field realisations on every mesh: KL eigenpairs from the 24x24 mesh are extended to other meshes by the Nystrom formula.
mesh_out = {}
res["R4_mesh"] = mesh_out
t = 45; kl24 = EvolvingKL(feA.xc, KT, M); N_MESH = 60 if Q else 300
xi_set = np.random.default_rng(77).standard_normal((N_MESH, M))
for label, cfg in {"A": dict(), "B": dict(bore_radius=0.2, dose_center=(0, 0), dose_width=0.4)}.items():
    mesh_out[label] = {}
    for n in [12, 24, 48]:
        fe_n = BrickFE(n, **cfg)
        # (n_e_new, M) field factor sqrt(lam) * phi_new on the new mesh (Nystrom: phi_new = C_cross phi / lam)
        field_factor = nystrom_field_factor(cross_covariance(fe_n.xc, feA.xc, t), kl24.phi[t], kl24.lam[t])
        q = np.array([fe_n.solve(np.exp(AgeingParams.mu(t) + field_factor @ x), AgeingParams.shrink(t))[0] for x in xi_set])
        mesh_out[label][str(n)] = dict(mean=float(q.mean()), std=float(q.std()), p95=float(np.percentile(q, 95)), values=q.tolist())
        log("R4", label, n, round(q.mean(), 3), round(q.std(), 3))
    ref = np.array(mesh_out[label]["48"]["values"])
    for n in ["12", "24", "48"]:     # the 48 entry is the reference itself: diff 0 and corr 1 by construction
        v = np.array(mesh_out[label][n]["values"]); mesh_out[label][n]["rel_mean_diff_vs48"] = float(v.mean() / ref.mean() - 1)
        mesh_out[label][n]["corr_vs48"] = float(np.corrcoef(v, ref)[0, 1]); del mesh_out[label][n]["values"]
save_partial()

# ===================== R5: dose uncertainty as an additional germ ==========================
# Dose amplitude A = exp(0.2 xi_11 - 0.02) multiplies the shrinkage EIGENSTRAIN (not the modulus); xi_11 is an extra
# standard-normal germ. E[A] = exp(-0.02 + 0.2^2 / 2) = 1 and CoV(A) = sqrt(exp(0.2^2) - 1) ~ 20 %.
R5 = {}
res["R5_dose"] = R5
for t in [30, 45]:
    kl = EvolvingKL(feA.xc, KT, M); Ntr, Nte = (150, 200) if Q else (300, 1000)
    rng = np.random.default_rng(500 + t); Xtr, Xte = rng.standard_normal((Ntr, M + 1)), rng.standard_normal((Nte, M + 1))
    run = lambda X: np.array([feA.solve(kl.field(x[:M], t), AgeingParams.shrink(t) * np.exp(0.2 * x[M] - 0.02))[0] for x in X])
    ytr, yte = run(Xtr), run(Xte)
    m = SparsePCE(M + 1, 4, .75).fit(Xtr, np.log(ytr)); S1, ST = m.sobol()
    R5[str(t)] = dict(err=float(rel_err(yte, np.exp(m.predict(Xte)))), nact=int(len(m.active)), ST_dose=float(ST[M]), ST_mode1=float(ST[0]),
                      std=float(yte.std()), mean=float(yte.mean()))
    log("R5", t, R5[str(t)])
    save_partial()

# ===================== R6: tail probabilities with subset simulation ========================
def subset_simulation(f, y_c, N, rng, p0=0.1, max_levels=10, dim=M):
    """Au & Beck (2001) subset simulation in standard-normal space; returns (P_f estimate, number of f-calls).

    Call count: N for the initial sample, then N - n_seed per level (each level has n_seed chains and
    chain_len - 1 proposals per chain; the seed values are reused, not re-evaluated). The early return
    therefore reports the evaluations actually made. N must be divisible by n_seed = int(p0 * N) (i.e. 1 / p0 must
    be an integer), otherwise a level would produce fewer than N samples."""
    assert N % int(p0 * N) == 0, "N must be divisible by n_seed = int(p0 * N)"
    X = rng.standard_normal((N, dim)); y = np.array([f(x) for x in X]); calls = N; p = 1.0
    for _ in range(max_levels):
        order = np.argsort(-y); n_seed = int(p0 * N); thr = y[order[n_seed - 1]]
        if thr >= y_c:
            return p * np.mean(y >= y_c), calls
        seeds, seed_y = X[order[:n_seed]], y[order[:n_seed]]
        p *= p0; chain_len = N // n_seed; Xn, yn = [seeds], [seed_y]; cur, cur_y = seeds.copy(), seed_y.copy()
        for _ in range(chain_len - 1):
            cand = cur + rng.uniform(-1.5, 1.5, cur.shape)                    # component-wise modified Metropolis
            accept = rng.random(cur.shape) < norm.pdf(cand) / norm.pdf(cur)
            cand = np.where(accept, cand, cur); cy = np.array([f(x) for x in cand]); calls += len(cy)
            ok = cy >= thr; cur = np.where(ok[:, None], cand, cur); cur_y = np.where(ok, cy, cur_y)
            Xn.append(cur.copy()); yn.append(cur_y.copy())
        X, y = np.vstack(Xn), np.concatenate(yn)
    return p * np.mean(y >= y_c), calls
t = 30; kl = EvolvingKL(feA.xc, KT, M); fq = lambda x: feA.solve(kl.field(x, t), AgeingParams.shrink(t))[0]
# one 10^6-sample germ set, reused for every PCE model below, so differences between models are not sampling noise
big = np.random.default_rng(5).standard_normal((1_000_000, M)); tail = {}
res["R6_tail"] = tail
pce = {}
for Ntr in [300, 800]:
    pce[Ntr] = []
    for s in range(3):
        rng = np.random.default_rng(2000 + s); X = rng.standard_normal((Ntr, M)); y = np.array([fq(x) for x in X])
        pce[Ntr].append(SparsePCE(M, 4, .75).fit(X, np.log(y)))
for y_c in ([9.0, 10.0] if Q else [9.0, 10.0, 11.0, 12.0]):
    sus = [subset_simulation(fq, y_c, N_SUS, np.random.default_rng(9000 + r)) for r in range(N_REP_SUS)]
    est = np.array([s[0] for s in sus])
    tail[str(y_c)] = dict(sus_mean=float(est.mean()), sus_cov=float(est.std(ddof=1) / est.mean()) if len(est) > 1 else None, sus_runs=est.tolist(),
                          sus_calls=float(np.mean([s[1] for s in sus])),
                          pce300=[float((np.exp(m.predict(big)) > y_c).mean()) for m in pce[300]],
                          pce800=[float((np.exp(m.predict(big)) > y_c).mean()) for m in pce[800]])
    log("R6", y_c, tail[str(y_c)])
    save_partial()
with open(out("results3.json"), "w") as f:
    json.dump(res, f, indent=1)

# ----------------------------------- figures -----------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
names = list(laws_out); y = np.arange(len(names))
# only t = 30 yr is plotted; the t = 45 yr values are in results3.json (R1_laws)
ax[0].barh(y - .2, [laws_out[n]["30"]["std_evo_ratio"] for n in names], .38, label="evolving"); ax[0].barh(y + .2, [laws_out[n]["30"]["std_fro_ratio"] for n in names], .38, label="frozen")
ax[0].axvline(1, color="k", lw=.7); ax[0].set_yticks(y); ax[0].set_yticklabels(names, fontsize=6.5); ax[0].set_xlabel("std of $\\sigma_{1,max}$ / full-rank, t=30 yr"); ax[0].legend(fontsize=6)
for key, ls, lab in [("coarse_15yr", "o-", "sign only, 15-yr steps"), ("fine_5yr", "s--", "sign only, 5-yr steps"),
                     ("coarse_15yr_procrustes", "^-", "+Procrustes, 15-yr steps"), ("fine_5yr_procrustes", "v--", "+Procrustes, 5-yr steps")]:
    mo = np.min([v["mode_overlap"] for v in res["R2"][key].values()], axis=0); ax[1].plot(range(1, M + 1), mo, ls, label=lab)
ax[1].set_xlabel("mode i"); ax[1].set_ylabel("min over steps of $|\\langle\\phi_i(t_k),\\phi_i(t_{k-1})\\rangle|$"); ax[1].legend(fontsize=5.5)
fig.tight_layout(); fig.savefig(out("fig_laws.png"), bbox_inches="tight"); plt.close()
fig, ax = plt.subplots(figsize=(4.4, 3)); ys = list(tail)
ax.semilogy([float(v) for v in ys], [tail[v]["sus_mean"] for v in ys], "ko-", label="subset simulation (mean of reps)")
ax.semilogy([float(v) for v in ys], [np.mean(tail[v]["pce300"]) for v in ys], "s--", label="sparse PCE, N=300")
ax.semilogy([float(v) for v in ys], [np.mean(tail[v]["pce800"]) for v in ys], "^:", label="sparse PCE, N=800")
ax.set_xlabel("critical stress $y_c$ [MPa]"); ax.set_ylabel("$P_f$ at t=30 yr"); ax.legend(fontsize=6.5)
fig.savefig(out("fig_tail_sus.png"), bbox_inches="tight"); plt.close()
log("done")
