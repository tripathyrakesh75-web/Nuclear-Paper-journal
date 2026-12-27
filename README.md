# Time-evolving Karhunen–Loève fields and sparse PCE for ageing graphite bricks

Python code for the paper *Non-intrusive uncertainty quantification of ageing nuclear structures with time-evolving Karhunen–Loève random fields and sparse polynomial chaos expansions* by Rakesh Kumar (manuscript under review, 2026).

The scripts regenerate the numerical results and figures of the paper and its supplement. Random seeds are fixed.

The two main benchmarks are simplified plane-stress models of a graphite brick cross-section, with additional 3-D and whole-section checks. The ageing statistics are prescribed scenarios and are not calibrated to measurements. The code is for testing the method and must not be used to assess a real reactor component.

## 1. Method in brief

The Young's modulus is a lognormal random field. Its mean decreases with service time, its variance grows and its correlation length shrinks. At each assessment age (0, 15, 30 and 45 years) the covariance is decomposed again, giving a Karhunen–Loève (KL) basis that is aligned with the previous one (signs, and optionally an orthogonal Procrustes rotation inside near-degenerate eigenspaces). The same standard normal variables `xi` are used at every age.

A sparse polynomial chaos expansion (PCE), fitted to the logarithm of the peak principal stress with hybrid LARS and leave-one-out model selection, maps `xi` to the response from a few hundred finite-element (FE) runs. Moments, Sobol' indices and failure probabilities follow from the PCE coefficients or from sampling the surrogate.

The baseline for comparison keeps the KL modes of the undamaged state and only rescales their amplitudes.

## 2. Files

| File | Content |
|---|---|
| `evolving_kl_pce.py` | Library: FE solvers `BrickFE` (2-D) and `BrickFE3D`, ageing law `AgeingParams`, `EvolvingKL`, `FrozenKL`, `SparsePCE`. Running it directly is a 10 s smoke test. |
| `run_experiments.py` | Benchmark A (solid brick): KL accuracy, field realisations, PCE convergence, Sobol' indices, failure probability. |
| `run_experiments2.py` | Replication, benchmark B (bored brick), Gaussian-process (GP) comparison, truncation order and kernel, tail probability. |
| `run_experiments3.py` | Ageing-law sensitivity, eigenvalue gaps and alignment, cost of the basis update, mesh sensitivity, dose uncertainty, subset simulation. |
| `run_experiments4.py` | Temporal coupling (sign alignment against Procrustes), bored brick on 48×48, group Sobol' indices. |
| `run_experiments5.py` | 3-D check on one octant of a brick. Parts V, S, P, F can run in separate processes with `--parts`. |
| `run_experiments6.py` | Frozen-basis control, log-PCE post-processing, PCE settings, number of modes, correlation-length sweep, whole-section model, influence maps, brute-force Monte Carlo, mesh study of B. |
| `run_experiments7.py` | Mesh convergence of B on 24, 48 and 96 elements per side; identifiability of the correlation length from synthetic data. |
| `make_figures6.py` | Draws `fig_bias.png` and `fig_pf_mc.png` from the JSON results. |
| `replot_fig_M.py` | Redraws `fig_M.png` with the two-standard-error band. |
| `test_core.py`, `test_3d.py` | Unit tests. |
| `results5_*.json`, `results6_*.json`, `results7_*.json` | Output of the full runs of scripts 5, 6 and 7 used in the paper. The output of scripts 1-4 is not stored; running them with the commands in Section 7 regenerates it (about 30 min in total). |

## 3. Installation

Python 3.9 or later. Tested with Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1 and Matplotlib 3.11.2.

```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

No GPU or compiled extensions are needed; everything runs on one CPU core.

## 4. Running

```bash
python evolving_kl_pce.py                         # smoke test, ~10 s, prints "OK"
python test_core.py                            # unit tests
python test_3d.py                              # 3-D solver tests

# Quick checks (small samples; numbers differ from the paper)
python run_experiments.py  --quick --outdir out   # ~1 min
python run_experiments2.py --quick --outdir out   # ~2 min
python run_experiments3.py --quick --outdir out   # ~2 min
python run_experiments4.py --quick --outdir out   # ~1 min
python run_experiments5.py --quick --outdir out   # a few minutes

# Full runs
python run_experiments.py  --outdir results       # ~5 min
python run_experiments2.py --outdir results       # ~13 min
python run_experiments3.py --outdir results       # ~10 min
python run_experiments4.py --outdir results       # ~2 min
python run_experiments5.py --outdir results5      # or run --parts V, S, P, F in parallel
python replot_fig_M.py results/results2.json results/fig_M.png   # add 200 as last argument for a --quick run
python run_experiments6.py --outdir results6      # parts C, P, H, M, L, S, I, T, G; see --parts
python run_experiments7.py --outdir results7      # parts V, R
python make_figures6.py . . figures              # redraws two figures from the stored JSON files
```

Each experiment script writes its numerical results as JSON, and its figures, into `--outdir` (default: current directory).

## 5. Which script produces which result

### Main paper

| Item | Script | Output / part |
|---|---|---|
| Table 1 (identifiability of correlation length) | `run_experiments7.py` | part R |
| Table 4, Fig. 2a (basis against covariance, §4.1) | `run_experiments6.py`, `make_figures6.py` | part C; `fig_bias.png` |
| Table 5, Fig. 1 (linearised analysis, influence maps, §4.1) | `run_experiments6.py` | part I |
| Table 6, Fig. 2b (correlation-length scenario, §4.2) | `run_experiments6.py`, `make_figures6.py` | part L; `fig_bias.png` |
| Table 7 (modes against age, §4.3) | `run_experiments6.py` | part M |
| Table 8 (PCE candidate sets, §4.4) | `run_experiments6.py` | part H |
| Table 9 (post-processing of ln Y, §4.4) | `run_experiments6.py` | part P |
| Fig. 3 (failure probability, §4.5) | `run_experiments6.py`, `run_experiments3.py`, `make_figures6.py` | part T and `R6_tail`; `fig_pf_mc.png` |
| Table 10 (mesh convergence of B, §4.5) | `run_experiments7.py` | part V |
| Table 11 (B on two meshes, §4.5) | `run_experiments6.py` | part G |
| Table 12 (whole-section model, §4.6) | `run_experiments6.py` | part S |
| 3-D check (§4.6) | `run_experiments5.py` | parts V, S, P, F |

Tables 2 and 3 list parameters and solver-run counts.

### Supplement

| Item | Script | Output / key |
|---|---|---|
| Fig. S1, S2 (realisations, spectra, covariance error) | `run_experiments.py` | `fig_fields.png`, `fig_kl.png` |
| Table S2, Fig. S3 (truncation order and kernel) | `run_experiments2.py`, `replot_fig_M.py` | `E2`; `fig_M.png` |
| Table S3 (ageing laws) | `run_experiments3.py` | `R1_laws` |
| Table S4 and §S3.3 (temporal coupling, alignment) | `run_experiments3.py`, `run_experiments4.py` | `R2`; `C1_implied_corr`, `C2_joint_qoi` |
| Table S5, Fig. S4 (PCE against GP) | `run_experiments2.py` | `E1`; `fig_rep.png` |
| §S3.4 (sparse against full PCE; dose uncertainty) | `run_experiments.py`, `run_experiments3.py` | `convergence_peak_stress`; `R5_dose` |
| §S3.5, Fig. S5 (Sobol' indices) | `run_experiments.py`, `run_experiments2.py`, `run_experiments4.py` | `main[t]`; `E4`, `fig_sobolB.png`; `C4_group_sobol` |
| §S3.6, Table S6 (failure probabilities and tail) | `run_experiments2.py`, `run_experiments3.py` | `E3`, `E4`; `R6_tail` |
| Table S7 (cost of basis update) | `run_experiments3.py` | `R3_cost` |
| Table S8 (mesh sensitivity) | `run_experiments3.py`, `run_experiments4.py` | `R4_mesh`; `C3_B_mesh48` |
| §S3.9, Table S9 (3-D) | `run_experiments5.py` | `results5_V/S/P/F.json` |
| Tables S10–S13 (§S4.1–S4.6) | `run_experiments6.py` | parts C, P, H, T (also I, L) |
| §S4.7, §S4.8 | `run_experiments7.py` | parts R, V |

## 6. Code map

- `BrickFE.solve(E, shrink)`: the black-box solver. Takes element-wise moduli and the shrinkage-strain amplitude; returns `(peak principal stress, strain energy)`.
- `AgeingParams`: the stylised ageing law μ(t), σ(t), ℓ(t) and shrinkage rate. Edit the class attributes to explore other scenarios. For non-linear laws set `sigma_shape` / `ell_shape` (a `staticmethod` of u = t/T) and reset them to `None` afterwards. ℓ enters the squared-exponential kernel as exp(−(d/ℓ)²).
- `covariance(xc, t, kernel)`: kernels `"se"` (main results), `"m32"` (kernel study), `"exp"`.
- `EvolvingKL(xc, times, M)`: `.field(xi, t)` returns the modulus field; `.captured[t]` is the variance fraction kept; `.truncate(M2)` keeps the first `M2` modes; `.phi_raw[t]` holds the eigenvectors before alignment.
- `EvolvingKL(..., degenerate_tol=1e-8)`: Procrustes alignment of near-degenerate eigenspaces across ages. The default (`None`) is sign alignment only, used for the supplement's §S3 results unless stated otherwise. A cluster that straddles the M / M+1 boundary is not rotated.
- `SparsePCE(M, p, q).fit(X, y)`: `.predict`, `.moments()`, `.sobol()`, `.sobol_group(indices)`.
- `FrozenKL`: `.cov_error_best_frozen(t)` (best rank-M covariance in the frozen subspace) and `.cov_error_evolving(t)`.
- `cross_covariance`, `nystrom_field_factor`: extend a KL basis to another mesh.

### Using your own solver

The workflow only needs a function that maps a modulus field to a positive scalar.

```python
import numpy as np
from evolving_kl_pce import EvolvingKL, SparsePCE

# element_centroids and my_solver come from your own model
kl = EvolvingKL(element_centroids, times=[0, 15, 30, 45], M=10)
X = np.random.default_rng(0).standard_normal((300, 10))
y = np.array([my_solver(kl.field(x, t=45)) for x in X])   # 300 solver runs
model = SparsePCE(M=10, p=4, q=0.75).fit(X, np.log(y))
S1, ST = model.sobol()                                    # indices of ln y
```

## 7. Reproducibility notes

- Seeds are set inside the scripts. The order of random draws matters, so moving code blocks changes the numbers.
- **Processor dependence.** The covariance on the symmetric square and cube has exactly repeated eigenvalues, and `numpy.linalg.eigh` returns a kernel-dependent rotation inside a repeated eigenspace. Realisations of the field, and numbers that depend on them, therefore differ between processors (different OpenBLAS kernels); the statistical conclusions do not. The numbers in the paper come from two kernels on one machine, single-threaded:
  ```bash
  export OPENBLAS_NUM_THREADS=1
  # scripts 1-5: AVX-512 kernel
  OPENBLAS_CORETYPE=SkylakeX python run_experiments.py --outdir results1   # likewise 2, 3, 4, 5
  # scripts 6-7: AVX2 kernel
  OPENBLAS_CORETYPE=Haswell python run_experiments6.py --outdir results6   # likewise 7
  ```
  Other library versions can also change the last digits. The GP hyper-parameter fit can vary a little more.
- Approximate single-core run times: 30 min for scripts 1–4; 12, 10, 3 and 16 min for parts S, P, V, F of script 5; 55 min for script 6 (brute-force Monte Carlo takes about 22 min); 25 min for script 7.
- `run_experiments3.py` writes `results3_partial.json` after every section.
- `--quick` only checks that a script runs.
- `AgeingParams` computes linear laws as `(sig1-sig0)*t/T`. Rewriting this expression changes the last digits and with them the random-number-dependent tables.
- Independent test sets are used only for reporting errors, never for fitting or model selection.

## 8. Limitations

- The models are elastic and uncalibrated. The evolution of the covariance is assumed, not identified from data, and the dependence between ages comes from sharing `xi`.
- Absolute stresses and failure probabilities of the 2-D quarter models are not representative.
- The 24×24 mesh of the bored brick is under-resolved at the bore; the 48×48 mesh is converged.
- For benchmark A, PCE failure probabilities agree with brute-force Monte Carlo down to about 1e-4 and are consistent with subset simulation at lower levels. Below about 1e-5 a single training set is not reliable.
- The GP is a plain baseline without optimiser restarts, and the adaptive-design result applies only to the simple scheme tested.

## 9. Citation and contact

Please cite the paper above.

Contact: Rakesh Kumar, kumar.137@alumni.iitj.ac.in
