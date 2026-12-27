"""
evolving_kl_pce.py
==================

Core library for the paper

    "Non-intrusive uncertainty quantification of ageing nuclear structures with
     time-evolving Karhunen-Loeve random fields and sparse polynomial chaos expansions"

What is in here
---------------
1. ``BrickFE``       - a small 2-D plane-stress finite-element solver (Q4 elements) used as a
                       *black box*. It models a quarter of a graphite brick cross-section with
                       irradiation shrinkage, optionally with a central bore.
2. ``AgeingParams``  - how the mean, variance and correlation length of the log-modulus field
                       change with service time (all values are stylised, not calibrated).
3. ``EvolvingKL``    - the time-evolving Karhunen-Loeve (KL) expansion: eigenpairs are
                       recomputed at every assessment time and sign-aligned by continuity,
                       while one set of standard-normal germs xi is shared across time.
   ``FrozenKL``      - the baseline that freezes the KL basis at t = 0.
   ``BrickFE3D``     - the same problem in 3-D (trilinear hexahedra, one octant of a brick); a drop-in
                       replacement used to check that the 2-D conclusions carry over.
4. ``SparsePCE``     - sparse polynomial chaos expansion (orthonormal Hermite polynomials,
                       hyperbolic truncation, hybrid LARS with leave-one-out model selection),
                       including analytic moments and Sobol' indices.

Units: length is normalised (unit square), stress and modulus in MPa, time in years.

Run ``python evolving_kl_pce.py`` for a 10-second smoke test.
"""
import itertools
import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import eval_hermitenorm, gammaln
from sklearn.linear_model import lars_path


# =============================================================================================
# 1. Finite-element model (treated as a black box by the UQ workflow)
# =============================================================================================
class BrickFE:
    """Plane-stress Q4 finite-element model of a quarter graphite-brick cross-section.

    Domain:      unit square [0,1]^2 split into n x n square elements.
    Supports:    rollers on x = 0 (u_x = 0) and y = 0 (u_y = 0); the other two edges are free.
    Load:        isotropic shrinkage eigenstrain  eps*(x) = -shrink * dose(x)  (Gaussian dose map).
    Bore:        if ``bore_radius`` > 0, elements whose centroid lies within that distance of the
                 origin are treated as void (modulus multiplied by 1e-6, excluded from outputs).

    Parameters
    ----------
    n            : number of elements per side (mesh is n x n).
    nu           : Poisson's ratio.
    dose_width   : standard deviation of the Gaussian dose map.
    bore_radius  : radius of the quarter bore centred at the origin (0 = solid brick).
    dose_center  : location of the dose peak.
    """

    def __init__(self, n=24, nu=0.2, dose_width=0.2, bore_radius=0.0, dose_center=(0.5, 0.5)):
        self.n, self.nu = n, nu
        h = 1.0 / n                                   # element size

        # --- element centroids (element index e = row * n + column) --------------------------
        centres_1d = (np.arange(n) + 0.5) * h
        X, Y = np.meshgrid(centres_1d, centres_1d, indexing="xy")
        self.xc = np.column_stack([X.ravel(), Y.ravel()])
        self.ne = n * n

        # --- dose map and (optional) bore ----------------------------------------------------
        r2 = (self.xc[:, 0] - dose_center[0]) ** 2 + (self.xc[:, 1] - dose_center[1]) ** 2
        self.dose = np.exp(-r2 / (2 * dose_width ** 2))          # normalised, peak = 1
        self.void = np.linalg.norm(self.xc, axis=1) < bore_radius
        self.solid = ~self.void

        # --- constitutive matrix for unit modulus (plane stress) -----------------------------
        self.D0 = 1.0 / (1 - nu ** 2) * np.array([[1, nu, 0],
                                                  [nu, 1, 0],
                                                  [0, 0, (1 - nu) / 2]])

        # --- element stiffness (unit modulus) and eigenstrain-load vector by 2x2 Gauss -------
        g = 1 / np.sqrt(3)
        Ke = np.zeros((8, 8))
        ge = np.zeros(8)
        for xi, eta in itertools.product([-g, g], repeat=2):
            B = self._strain_displacement(xi, eta, h)
            w = (h / 2) ** 2                                      # Gauss weight x Jacobian
            Ke += B.T @ self.D0 @ B * w
            ge += B.T @ self.D0 @ np.array([1.0, 1.0, 0.0]) * w
        self.Ke0, self.ge0 = Ke, ge
        self.B_centre = self._strain_displacement(0.0, 0.0, h)   # for stress recovery at centroids

        # --- connectivity: nodes numbered row by row; element nodes run counter-clockwise ----
        n_nodes_side = n + 1
        col, row = np.meshgrid(np.arange(n), np.arange(n), indexing="xy")
        col, row = col.ravel(), row.ravel()
        nodes = np.column_stack([row * n_nodes_side + col,
                                 row * n_nodes_side + col + 1,
                                 (row + 1) * n_nodes_side + col + 1,
                                 (row + 1) * n_nodes_side + col])
        self.edof = np.empty((self.ne, 8), dtype=int)             # element degrees of freedom
        self.edof[:, 0::2], self.edof[:, 1::2] = 2 * nodes, 2 * nodes + 1
        self._coo_rows = np.repeat(self.edof, 8, axis=1).ravel()  # sparse-assembly index arrays
        self._coo_cols = np.tile(self.edof, (1, 8)).ravel()

        # --- boundary conditions -------------------------------------------------------------
        self.ndof = 2 * n_nodes_side ** 2
        gx, gy = np.meshgrid(np.arange(n_nodes_side), np.arange(n_nodes_side), indexing="xy")
        gx, gy = gx.ravel(), gy.ravel()
        node_id = gy * n_nodes_side + gx
        fixed = np.concatenate([2 * node_id[gx == 0],             # u_x = 0 on x = 0
                                2 * node_id[gy == 0] + 1])        # u_y = 0 on y = 0
        self.free = np.setdiff1d(np.arange(self.ndof), fixed)

    @staticmethod
    def _strain_displacement(xi, eta, h):
        """B-matrix of a Q4 element at natural coordinates (xi, eta); element size h."""
        dN = 0.25 * np.array([[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)],
                              [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]]) * (2 / h)
        B = np.zeros((3, 8))
        B[0, 0::2] = dN[0]
        B[1, 1::2] = dN[1]
        B[2, 0::2] = dN[1]
        B[2, 1::2] = dN[0]
        return B

    def solve(self, E, shrink, return_map=False):
        """Solve one realisation.

        Parameters
        ----------
        E          : (n_elements,) Young's modulus per element [MPa].
        shrink     : scalar shrinkage-strain amplitude (= shrinkage rate x service time).
        return_map : if True, return the principal-stress value of every element instead
                     (used for the influence maps in run_experiments6.py).

        Returns
        -------
        (peak_principal_stress, elastic_strain_energy) over the solid elements.
        """
        E = np.where(self.void, E * 1e-6, E)
        eps_star = -shrink * self.dose                  # shrinkage = negative eigenstrain

        # assemble global stiffness (sparse) and eigenstrain load
        values = (E[:, None] * self.Ke0.ravel()[None, :]).ravel()
        K = sp.coo_matrix((values, (self._coo_rows, self._coo_cols)),
                          shape=(self.ndof, self.ndof)).tocsc()
        f = np.zeros(self.ndof)
        np.add.at(f, self.edof.ravel(), ((E * eps_star)[:, None] * self.ge0[None, :]).ravel())

        # solve on the free degrees of freedom
        u = np.zeros(self.ndof)
        free = self.free
        u[free] = spla.spsolve(K[free][:, free].tocsc(), f[free])

        # recover element-centroid stresses:  sigma = E * D0 * (B u - eps*)
        u_el = u[self.edof]
        mech_strain = u_el @ self.B_centre.T - eps_star[:, None] * np.array([1.0, 1.0, 0.0])[None, :]
        sigma = E[:, None] * (mech_strain @ self.D0.T)
        sx, sy, txy = sigma[:, 0], sigma[:, 1], sigma[:, 2]
        sigma_1 = 0.5 * (sx + sy) + np.sqrt((0.5 * (sx - sy)) ** 2 + txy ** 2)   # max principal
        if return_map:
            return sigma_1

        # strain energy: sum of (sigma : strain) over solid elements, times element area, times 1/2
        energy_density = np.sum(sigma * mech_strain, axis=1)
        energy = 0.5 * energy_density[self.solid].sum() * (1.0 / self.n) ** 2
        return sigma_1[self.solid].max(), energy


class BrickFE3D:
    """Three-dimensional trilinear-hexahedron (Q8) model of one octant of a graphite brick.

    It is a drop-in replacement for ``BrickFE`` (same ``xc``, ``solve(E, shrink)`` interface), so the
    evolving-KL / sparse-PCE workflow runs unchanged on a 3-D random field.

    Domain:      box [0,1] x [0,1] x [0,Lz] split into n x n x nz identical hexahedra.
    Supports:    rollers on the three symmetry planes x = 0, y = 0 and z = 0 (mid-height of the brick);
                 all other faces are free.
    Load:        isotropic shrinkage eigenstrain  eps*(x) = -shrink * dose(x)  with
                 dose(x, y, z) = exp(-r^2 / (2 w^2)) * (1 - axial_drop * (z / Lz)^2), r the in-plane
                 distance from ``dose_center`` (a Gaussian in-plane peak with a mild axial fall-off).
    Bore:        if ``bore_radius`` > 0, elements whose in-plane centroid lies within that distance of
                 the z-axis are void (modulus x 1e-6, excluded from the outputs): a prismatic bore.
    Output:      (peak 3-D principal stress at element centroids, elastic strain energy), over the
                 solid elements.

    Strains are ordered [xx, yy, zz, yz, xz, xy] (engineering shear). Element stiffness is the same
    for every element at unit modulus, so assembly only scales it by the element modulus.
    """

    def __init__(self, n=10, nz=None, Lz=1.0, nu=0.2, dose_width=0.2, dose_center=(0.5, 0.5),
                 axial_drop=0.25, bore_radius=0.0):
        nz = n if nz is None else nz
        self.n, self.nz, self.nu, self.Lz = n, nz, nu, Lz
        hx = hy = 1.0 / n
        hz = Lz / nz
        self.h = (hx, hy, hz)

        # --- element centroids, element index e = (k * n + j) * n + i  (i: x, j: y, k: z) ----------
        k, j, i = np.meshgrid(np.arange(nz), np.arange(n), np.arange(n), indexing="ij")
        i, j, k = i.ravel(), j.ravel(), k.ravel()
        self.xc = np.column_stack([(i + 0.5) * hx, (j + 0.5) * hy, (k + 0.5) * hz])
        self.ne = n * n * nz

        # --- dose map and (optional) bore -----------------------------------------------------------
        r2 = (self.xc[:, 0] - dose_center[0]) ** 2 + (self.xc[:, 1] - dose_center[1]) ** 2
        self.dose = np.exp(-r2 / (2 * dose_width ** 2)) * (1 - axial_drop * (self.xc[:, 2] / Lz) ** 2)
        self.void = np.hypot(self.xc[:, 0], self.xc[:, 1]) < bore_radius
        self.solid = ~self.void

        # --- isotropic elasticity for unit modulus -----------------------------------------------------
        lam = nu / ((1 + nu) * (1 - 2 * nu))
        mu = 1.0 / (2 * (1 + nu))
        D0 = np.zeros((6, 6))
        D0[:3, :3] = lam
        D0[range(3), range(3)] = lam + 2 * mu
        D0[range(3, 6), range(3, 6)] = mu
        self.D0 = D0
        e0 = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

        # --- element stiffness and eigenstrain load by 2 x 2 x 2 Gauss integration ------------------------
        g = 1 / np.sqrt(3)
        Ke, ge = np.zeros((24, 24)), np.zeros(24)
        weight = hx * hy * hz / 8                                  # Gauss weight (1) x Jacobian
        for xi, eta, zeta in itertools.product([-g, g], repeat=3):
            B = self._strain_displacement(xi, eta, zeta, self.h)
            Ke += B.T @ D0 @ B * weight
            ge += B.T @ D0 @ e0 * weight
        self.Ke0, self.ge0 = Ke, ge
        self.B_centre = self._strain_displacement(0.0, 0.0, 0.0, self.h)
        self._e0 = e0

        # --- connectivity (nodes numbered x fastest, then y, then z; local order as in _NODE_SIGNS) ----------
        ns = n + 1
        node = lambda a, b, c: (c * ns + b) * ns + a
        nodes = np.column_stack([node(i + di, j + dj, k + dk) for di, dj, dk in self._NODE_OFFSETS])
        self.edof = np.empty((self.ne, 24), dtype=int)
        for d in range(3):
            self.edof[:, d::3] = 3 * nodes + d

        # --- boundary conditions: u_x = 0 on x = 0, u_y = 0 on y = 0, u_z = 0 on z = 0 -----------------------
        self.ndof = 3 * ns * ns * (nz + 1)
        c, b, a = np.meshgrid(np.arange(nz + 1), np.arange(ns), np.arange(ns), indexing="ij")
        a, b, c = a.ravel(), b.ravel(), c.ravel()
        node_id = node(a, b, c)
        fixed = np.concatenate([3 * node_id[a == 0], 3 * node_id[b == 0] + 1, 3 * node_id[c == 0] + 2])
        self.free = np.setdiff1d(np.arange(self.ndof), fixed)

        # --- sparse assembly on the free dofs only: the sparsity pattern is fixed, so the index arrays are
        #     built once (rows / columns touching a fixed dof are dropped) -----------------------------------
        new_index = -np.ones(self.ndof, dtype=int)
        new_index[self.free] = np.arange(len(self.free))
        rows = np.repeat(self.edof, 24, axis=1).ravel()
        cols = np.tile(self.edof, (1, 24)).ravel()
        self._keep = (new_index[rows] >= 0) & (new_index[cols] >= 0)
        self._rows, self._cols = new_index[rows][self._keep], new_index[cols][self._keep]
        self.n_free = len(self.free)

    # local node offsets (di, dj, dk) and the matching natural-coordinate signs of a hexahedron
    _NODE_OFFSETS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    _NODE_SIGNS = np.array(_NODE_OFFSETS) * 2.0 - 1.0

    @classmethod
    def _strain_displacement(cls, xi, eta, zeta, h):
        """B-matrix (6 x 24) of a hexahedron at natural coordinates (xi, eta, zeta); element size h."""
        sx, sy, sz = cls._NODE_SIGNS.T
        dN = np.array([0.125 * sx * (1 + eta * sy) * (1 + zeta * sz) * (2 / h[0]),
                       0.125 * sy * (1 + xi * sx) * (1 + zeta * sz) * (2 / h[1]),
                       0.125 * sz * (1 + xi * sx) * (1 + eta * sy) * (2 / h[2])])   # (3, 8): d/dx, d/dy, d/dz
        B = np.zeros((6, 24))
        B[0, 0::3] = dN[0]
        B[1, 1::3] = dN[1]
        B[2, 2::3] = dN[2]
        B[3, 1::3], B[3, 2::3] = dN[2], dN[1]
        B[4, 0::3], B[4, 2::3] = dN[2], dN[0]
        B[5, 0::3], B[5, 1::3] = dN[1], dN[0]
        return B

    def solve(self, E, shrink):
        """Solve one realisation: E is the (n_elements,) modulus [MPa], shrink the shrinkage amplitude.

        Returns (peak_principal_stress, elastic_strain_energy) over the solid elements."""
        E = np.where(self.void, E * 1e-6, E)
        eps_star = -shrink * self.dose

        values = (E[:, None] * self.Ke0.ravel()[None, :]).ravel()[self._keep]
        K = sp.coo_matrix((values, (self._rows, self._cols)), shape=(self.n_free, self.n_free)).tocsc()
        f = np.bincount(self.edof.ravel(), weights=((E * eps_star)[:, None] * self.ge0[None, :]).ravel(),
                        minlength=self.ndof)
        u = np.zeros(self.ndof)
        u[self.free] = spla.spsolve(K, f[self.free])

        # element-centroid stresses  sigma = E * D0 * (B u - eps*)
        mech_strain = u[self.edof] @ self.B_centre.T - eps_star[:, None] * self._e0[None, :]
        sigma = E[:, None] * (mech_strain @ self.D0.T)
        sxx, syy, szz, syz, sxz, sxy = sigma.T
        tensor = np.stack([np.stack([sxx, sxy, sxz], axis=1),
                           np.stack([sxy, syy, syz], axis=1),
                           np.stack([sxz, syz, szz], axis=1)], axis=1)           # (ne, 3, 3)
        sigma_1 = np.linalg.eigvalsh(tensor)[:, -1]                             # largest principal stress
        energy_density = np.sum(sigma * mech_strain, axis=1)
        energy = 0.5 * energy_density[self.solid].sum() * np.prod(self.h)
        return sigma_1[self.solid].max(), energy


# =============================================================================================
# 2. Ageing law and non-stationary covariance
# =============================================================================================
class AgeingParams:
    """Stylised ageing law (not calibrated to reactor data). Times in years.

    ln E(x,t) is Gaussian with mean  mu(t) = ln(E0) - gamma * t.  Its standard deviation sigma(t)
    and length scale ell(t) move from their t = 0 value to their t = T value along a *shape
    function* s(u), u = t / T in [0, 1]:

        sigma(t) = sig0 + (sig1 - sig0) * sigma_shape(u)        (same for ell with ell_shape)

    The baseline law is linear and is the default (``sigma_shape = ell_shape = None``). To explore
    other laws, assign new shape functions (wrapped in ``staticmethod``) to ``sigma_shape`` /
    ``ell_shape`` and restore them to None afterwards; run_experiments3.py does this in its
    ageing-law study.

    Why None instead of ``lambda u: u``: the baseline is evaluated as (d * t) / T, which differs
    from d * (t / T) by one unit in the last place. That is enough to rotate the (near-)degenerate
    eigenvector pairs of the covariance, so the original arithmetic is kept bit for bit.

    Note on ``ell``: it enters the squared-exponential kernel as exp(-(d/ell)^2), so the
    correlation drops to exp(-1) (not exp(-1/2)) at d = ell. Treat it as a length scale.
    """
    E0, gamma = 10_000.0, 0.004          # initial modulus [MPa], mean decay rate [1/yr]
    sig0, sig1 = 0.10, 0.30              # std of ln E at t = 0 and t = T
    ell0, ell1 = 0.80, 0.40              # length scale at t = 0 and t = T (unit square)
    s_rate = 0.5e-3 / 10.0               # shrinkage strain growth per year (5e-5 / yr)
    T = 45.0                             # end of life [yr]

    sigma_shape = None                   # None = baseline linear law (see class docstring)
    ell_shape = None

    @classmethod
    def sigma(cls, t):
        if cls.sigma_shape is None:
            return cls.sig0 + (cls.sig1 - cls.sig0) * t / cls.T
        return cls.sig0 + (cls.sig1 - cls.sig0) * cls.sigma_shape(t / cls.T)

    @classmethod
    def ell(cls, t):
        if cls.ell_shape is None:
            return cls.ell0 + (cls.ell1 - cls.ell0) * t / cls.T
        return cls.ell0 + (cls.ell1 - cls.ell0) * cls.ell_shape(t / cls.T)

    @classmethod
    def mu(cls, t):
        return np.log(cls.E0) - cls.gamma * t

    @classmethod
    def shrink(cls, t):
        return cls.s_rate * t


def covariance(xc, t, kernel="se"):
    """Covariance matrix of ln E at time t, evaluated at element centroids ``xc``.

    kernel = "se"  : squared exponential  s^2 exp(-(d/l)^2)           (smooth; used in the paper)
             "m32" : Matern-3/2           s^2 (1+sqrt3 d/l) exp(-sqrt3 d/l)
             "exp" : exponential          s^2 exp(-d/l)               (rough; needs many modes)

    Convention: the "se" kernel has no factor 2 in the exponent, i.e. exp(-(d/l)^2) and not the
    textbook exp(-d^2 / (2 l^2)).
    """
    d = np.linalg.norm(xc[:, None, :] - xc[None, :, :], axis=2)
    ell, s = AgeingParams.ell(t), AgeingParams.sigma(t)
    if kernel == "exp":
        return s ** 2 * np.exp(-d / ell)
    if kernel == "m32":
        return s ** 2 * (1 + np.sqrt(3) * d / ell) * np.exp(-np.sqrt(3) * d / ell)
    return s ** 2 * np.exp(-(d / ell) ** 2)


def cross_covariance(xa, xb, t):
    """Squared-exponential covariance between two point sets (same convention as ``covariance``)."""
    d = np.linalg.norm(xa[:, None, :] - xb[None, :, :], axis=2)
    return AgeingParams.sigma(t) ** 2 * np.exp(-(d / AgeingParams.ell(t)) ** 2)


def nystrom_field_factor(C_cross, phi, lam):
    """Extend the KL field factor sqrt(lambda) * phi to a new set of points (Nystrom formula).

    The Nystrom eigenfunction on the new points is  phi_new = (1 / lambda) C_cross phi, so the
    field factor is  sqrt(lambda) phi_new = C_cross phi / sqrt(lambda).

    C_cross : (n_new, n_old) covariance between new and old points.
    phi     : (n_old, M) eigenvectors on the old points;  lam : (M,) eigenvalues.
    Returns the (n_new, M) matrix F such that ln E - mu = F @ xi on the new points.
    """
    return C_cross @ phi / np.sqrt(lam)[None, :]


# =============================================================================================
# 3. Evolving KL expansion and the frozen baseline
# =============================================================================================
class EvolvingKL:
    """Time-evolving Karhunen-Loeve expansion with a fixed number of modes M.

        ln E(x, t_k) = mu(t_k) + sum_i sqrt(lambda_i(t_k)) phi_i(x, t_k) xi_i ,   xi ~ N(0, I_M)

    Eigenpairs are recomputed at every assessment time ``times``. Eigenvector signs are fixed by
    continuity (positive inner product with the previous time's mode). The same germs xi are
    used at all times, which is a modelling assumption about temporal dependence.

    Optional Procrustes alignment (``degenerate_tol``): clusters of (near-)degenerate eigenvalues
    are rotated onto the previous time's eigenspace before the sign fix. Only clusters lying
    entirely inside the first M modes are treated. A cluster that straddles the M / M+1
    boundary is not Procrustes-aligned and falls back to sign-only alignment.

    Attributes (dictionaries keyed by the time value)
    -------------------------------------------------
    lam       : first M eigenvalues            phi : (n_elements, M) aligned eigenvectors
    phi_raw   : (n_elements, M) eigenvectors exactly as returned by the eigen-solver (largest
                first, before any alignment) - useful for alignment diagnostics
    captured  : fraction of total variance kept   cov : full covariance matrix at that time
    eigh_full : raw ``np.linalg.eigh(cov)`` output (ascending eigenvalues, all eigenvectors),
                cached so full-rank sampling does not have to repeat the decomposition
    lam_full  : all eigenvalues, largest first

    ``eigh_cache`` (optional dict, time -> eigh output) lets several EvolvingKL objects that use
    the same kernel and times share one eigen-decomposition per time; missing entries are filled in.
    The caller must only share a cache between objects with the same ``kernel``.
    """

    def __init__(self, xc, times, M, kernel="se", degenerate_tol=None, eigh_cache=None):
        self.xc, self.times, self.M = xc, np.asarray(times, dtype=float), M
        self.kernel, self.degenerate_tol = kernel, degenerate_tol
        self.lam, self.phi, self.phi_raw, self.lam_full = {}, {}, {}, {}
        self.captured, self.cov, self.eigh_full = {}, {}, {}
        previous = None
        for t in self.times:
            C = covariance(xc, t, kernel)
            if eigh_cache is not None and t in eigh_cache:
                eigvals, eigvecs = eigh_cache[t]
            else:
                eigvals, eigvecs = np.linalg.eigh(C)
                if eigh_cache is not None:
                    eigh_cache[t] = (eigvals, eigvecs)
            self.eigh_full[t] = (eigvals, eigvecs)               # ascending order, as returned
            order = np.argsort(eigvals)[::-1]                    # largest first
            eigvals, eigvecs = eigvals[order], eigvecs[:, order]
            self.lam_full[t] = eigvals
            modes = eigvecs[:, :M].copy()
            self.phi_raw[t] = modes.copy()
            if previous is not None and degenerate_tol is not None:
                rel_gap = (eigvals[:-1] - eigvals[1:]) / eigvals[:-1]
                assert len(rel_gap) >= M, "need more than M eigenvalues to look for a gap after mode M"
                start = 0
                while start < M:                                  # find clusters of (near-)equal eigenvalues
                    # `stop` is exclusive: the cluster is modes start .. stop-1.
                    stop = start + 1
                    while stop < M + 1 and rel_gap[stop - 1] < degenerate_tol:
                        stop += 1
                    # only rotate when the whole cluster is retained (stop <= M)
                    if 1 < stop - start and stop <= M:
                        U, _, Vt = np.linalg.svd(modes[:, start:stop].T @ previous[:, start:stop])
                        modes[:, start:stop] = modes[:, start:stop] @ (U @ Vt)
                    start = stop
            if previous is not None:                             # sign alignment by continuity
                modes *= np.sign(np.sum(modes * previous, axis=0))[None, :]
            previous = modes
            self.lam[t], self.phi[t] = eigvals[:M], modes
            self.captured[t] = eigvals[:M].sum() / eigvals.sum()
            self.cov[t] = C

    def field(self, xi, t):
        """Young's modulus field E(x, t) [MPa] for the germ vector ``xi`` (length M)."""
        return np.exp(AgeingParams.mu(t) + self.phi[t] @ (np.sqrt(self.lam[t]) * xi))

    def truncate(self, M):
        """A copy that keeps only the first ``M`` modes (M <= self.M), without a new eigen-decomposition.

        Eigenpairs are nested and the sign alignment acts mode by mode, so this equals building
        ``EvolvingKL(..., M)`` from scratch. Not available with Procrustes alignment, because which
        clusters are rotated depends on M.
        """
        if self.degenerate_tol is not None:
            raise NotImplementedError("truncate() is only exact for sign-only alignment")
        if M > self.M:
            raise ValueError(f"cannot grow from {self.M} to {M} modes")
        new = object.__new__(EvolvingKL)
        new.xc, new.times, new.M = self.xc, self.times, M
        new.kernel, new.degenerate_tol = self.kernel, None
        new.cov, new.eigh_full, new.lam_full = self.cov, self.eigh_full, self.lam_full
        new.lam = {t: v[:M] for t, v in self.lam.items()}
        new.phi = {t: v[:, :M] for t, v in self.phi.items()}
        new.phi_raw = {t: v[:, :M] for t, v in self.phi_raw.items()}
        new.captured = {t: self.lam_full[t][:M].sum() / self.lam_full[t].sum() for t in self.lam}
        return new


class FrozenKL:
    """Baseline: the KL basis computed at time ``t0`` is used at all times.

    Two diagnostics are provided, and they are deliberately not symmetric:

    * ``cov_error_best_frozen`` - error of the *best possible* rank-M covariance inside the
      frozen subspace (orthogonal projection of C(t) onto it), so it is a lower bound for any
      frozen-basis approach.
    * ``cov_error_evolving``    - truncation error of the rank-M evolving KL at time t.

    The simpler practice (rescaling amplitudes by sigma(t)/sigma(t0)) is used in the
    experiment scripts when comparing quantities of interest.
    """

    def __init__(self, evolving_kl, t0):
        self.ekl, self.t0 = evolving_kl, t0

    def cov_error_best_frozen(self, t):
        """Relative Frobenius error of the best rank-M covariance in the frozen subspace."""
        P = self.ekl.phi[self.t0]
        C = self.ekl.cov[t]
        C_projected = P @ (P.T @ C @ P) @ P.T
        return np.linalg.norm(C - C_projected) / np.linalg.norm(C)

    cov_error = cov_error_best_frozen            # old name, kept so existing code still works

    def cov_error_evolving(self, t):
        """Relative Frobenius error of the rank-M evolving KL covariance at time t."""
        lam, P = self.ekl.lam[t], self.ekl.phi[t]
        C = self.ekl.cov[t]
        return np.linalg.norm(C - (P * lam) @ P.T) / np.linalg.norm(C)


# =============================================================================================
# 4. Sparse polynomial chaos expansion
# =============================================================================================
def multi_indices(M, p, q=1.0):
    """All multi-indices alpha in N^M with (sum alpha_i^q)^(1/q) <= p (hyperbolic truncation).

    q = 1 gives the usual total-degree set; q < 1 favours low-order interactions.

    The recursion enumerates every total-degree-p index and filters at the leaves, so it is only
    meant for moderate sizes (M = 10, p <= 4 takes a moment; p = 6 gets slow and large).
    """
    if p > 6:
        warnings.warn(f"multi_indices with p={p} enumerates a very large set; expect it to be slow", stacklevel=2)
    indices = []

    def recurse(position, remaining_degree, current):
        if position == M:
            alpha = np.array(current)
            if np.sum(alpha.astype(float) ** q) ** (1 / q) <= p + 1e-12:
                indices.append(alpha)
            return
        for k in range(remaining_degree + 1):
            recurse(position + 1, remaining_degree - k, current + [k])

    recurse(0, p, [])
    return np.array(indices)


def design(X, alphas):
    """Design matrix Psi[n, j] = prod_i  He_{alpha_ji}(x_ni) / sqrt(alpha_ji!)  (orthonormal Hermite)."""
    N, M = X.shape
    max_degree = alphas.max()
    norm_const = np.exp(0.5 * gammaln(np.arange(max_degree + 1) + 1))   # sqrt(d!) for d = 0..max_degree
    one_d = np.empty((M, max_degree + 1, N))                # one_d[i, d, n] = P_d(x_ni)
    for d in range(max_degree + 1):
        one_d[:, d, :] = (eval_hermitenorm(d, X) / norm_const[d]).T
    # Multiply the per-germ factors dimension by dimension; a germ with alpha_i = 0 contributes P_0 = 1,
    # so this is the same product the term-by-term loop gave, without the Python loop over terms.
    Psi = np.ones((N, len(alphas)))
    for i in range(M):
        Psi *= one_d[i][alphas[:, i]].T
    return Psi


def _ols_with_loo(Psi, y):
    """Ordinary least squares plus the leave-one-out error computed from the hat matrix."""
    Q, R = np.linalg.qr(Psi)
    try:
        coef = np.linalg.solve(R, Q.T @ y)
    except np.linalg.LinAlgError:                    # rank-deficient design: minimum-norm solution
        coef = np.linalg.lstsq(Psi, y, rcond=None)[0]
    leverage = np.sum(Q ** 2, axis=1)
    residual = y - Psi @ coef
    loo_error = np.mean((residual / (1 - np.minimum(leverage, 0.999))) ** 2)
    return coef, loo_error


class SparsePCE:
    """Sparse polynomial chaos expansion in standard-normal germs (orthonormal Hermite basis).

    Parameters
    ----------
    M      : number of germs.
    p, q   : maximum degree and hyperbolic-truncation exponent of the candidate basis.
    sparse : True = hybrid LARS with leave-one-out selection (default);
             False = ordinary least squares on the full candidate basis.

    Usage
    -----
    >>> model = SparsePCE(M=10, p=4, q=0.75).fit(X_train, y_train)
    >>> y_hat = model.predict(X_test)
    >>> mean, variance = model.moments()
    >>> first_order, total = model.sobol()
    """

    def __init__(self, M, p=4, q=0.75, sparse=True):
        self.M, self.p, self.q, self.sparse = M, p, q, sparse
        self.alphas = multi_indices(M, p, q)

    def fit(self, X, y):
        Psi = design(X, self.alphas)
        N = len(y)
        if not self.sparse:                                 # full OLS PCE
            self.active = np.arange(len(self.alphas))
            self.coef, _ = _ols_with_loo(Psi, y)
            return self

        # 1) LARS ranks the non-constant candidate terms (the constant is always kept)
        y_centred = y - y.mean()
        candidates = np.arange(1, len(self.alphas))
        _, entry_order, _ = lars_path(Psi[:, candidates], y_centred, method="lar",
                                      max_iter=min(N // 2, 150))
        # 2) refit by OLS for growing active sets and keep the one with the smallest LOO error
        best_loo, best_cols, best_coef = np.inf, None, None
        for k in range(1, len(entry_order) + 1):
            cols = np.r_[0, candidates[entry_order[:k]]]
            if len(cols) >= N:                              # leverage would reach 1: LOO is meaningless
                break
            coef, loo = _ols_with_loo(Psi[:, cols], y)
            if loo < best_loo:
                best_loo, best_cols, best_coef = loo, cols, coef
        if best_cols is None:                               # tiny N: LARS gave nothing usable -> constant only
            best_cols = np.array([0])
            best_coef, best_loo = _ols_with_loo(Psi[:, best_cols], y)
        self.loo, self.active, self.coef = best_loo, best_cols, best_coef
        return self

    def predict(self, X):
        """Evaluate the surrogate at germ samples X of shape (n, M)."""
        return design(X, self.alphas[self.active]) @ self.coef

    # ---- post-processing straight from the coefficients (orthonormal basis) ---------------
    def moments(self):
        """(mean, variance) of the surrogate output."""
        a = self.alphas[self.active]
        non_constant = a.sum(axis=1) > 0
        return self.coef[~non_constant].sum(), np.sum(self.coef[non_constant] ** 2)

    def sobol(self):
        """First-order and total Sobol' indices with respect to each germ (arrays of length M)."""
        a = self.alphas[self.active]
        _, variance = self.moments()
        first, total = np.zeros(self.M), np.zeros(self.M)
        for c, alpha in zip(self.coef, a):
            if alpha.sum() == 0:
                continue
            support = np.nonzero(alpha)[0]
            total[support] += c ** 2
            if len(support) == 1:
                first[support[0]] += c ** 2
        return first / variance, total / variance

    def sobol_group(self, group):
        """First-order (closed) and total Sobol' index of a *group* of germs (0-based indices).

        Useful for (nearly) degenerate eigenspaces, where individual-mode indices are not invariant
        to rotations inside the eigenspace but the group index is.
        """
        group = set(int(g) for g in group)
        a = self.alphas[self.active]
        _, variance = self.moments()
        first = total = 0.0
        for c, alpha in zip(self.coef, a):
            if alpha.sum() == 0:
                continue
            support = set(np.nonzero(alpha)[0].tolist())
            if support & group:
                total += c ** 2
            if support <= group:
                first += c ** 2
        return first / variance, total / variance


def rel_err(y, y_hat):
    """Relative generalisation error  sum (y - y_hat)^2 / sum (y - mean(y))^2."""
    return np.sum((y - y_hat) ** 2) / np.sum((y - y.mean()) ** 2)


# =============================================================================================
# Smoke test:  python evolving_kl_pce.py
# =============================================================================================
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    M, t = 6, 30
    fe = BrickFE(n=16)
    kl = EvolvingKL(fe.xc, [0, 15, 30, 45], M)
    print(f"variance captured by {M} modes at t={t} yr: {kl.captured[t]:.3f}")

    def qoi(x):
        return fe.solve(kl.field(x, t), AgeingParams.shrink(t))[0]

    X_train, X_test = rng.standard_normal((150, M)), rng.standard_normal((200, M))
    y_train = np.array([qoi(x) for x in X_train])
    y_test = np.array([qoi(x) for x in X_test])
    model = SparsePCE(M, p=3, q=0.75).fit(X_train, np.log(y_train))
    error = rel_err(y_test, np.exp(model.predict(X_test)))
    print(f"sparse PCE: {len(model.active)} active terms, relative test error {error:.2e}")
    # loose bound (typical error is ~1e-3) so a different BLAS/LAPACK build does not trip it
    assert error < 0.1, "smoke test failed: surrogate error unexpectedly large"
    print("OK")
