"""Higher-Order (2, 3) Trefoil Torus Knot vs. (1, 1) Hopfion in a Photonic Time Crystal Slab.

Extends the 3D staggered Yee FDTD solver (``hopfion_fdtd.py``, ``ptc_slab_experiment.py``)
and generalized Bateman-Ranada radiation-gauge potentials (``hopfion_potentials.py``)
to compare the canonical (1, 1) electromagnetic hopfion against the (2, 3) trefoil
torus knot inside:
  (a) Free-space vacuum (pre-Mur conservation baseline for the (2, 3) trefoil),
  (b) Uniform full-volume Photonic Time Crystal (``ptc_full``),
  (c) Finite-thickness PTC slabs (``ptc_slab``) of half-widths
      ``z_slab in {1.0, 2.0, 3.5} L_0``, highlighting the resonant Fabry-Perot
      slab at ``z_slab = 2.0 L_0``.

Tracks:
  1. Shell-by-shell radial k-spectrum ``E_B(k, t) = E_{B,+}(k, t) + E_{B,-}(k, t)``
     across the primary Floquet k-gap ``[2.125, 2.675] L_0^-1``.
  2. Inverted topological-ratio shift ``<H_m/U>`` (rising from ``0.200 -> 0.417``
     for (2, 3) vs. falling from ``0.500 -> 0.417`` for (1, 1) in ``ptc_full``)
     and opposite-helicity mixing ``chi_-(t)`` induced by slab reflections.
  3. 3D magnetic field-line linking (``Lk = +6`` for (2, 3) vs. ``+1`` for (1, 1)),
     reconnection rate ``R_EB = -2 * int(E . B dV)``, negative-helicity density
     ``f_neg``, and topological fission / lobe fragmentation diagnostics.

Units & Conventions
-------------------
- Natural Heaviside-Lorentz units: ``c = eps_0 = mu_0 = 1``, knot scale ``L_0 = 1``.
- Radiation / temporal gauge: ``Phi = 0``, ``dA/dt = -E``, ``B = curl(A)``.
- Conservative Maxwell flux form for lossless non-magnetic space-time media:
      dB/dt = -curl(E),    dD/dt = curl(B),    E = D / eps(z, t),
  with ``eps(z, t) = eps_b * (1 + m * cos(2 * omega_p * t))`` for ``|z| <= z_slab``
  and ``1`` for ``|z| > z_slab`` (``eps_b = 4.0, m = 0.45, omega_p = 1.25``;
  primary k-gap ``[2.125, 2.675]``, ``k_peak = 2.400``, ``gamma_max = 0.15139``).
- Provenance: Ranada (1989); Kedia et al., PRL 111, 150404 (2013); Arrayas,
  Bouwmeester & Trueba, Phys. Rep. 667 (2017); Yee (1966); Mur (1981);
  Lustig et al., Optica 5, 1390 (2018); Lyubarov et al., Science 377, 425 (2022).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy.ndimage import label as ndimage_label
import sympy as sp

try:
    from . import hopfion_fdtd as hf
    from . import hopfion_potentials as hp
    from . import ptc_slab_experiment as pse
except ImportError:
    import hopfion_fdtd as hf
    import hopfion_potentials as hp
    import ptc_slab_experiment as pse


# =============================================================================
# 1. Mandatory SymPy Symbolic Verification Suite
# =============================================================================


def verify_symbolic_torus_knot_ptc() -> dict[str, bool]:
    """Verify (p,q) torus-knot radiation gauge, S^3 invariants, spectral shift & Yee gauge."""
    checks = hp.verify_symbolic_torus_knots(pairs=((1, 1), (2, 3), (2, 5)), chirality=1)

    u_s = sp.symbols("u_s", real=True)
    s3_ok = True
    for pv, qv, u_rat, h_rat in [
        (1, 1, sp.Integer(2), sp.Integer(1)),
        (2, 3, sp.Integer(6), sp.Rational(6, 5)),
        (2, 5, sp.Rational(20, 3), sp.Rational(20, 21)),
    ]:
        # Substitute u = sin(chi), du = cos(chi) dchi: int_0^1 (1 - u^2)^(p-1) u^(2q-1) du
        beta_int = sp.integrate((1 - u_s**2) ** (pv - 1) * (u_s ** (2 * qv - 1)), (u_s, 0, 1))
        u_expr = sp.Rational(1, 2) * (pv * qv) ** 2 * 2 * (4 * sp.pi**2) * beta_int
        h_expr = u_expr / (pv + qv)
        if sp.simplify(u_expr / sp.pi**2 - u_rat) != 0 or sp.simplify(h_expr / sp.pi**2 - h_rat) != 0:
            s3_ok = False
    checks["s3_exact_energy_and_helicity_invariants"] = s3_ok

    g, Ug, Uh, kg, kh = sp.symbols("g Ug Uh kg kh", positive=True)
    R_g = (g * Ug / kg + Uh / kh) / (g * Ug + Uh)
    dR_dg = sp.factor(sp.diff(R_g, g))
    expected_dR = Ug * Uh * (kh - kg) / (kg * kh * (g * Ug + Uh) ** 2)
    checks["inverted_spectral_selection_shift_identity"] = (
        sp.simplify(dR_dg - expected_dR) == 0 and sp.simplify(sp.limit(R_g, g, sp.oo) - 1 / kg) == 0
    )

    chi_m = sp.symbols("chi_m", real=True)
    ratio_mix = ((1 - chi_m) - chi_m) / (kg * ((1 - chi_m) + chi_m))
    checks["opposite_helicity_mixing_dilution_law"] = (
        sp.simplify(ratio_mix - (1 - 2 * chi_m) / kg) == 0 and sp.simplify(sp.diff(ratio_mix, chi_m) + 2 / kg) == 0
    )

    h, dt = sp.symbols("h dt", positive=True)
    Ax_e = sp.symbols("Ax00 Ax10 Ax01 Ax11")
    Ay_e = sp.symbols("Ay00 Ay10 Ay01 Ay11")
    Az_e = sp.symbols("Az00 Az10 Az01 Az11")
    Bx0 = ((Az_e[2] - Az_e[0]) - (Ay_e[2] - Ay_e[0])) / h
    Bx1 = ((Az_e[3] - Az_e[1]) - (Ay_e[3] - Ay_e[1])) / h
    By0 = ((Ax_e[2] - Ax_e[0]) - (Az_e[1] - Az_e[0])) / h
    By1 = ((Ax_e[3] - Ax_e[1]) - (Az_e[3] - Az_e[2])) / h
    Bz0 = ((Ay_e[1] - Ay_e[0]) - (Ax_e[1] - Ax_e[0])) / h
    Bz1 = ((Ay_e[3] - Ay_e[2]) - (Ax_e[3] - Ax_e[2])) / h
    div_curl_A = sp.simplify(((Bx1 - Bx0) + (By1 - By0) + (Bz1 - Bz0)) / h)
    Dz0, Dz1, Dy0, Dy1 = sp.symbols("Dz0 Dz1 Dy0 Dy1")
    ez0, ez1, ey0, ey1 = sp.symbols("ez0 ez1 ey0 ey1", positive=True)
    Ez0, Ez1, Ey0, Ey1 = Dz0 / ez0, Dz1 / ez1, Dy0 / ey0, Dy1 / ey1
    cEx0 = ((Ez1 - Ez0) - (Ey1 - Ey0)) / h
    Bx_step = Bx0 - dt * cEx0
    Bx_from_A = (((Az_e[2] - dt * Ez1) - (Az_e[0] - dt * Ez0)) - ((Ay_e[2] - dt * Ey1) - (Ay_e[0] - dt * Ey0))) / h
    checks["discrete_yee_divB_zero_and_gauge_for_arbitrary_A"] = (
        div_curl_A == 0 and sp.simplify(Bx_step - Bx_from_A) == 0
    )

    for name, ok in checks.items():
        if not ok:
            raise AssertionError(f"Symbolic torus-knot PTC check failed: {name}")
    return checks

# =============================================================================
# 2. Pure Physics Kernels: Torus-Knot Yee Init, Radial k-Shells & Field Lines
# =============================================================================


def _eval_torus_knot_on_edges(
    grid_cfg: hf.YeeGridConfig,
    t_eval: float,
    field_key: str,
    p: int,
    q: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact (p, q) torus-knot vector component (A or E) on Yee edges."""
    need_pot = field_key in ("A", "C")
    nodes, centers = hf._yee_coordinates(grid_cfg)
    Xc, Yn, Zn = np.meshgrid(centers, nodes, nodes, indexing="ij")
    fx = hp.evaluate_torus_knot_fields(Xc, Yn, Zn, t=t_eval, p=p, q=q, chirality=grid_cfg.chirality, need_potentials=need_pot)[field_key][0]
    Xn, Yc, Zn2 = np.meshgrid(nodes, centers, nodes, indexing="ij")
    fy = hp.evaluate_torus_knot_fields(Xn, Yc, Zn2, t=t_eval, p=p, q=q, chirality=grid_cfg.chirality, need_potentials=need_pot)[field_key][1]
    Xn2, Yn2, Zc = np.meshgrid(nodes, nodes, centers, indexing="ij")
    fz = hp.evaluate_torus_knot_fields(Xn2, Yn2, Zc, t=t_eval, p=p, q=q, chirality=grid_cfg.chirality, need_potentials=need_pot)[field_key][2]
    return fx, fy, fz


def initialize_torus_knot_yee(
    grid_cfg: hf.YeeGridConfig,
    med_cfg: hf.MediumConfig,
    p: int = 2,
    q: int = 3,
) -> dict[str, Any]:
    """Initialize staggered Yee (A^{-1/2}, B^{-1/2}=curl_h A, E^0, D^0, E^{-1}) for (p, q)."""
    h, dt = grid_cfg.dx, grid_cfg.dt
    eps0 = med_cfg.eps_scalar(0.0)
    v0 = 1.0 / float(np.sqrt(eps0))

    Ax, Ay, Az = _eval_torus_knot_on_edges(grid_cfg, -0.5 * v0 * dt, "A", p, q)
    Bx, By, Bz = hf.yee_curl_e(Ax, Ay, Az, h)

    Ex0, Ey0, Ez0 = _eval_torus_knot_on_edges(grid_cfg, 0.0, "E", p, q)
    Ex, Ey, Ez = v0 * Ex0, v0 * Ey0, v0 * Ez0
    Ex_m1, Ey_m1, Ez_m1 = _eval_torus_knot_on_edges(grid_cfg, -v0 * dt, "E", p, q)
    Ex_nm1, Ey_nm1, Ez_nm1 = v0 * Ex_m1, v0 * Ey_m1, v0 * Ez_m1

    slab_masks = hf._slab_edge_masks(grid_cfg, med_cfg)
    if slab_masks is None:
        Dx, Dy, Dz = eps0 * Ex, eps0 * Ey, eps0 * Ez
    else:
        mx, my, mz = slab_masks
        Dx = (1.0 + mx * (eps0 - 1.0)) * Ex
        Dy = (1.0 + my * (eps0 - 1.0)) * Ey
        Dz = (1.0 + mz * (eps0 - 1.0)) * Ez

    return {
        "Ax": Ax, "Ay": Ay, "Az": Az, "Bx": Bx, "By": By, "Bz": Bz,
        "Ex": Ex, "Ey": Ey, "Ez": Ez, "Dx": Dx, "Dy": Dy, "Dz": Dz,
        "Ex_nm1": Ex_nm1, "Ey_nm1": Ey_nm1, "Ez_nm1": Ez_nm1,
    }


def _build_k_cache(n: int, dx: float) -> dict[str, Any]:
    """Precompute static 3D rFFT wavevector unit vectors and Hermitian weights."""
    k1d = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    kr1d = 2.0 * np.pi * np.fft.rfftfreq(n, d=dx)
    Kx, Ky, Kz = np.meshgrid(k1d, k1d, kr1d, indexing="ij")
    K2 = Kx**2 + Ky**2 + Kz**2
    Kmag = np.sqrt(K2)
    nz = Kmag > 0.0
    w_rfft = np.full(Kmag.shape, 2.0, dtype=np.float64)
    w_rfft[:, :, 0] = 1.0
    if n % 2 == 0:
        w_rfft[:, :, -1] = 1.0
    inv_K = np.zeros_like(Kmag)
    inv_K[nz] = 1.0 / Kmag[nz]
    return {
        "n": n, "dx": dx, "nz": nz, "K2": K2, "Kmag": Kmag, "km_nz": Kmag[nz],
        "kz2_over_k2": (Kz[nz] ** 2) / K2[nz],
        "w_nz": (0.5 * (dx**3) / float(n**3)) * w_rfft[nz],
        "kh_x": Kx * inv_K, "kh_y": Ky * inv_K, "kh_z": Kz * inv_K,
    }


def compute_radial_k_shell_spectrum(
    Bx_c: np.ndarray,
    By_c: np.ndarray,
    Bz_c: np.ndarray,
    dx: float,
    k_max: float = 12.0,
    n_bins: int = 48,
    k_gap: tuple[float, float] = (2.125, 2.675),
    k_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Exact 3D rFFT helical curl-eigenmode decomposition into radial k-shells."""
    n = Bx_c.shape[0]
    kc = k_cache if (k_cache is not None and k_cache["n"] == n) else _build_k_cache(n, dx)
    nz, km_nz, w_nz = kc["nz"], kc["km_nz"], kc["w_nz"]
    kh_x, kh_y, kh_z = kc["kh_x"], kc["kh_y"], kc["kh_z"]

    Bhat_x, Bhat_y, Bhat_z = np.fft.rfftn(Bx_c), np.fft.rfftn(By_c), np.fft.rfftn(Bz_c)
    kdotB = kh_x * Bhat_x + kh_y * Bhat_y + kh_z * Bhat_z
    Bpx, Bpy, Bpz = Bhat_x - kdotB * kh_x, Bhat_y - kdotB * kh_y, Bhat_z - kdotB * kh_z
    cx, cy, cz = kh_y * Bpz - kh_z * Bpy, kh_z * Bpx - kh_x * Bpz, kh_x * Bpy - kh_y * Bpx

    mag_p2 = (
        np.abs(0.5 * (Bpx + 1.0j * cx)) ** 2
        + np.abs(0.5 * (Bpy + 1.0j * cy)) ** 2
        + np.abs(0.5 * (Bpz + 1.0j * cz)) ** 2
    )
    mag_m2 = (
        np.abs(0.5 * (Bpx - 1.0j * cx)) ** 2
        + np.abs(0.5 * (Bpy - 1.0j * cy)) ** 2
        + np.abs(0.5 * (Bpz - 1.0j * cz)) ** 2
    )
    mag_tot2 = np.abs(Bpx) ** 2 + np.abs(Bpy) ** 2 + np.abs(Bpz) ** 2
    parseval_err = float(
        np.max(np.abs((mag_p2[nz] + mag_m2[nz]) - mag_tot2[nz])) / max(float(np.max(mag_tot2[nz])), 1e-30)
    )

    wp, wm, wt = w_nz * mag_p2[nz], w_nz * mag_m2[nz], w_nz * mag_tot2[nz]
    U_plus, U_minus = float(np.sum(wp)), float(np.sum(wm))
    U_tot = max(U_plus + U_minus, 1e-30)

    edges = np.linspace(0.0, k_max, n_bins + 1)
    k_centers = 0.5 * (edges[:-1] + edges[1:])
    E_tot_shell, _ = np.histogram(km_nz, bins=edges, weights=wt)
    E_plus_shell, _ = np.histogram(km_nz, bins=edges, weights=wp)
    E_minus_shell, _ = np.histogram(km_nz, bins=edges, weights=wm)
    overflow = float(np.sum(wt[km_nz >= k_max]))
    shell_sum_err = abs((float(np.sum(E_tot_shell)) + overflow) - float(np.sum(wt))) / U_tot

    k_lo, k_hi = k_gap
    return {
        "k_edges": edges, "k_centers": k_centers,
        "E_tot_shell": E_tot_shell, "E_plus_shell": E_plus_shell, "E_minus_shell": E_minus_shell,
        "chi_minus": U_minus / U_tot, "k_mean": float(np.sum(wt * km_nz) / U_tot),
        "kz_share": float(np.sum(wt * kc["kz2_over_k2"]) / U_tot),
        "f_lo": float(np.sum(wt[km_nz < k_lo])) / U_tot,
        "f_gap": float(np.sum(wt[(km_nz >= k_lo) & (km_nz <= k_hi)])) / U_tot,
        "f_hi": float(np.sum(wt[km_nz > k_hi])) / U_tot,
        "parseval_err": parseval_err, "shell_sum_err": shell_sum_err,
    }



def _interp_b_trilinear(
    pt: np.ndarray,
    Bx_c: np.ndarray,
    By_c: np.ndarray,
    Bz_c: np.ndarray,
    c0: float,
    inv_dx: float,
    n: int,
) -> np.ndarray | None:
    """Fast trilinear interpolation of cell-centered B on cubic grid [c0, c0+(n-1)*dx]^3."""
    fx, fy, fz = (pt[0] - c0) * inv_dx, (pt[1] - c0) * inv_dx, (pt[2] - c0) * inv_dx
    if fx < 0.0 or fy < 0.0 or fz < 0.0 or fx >= n - 1.0 or fy >= n - 1.0 or fz >= n - 1.0:
        return None
    ix, iy, iz = int(fx), int(fy), int(fz)
    tx, ty, tz = fx - ix, fy - iy, fz - iz
    wx0, wx1, wy0, wy1, wz0, wz1 = 1.0 - tx, tx, 1.0 - ty, ty, 1.0 - tz, tz

    def _tri(F: np.ndarray) -> float:
        c00 = F[ix, iy, iz] * wx0 + F[ix + 1, iy, iz] * wx1
        c10 = F[ix, iy + 1, iz] * wx0 + F[ix + 1, iy + 1, iz] * wx1
        c01 = F[ix, iy, iz + 1] * wx0 + F[ix + 1, iy, iz + 1] * wx1
        c11 = F[ix, iy + 1, iz + 1] * wx0 + F[ix + 1, iy + 1, iz + 1] * wx1
        return float((c00 * wy0 + c10 * wy1) * wz0 + (c01 * wy0 + c11 * wy1) * wz1)

    return np.array([_tri(Bx_c), _tri(By_c), _tri(Bz_c)], dtype=np.float64)


def trace_grid_field_line(
    Bx_c: np.ndarray,
    By_c: np.ndarray,
    Bz_c: np.ndarray,
    centers: np.ndarray,
    seed: np.ndarray,
    s_max: float = 34.0,
    ds: float = 0.04,
    close_tol: float = 0.35,
) -> dict[str, Any]:
    """Trace a normalized 3D B-field line dr/ds = B/|B| via RK4 on cell-centered Yee grid."""
    n = Bx_c.shape[0]
    c0 = float(centers[0])
    inv_dx = 1.0 / float(centers[1] - centers[0])
    n_steps = int(s_max / ds)
    pts = [np.asarray(seed, dtype=np.float64).copy()]
    r = pts[0].copy()
    closed = escaped = False
    min_ret = np.inf
    min_close_idx = max(25, int(1.5 / ds))

    def _unit_b(p_cur: np.ndarray) -> np.ndarray | None:
        bv = _interp_b_trilinear(p_cur, Bx_c, By_c, Bz_c, c0, inv_dx, n)
        if bv is None:
            return None
        nb = float(np.linalg.norm(bv))
        return None if nb < 1e-12 else (bv / nb)

    for step in range(1, n_steps + 1):
        k1 = _unit_b(r)
        if k1 is None:
            escaped = True
            break
        k2 = _unit_b(r + 0.5 * ds * k1)
        if k2 is None:
            escaped = True
            break
        k3 = _unit_b(r + 0.5 * ds * k2)
        if k3 is None:
            escaped = True
            break
        k4 = _unit_b(r + ds * k3)
        if k4 is None:
            escaped = True
            break
        r = r + (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        pts.append(r.copy())
        if step >= min_close_idx:
            dist = float(np.linalg.norm(r - pts[0]))
            if dist < min_ret:
                min_ret = dist
            if dist < close_tol:
                closed = True
                break

    return {
        "pts": np.asarray(pts, dtype=np.float64),
        "closed": closed,
        "escaped": escaped,
        "min_return_dist": float(min_ret) if np.isfinite(min_ret) else float(np.linalg.norm(r - pts[0])),
        "length": float((len(pts) - 1) * ds),
    }


def compute_topological_fission_metrics(
    Bx_c: np.ndarray,
    By_c: np.ndarray,
    Bz_c: np.ndarray,
    hm_dens: np.ndarray,
    centers: np.ndarray,
    p: int,
    q: int,
    chirality: int = 1,
) -> dict[str, Any]:
    """Quantify core-torus field-line closure, Gauss linking, and helicity lobe fission."""
    c0_ana = hp.torus_knot_core_curve(p, q, n_pts=400, branch=0, chirality=chirality)
    c1_ana = hp.torus_knot_core_curve(p, q, n_pts=400, branch=1, chirality=chirality)
    idx0 = int(np.argmin(np.sum(c0_ana**2, axis=1)))
    idx1 = int(np.argmin(np.sum(c1_ana**2, axis=1)))
    tr0 = trace_grid_field_line(Bx_c, By_c, Bz_c, centers, c0_ana[idx0], s_max=34.0, ds=0.04, close_tol=0.35)
    tr1 = trace_grid_field_line(Bx_c, By_c, Bz_c, centers, c1_ana[idx1], s_max=34.0, ds=0.04, close_tol=0.35)

    probe_idx = np.linspace(0, 399, 6, endpoint=False, dtype=int)
    probe_tr = [
        trace_grid_field_line(Bx_c, By_c, Bz_c, centers, c0_ana[i], s_max=30.0, ds=0.05, close_tol=0.35)
        for i in probe_idx
        if float(np.max(np.abs(c0_ana[i]))) < float(centers[-2])
    ]
    all_tr = [tr0, tr1] + probe_tr
    p0, p1 = tr0["pts"], tr1["pts"]
    s0 = p0[:: max(1, len(p0) // 250)]
    s1 = p1[:: max(1, len(p1) // 250)]
    lk_grid = hp.gauss_linking_number(s0, s1) if (len(s0) >= 10 and len(s1) >= 10) else np.nan

    f_neg_hm = float(np.sum(np.abs(hm_dens[hm_dens < 0.0]))) / max(float(np.sum(np.abs(hm_dens))), 1e-30)
    j_mid = hm_dens.shape[1] // 2
    hm_xz = 0.5 * (hm_dens[:, j_mid - 1, :] + hm_dens[:, j_mid, :])
    peak_hm = max(float(np.max(np.abs(hm_xz))), 1e-30)
    _, n_pos = ndimage_label(hm_xz > 0.20 * peak_hm)
    _, n_neg = ndimage_label(hm_xz < -0.20 * peak_hm)

    return {
        "closed_frac": float(np.mean([1.0 if t["closed"] else 0.0 for t in all_tr])),
        "escaped_frac": float(np.mean([1.0 if t["escaped"] else 0.0 for t in all_tr])),
        "mean_return_dist": float(np.mean([t["min_return_dist"] for t in all_tr])),
        "gauss_lk_grid": float(lk_grid),
        "f_neg_hm": f_neg_hm,
        "n_pos_lobes": int(n_pos),
        "n_neg_lobes": int(n_neg),
        "n_total_lobes": int(n_pos + n_neg),
        "core_trace_0": p0,
        "core_trace_1": p1,
    }



# =============================================================================
# 3. Instrumented 3D Yee FDTD Runner & Experimental Matrix
# =============================================================================


def _assemble_torus_knot_result(
    p: int, q: int, grid_cfg: hf.YeeGridConfig, med_cfg: hf.MediumConfig,
    times: np.ndarray, U_arr: np.ndarray, U_E_arr: np.ndarray, U_B_arr: np.ndarray,
    H_m_arr: np.ndarray, ratio_arr: np.ndarray,
    diag_steps: list[int], f_core_s: list[float], f_slab_s: list[float],
    f_neg_s: list[float], reconn_s: list[float], P_Mz_s: list[float],
    fft_steps: list[int], fft_times: list[float], k_centers_ref: np.ndarray,
    shell_tot_list: list[np.ndarray], shell_p_list: list[np.ndarray], shell_m_list: list[np.ndarray],
    chi_s: list[float], km_s: list[float], f_lo_s: list[float], f_gap_s: list[float], f_hi_s: list[float],
    divB_max_arr: np.ndarray, divB_drift_arr: np.ndarray, curlA_err_arr: np.ndarray,
    max_parseval_err: float, max_shell_err: float,
    n_late: int, late_start: int, centers: np.ndarray,
    hm_xz_init: np.ndarray, hm_xz_end: np.ndarray,
    topo_init: dict[str, Any], topo_end: dict[str, Any],
) -> dict[str, Any]:
    """Assemble full time-series and cycle-averaged summary dictionary for a (p, q) FDTD run."""
    late_sl = slice(late_start, len(times))
    d_idx = np.asarray(diag_steps, dtype=int)
    d_late = d_idx >= late_start
    fft_late = np.asarray(fft_steps, dtype=int) >= late_start
    chi_arr, km_arr = np.asarray(chi_s), np.asarray(km_s)
    f_lo_arr, f_gap_arr, f_hi_arr = np.asarray(f_lo_s), np.asarray(f_gap_s), np.asarray(f_hi_s)
    f_core_arr, f_slab_arr, f_neg_arr = np.asarray(f_core_s), np.asarray(f_slab_s), np.asarray(f_neg_s)
    reconn_arr, P_Mz_arr = np.asarray(reconn_s), np.asarray(P_Mz_s)
    shell_tot, shell_p, shell_m = np.asarray(shell_tot_list), np.asarray(shell_p_list), np.asarray(shell_m_list)
    curlA_rel_max = float(np.max(curlA_err_arr) / max(float(np.sqrt(np.max(U_arr))), 1.0))

    return {
        "p": p, "q": q, "medium": med_cfg, "grid": grid_cfg, "t": times, "diag_t": times[d_idx],
        "U": U_arr, "U_E": U_E_arr, "U_B": U_B_arr, "H_m": H_m_arr, "ratio": ratio_arr,
        "f_core": f_core_arr, "f_slab": f_slab_arr, "f_neg": f_neg_arr,
        "reconn_rate": reconn_arr, "P_Mz": P_Mz_arr,
        "fft_t": np.asarray(fft_times), "k_centers": k_centers_ref,
        "shell_tot": shell_tot, "shell_plus": shell_p, "shell_minus": shell_m,
        "shell_tot_late": np.mean(shell_tot[fft_late], axis=0),
        "shell_plus_late": np.mean(shell_p[fft_late], axis=0),
        "shell_minus_late": np.mean(shell_m[fft_late], axis=0),
        "chi_minus": chi_arr, "k_mean": km_arr, "f_lo": f_lo_arr, "f_gap": f_gap_arr, "f_hi": f_hi_arr,
        "max_parseval_err": max_parseval_err, "max_shell_err": max_shell_err,
        "max_divB": float(np.max(divB_max_arr)), "max_divB_drift": float(np.max(divB_drift_arr)),
        "max_curlA_rel": curlA_rel_max, "n_late": n_late, "centers": centers,
        "hm_xz_init": hm_xz_init, "hm_xz_end": hm_xz_end,
        "topo_init": topo_init, "topo_end": topo_end,
        "summary": {
            "label": f"({p},{q}) {med_cfg.name}", "p": p, "q": q, "mode": med_cfg.mode,
            "z_slab": np.inf if med_cfg.slab_half_width is None else float(med_cfg.slab_half_width),
            "U0": float(U_arr[0]), "U_end": float(U_arr[-1]), "U_gain": float(U_arr[-1] / U_arr[0]),
            "Hm0": float(H_m_arr[0]), "Hm_end": float(H_m_arr[-1]), "Hm_gain": float(H_m_arr[-1] / H_m_arr[0]),
            "ratio_init": float(ratio_arr[0]),
            "ratio_late_mean": float(np.mean(ratio_arr[late_sl])),
            "ratio_late_std": float(np.std(ratio_arr[late_sl])),
            "chi_minus_init": float(chi_arr[0]), "chi_minus_late": float(np.mean(chi_arr[fft_late])),
            "f_neg_late": float(np.mean(f_neg_arr[d_late])),
            "k_mean_init": float(km_arr[0]), "k_mean_late": float(np.mean(km_arr[fft_late])),
            "f_gap_init": float(f_gap_arr[0]), "f_gap_late": float(np.mean(f_gap_arr[fft_late])),
            "f_hi_init": float(f_hi_arr[0]), "f_hi_late": float(np.mean(f_hi_arr[fft_late])),
            "f_core_late": float(np.mean(f_core_arr[d_late])), "f_slab_late": float(np.mean(f_slab_arr[d_late])),
            "reconn_peak": float(np.max(np.abs(reconn_arr))),
            "closed_init": topo_init["closed_frac"], "closed_end": topo_end["closed_frac"],
            "lobes_init": topo_init["n_total_lobes"], "lobes_end": topo_end["n_total_lobes"],
            "lk_grid_init": topo_init["gauss_lk_grid"],
            "max_divB": float(np.max(divB_max_arr)), "max_divB_drift": float(np.max(divB_drift_arr)),
            "max_curlA_rel": curlA_rel_max,
        },
    }



def _prepare_fdtd_state(
    grid_cfg: hf.YeeGridConfig,
    med_cfg: hf.MediumConfig,
    p: int,
    q: int,
    base_init: dict[str, Any] | None,
) -> tuple[Any, ...]:
    """Build or clone staggered Yee state and slab z-masks for a (p, q) run."""
    nodes, centers = hf._yee_coordinates(grid_cfg)
    if med_cfg.mode == "ptc_slab":
        hw = med_cfg.slab_half_width if med_cfg.slab_half_width is not None else 2.0
        slab_z_masks: tuple[np.ndarray, np.ndarray] | None = (np.abs(nodes) <= hw, np.abs(centers) <= hw)
    else:
        slab_z_masks = None

    if base_init is None:
        st = initialize_torus_knot_yee(grid_cfg, med_cfg, p=p, q=q)
        Ax, Ay, Az = st["Ax"], st["Ay"], st["Az"]
        Bx, By, Bz = st["Bx"], st["By"], st["Bz"]
        Ex, Ey, Ez = st["Ex"], st["Ey"], st["Ez"]
        Dx, Dy, Dz = st["Dx"], st["Dy"], st["Dz"]
        mur_nm1 = hf._extract_mur_slabs(st["Ex_nm1"], st["Ey_nm1"], st["Ez_nm1"])
    else:
        Ax, Ay, Az = base_init["Ax"].copy(), base_init["Ay"].copy(), base_init["Az"].copy()
        Bx, By, Bz = base_init["Bx"].copy(), base_init["By"].copy(), base_init["Bz"].copy()
        Ex, Ey, Ez = base_init["Ex"].copy(), base_init["Ey"].copy(), base_init["Ez"].copy()
        eps0 = med_cfg.eps_scalar(0.0)
        if slab_z_masks is None:
            Dx, Dy, Dz = eps0 * Ex, eps0 * Ey, eps0 * Ez
        else:
            ez_node = np.where(slab_z_masks[0], eps0, 1.0)[None, None, :]
            ez_cell = np.where(slab_z_masks[1], eps0, 1.0)[None, None, :]
            Dx, Dy, Dz = ez_node * Ex, ez_node * Ey, ez_cell * Ez
        mur_nm1 = hf._extract_mur_slabs(base_init["Ex_nm1"], base_init["Ey_nm1"], base_init["Ez_nm1"])
    return centers, slab_z_masks, Ax, Ay, Az, Bx, By, Bz, Ex, Ey, Ez, Dx, Dy, Dz, mur_nm1



def _record_step_diagnostics(
    step: int, dV: float,
    Ex: np.ndarray, Ey: np.ndarray, Ez: np.ndarray,
    Dx: np.ndarray, Dy: np.ndarray, Dz: np.ndarray,
    Bx_p: np.ndarray, By_p: np.ndarray, Bz_p: np.ndarray,
    Bx_c: np.ndarray, By_c: np.ndarray, Bz_c: np.ndarray,
    hm_dens: np.ndarray, core_mask: np.ndarray, slab_cell_mask: np.ndarray,
    diag: dict[str, list[Any]],
) -> None:
    """Append real-space confinement, reconnection, negative-helicity & momentum diagnostics."""
    diag["steps"].append(step)
    diag["f_neg"].append(float(np.sum(np.abs(hm_dens[hm_dens < 0.0]))) / max(float(np.sum(np.abs(hm_dens))), 1e-30))
    Bx_n, By_n, Bz_n = 0.5 * (Bx_p + Bx_c), 0.5 * (By_p + By_c), 0.5 * (Bz_p + Bz_c)
    Ex_c, Ey_c, Ez_c, Dx_c, Dy_c, Dz_c = pse._compute_cell_centered_E_D(Ex, Ey, Ez, Dx, Dy, Dz)
    u_cell = 0.5 * (Dx_c * Ex_c + Dy_c * Ey_c + Dz_c * Ez_c + Bx_n**2 + By_n**2 + Bz_n**2)
    u_ctot = max(float(np.sum(u_cell)), 1e-30)
    diag["f_core"].append(float(np.sum(u_cell[core_mask])) / u_ctot)
    diag["f_slab"].append(float(np.sum(u_cell[slab_cell_mask])) / u_ctot)
    diag["reconn"].append(-2.0 * float(np.sum(Ex_c * Bx_n + Ey_c * By_n + Ez_c * Bz_n) * dV))
    diag["P_Mz"].append(float(np.sum(Dx_c * By_n - Dy_c * Bx_n) * dV))



def _step_faraday_and_ub_inplace(
    Bx: np.ndarray, By: np.ndarray, Bz: np.ndarray,
    Ex: np.ndarray, Ey: np.ndarray, Ez: np.ndarray,
    fx1: np.ndarray, fx2: np.ndarray, fy1: np.ndarray, fy2: np.ndarray, fz1: np.ndarray, fz2: np.ndarray,
    c_dt_h: float, dV: float,
) -> float:
    """In-place Faraday update B -= (dt/h)*curl_h(E) returning exact symplectic U_B."""
    np.subtract(Ez[:, 1:, :], Ez[:, :-1, :], out=fx1); np.subtract(Ey[:, :, 1:], Ey[:, :, :-1], out=fx2)
    fx1 -= fx2; fx1 *= c_dt_h
    np.subtract(Ex[:, :, 1:], Ex[:, :, :-1], out=fy1); np.subtract(Ez[1:, :, :], Ez[:-1, :, :], out=fy2)
    fy1 -= fy2; fy1 *= c_dt_h
    np.subtract(Ey[1:, :, :], Ey[:-1, :, :], out=fz1); np.subtract(Ex[:, 1:, :], Ex[:, :-1, :], out=fz2)
    fz1 -= fz2; fz1 *= c_dt_h
    u_b = 0.5 * dV * (
        (hf._vdot_face_trapz(Bx, Bx, 0) - hf._vdot_face_trapz(Bx, fx1, 0))
        + (hf._vdot_face_trapz(By, By, 1) - hf._vdot_face_trapz(By, fy1, 1))
        + (hf._vdot_face_trapz(Bz, Bz, 2) - hf._vdot_face_trapz(Bz, fz1, 2))
    )
    Bx -= fx1; By -= fy1; Bz -= fz1
    return u_b


def _step_ampere_and_mur_inplace(
    Ex: np.ndarray, Ey: np.ndarray, Ez: np.ndarray,
    Dx: np.ndarray, Dy: np.ndarray, Dz: np.ndarray,
    Bx: np.ndarray, By: np.ndarray, Bz: np.ndarray,
    ex1: np.ndarray, ex2: np.ndarray, ey1: np.ndarray, ey2: np.ndarray, ez1: np.ndarray, ez2: np.ndarray,
    slab_z_masks: tuple[np.ndarray, np.ndarray] | None,
    mur_nm1: dict[str, np.ndarray],
    med_cfg: hf.MediumConfig,
    h: float, dt: float, c_dt_h: float, step: int,
) -> dict[str, np.ndarray]:
    """In-place Ampere-Maxwell update D += (dt/h)*curl_h(B), E = D/eps(z,t), and 2nd-order Mur ABC."""
    mur_n = hf._extract_mur_slabs(Ex, Ey, Ez)
    np.subtract(Bz[:, 1:, 1:-1], Bz[:, :-1, 1:-1], out=ex1); np.subtract(By[:, 1:-1, 1:], By[:, 1:-1, :-1], out=ex2)
    ex1 -= ex2; ex1 *= c_dt_h; Dx[:, 1:-1, 1:-1] += ex1
    np.subtract(Bx[1:-1, :, 1:], Bx[1:-1, :, :-1], out=ey1); np.subtract(Bz[1:, :, 1:-1], Bz[:-1, :, 1:-1], out=ey2)
    ey1 -= ey2; ey1 *= c_dt_h; Dy[1:-1, :, 1:-1] += ey1
    np.subtract(By[1:, 1:-1, :], By[:-1, 1:-1, :], out=ez1); np.subtract(Bx[1:-1, 1:, :], Bx[1:-1, :-1, :], out=ez2)
    ez1 -= ez2; ez1 *= c_dt_h; Dz[1:-1, 1:-1, :] += ez1

    eps_np1 = med_cfg.eps_scalar((step + 1) * dt)
    inv_eps = 1.0 / eps_np1
    if slab_z_masks is None:
        np.multiply(Dx[:, 1:-1, 1:-1], inv_eps, out=Ex[:, 1:-1, 1:-1])
        np.multiply(Dy[1:-1, :, 1:-1], inv_eps, out=Ey[1:-1, :, 1:-1])
        np.multiply(Dz[1:-1, 1:-1, :], inv_eps, out=Ez[1:-1, 1:-1, :])
    else:
        inv_z_node = np.where(slab_z_masks[0], inv_eps, 1.0)[None, None, 1:-1]
        inv_z_cell = np.where(slab_z_masks[1], inv_eps, 1.0)[None, None, :]
        np.multiply(Dx[:, 1:-1, 1:-1], inv_z_node, out=Ex[:, 1:-1, 1:-1])
        np.multiply(Dy[1:-1, :, 1:-1], inv_z_node, out=Ey[1:-1, :, 1:-1])
        np.multiply(Dz[1:-1, 1:-1, :], inv_z_cell, out=Ez[1:-1, 1:-1, :])

    s_bnd = med_cfg.boundary_wave_speed((step + 0.5) * dt) * c_dt_h
    hf._apply_mur_abc_slabs(Ex, Ey, Ez, mur_n, mur_nm1, s_bnd)
    hf._sync_boundary_d(Dx, Dy, Dz, Ex, Ey, Ez, 1.0 if med_cfg.mode == "ptc_slab" else eps_np1)
    return mur_n


def run_torus_knot_fdtd(
    grid_cfg: hf.YeeGridConfig, med_cfg: hf.MediumConfig,
    p: int = 2, q: int = 3, n_steps: int = 200, r_core: float = 2.0,
    diag_stride: int = 10, fft_stride: int = 25,
    k_gap: tuple[float, float] = (2.125, 2.675), base_init: dict[str, Any] | None = None,
    k_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evolve a (p, q) torus knot on a 3D Yee lattice with radial k-shell & fission tracking."""
    h, dt, dV, n = grid_cfg.dx, grid_cfg.dt, grid_cfg.dV, grid_cfg.n_cells
    inv_h = 1.0 / h
    kc = k_cache if (k_cache is not None and k_cache["n"] == n) else _build_k_cache(n, h)
    centers, slab_z_masks, Ax, Ay, Az, Bx, By, Bz, Ex, Ey, Ez, Dx, Dy, Dz, mur_nm1 = _prepare_fdtd_state(
        grid_cfg, med_cfg, p, q, base_init
    )
    buf_a, buf_b = np.empty((n, n, n)), np.empty((n, n, n))
    a_tmp = np.empty((n + 1, n + 1, n + 1))
    fx1, fx2 = np.empty_like(Bx), np.empty_like(Bx)
    fy1, fy2 = np.empty_like(By), np.empty_like(By)
    fz1, fz2 = np.empty_like(Bz), np.empty_like(Bz)
    ex1, ex2 = np.empty((n, n - 1, n - 1)), np.empty((n, n - 1, n - 1))
    ey1, ey2 = np.empty((n - 1, n, n - 1)), np.empty((n - 1, n, n - 1))
    ez1, ez2 = np.empty((n - 1, n - 1, n)), np.empty((n - 1, n - 1, n))
    c_dt_h = dt * inv_h
    Xc, Yc, Zc = np.meshgrid(centers, centers, centers, indexing="ij")
    core_mask = (Xc**2 + Yc**2 + Zc**2) <= (r_core**2)
    slab_cell_mask = (
        (np.abs(Zc) <= med_cfg.slab_half_width)
        if (med_cfg.mode == "ptc_slab" and med_cfg.slab_half_width is not None)
        else np.ones((n, n, n), dtype=bool)
    )
    divB0 = hf.yee_div_b(Bx, By, Bz, h)
    H_m_prev = hf._fast_helicity_integral(Ax, Ay, Az, Bx, By, Bz, buf_a, buf_b, dV)
    (times, U_arr, U_E_arr, U_B_arr, H_m_arr, ratio_arr,
     divB_max_arr, divB_drift_arr, curlA_err_arr) = [np.zeros(n_steps) for _ in range(9)]

    diag: dict[str, list[Any]] = {"steps": [], "f_core": [], "f_slab": [], "f_neg": [], "reconn": [], "P_Mz": []}
    fft_d: dict[str, list[Any]] = {k: [] for k in ("steps", "t", "chi", "km", "flo", "fgap", "fhi", "st", "sp", "sm")}
    k_centers_ref = np.zeros(48)
    max_parseval_err = max_shell_err = 0.0

    period_est = np.pi / med_cfg.omega_p if med_cfg.omega_p > 0 else 2.5
    n_late = max(10, int(round(period_est / dt)))
    late_start = max(0, n_steps - n_late)
    j_lo, j_hi = n // 2 - 1, n // 2
    hm_xz_init = hm_xz_end = np.zeros((n, n))
    topo_init: dict[str, Any] = {}
    topo_end: dict[str, Any] = {}

    for step in range(n_steps):
        t_n = step * dt
        times[step] = t_n
        do_diag = (step == 0) or (step == n_steps - 1) or (step % diag_stride == 0)
        do_fft = (step == 0) or (step == n_steps - 1) or (step % fft_stride == 0) or (step >= late_start and step % 4 == 0)

        u_e = 0.5 * dV * (hf._vdot_edge_trapz(Dx, Ex, 0) + hf._vdot_edge_trapz(Dy, Ey, 1) + hf._vdot_edge_trapz(Dz, Ez, 2))
        np.multiply(Ex, dt, out=a_tmp[:n, :, :]); Ax -= a_tmp[:n, :, :]
        np.multiply(Ey, dt, out=a_tmp[:, :n, :]); Ay -= a_tmp[:, :n, :]
        np.multiply(Ez, dt, out=a_tmp[:, :, :n]); Az -= a_tmp[:, :, :n]

        if do_diag:
            Bx_p, By_p, Bz_p = 0.5 * (Bx[:-1] + Bx[1:]), 0.5 * (By[:, :-1] + By[:, 1:]), 0.5 * (Bz[:, :, :-1] + Bz[:, :, 1:])

        u_b = _step_faraday_and_ub_inplace(Bx, By, Bz, Ex, Ey, Ez, fx1, fx2, fy1, fy2, fz1, fz2, c_dt_h, dV)
        U_E_arr[step], U_B_arr[step], U_arr[step] = u_e, u_b, u_e + u_b

        if do_diag or do_fft:
            H_m_half, hm_dens, Bx_c, By_c, Bz_c = hf.compute_cell_helicity_and_B(Ax, Ay, Az, Bx, By, Bz, dV)
        else:
            H_m_half = hf._fast_helicity_integral(Ax, Ay, Az, Bx, By, Bz, buf_a, buf_b, dV)
        H_m_sync = 0.5 * (H_m_prev + H_m_half)
        H_m_arr[step], ratio_arr[step], H_m_prev = H_m_sync, H_m_sync / max(U_arr[step], 1e-30), H_m_half

        if do_diag:
            _record_step_diagnostics(step, dV, Ex, Ey, Ez, Dx, Dy, Dz, Bx_p, By_p, Bz_p, Bx_c, By_c, Bz_c, hm_dens, core_mask, slab_cell_mask, diag)

        if do_fft:
            kd = compute_radial_k_shell_spectrum(Bx_c, By_c, Bz_c, h, k_gap=k_gap, k_cache=kc)
            k_centers_ref = kd["k_centers"]
            fft_d["steps"].append(step); fft_d["t"].append(t_n + 0.5 * dt)
            for dk, kk in (("chi", "chi_minus"), ("km", "k_mean"), ("flo", "f_lo"), ("fgap", "f_gap"), ("fhi", "f_hi"),
                           ("st", "E_tot_shell"), ("sp", "E_plus_shell"), ("sm", "E_minus_shell")):
                fft_d[dk].append(kd[kk])
            max_parseval_err, max_shell_err = max(max_parseval_err, kd["parseval_err"]), max(max_shell_err, kd["shell_sum_err"])

        if step == 0:
            hm_xz_init = 0.5 * (hm_dens[:, j_lo, :] + hm_dens[:, j_hi, :])
            topo_init = compute_topological_fission_metrics(Bx_c, By_c, Bz_c, hm_dens, centers, p, q, grid_cfg.chirality)
        elif step == n_steps - 1:
            hm_xz_end = 0.5 * (hm_dens[:, j_lo, :] + hm_dens[:, j_hi, :])
            topo_end = compute_topological_fission_metrics(Bx_c, By_c, Bz_c, hm_dens, centers, p, q, grid_cfg.chirality)

        np.subtract(Bx[1:, :, :], Bx[:-1, :, :], out=buf_a)
        np.subtract(By[:, 1:, :], By[:, :-1, :], out=buf_b); buf_a += buf_b
        np.subtract(Bz[:, :, 1:], Bz[:, :, :-1], out=buf_b); buf_a += buf_b; buf_a *= inv_h
        divB_max_arr[step] = float(np.max(np.abs(buf_a)))
        np.subtract(buf_a, divB0, out=buf_b); divB_drift_arr[step] = float(np.max(np.abs(buf_b)))

        if step == 0 or step == n_steps - 1 or (step % 15 == 0):
            cAx, cAy, cAz = hf.yee_curl_e(Ax, Ay, Az, h)
            curlA_err_arr[step] = max(float(np.max(np.abs(Bx - cAx))), float(np.max(np.abs(By - cAy))), float(np.max(np.abs(Bz - cAz))))

        mur_nm1 = _step_ampere_and_mur_inplace(
            Ex, Ey, Ez, Dx, Dy, Dz, Bx, By, Bz, ex1, ex2, ey1, ey2, ez1, ez2,
            slab_z_masks, mur_nm1, med_cfg, h, dt, c_dt_h, step,
        )

    return _assemble_torus_knot_result(
        p, q, grid_cfg, med_cfg, times, U_arr, U_E_arr, U_B_arr, H_m_arr, ratio_arr,
        diag["steps"], diag["f_core"], diag["f_slab"], diag["f_neg"], diag["reconn"], diag["P_Mz"],
        fft_d["steps"], fft_d["t"], k_centers_ref, fft_d["st"], fft_d["sp"], fft_d["sm"],
        fft_d["chi"], fft_d["km"], fft_d["flo"], fft_d["fgap"], fft_d["fhi"],
        divB_max_arr, divB_drift_arr, curlA_err_arr, max_parseval_err, max_shell_err,
        n_late, late_start, centers, hm_xz_init, hm_xz_end, topo_init, topo_end,
    )



def run_torus_knot_ptc_experiment(
    n_cells: int = 64,
    n_steps: int = 200,
    slab_half_widths: tuple[float, ...] = (1.0, 2.0, 3.5),
    eps_base: float = 4.0,
    mod_depth: float = 0.45,
    omega_p: float = 1.25,
    parallel: bool = True,
) -> dict[str, Any]:
    """Run controlled (1, 1) hopfion vs. (2, 3) trefoil PTC & slab comparison."""
    grid_cfg = hf.YeeGridConfig(n_cells=n_cells, domain_size=12.8, courant=0.50, chirality=1)
    med_vac = hf.MediumConfig(name="Vacuum", mode="vacuum")
    med_full = hf.MediumConfig(name="PTC Full", mode="ptc_full", eps_base=eps_base, mod_depth=mod_depth, omega_p=omega_p)
    med_slabs = {
        zw: hf.MediumConfig(
            name=f"Slab z={zw:.1f}", mode="ptc_slab",
            eps_base=eps_base, mod_depth=mod_depth, omega_p=omega_p, slab_half_width=float(zw),
        )
        for zw in slab_half_widths
    }
    floquet = hf.compute_ptc_floquet_spectrum(med_full, k_min=1.0, k_max=4.0, n_k=121)
    k_gap = (float(floquet["k_gap_bounds"][0]), float(floquet["k_gap_bounds"][1]))
    k_cache = _build_k_cache(grid_cfg.n_cells, grid_cfg.dx)

    if parallel:
        with ThreadPoolExecutor(max_workers=2) as ex_i:
            f11 = ex_i.submit(initialize_torus_knot_yee, grid_cfg, med_full, 1, 1)
            f23 = ex_i.submit(initialize_torus_knot_yee, grid_cfg, med_full, 2, 3)
            init_11_ptc, init_23_ptc = f11.result(), f23.result()
    else:
        init_11_ptc = initialize_torus_knot_yee(grid_cfg, med_full, p=1, q=1)
        init_23_ptc = initialize_torus_knot_yee(grid_cfg, med_full, p=2, q=3)

    jobs: list[tuple[str, int, int, hf.MediumConfig, int, dict[str, Any] | None]] = [
        ("hopf_ptc_full", 1, 1, med_full, n_steps, init_11_ptc),
        ("hopf_slab_2.0", 1, 1, med_slabs[2.0], n_steps, init_11_ptc),
        ("tref_vacuum", 2, 3, med_vac, min(n_steps, 60), None),
        ("tref_ptc_full", 2, 3, med_full, n_steps, init_23_ptc),
    ]
    for zw in slab_half_widths:
        jobs.append((f"tref_slab_{zw:.1f}", 2, 3, med_slabs[zw], n_steps, init_23_ptc))

    def _exec(job: tuple[str, int, int, hf.MediumConfig, int, dict[str, Any] | None]) -> tuple[str, dict[str, Any]]:
        key, pv, qv, med, steps_run, b_init = job
        return key, run_torus_knot_fdtd(
            grid_cfg, med, p=pv, q=qv, n_steps=steps_run, k_gap=k_gap, base_init=b_init, k_cache=k_cache
        )

    if parallel:
        with ThreadPoolExecutor(max_workers=7) as ex:
            pairs_out = list(ex.map(_exec, jobs))
    else:
        pairs_out = [_exec(j) for j in jobs]

    results = dict(pairs_out)
    order = [j[0] for j in jobs]
    return {"grid": grid_cfg, "floquet": floquet, "k_gap": k_gap, "slab_half_widths": slab_half_widths, "order": order, "results": results}



# =============================================================================
# 4. Conservation, Analytical Linking & Physics Verification Suite
# =============================================================================


def verify_conservation(
    sym_checks: dict[str, bool],
    exp: dict[str, Any],
) -> dict[str, Any]:
    """Assert symbolic, Gauss-linking, CFL, div_h(B), gauge, Parseval & trefoil PTC checks."""
    grid: hf.YeeGridConfig = exp["grid"]
    results: dict[str, dict[str, Any]] = exp["results"]
    order: list[str] = exp["order"]

    lk_11 = hp.gauss_linking_number(hp.torus_knot_core_curve(1, 1, 400, 0), hp.torus_knot_core_curve(1, 1, 400, 1))
    lk_23 = hp.gauss_linking_number(hp.torus_knot_core_curve(2, 3, 400, 0), hp.torus_knot_core_curve(2, 3, 400, 1))
    lk_ok = (abs(lk_11 - 1.0) < 1e-3) and (abs(lk_23 - 6.0) < 1e-2)

    cfl_lim = grid.cfl_limit
    max_s_all = max(grid.courant / float(np.sqrt(results[k]["medium"].eps_min())) for k in order)
    max_divB = max(results[k]["max_divB"] for k in order)
    max_divB_drift = max(results[k]["max_divB_drift"] for k in order)
    max_curlA_rel = max(results[k]["max_curlA_rel"] for k in order)
    max_parseval = max(results[k]["max_parseval_err"] for k in order)
    max_shell = max(results[k]["max_shell_err"] for k in order)

    r_vac = results["tref_vacuum"]
    m_pre = r_vac["t"] <= 2.4 + 1e-9
    vac_u_drift = float(np.max(np.abs(r_vac["U"][m_pre] / r_vac["U"][0] - 1.0)))
    vac_hm_drift = float(np.max(np.abs(r_vac["H_m"][m_pre] / r_vac["H_m"][0] - 1.0)))

    s_h_full = results["hopf_ptc_full"]["summary"]
    s_h_s20 = results["hopf_slab_2.0"]["summary"]
    s_t_full = results["tref_ptc_full"]["summary"]
    s_t_s10 = results["tref_slab_1.0"]["summary"]
    s_t_s20 = results["tref_slab_2.0"]["summary"]
    s_t_s35 = results["tref_slab_3.5"]["summary"]

    initial_k_shift_ok = (s_t_full["f_gap_init"] < s_h_full["f_gap_init"]) and (s_t_full["k_mean_init"] > 2.0 * s_h_full["k_mean_init"])
    condensation_ok = (s_t_full["f_gap_late"] > 4.0 * s_t_full["f_gap_init"]) and (s_t_full["k_mean_late"] < s_t_full["k_mean_init"])
    inverted_shift_ok = (s_t_full["ratio_late_mean"] > s_t_full["ratio_init"]) and (s_h_full["ratio_late_mean"] < s_h_full["ratio_init"])
    slab_mixing_ok = (s_t_s20["chi_minus_late"] > s_t_full["chi_minus_late"]) and (s_h_s20["chi_minus_late"] > s_h_full["chi_minus_late"])
    tref_gain_ok = (s_t_full["U_gain"] > 1.0) and (s_t_full["Hm_gain"] > s_t_full["U_gain"])

    checks: list[tuple[str, bool, str]] = [
        (f"SymPy symbolic identities ({len(sym_checks)}/{len(sym_checks)})", all(sym_checks.values()), "all residuals == 0"),
        ("Analytical core Gauss linking Lk(1,1)=+1, Lk(2,3)=+6", lk_ok, f"Lk(1,1)={lk_11:+.5f}, Lk(2,3)={lk_23:+.5f}"),
        ("CFL stability across all 7 runs (S_max < 1/sqrt(3))", max_s_all < cfl_lim, f"S_max={max_s_all:.4f} < {cfl_lim:.5f}"),
        ("Discrete |div_h(B)| < 1e-13 across all runs", max_divB < 1e-13, f"max={max_divB:.3e}"),
        ("Discrete div_h(B) drift < 1e-13 across all runs", max_divB_drift < 1e-13, f"max={max_divB_drift:.3e}"),
        ("Radiation-gauge |B - curl_h(A)|_rel < 1e-12", max_curlA_rel < 1e-12, f"max rel={max_curlA_rel:.3e}"),
        ("3D rFFT helical Parseval & radial shell-sum < 1e-13", max(max_parseval, max_shell) < 1e-13, f"P={max_parseval:.2e}, S={max_shell:.2e}"),
        ("(2,3) Trefoil vacuum pre-Mur U & H_m conservation", vac_u_drift < 2e-2 and vac_hm_drift < 5e-2, f"dU={vac_u_drift:.2%}, dHm={vac_hm_drift:.2%}"),
        ("(2,3) Spectral upshift vs (1,1) relative to k-gap", initial_k_shift_ok, f"f_gap(0): (2,3)={100*s_t_full['f_gap_init']:.1f}% < (1,1)={100*s_h_full['f_gap_init']:.1f}%"),
        ("(2,3) Parametric k-gap spectral condensation", condensation_ok, f"f_gap: {100*s_t_full['f_gap_init']:.1f}%->{100*s_t_full['f_gap_late']:.1f}%, <k>: {s_t_full['k_mean_init']:.2f}->{s_t_full['k_mean_late']:.2f}"),
        ("Inverted <H_m/U> shift: (2,3) rises vs (1,1) drops", inverted_shift_ok, f"(2,3): {s_t_full['ratio_init']:.3f}->{s_t_full['ratio_late_mean']:.3f}; (1,1): {s_h_full['ratio_init']:.3f}->{s_h_full['ratio_late_mean']:.3f}"),
        ("Trefoil helicity gain exceeds energy gain in ptc_full", tref_gain_ok, f"U/U0={s_t_full['U_gain']:.2f}x, Hm/Hm0={s_t_full['Hm_gain']:.2f}x"),
        ("Slab reflections enhance chi_- for both knots", slab_mixing_ok, f"chi_- (2,3): full={100*s_t_full['chi_minus_late']:.1f}% < z2.0={100*s_t_s20['chi_minus_late']:.1f}%"),
    ]
    return {
        "all_passed": all(ok for _, ok, _ in checks), "checks": checks,
        "lk_11": lk_11, "lk_23": lk_23, "max_divB": max_divB,
        "max_divB_drift": max_divB_drift, "max_curlA_rel": max_curlA_rel,
        "slab_gains": (s_t_s10["U_gain"], s_t_s20["U_gain"], s_t_s35["U_gain"]),
    }



# =============================================================================
# 5. 4-Panel Publication Figure & CLI Entry Point
# =============================================================================


def _plot_top_row_panels(
    fig: plt.Figure,
    gs: GridSpec,
    exp: dict[str, Any],
    b_styles: list[tuple[str, str, float, str]],
) -> None:
    """Render panels (a) radial k-spectrum evolution and (b) energy/helicity gain."""
    results, floq, k_gap = exp["results"], exp["floquet"], exp["k_gap"]

    ax_a = fig.add_subplot(gs[0, 0])
    k_c = results["tref_ptc_full"]["k_centers"]
    ax_a.axvspan(k_gap[0], k_gap[1], color="#ffe082", alpha=0.45, label=rf"Floquet $k$-gap $[{k_gap[0]:.2f},{k_gap[1]:.2f}]$")

    def _ns(arr: np.ndarray) -> np.ndarray:
        return arr / max(float(np.sum(arr)), 1e-30)

    ax_a.plot(k_c, _ns(results["hopf_ptc_full"]["shell_tot"][0]), color="#1f77b4", ls="--", lw=1.7, label=r"$(1,1)$ Hopfion $t=0$")
    ax_a.plot(k_c, _ns(results["hopf_ptc_full"]["shell_tot_late"]), color="#1f77b4", ls="-", lw=2.2, label=r"$(1,1)$ PTC Full (late)")
    ax_a.plot(k_c, _ns(results["tref_ptc_full"]["shell_tot"][0]), color="#d62728", ls="--", lw=1.7, label=r"$(2,3)$ Trefoil $t=0$")
    ax_a.plot(k_c, _ns(results["tref_ptc_full"]["shell_tot_late"]), color="#d62728", ls="-", lw=2.3, label=r"$(2,3)$ PTC Full (late)")
    ax_a.plot(k_c, _ns(results["tref_slab_2.0"]["shell_tot_late"]), color="#ff7f0e", ls="-.", lw=2.0, label=r"$(2,3)$ Slab $z=2.0$ (late)")

    ax_a2 = ax_a.twinx()
    ax_a2.plot(floq["k"], floq["gamma"], color="#555555", ls=":", lw=1.5)
    ax_a2.set_ylabel(r"Floquet Growth Rate $\gamma(k)$", fontsize=9.2, color="#444444")
    ax_a2.set_ylim(0.0, 0.24)
    ax_a2.tick_params(axis="y", labelcolor="#444444", labelsize=8.5)

    ax_a.set_xlim(0.0, 11.0)
    ax_a.set_xlabel(r"Radial Wavenumber $k$ ($L_0^{-1}$)", fontsize=10.0)
    ax_a.set_ylabel(r"Normalized Radial Shell Energy $E_B(k)/U_B$", fontsize=9.8)
    ax_a.set_title(r"(a) Shell-by-Shell $k$-Spectrum & Parametric $k$-Gap Condensation", fontsize=11.0)
    ax_a.grid(True, alpha=0.25)
    ax_a.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    ax_b = fig.add_subplot(gs[0, 1])
    y_max = 10.0
    for key, col, lw, lbl in b_styles:
        r = results[key]
        u_n = r["U"] / r["U"][0]
        h_n = np.maximum(r["H_m"] / r["H_m"][0], 1e-4)
        y_max = max(y_max, float(np.max(u_n)), float(np.max(h_n)))
        ax_b.semilogy(r["t"], u_n, color=col, lw=lw, ls="-", label=lbl)
        ax_b.semilogy(r["t"], h_n, color=col, lw=1.25, ls="--", alpha=0.78)
    ax_b.axhline(1.0, color="#777777", lw=0.8, ls=":")
    ax_b.set_ylim(0.08, 3.2 * y_max)
    ax_b.set_xlabel(r"Time $t$ ($L_0 / c$)", fontsize=10.0)
    ax_b.set_ylabel(r"$U(t)/U_0$ (solid) & $H_m(t)/H_{m0}$ (dashed)", fontsize=9.8)
    ax_b.set_title(r"(b) Parametric Amplification: Energy vs. Magnetic Helicity", fontsize=11.0)
    ax_b.grid(True, which="both", alpha=0.25)
    ax_b.legend(loc="upper left", fontsize=7.9, ncol=2, framealpha=0.92)

    ins_b = ax_b.inset_axes([0.55, 0.08, 0.42, 0.34])
    bar_keys = ["hopf_ptc_full", "tref_ptc_full", "tref_slab_3.5", "tref_slab_2.0", "tref_slab_1.0"]
    bar_lbls = ["(1,1)\nFull", "(2,3)\nFull", "z=3.5", "z=2.0", "z=1.0"]
    bar_cols = ["#1f77b4", "#111111", "#2ca02c", "#ff7f0e", "#d62728"]
    fgap_vals = [100.0 * results[k]["summary"]["f_gap_late"] for k in bar_keys]
    xb = np.arange(len(bar_keys))
    bars = ins_b.bar(xb, fgap_vals, width=0.58, color=bar_cols, alpha=0.88)
    for b, v in zip(bars, fgap_vals):
        ins_b.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.8)
    ins_b.set_xticks(xb); ins_b.set_xticklabels(bar_lbls, fontsize=6.9)
    ins_b.set_ylabel(r"$f_{\mathrm{gap}}$ (%)", fontsize=7.4)
    ins_b.set_ylim(0.0, max(fgap_vals) * 1.28 + 5.0)
    ins_b.set_title(r"Late-Time In-Gap Share", fontsize=7.6)
    ins_b.grid(True, axis="y", alpha=0.25); ins_b.tick_params(labelsize=7.0)



def plot_torus_knot_ptc(
    exp: dict[str, Any],
    verif: dict[str, Any],
    output_path: Path,
) -> Path:
    """Save 4-panel comparison figure figures/torus_knot_ptc.png for (1,1) vs (2,3)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(15.4, 10.6), dpi=200)
    gs = GridSpec(2, 2, figure=fig, hspace=0.30, wspace=0.25, left=0.06, right=0.96, top=0.91, bottom=0.06)

    results, floq = exp["results"], exp["floquet"]
    inv_k_peak = 1.0 / float(floq["k_peak"])
    b_styles = [
        ("hopf_ptc_full", "#1f77b4", 2.0, r"$(1,1)$ Full PTC"),
        ("hopf_slab_2.0", "#6baed6", 1.7, r"$(1,1)$ Slab $z=2.0$"),
        ("tref_ptc_full", "#111111", 2.3, r"$(2,3)$ Full PTC"),
        ("tref_slab_3.5", "#2ca02c", 1.9, r"$(2,3)$ Slab $z=3.5$"),
        ("tref_slab_2.0", "#ff7f0e", 2.0, r"$(2,3)$ Slab $z=2.0$"),
        ("tref_slab_1.0", "#d62728", 1.9, r"$(2,3)$ Slab $z=1.0$"),
    ]
    _plot_top_row_panels(fig, gs, exp, b_styles)

    ax_c = fig.add_subplot(gs[1, 0])
    for key, col, lw, lbl in b_styles:
        r = results[key]
        w = r["n_late"]
        r_avg = np.convolve(r["ratio"], np.ones(w) / w, mode="valid")
        t_avg = r["t"][w // 2 : w // 2 + r_avg.size]
        ax_c.plot(t_avg, r_avg, color=col, lw=lw, label=lbl)
        ax_c.plot(r["t"], r["ratio"], color=col, lw=0.6, alpha=0.14)
    ax_c.axhline(0.5, color="#1f77b4", lw=1.0, ls=":", alpha=0.75, label=r"$(1,1)$ Vac $1/2$")
    ax_c.axhline(0.2, color="#d62728", lw=1.0, ls=":", alpha=0.75, label=r"$(2,3)$ Vac $1/5$")
    ax_c.axhline(inv_k_peak, color="#9467bd", lw=1.3, ls="-.", label=rf"Floquet $1/k_p={inv_k_peak:.3f}$")
    ax_c.set_ylim(0.05, 0.57)
    ax_c.set_xlabel(r"Time $t$ ($L_0 / c$)", fontsize=10.0)
    ax_c.set_ylabel(r"1-Cycle Avg. Topological Ratio $\langle H_m(t)/U(t)\rangle$", fontsize=9.8)
    ax_c.set_title(r"(c) Inverted Topological Shift & Opposite-Helicity Mixing", fontsize=11.0)
    ax_c.grid(True, alpha=0.25)
    ax_c.legend(loc="upper right", fontsize=7.3, ncol=2, framealpha=0.92)

    ins_c = ax_c.inset_axes([0.09, 0.08, 0.43, 0.31])
    for key, col, lw, _ in b_styles:
        r = results[key]
        ins_c.plot(r["fft_t"], 100.0 * r["chi_minus"], color=col, lw=1.45, marker="o", ms=1.8)
    ins_c.set_xlabel(r"$t$ ($L_0/c$)", fontsize=7.4); ins_c.set_ylabel(r"$\chi_-$ (%)", fontsize=7.4)
    ins_c.set_title(r"Opposite-Helicity Mixing $\chi_-(t)$", fontsize=7.6)
    ins_c.grid(True, alpha=0.25); ins_c.tick_params(labelsize=7.0)

    div_m, div_e = f"{verif['max_divB_drift']:.1e}".split("e")
    g_m, g_e = f"{verif['max_curlA_rel']:.1e}".split("e")
    badge = (
        f"$\\max|\\Delta\\nabla_h\\cdot\\mathbf{{B}}| = {div_m}\\times 10^{{{int(div_e)}}}$\n"
        f"$\\max|\\mathbf{{B}}-\\nabla_h\\times\\mathbf{{A}}|_\\mathrm{{rel}} = {g_m}\\times 10^{{{int(g_e)}}}$"
    )
    ax_c.text(
        0.98, 0.04, badge, transform=ax_c.transAxes, va="bottom", ha="right", fontsize=7.7,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#f7f9fc", "edgecolor": "#99aabb", "alpha": 0.92},
    )

    gs_d = gs[1, 1].subgridspec(1, 2, wspace=0.26)
    ax_d1 = fig.add_subplot(gs_d[0, 0], projection="3d")
    c0 = hp.torus_knot_core_curve(2, 3, n_pts=400, branch=0, chirality=1)
    c1 = hp.torus_knot_core_curve(2, 3, n_pts=400, branch=1, chirality=1)
    c0p, c1p = np.vstack([c0, c0[0]]), np.vstack([c1, c1[0]])
    ax_d1.plot(c0p[:, 0], c0p[:, 1], c0p[:, 2], color="#1f77b4", lw=1.9, label=r"$\gamma_1$")
    ax_d1.plot(c1p[:, 0], c1p[:, 1], c1p[:, 2], color="#d62728", lw=1.9, label=r"$\gamma_2$")
    lim3 = 2.6
    ax_d1.set(xlim=(-lim3, lim3), ylim=(-lim3, lim3), zlim=(-lim3, lim3))
    ax_d1.set_xlabel(r"$x$", fontsize=8.0, labelpad=-4); ax_d1.set_ylabel(r"$y$", fontsize=8.0, labelpad=-4); ax_d1.set_zlabel(r"$z$", fontsize=8.0, labelpad=-4)
    ax_d1.tick_params(labelsize=7.0, pad=-2); ax_d1.view_init(elev=24, azim=38)
    ax_d1.set_title(rf"(d1) $(2,3)$ Core $\mathbf{{B}}$-Knots ($\mathrm{{Lk}}={verif['lk_23']:+.2f}$)", fontsize=9.8)
    ax_d1.legend(loc="upper left", fontsize=7.4, framealpha=0.88)

    ax_d2 = fig.add_subplot(gs_d[0, 1])
    r_s20 = results["tref_slab_2.0"]
    cc = r_s20["centers"]
    Xc, Zc = np.meshgrid(cc, cc, indexing="ij")
    hm_end = r_s20["hm_xz_end"]
    vmax = max(float(np.percentile(np.abs(hm_end), 99.5)), 1e-12)
    im = ax_d2.pcolormesh(Xc, Zc, hm_end, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
    ax_d2.axhline(2.0, color="#111111", ls="--", lw=1.2); ax_d2.axhline(-2.0, color="#111111", ls="--", lw=1.2)
    cb = fig.colorbar(im, ax=ax_d2, fraction=0.048, pad=0.03)
    cb.set_label(r"$h_m = \mathbf{A}\cdot\mathbf{B}$", fontsize=8.5); cb.ax.tick_params(labelsize=7.5)
    ax_d2.set_xlim(-5.2, 5.2); ax_d2.set_ylim(-5.2, 5.2); ax_d2.set_aspect("equal")
    ax_d2.set_xlabel(r"$x / L_0$", fontsize=9.2); ax_d2.set_ylabel(r"$z / L_0$", fontsize=9.2)
    s20 = r_s20["summary"]
    ax_d2.set_title(rf"(d2) Slab $z=2.0$ Fission ($f_{{\mathrm{{neg}}}}={100*s20['f_neg_late']:.1f}\%$)", fontsize=9.8)
    ax_d2.text(
        0.04, 0.96, f"Lobes: {s20['lobes_init']}$\\to${s20['lobes_end']}\nClosed: {100*s20['closed_init']:.0f}%$\\to${100*s20['closed_end']:.0f}%",
        transform=ax_d2.transAxes, va="top", ha="left", fontsize=7.4,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.86, "edgecolor": "#888888"},
    )

    grid, med = exp["grid"], results["tref_ptc_full"]["medium"]
    fig.suptitle(
        rf"Higher-Order $(2,3)$ Trefoil Knot vs. $(1,1)$ Hopfion in Photonic Time Crystal Slabs "
        rf"({grid.n_cells}$^3$ Yee FDTD, $\varepsilon_b={med.eps_base:.1f}, m={med.mod_depth:.2f}, \omega_p={med.omega_p:.2f}$)",
        fontsize=12.4, fontweight="bold",
    )
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path



def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Higher-order (2, 3) trefoil vs. (1, 1) hopfion in uniform PTC and finite PTC slabs."
    )
    parser.add_argument("--grid", type=int, default=64, help="Cubic Yee grid size N (default: 64)")
    parser.add_argument("--steps", type=int, default=200, help="Number of FDTD time steps (default: 200)")
    parser.add_argument("--serial", action="store_true", help="Disable ThreadPoolExecutor parallelism")
    args = parser.parse_args(argv)

    print("=" * 102)
    print("HIGHER-ORDER (2, 3) TREFOIL KNOT vs. (1, 1) HOPFION IN PHOTONIC TIME CRYSTAL SLABS")
    print("=" * 102)

    print("\n[1] SymPy Symbolic Verification (All residuals reduced to exact 0):")
    sym_checks = verify_symbolic_torus_knot_ptc()
    for name, ok in sym_checks.items():
        print(f"    {'PASS' if ok else 'FAIL'}  {name}")

    print(f"\n[2] Running 3D Yee FDTD ({args.grid}^3, {args.steps} steps): (1,1) vs. (2,3) in PTC & Slabs...")
    exp = run_torus_knot_ptc_experiment(
        n_cells=args.grid, n_steps=args.steps, slab_half_widths=(1.0, 2.0, 3.5), parallel=not args.serial
    )
    floq = exp["floquet"]
    print(
        f"    Floquet k-gap: [{floq['k_gap_bounds'][0]:.3f}, {floq['k_gap_bounds'][1]:.3f}] L_0^-1, "
        f"k_peak = {floq['k_peak']:.3f}, 1/k_peak = {1.0/floq['k_peak']:.4f}, gamma_max = {floq['gamma_max']:.5f}"
    )

    print("\n[3] Quantitative Comparison Table (Late-Time Cycle-Averaged Over Final Modulation Period):")
    hdr = (
        f"    {'Config':<20s} | {'U/U0':>6s} | {'Hm/H0':>6s} | {'<H/U>0':>6s} | {'<H/U>L':>6s} | "
        f"{'f_gap0':>6s} | {'f_gapL':>6s} | {'<k>L':>5s} | {'chi_-':>6s} | {'f_neg':>6s} | {'Lobes':>7s}"
    )
    print(hdr)
    print("    " + "-" * (len(hdr) - 4))
    for key in exp["order"]:
        s = exp["results"][key]["summary"]
        print(
            f"    {s['label']:<20s} | {s['U_gain']:5.2f}x | {s['Hm_gain']:5.2f}x | "
            f"{s['ratio_init']:6.3f} | {s['ratio_late_mean']:6.3f} | "
            f"{100*s['f_gap_init']:5.1f}% | {100*s['f_gap_late']:5.1f}% | {s['k_mean_late']:5.2f} | "
            f"{100*s['chi_minus_late']:5.1f}% | {100*s['f_neg_late']:5.1f}% | "
            f"{s['lobes_init']:2d}->{s['lobes_end']:2d}"
        )

    print("\n    Per-Run Exact Divergence, Radiation-Gauge & Field-Line Topology Audit:")
    for key in exp["order"]:
        s = exp["results"][key]["summary"]
        print(
            f"    {s['label']:<20s} | max|divB|={s['max_divB']:.2e} | d(divB)={s['max_divB_drift']:.2e} | "
            f"|B-curlA|_rel={s['max_curlA_rel']:.2e} | closed={100*s['closed_init']:3.0f}%->{100*s['closed_end']:3.0f}% | "
            f"max|R_EB|={s['reconn_peak']:.2f}"
        )

    print("\n[4] Conservation, Linking & Physics Verification Summary:")
    verif = verify_conservation(sym_checks, exp)
    for label, ok, detail in verif["checks"]:
        print(f"    [{'PASS' if ok else 'FAIL'}] {label:<54s} | {detail}")

    fig_path = Path(__file__).resolve().parents[2] / "figures" / "torus_knot_ptc.png"
    plot_torus_knot_ptc(exp, verif, fig_path)
    print(f"\n[5] 4-panel comparison figure saved: {fig_path}")
    print("=" * 102)

    if not verif["all_passed"]:
        print("OVERALL STATUS: FAIL (one or more conservation/verification checks failed)")
        return 1
    print("OVERALL STATUS: PASS (all symbolic, conservation, linking, and PTC checks passed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())


