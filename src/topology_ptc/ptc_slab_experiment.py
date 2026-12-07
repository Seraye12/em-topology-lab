"""Spatial Symmetry-Breaking Comparison: Uniform PTC vs. Finite-Thickness PTC Slabs.

Imports the 3D staggered Yee FDTD solver from ``hopfion_fdtd.py`` and executes a
controlled comparison on a 64x64x64 lattice (200 time steps) for a canonical
(1, 1) Ranada electromagnetic hopfion evolving in:
  (a) Uniform full-volume Photonic Time Crystal (``ptc_full``)
  (b) Finite-thickness PTC slabs (``ptc_slab``) of half-widths
      ``z_slab in {1.0, 2.0, 3.5} L_0`` surrounded by vacuum (``eps = 1``).

Quantifies how sharp spatial dielectric interfaces at ``z = +/- z_slab``:
  1. Break z-momentum conservation via the Helmholtz interface force density
     ``f_z = -0.5 * |E|^2 * d(eps)/dz``, reversing Minkowski momentum ``P_{M,z}``
     and symmetrizing the ``k_z`` spectrum.
  2. Mix opposite circular helicities (``lambda = +1 -> -1``) through Fresnel
     spatial reflections, quantified via both exact 3D Fourier curl-eigenmode
     projection ``chi_- = U_{B,-} / (U_{B,+} + U_{B,-})`` and real-space
     negative-helicity density fraction ``f_neg``.
  3. Alter the late-time cycle-averaged topological ratio ``<H_m / U>_late``
     relative to the uniform PTC Floquet prediction ``1 / k_peak`` and the
     vacuum hopfion invariant ``1/2``.
  4. Control core energy trapping ``f_core = U(r <= 2 L_0) / U`` vs. outward
     Poynting radiation leakage through the 2nd-order Mur absorbing boundaries
     (decomposed into transverse ``+/- z`` vs. guided lateral ``+/- x, y`` flux).

Units & Conventions
-------------------
- Natural Heaviside-Lorentz units: ``c = eps_0 = mu_0 = 1``, hopfion length scale
  ``L_0 = 1``.
- Temporal / radiation gauge: ``Phi = 0``, ``dA/dt = -E``, ``B = curl(A)``.
- Conservative Maxwell flux form for lossless non-magnetic time-space media:
      dB/dt = -curl(E),    dD/dt = curl(B),    E = D / eps(z, t),
  with piecewise slab permittivity:
      eps(z, t) = eps_b * (1 + m * cos(2 * omega_p * t))  for |z| <= z_slab,
      eps(z, t) = 1                                       for |z| >  z_slab,
  using benchmark PTC parameters ``eps_b = 4.0, m = 0.45, omega_p = 1.25``
  (primary Floquet k-gap ``[2.125, 2.675] L_0^-1``, ``k_peak = 2.400``,
  ``gamma_max = 0.15139``, modulation period ``T_mod = pi / omega_p = 2.5133``).
- Source provenance:
  - A. F. Ranada, Lett. Math. Phys. 18, 97 (1989); M. Arrayas, D. Bouwmeester
    & J. L. Trueba, Phys. Rep. 667, 1-61 (2017).
  - K. S. Yee, IEEE Trans. Antennas Propag. 14(3), 302-307 (1966).
  - G. Mur, IEEE Trans. Electromagn. Compat. EMC-23(4), 377-382 (1981).
  - E. Lustig et al., Optica 5, 1390 (2018); M. Lyubarov et al., Science 377,
    425 (2022).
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
import numpy as np
import sympy as sp

try:
    from . import hopfion_fdtd as hf
except ImportError:
    import hopfion_fdtd as hf


# =============================================================================
# 1. Mandatory SymPy Symbolic Verification Suite
# =============================================================================


def _sym_curl(vec: sp.Matrix, coords: tuple[sp.Symbol, sp.Symbol, sp.Symbol]) -> sp.Matrix:
    x, y, z = coords
    return sp.Matrix([
        sp.diff(vec[2], y) - sp.diff(vec[1], z),
        sp.diff(vec[0], z) - sp.diff(vec[2], x),
        sp.diff(vec[1], x) - sp.diff(vec[0], y),
    ])


def _sym_div(vec: sp.Matrix, coords: tuple[sp.Symbol, sp.Symbol, sp.Symbol]) -> sp.Expr:
    x, y, z = coords
    return sp.diff(vec[0], x) + sp.diff(vec[1], y) + sp.diff(vec[2], z)


def verify_symbolic_slab_identities() -> dict[str, bool]:
    """Verify Minkowski momentum breaking, Fresnel helicity flip, FFT projection & Yee gauge."""
    x, y, z, t = sp.symbols("x y z t", real=True)
    coords = (x, y, z)

    # (1) Inhomogeneous Minkowski momentum balance & Helmholtz interface force
    eps_rt = sp.Function("eps")(x, y, z, t)
    Ex = sp.Function("Ex")(x, y, z, t)
    Ey = sp.Function("Ey")(x, y, z, t)
    Ez = sp.Function("Ez")(x, y, z, t)
    Bx = sp.Function("Bx")(x, y, z, t)
    By = sp.Function("By")(x, y, z, t)
    Bz = sp.Function("Bz")(x, y, z, t)
    E_vec = sp.Matrix([Ex, Ey, Ez])
    B_vec = sp.Matrix([Bx, By, Bz])
    D_vec = eps_rt * E_vec
    curl_E = _sym_curl(E_vec, coords)
    curl_B = _sym_curl(B_vec, coords)
    div_D = _sym_div(D_vec, coords)
    div_B = _sym_div(B_vec, coords)

    subs_maxwell = {
        sp.diff(Bx, t): -curl_E[0],
        sp.diff(By, t): -curl_E[1],
        sp.diff(Bz, t): -curl_E[2],
        sp.diff(Ex, t): (curl_B[0] - sp.diff(eps_rt, t) * Ex) / eps_rt,
        sp.diff(Ey, t): (curl_B[1] - sp.diff(eps_rt, t) * Ey) / eps_rt,
        sp.diff(Ez, t): (curl_B[2] - sp.diff(eps_rt, t) * Ez) / eps_rt,
    }

    g_M = D_vec.cross(B_vec)
    u_tot = sp.Rational(1, 2) * (D_vec.dot(E_vec) + B_vec.dot(B_vec))
    T_mat = sp.Matrix(3, 3, lambda i, j: D_vec[i] * E_vec[j] + B_vec[i] * B_vec[j] - (u_tot if i == j else 0))
    mom_ok = True
    for i in range(3):
        div_Ti = sum(sp.diff(T_mat[i, j], coords[j]) for j in range(3))
        res_i = sp.expand(
            sp.diff(g_M[i], t).subs(subs_maxwell)
            - div_Ti
            - sp.Rational(1, 2) * E_vec.dot(E_vec) * sp.diff(eps_rt, coords[i])
            + E_vec[i] * div_D
            + B_vec[i] * div_B
        )
        if res_i != 0:
            mom_ok = False

    # (2) Inhomogeneous Poynting-work & magnetic helicity balance laws
    energy_res = sp.simplify(
        sp.diff(u_tot, t).subs(subs_maxwell)
        + _sym_div(E_vec.cross(B_vec), coords)
        + sp.Rational(1, 2) * sp.diff(eps_rt, t) * E_vec.dot(E_vec)
    )
    Ax = sp.Function("Ax")(x, y, z, t)
    Ay = sp.Function("Ay")(x, y, z, t)
    Az = sp.Function("Az")(x, y, z, t)
    A_vec = sp.Matrix([Ax, Ay, Az])
    E_g = -sp.diff(A_vec, t)
    B_g = _sym_curl(A_vec, coords)
    hel_res = sp.simplify(
        sp.diff(A_vec.dot(B_g), t) + _sym_div(E_g.cross(A_vec), coords) + 2 * E_g.dot(B_g)
    )
    inhom_balance_ok = (energy_res == 0) and (hel_res == 0)

    # (3) Spatial Fresnel reflection helicity flip (lambda = +1 -> -1) & topological dilution
    n1, n2, w_s = sp.symbols("n1 n2 omega", positive=True)
    r_f, t_f = sp.symbols("r_f t_f")
    k1, k2 = n1 * w_s, n2 * w_s
    e_plus = sp.Matrix([1, sp.I, 0]) / sp.sqrt(2)

    E_inc = e_plus * sp.exp(sp.I * (k1 * z - w_s * t))
    E_ref = r_f * e_plus * sp.exp(sp.I * (-k1 * z - w_s * t))
    E_trn = t_f * e_plus * sp.exp(sp.I * (k2 * z - w_s * t))

    B_inc = _sym_curl(E_inc, coords) / (sp.I * w_s)
    B_ref = _sym_curl(E_ref, coords) / (sp.I * w_s)
    B_trn = _sym_curl(E_trn, coords) / (sp.I * w_s)

    eq_E = sp.simplify(((E_inc[0] + E_ref[0] - E_trn[0]).subs(z, 0)) * sp.exp(sp.I * w_s * t))
    eq_B = sp.simplify(((B_inc[0] + B_ref[0] - B_trn[0]).subs(z, 0)) * sp.exp(sp.I * w_s * t))
    sol_rt = sp.solve([eq_E, eq_B], [r_f, t_f])
    r_expr = sp.simplify(sol_rt[r_f])
    t_expr = sp.simplify(sol_rt[t_f])

    hel_inc_ok = all(sp.simplify(c) == 0 for c in (_sym_curl(E_inc, coords) - k1 * E_inc))
    hel_trn_ok = all(sp.simplify(c) == 0 for c in (_sym_curl(E_trn, coords) - k2 * E_trn))
    hel_ref_flip_ok = all(sp.simplify(c) == 0 for c in (_sym_curl(E_ref, coords) + k1 * E_ref))
    flux_ok = sp.simplify(r_expr**2 + (n2 / n1) * t_expr**2 - 1) == 0
    dilution_ok = sp.simplify((1 - r_expr**2) / (1 + r_expr**2) - (2 * n1 * n2) / (n1**2 + n2**2)) == 0
    fresnel_helicity_ok = (
        sp.simplify(r_expr - (n1 - n2) / (n1 + n2)) == 0
        and sp.simplify(t_expr - 2 * n1 / (n1 + n2)) == 0
        and hel_inc_ok
        and hel_trn_ok
        and hel_ref_flip_ok
        and flux_ok
        and dilution_ok
    )

    # (4) Coordinate-free 3D Fourier helical projection B_pm = 0.5*(B_perp +/- i k_hat x B_perp)
    kx = sp.Symbol("kx", real=True, nonzero=True)
    ky, kz = sp.symbols("ky kz", real=True)
    k_mag = sp.sqrt(kx**2 + ky**2 + kz**2)
    k_vec = sp.Matrix([kx, ky, kz])
    k_hat = k_vec / k_mag
    vrx, vry, vrz, vix, viy, viz = sp.symbols("vrx vry vrz vix viy viz", real=True)
    v_cplx = sp.Matrix([vrx + sp.I * vix, vry + sp.I * viy, vrz + sp.I * viz])
    B_perp = k_vec.cross(v_cplx)
    B_plus = sp.Rational(1, 2) * (B_perp + sp.I * k_hat.cross(B_perp))
    B_minus = sp.Rational(1, 2) * (B_perp - sp.I * k_hat.cross(B_perp))

    eig_plus = [sp.simplify(c) for c in (sp.I * k_vec.cross(B_plus) - k_mag * B_plus)]
    eig_minus = [sp.simplify(c) for c in (sp.I * k_vec.cross(B_minus) + k_mag * B_minus)]
    recon_ok = all(sp.simplify(c) == 0 for c in (B_plus + B_minus - B_perp))
    parseval_res = sp.simplify((B_plus.H * B_plus + B_minus.H * B_minus - B_perp.H * B_perp)[0])
    orthog_res = sp.simplify((B_plus.H * B_minus)[0])
    fft_hel_proj_ok = (
        all(c == 0 for c in eig_plus)
        and all(c == 0 for c in eig_minus)
        and recon_ok
        and (parseval_res == 0)
        and (orthog_res == 0)
    )

    # (5) Discrete Yee div_h(B) == 0 & radiation-gauge tracking across discontinuous edge eps_e
    h, dt = sp.symbols("h dt", positive=True)
    D_edges = sp.symbols("Dx00 Dx10 Dx01 Dx11 Dy00 Dy10 Dy01 Dy11 Dz00 Dz10 Dz01 Dz11")
    e_edges = sp.symbols("ex00 ex10 ex01 ex11 ey00 ey10 ey01 ey11 ez00 ez10 ez01 ez11", positive=True)
    Ex00, Ex10, Ex01, Ex11, Ey00, Ey10, Ey01, Ey11, Ez00, Ez10, Ez01, Ez11 = [
        d_i / e_i for d_i, e_i in zip(D_edges, e_edges)
    ]
    cBx0 = ((Ez01 - Ez00) - (Ey01 - Ey00)) / h
    cBx1 = ((Ez11 - Ez10) - (Ey11 - Ey10)) / h
    cBy0 = ((Ex01 - Ex00) - (Ez10 - Ez00)) / h
    cBy1 = ((Ex11 - Ex10) - (Ez11 - Ez01)) / h
    cBz0 = ((Ey10 - Ey00) - (Ex10 - Ex00)) / h
    cBz1 = ((Ey11 - Ey01) - (Ex11 - Ex01)) / h
    div_curl_inhom = sp.simplify(((cBx1 - cBx0) + (cBy1 - cBy0) + (cBz1 - cBz0)) / h)

    Az00, Az01, Ay00_a, Ay01_a = sp.symbols("Az00 Az01 Ay00_a Ay01_a")
    Bx_prev = ((Az01 - Az00) - (Ay01_a - Ay00_a)) / h
    Bx_next = Bx_prev - dt * cBx0
    Bx_from_A = (((Az01 - dt * Ez01) - (Az00 - dt * Ez00)) - ((Ay01_a - dt * Ey01) - (Ay00_a - dt * Ey00))) / h
    yee_slab_gauge_ok = (div_curl_inhom == 0) and (sp.simplify(Bx_next - Bx_from_A) == 0)

    checks = {
        "inhom_minkowski_momentum_and_helmholtz_force": mom_ok,
        "inhom_poynting_energy_and_helicity_balance": inhom_balance_ok,
        "fresnel_spatial_reflection_helicity_flip_and_dilution": fresnel_helicity_ok,
        "fourier_3d_helical_eigenmode_projection_parseval": fft_hel_proj_ok,
        "discrete_yee_divB_and_gauge_across_slab_jump": yee_slab_gauge_ok,
    }
    for name, ok in checks.items():
        if not ok:
            raise AssertionError(f"Symbolic slab identity check failed: {name}")
    return checks


# =============================================================================
# 2. Pure Physics Diagnostic Kernels (3D Helical FFT, Momentum, Leakage)
# =============================================================================


def compute_helical_kspace_diagnostics(
    Bx_c: np.ndarray,
    By_c: np.ndarray,
    Bz_c: np.ndarray,
    dx: float,
) -> dict[str, float]:
    """Exact 3D rFFT curl-eigenmode decomposition of real B into +1/-1 helicity sectors."""
    n = Bx_c.shape[0]
    Bhat_x = np.fft.rfftn(Bx_c)
    Bhat_y = np.fft.rfftn(By_c)
    Bhat_z = np.fft.rfftn(Bz_c)

    k1d = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    kr1d = 2.0 * np.pi * np.fft.rfftfreq(n, d=dx)
    Kx, Ky, Kz = np.meshgrid(k1d, k1d, kr1d, indexing="ij")
    K2 = Kx**2 + Ky**2 + Kz**2
    Kmag = np.sqrt(K2)
    nonzero = Kmag > 0.0

    # Hermitian rfftn degeneracy weights: 1 for kz=0 and Nyquist, 2 for interior kz > 0
    w_rfft = np.full(Bhat_x.shape, 2.0, dtype=np.float64)
    w_rfft[:, :, 0] = 1.0
    if n % 2 == 0:
        w_rfft[:, :, -1] = 1.0

    inv_K = np.zeros_like(Kmag)
    inv_K[nonzero] = 1.0 / Kmag[nonzero]
    kh_x, kh_y, kh_z = Kx * inv_K, Ky * inv_K, Kz * inv_K

    kdotB = kh_x * Bhat_x + kh_y * Bhat_y + kh_z * Bhat_z
    Bpx = Bhat_x - kdotB * kh_x
    Bpy = Bhat_y - kdotB * kh_y
    Bpz = Bhat_z - kdotB * kh_z

    cx = kh_y * Bpz - kh_z * Bpy
    cy = kh_z * Bpx - kh_x * Bpz
    cz = kh_x * Bpy - kh_y * Bpx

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
        np.max(np.abs((mag_p2[nonzero] + mag_m2[nonzero]) - mag_tot2[nonzero]))
        / max(float(np.max(mag_tot2[nonzero])), 1e-30)
    )

    U_plus = float(np.sum(w_rfft[nonzero] * mag_p2[nonzero]))
    U_minus = float(np.sum(w_rfft[nonzero] * mag_m2[nonzero]))
    U_tot = max(U_plus + U_minus, 1e-30)
    chi_minus = U_minus / U_tot
    chirality_purity = (U_plus - U_minus) / U_tot

    w_tot = w_rfft[nonzero] * mag_tot2[nonzero]
    w_tot_sum = max(float(np.sum(w_tot)), 1e-30)
    kz_share = float(np.sum(w_tot * (Kz[nonzero] ** 2 / K2[nonzero])) / w_tot_sum)
    k_mean = float(np.sum(w_tot * Kmag[nonzero]) / w_tot_sum)

    return {
        "chi_minus": chi_minus,
        "chirality_purity": chirality_purity,
        "kz_asymmetry": kz_share,
        "kz_backward_frac": 1.0 - kz_share,
        "k_mean": k_mean,
        "parseval_err": parseval_err,
    }


def _compute_cell_centered_E_D(
    Ex: np.ndarray, Ey: np.ndarray, Ez: np.ndarray,
    Dx: np.ndarray, Dy: np.ndarray, Dz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Average Yee edge fields (E, D) symmetrically to cell centers (N, N, N)."""
    Ex_c = 0.25 * (Ex[:, :-1, :-1] + Ex[:, 1:, :-1] + Ex[:, :-1, 1:] + Ex[:, 1:, 1:])
    Ey_c = 0.25 * (Ey[:-1, :, :-1] + Ey[1:, :, :-1] + Ey[:-1, :, 1:] + Ey[1:, :, 1:])
    Ez_c = 0.25 * (Ez[:-1, :-1, :] + Ez[1:, :-1, :] + Ez[:-1, 1:, :] + Ez[1:, 1:, :])

    Dx_c = 0.25 * (Dx[:, :-1, :-1] + Dx[:, 1:, :-1] + Dx[:, :-1, 1:] + Dx[:, 1:, 1:])
    Dy_c = 0.25 * (Dy[:-1, :, :-1] + Dy[1:, :, :-1] + Dy[:-1, :, 1:] + Dy[1:, :, 1:])
    Dz_c = 0.25 * (Dz[:-1, :-1, :] + Dz[1:, :-1, :] + Dz[:-1, 1:, :] + Dz[1:, 1:, :])
    return Ex_c, Ey_c, Ez_c, Dx_c, Dy_c, Dz_c


def _compute_poynting_box_flux(
    Ex_c: np.ndarray, Ey_c: np.ndarray, Ez_c: np.ndarray,
    Bx_c: np.ndarray, By_c: np.ndarray, Bz_c: np.ndarray,
    dx: float,
    margin: int = 2,
) -> tuple[float, float, float]:
    """Compute outward Poynting flux across the 6 faces of inner box [m : N-m]^3."""
    m = margin
    s = slice(m, -m)
    dA = dx * dx

    Sx_hi = Ey_c[-1 - m, s, s] * Bz_c[-1 - m, s, s] - Ez_c[-1 - m, s, s] * By_c[-1 - m, s, s]
    Sx_lo = Ey_c[m, s, s] * Bz_c[m, s, s] - Ez_c[m, s, s] * By_c[m, s, s]
    flux_x = float(np.sum(Sx_hi - Sx_lo) * dA)

    Sy_hi = Ez_c[s, -1 - m, s] * Bx_c[s, -1 - m, s] - Ex_c[s, -1 - m, s] * Bz_c[s, -1 - m, s]
    Sy_lo = Ez_c[s, m, s] * Bx_c[s, m, s] - Ex_c[s, m, s] * Bz_c[s, m, s]
    flux_y = float(np.sum(Sy_hi - Sy_lo) * dA)

    Sz_hi = Ex_c[s, s, -1 - m] * By_c[s, s, -1 - m] - Ey_c[s, s, -1 - m] * Bx_c[s, s, -1 - m]
    Sz_lo = Ex_c[s, s, m] * By_c[s, s, m] - Ey_c[s, s, m] * Bx_c[s, s, m]
    flux_z = float(np.sum(Sz_hi - Sz_lo) * dA)

    flux_lat = flux_x + flux_y
    return flux_z + flux_lat, flux_z, flux_lat


# =============================================================================
# 3. Instrumented 3D Yee FDTD Runner (Imports Solver Kernels from hopfion_fdtd)
# =============================================================================


def _summarize_run(
    grid_cfg: hf.YeeGridConfig,
    med_cfg: hf.MediumConfig,
    times: np.ndarray,
    U_arr: np.ndarray,
    U_E_arr: np.ndarray,
    U_B_arr: np.ndarray,
    H_m_arr: np.ndarray,
    ratio_arr: np.ndarray,
    diag_steps: list[int],
    f_core_s: list[float],
    f_slab_s: list[float],
    f_neg_s: list[float],
    P_Mz_s: list[float],
    P_Az_s: list[float],
    flux_tot_s: list[float],
    flux_z_s: list[float],
    flux_lat_s: list[float],
    divB_max_arr: np.ndarray,
    divB_drift_arr: np.ndarray,
    curlA_err_arr: np.ndarray,
    fft_steps: list[int],
    fft_times: list[float],
    chi_minus_series: list[float],
    kz_asym_series: list[float],
    kz_back_series: list[float],
    k_mean_series: list[float],
    max_parseval_err: float,
    n_late: int,
    late_start: int,
) -> dict[str, Any]:
    """Assemble full time-series output and cycle-averaged summary dictionary."""
    d_idx = np.asarray(diag_steps, dtype=int)
    d_t = times[d_idx]
    f_core_arr = np.asarray(f_core_s, dtype=np.float64)
    f_slab_arr = np.asarray(f_slab_s, dtype=np.float64)
    f_neg_arr = np.asarray(f_neg_s, dtype=np.float64)
    P_Mz_arr = np.asarray(P_Mz_s, dtype=np.float64)
    P_Az_arr = np.asarray(P_Az_s, dtype=np.float64)
    flux_tot_arr = np.asarray(flux_tot_s, dtype=np.float64)
    flux_z_arr = np.asarray(flux_z_s, dtype=np.float64)
    flux_lat_arr = np.asarray(flux_lat_s, dtype=np.float64)

    # Exact trapezoidal cumulative radiation leakage over diagnostic timestamps
    dt_d = np.diff(d_t, prepend=d_t[0])
    U_leak_tot = np.cumsum(0.5 * (flux_tot_arr + np.roll(flux_tot_arr, 1)) * dt_d)
    U_leak_z = np.cumsum(0.5 * (flux_z_arr + np.roll(flux_z_arr, 1)) * dt_d)
    U_leak_lat = np.cumsum(0.5 * (flux_lat_arr + np.roll(flux_lat_arr, 1)) * dt_d)
    U_leak_tot[0] = U_leak_z[0] = U_leak_lat[0] = 0.0
    leak_rate_arr = flux_tot_arr / np.maximum(U_arr[d_idx], 1e-30)

    late_sl = slice(late_start, len(times))
    d_late_mask = d_idx >= late_start
    fft_steps_arr = np.asarray(fft_steps, dtype=int)
    fft_late_mask = fft_steps_arr >= late_start
    chi_arr = np.asarray(chi_minus_series, dtype=np.float64)
    kz_asym_arr = np.asarray(kz_asym_series, dtype=np.float64)
    kz_back_arr = np.asarray(kz_back_series, dtype=np.float64)
    k_mean_arr = np.asarray(k_mean_series, dtype=np.float64)

    pre_mur_mask = d_t <= 3.0 + 1e-9
    p_mz_init = float(P_Mz_arr[0])
    p_mz_pre_drift = float(np.max(np.abs(P_Mz_arr[pre_mur_mask] / p_mz_init - 1.0)))
    p_mz_over_U_init = abs(p_mz_init) / max(float(U_arr[0]), 1e-30)
    p_mz_over_U_late = float(np.mean(np.abs(P_Mz_arr[d_late_mask]) / np.maximum(U_arr[d_idx[d_late_mask]], 1e-30)))
    curlA_rel_max = float(np.max(curlA_err_arr) / max(float(np.sqrt(np.max(U_arr))), 1.0))

    return {
        "medium": med_cfg, "grid": grid_cfg, "t": times, "diag_t": d_t,
        "U": U_arr, "U_E": U_E_arr, "U_B": U_B_arr, "H_m": H_m_arr, "ratio": ratio_arr,
        "f_core": f_core_arr, "f_slab": f_slab_arr, "f_neg": f_neg_arr,
        "P_Mz": P_Mz_arr, "P_Az": P_Az_arr,
        "flux_tot": flux_tot_arr, "flux_z": flux_z_arr, "flux_lat": flux_lat_arr,
        "U_leak_tot": U_leak_tot, "U_leak_z": U_leak_z, "U_leak_lat": U_leak_lat,
        "leak_rate": leak_rate_arr,
        "fft_t": np.asarray(fft_times, dtype=np.float64),
        "chi_minus": chi_arr, "kz_asym": kz_asym_arr, "kz_back": kz_back_arr, "k_mean": k_mean_arr,
        "max_parseval_err": max_parseval_err,
        "max_divB": float(np.max(divB_max_arr)),
        "max_divB_drift": float(np.max(divB_drift_arr)),
        "max_curlA_err": float(np.max(curlA_err_arr)),
        "max_curlA_rel": curlA_rel_max,
        "n_late": n_late,
        "summary": {
            "label": med_cfg.name, "mode": med_cfg.mode,
            "z_slab": np.inf if med_cfg.slab_half_width is None else float(med_cfg.slab_half_width),
            "U0": float(U_arr[0]), "U_end": float(U_arr[-1]), "U_gain": float(U_arr[-1] / U_arr[0]),
            "Hm0": float(H_m_arr[0]), "Hm_end": float(H_m_arr[-1]),
            "Hm_late_peak_gain": float(np.max(H_m_arr[late_sl]) / H_m_arr[0]),
            "ratio_late_mean": float(np.mean(ratio_arr[late_sl])),
            "ratio_late_std": float(np.std(ratio_arr[late_sl])),
            "chi_minus_init": float(chi_arr[0]), "chi_minus_late": float(np.mean(chi_arr[fft_late_mask])),
            "f_neg_late": float(np.mean(f_neg_arr[d_late_mask])),
            "kz_asym_init": float(kz_asym_arr[0]), "kz_asym_late": float(np.mean(kz_asym_arr[fft_late_mask])),
            "kz_back_late": float(np.mean(kz_back_arr[fft_late_mask])),
            "k_mean_late": float(np.mean(k_mean_arr[fft_late_mask])),
            "P_Mz_pre_drift": p_mz_pre_drift,
            "P_Mz_over_U_init": p_mz_over_U_init, "P_Mz_over_U_late": p_mz_over_U_late,
            "f_core_init": float(f_core_arr[0]), "f_core_late": float(np.mean(f_core_arr[d_late_mask])),
            "f_slab_late": float(np.mean(f_slab_arr[d_late_mask])),
            "U_leak_end": float(U_leak_tot[-1]), "U_leak_over_U0": float(U_leak_tot[-1] / U_arr[0]),
            "U_leak_z_frac": float(U_leak_z[-1] / max(U_leak_tot[-1], 1e-30)),
            "leak_rate_late": float(np.mean(leak_rate_arr[d_late_mask])),
            "max_divB": float(np.max(divB_max_arr)), "max_divB_drift": float(np.max(divB_drift_arr)),
            "max_curlA_rel": curlA_rel_max,
        },
    }


def _advance_e_and_mur(
    Ex: np.ndarray, Ey: np.ndarray, Ez: np.ndarray,
    Dx: np.ndarray, Dy: np.ndarray, Dz: np.ndarray,
    Bx: np.ndarray, By: np.ndarray, Bz: np.ndarray,
    slab_z_masks: tuple[np.ndarray, np.ndarray] | None,
    mur_nm1: dict[str, np.ndarray],
    med_cfg: hf.MediumConfig,
    h: float, dt: float, step: int,
) -> dict[str, np.ndarray]:
    """Perform Ampere-Maxwell interior update, constitutive E=D/eps(z,t), and 2nd-order Mur ABC."""
    mur_n = hf._extract_mur_slabs(Ex, Ey, Ez)
    cEx, cEy, cEz = hf.yee_curl_b_interior(Bx, By, Bz, h)
    Dx[:, 1:-1, 1:-1] += dt * cEx
    Dy[1:-1, :, 1:-1] += dt * cEy
    Dz[1:-1, 1:-1, :] += dt * cEz

    eps_np1 = med_cfg.eps_scalar((step + 1) * dt)
    inv_eps = 1.0 / eps_np1
    if slab_z_masks is None:
        np.multiply(Dx[:, 1:-1, 1:-1], inv_eps, out=Ex[:, 1:-1, 1:-1])
        np.multiply(Dy[1:-1, :, 1:-1], inv_eps, out=Ey[1:-1, :, 1:-1])
        np.multiply(Dz[1:-1, 1:-1, :], inv_eps, out=Ez[1:-1, 1:-1, :])
    else:
        mz_node_bool, mz_cell_bool = slab_z_masks
        inv_z_node = np.where(mz_node_bool, inv_eps, 1.0)[None, None, 1:-1]
        inv_z_cell = np.where(mz_cell_bool, inv_eps, 1.0)[None, None, :]
        np.multiply(Dx[:, 1:-1, 1:-1], inv_z_node, out=Ex[:, 1:-1, 1:-1])
        np.multiply(Dy[1:-1, :, 1:-1], inv_z_node, out=Ey[1:-1, :, 1:-1])
        np.multiply(Dz[1:-1, 1:-1, :], inv_z_cell, out=Ez[1:-1, 1:-1, :])

    s_bnd = med_cfg.boundary_wave_speed((step + 0.5) * dt) * dt / h
    hf._apply_mur_abc_slabs(Ex, Ey, Ez, mur_n, mur_nm1, s_bnd)
    hf._sync_boundary_d(Dx, Dy, Dz, Ex, Ey, Ez, 1.0 if med_cfg.mode == "ptc_slab" else eps_np1)
    return mur_n


def run_slab_fdtd_diagnostics(
    grid_cfg: hf.YeeGridConfig,
    med_cfg: hf.MediumConfig,
    n_steps: int = 200,
    r_core: float = 2.0,
    diag_stride: int = 5,
    fft_stride: int = 20,
    base_init: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run 3D Yee FDTD using hopfion_fdtd kernels with full spatial-symmetry diagnostics."""
    h, dt, dV, n = grid_cfg.dx, grid_cfg.dt, grid_cfg.dV, grid_cfg.n_cells
    inv_h = 1.0 / h

    nodes, centers = hf._yee_coordinates(grid_cfg)
    if med_cfg.mode == "ptc_slab":
        hw = med_cfg.slab_half_width if med_cfg.slab_half_width is not None else 2.5
        mz_node_bool = np.abs(nodes) <= hw
        mz_cell_bool = np.abs(centers) <= hw
        slab_z_masks: tuple[np.ndarray, np.ndarray] | None = (mz_node_bool, mz_cell_bool)
    else:
        slab_z_masks = None

    if base_init is None:
        st = hf.initialize_hopfion_yee(grid_cfg, med_cfg)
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

    buf_a, buf_b = np.empty((n, n, n)), np.empty((n, n, n))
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

    diag_steps: list[int] = []
    f_core_s, f_slab_s, f_neg_s, P_Mz_s, P_Az_s = [], [], [], [], []
    flux_tot_s, flux_z_s, flux_lat_s = [], [], []
    fft_steps: list[int] = []
    fft_times: list[float] = []
    chi_s, kza_s, kzb_s, km_s = [], [], [], []
    max_parseval_err = 0.0

    period_est = np.pi / med_cfg.omega_p if med_cfg.omega_p > 0 else 2.5
    n_late = max(10, int(round(period_est / dt)))
    late_start = max(0, n_steps - n_late)

    for step in range(n_steps):
        t_n = step * dt
        times[step] = t_n
        do_diag = (step == 0) or (step == n_steps - 1) or (step % diag_stride == 0)
        do_fft = (step == 0) or (step == n_steps - 1) or (step % fft_stride == 0) or (step >= late_start and step % 4 == 0)

        u_e = 0.5 * dV * (
            hf._vdot_edge_trapz(Dx, Ex, 0) + hf._vdot_edge_trapz(Dy, Ey, 1) + hf._vdot_edge_trapz(Dz, Ez, 2)
        )
        Ax -= dt * Ex
        Ay -= dt * Ey
        Az -= dt * Ez

        if do_diag:
            Bx_p = 0.5 * (Bx[:-1, :, :] + Bx[1:, :, :])
            By_p = 0.5 * (By[:, :-1, :] + By[:, 1:, :])
            Bz_p = 0.5 * (Bz[:, :, :-1] + Bz[:, :, 1:])

        cBx, cBy, cBz = hf.yee_curl_e(Ex, Ey, Ez, h)
        u_b = 0.5 * dV * (
            (hf._vdot_face_trapz(Bx, Bx, 0) - dt * hf._vdot_face_trapz(Bx, cBx, 0))
            + (hf._vdot_face_trapz(By, By, 1) - dt * hf._vdot_face_trapz(By, cBy, 1))
            + (hf._vdot_face_trapz(Bz, Bz, 2) - dt * hf._vdot_face_trapz(Bz, cBz, 2))
        )
        Bx -= dt * cBx
        By -= dt * cBy
        Bz -= dt * cBz
        U_E_arr[step], U_B_arr[step], U_arr[step] = u_e, u_b, u_e + u_b

        if do_diag or do_fft:
            H_m_half, hm_dens, Bx_c, By_c, Bz_c = hf.compute_cell_helicity_and_B(Ax, Ay, Az, Bx, By, Bz, dV)
        else:
            H_m_half = hf._fast_helicity_integral(Ax, Ay, Az, Bx, By, Bz, buf_a, buf_b, dV)
        H_m_sync = 0.5 * (H_m_prev + H_m_half)
        H_m_arr[step], ratio_arr[step], H_m_prev = H_m_sync, H_m_sync / max(U_arr[step], 1e-30), H_m_half

        if do_diag:
            diag_steps.append(step)
            f_neg_s.append(float(np.sum(np.abs(hm_dens[hm_dens < 0.0]))) / max(float(np.sum(np.abs(hm_dens))), 1e-30))
            Bx_n, By_n, Bz_n = 0.5 * (Bx_p + Bx_c), 0.5 * (By_p + By_c), 0.5 * (Bz_p + Bz_c)
            Ex_c, Ey_c, Ez_c, Dx_c, Dy_c, Dz_c = _compute_cell_centered_E_D(Ex, Ey, Ez, Dx, Dy, Dz)
            u_cell = 0.5 * (Dx_c * Ex_c + Dy_c * Ey_c + Dz_c * Ez_c + Bx_n**2 + By_n**2 + Bz_n**2)
            u_ctot = max(float(np.sum(u_cell)), 1e-30)
            f_core_s.append(float(np.sum(u_cell[core_mask])) / u_ctot)
            f_slab_s.append(float(np.sum(u_cell[slab_cell_mask])) / u_ctot)
            P_Mz_s.append(float(np.sum(Dx_c * By_n - Dy_c * Bx_n) * dV))
            P_Az_s.append(float(np.sum(Ex_c * By_n - Ey_c * Bx_n) * dV))
            ftot, fz, flat = _compute_poynting_box_flux(Ex_c, Ey_c, Ez_c, Bx_n, By_n, Bz_n, h, margin=2)
            flux_tot_s.append(ftot)
            flux_z_s.append(fz)
            flux_lat_s.append(flat)

        if do_fft:
            kd = compute_helical_kspace_diagnostics(Bx_c, By_c, Bz_c, h)
            fft_steps.append(step)
            fft_times.append(t_n + 0.5 * dt)
            chi_s.append(kd["chi_minus"])
            kza_s.append(kd["kz_asymmetry"])
            kzb_s.append(kd["kz_backward_frac"])
            km_s.append(kd["k_mean"])
            max_parseval_err = max(max_parseval_err, kd["parseval_err"])

        np.subtract(Bx[1:, :, :], Bx[:-1, :, :], out=buf_a)
        np.subtract(By[:, 1:, :], By[:, :-1, :], out=buf_b)
        buf_a += buf_b
        np.subtract(Bz[:, :, 1:], Bz[:, :, :-1], out=buf_b)
        buf_a += buf_b
        buf_a *= inv_h
        divB_max_arr[step] = float(np.max(np.abs(buf_a)))
        np.subtract(buf_a, divB0, out=buf_b)
        divB_drift_arr[step] = float(np.max(np.abs(buf_b)))

        if step == 0 or step == n_steps - 1 or (step % 15 == 0):
            cAx, cAy, cAz = hf.yee_curl_e(Ax, Ay, Az, h)
            curlA_err_arr[step] = max(
                float(np.max(np.abs(Bx - cAx))),
                float(np.max(np.abs(By - cAy))),
                float(np.max(np.abs(Bz - cAz))),
            )

        mur_nm1 = _advance_e_and_mur(
            Ex, Ey, Ez, Dx, Dy, Dz, Bx, By, Bz, slab_z_masks, mur_nm1, med_cfg, h, dt, step
        )

    return _summarize_run(
        grid_cfg, med_cfg, times, U_arr, U_E_arr, U_B_arr, H_m_arr, ratio_arr,
        diag_steps, f_core_s, f_slab_s, f_neg_s, P_Mz_s, P_Az_s,
        flux_tot_s, flux_z_s, flux_lat_s, divB_max_arr, divB_drift_arr, curlA_err_arr,
        fft_steps, fft_times, chi_s, kza_s, kzb_s, km_s, max_parseval_err, n_late, late_start,
    )


def run_ptc_slab_comparison(
    n_cells: int = 64,
    n_steps: int = 200,
    slab_half_widths: tuple[float, ...] = (1.0, 2.0, 3.5),
    eps_base: float = 4.0,
    mod_depth: float = 0.45,
    omega_p: float = 1.25,
    parallel: bool = True,
) -> dict[str, Any]:
    """Run controlled comparison of ptc_full vs. ptc_slab(z_slab in {1.0, 2.0, 3.5} L_0)."""
    grid_cfg = hf.YeeGridConfig(n_cells=n_cells, domain_size=12.8, courant=0.50, chirality=1)

    media: list[hf.MediumConfig] = [
        hf.MediumConfig(
            name="PTC Full Volume",
            mode="ptc_full",
            eps_base=eps_base,
            mod_depth=mod_depth,
            omega_p=omega_p,
            slab_half_width=None,
        )
    ]
    for zw in slab_half_widths:
        media.append(
            hf.MediumConfig(
                name=f"PTC Slab (z_slab={zw:.1f} L_0)",
                mode="ptc_slab",
                eps_base=eps_base,
                mod_depth=mod_depth,
                omega_p=omega_p,
                slab_half_width=float(zw),
            )
        )

    floquet = hf.compute_ptc_floquet_spectrum(media[0])
    # All 4 runs share identical eps(0) at the core; initialize hopfion fields once via hopfion_fdtd
    base_init = hf.initialize_hopfion_yee(grid_cfg, media[0])
    run_fn = lambda m: run_slab_fdtd_diagnostics(grid_cfg, m, n_steps=n_steps, base_init=base_init)

    if parallel and len(media) > 1:
        with ThreadPoolExecutor(max_workers=min(len(media), 4)) as ex:
            results_list = list(ex.map(run_fn, media))
    else:
        results_list = [run_fn(m) for m in media]

    results = {"ptc_full": results_list[0]}
    for zw, res in zip(slab_half_widths, results_list[1:]):
        results[f"slab_{zw:.1f}"] = res

    return {
        "grid": grid_cfg,
        "floquet": floquet,
        "slab_half_widths": slab_half_widths,
        "order": ["ptc_full"] + [f"slab_{zw:.1f}" for zw in slab_half_widths],
        "results": results,
    }


# =============================================================================
# 4. Conservation, Solver Consistency & Physics Verification Suite
# =============================================================================


def verify_conservation(
    sym_checks: dict[str, bool],
    exp: dict[str, Any],
) -> dict[str, Any]:
    """Assert symbolic, CFL, solver-equivalence, div_h(B), gauge, and slab symmetry-breaking checks."""
    grid: hf.YeeGridConfig = exp["grid"]
    floquet: dict[str, Any] = exp["floquet"]
    results: dict[str, dict[str, Any]] = exp["results"]
    order: list[str] = exp["order"]

    g_chk = hf.YeeGridConfig(n_cells=24, domain_size=12.8, courant=0.50, chirality=1)
    m_chk = hf.MediumConfig(name="chk", mode="ptc_slab", eps_base=4.0, mod_depth=0.45, omega_p=1.25, slab_half_width=2.0)
    r_ref = hf.run_fdtd_simulation(g_chk, m_chk, n_steps=12)
    r_ins = run_slab_fdtd_diagnostics(g_chk, m_chk, n_steps=12)
    solver_match_err = max(
        float(np.max(np.abs(r_ref["U"] - r_ins["U"]))),
        float(np.max(np.abs(r_ref["H_m"] - r_ins["H_m"]))),
        float(np.max(np.abs(r_ref["ratio"] - r_ins["ratio"]))),
    )

    cfl_lim = grid.cfl_limit
    max_s_all = max(grid.courant / float(np.sqrt(results[k]["medium"].eps_min())) for k in order)
    max_divB_abs = max(results[k]["max_divB"] for k in order)
    max_divB_drift = max(results[k]["max_divB_drift"] for k in order)
    max_curlA_rel = max(results[k]["max_curlA_rel"] for k in order)
    max_parseval = max(results[k]["max_parseval_err"] for k in order)

    full_sum = results["ptc_full"]["summary"]
    slab_keys = [k for k in order if k != "ptc_full"]
    slab_sums = [results[k]["summary"] for k in slab_keys]
    max_chi_init = max(results[k]["summary"]["chi_minus_init"] for k in order)

    p_drift_full = full_sum["P_Mz_pre_drift"]
    min_p_drift_slab = min(s["P_Mz_pre_drift"] for s in slab_sums)
    momentum_broken_ok = (min_p_drift_slab > 3.0 * max(p_drift_full, 1e-4))

    chi_full_late = full_sum["chi_minus_late"]
    min_chi_slab_late = min(s["chi_minus_late"] for s in slab_sums)
    max_chi_slab_late = max(s["chi_minus_late"] for s in slab_sums)
    helicity_mixing_ok = (min_chi_slab_late > chi_full_late) and (max_chi_slab_late > 2.0 * max(chi_full_late, 1e-4))

    inv_k_peak = 1.0 / float(floquet["k_peak"])
    full_ratio_rel_err = abs(full_sum["ratio_late_mean"] - inv_k_peak) / inv_k_peak
    max_ratio_shift = max(abs(s["ratio_late_mean"] - full_sum["ratio_late_mean"]) for s in slab_sums)

    thin_sum = results[slab_keys[0]]["summary"]
    thick_sum = results[slab_keys[-1]]["summary"]
    gain_ordering_ok = (full_sum["U_gain"] > thin_sum["U_gain"]) and (thick_sum["U_gain"] > thin_sum["U_gain"])
    leakage_detected_ok = all(s["U_leak_end"] > 0.0 for s in slab_sums)

    checks: list[tuple[str, bool, str]] = [
        ("SymPy symbolic slab identities (5/5)", all(sym_checks.values()), "all residuals == 0"),
        ("Solver equivalence vs hopfion_fdtd.run_fdtd_simulation", solver_match_err < 1e-12, f"max diff={solver_match_err:.2e}"),
        ("CFL stability across all media (S_max < 1/sqrt(3))", max_s_all < cfl_lim, f"S_max={max_s_all:.4f} < {cfl_lim:.5f}"),
        ("Discrete |div_h(B)| < 1e-13 across all runs", max_divB_abs < 1e-13, f"max={max_divB_abs:.3e}"),
        ("Discrete div_h(B) drift < 1e-13 across all runs", max_divB_drift < 1e-13, f"max={max_divB_drift:.3e}"),
        ("Radiation-gauge |B - curl_h(A)| tracking (all runs)", max_curlA_rel < 1e-12, f"max rel={max_curlA_rel:.3e}"),
        ("3D FFT helical Parseval identity (all runs)", max_parseval < 1e-13, f"max err={max_parseval:.3e}"),
        ("Initial hopfion chirality purity chi_-(0) < 1e-2", max_chi_init < 1e-2, f"max chi_-(0)={max_chi_init:.4e}"),
        ("Uniform PTC <H_m/U>_late vs Floquet 1/k_peak", full_ratio_rel_err < 0.10,
         f"<H_m/U>={full_sum['ratio_late_mean']:.4f} vs {inv_k_peak:.4f} (rel={full_ratio_rel_err:.2%})"),
        ("Slab spatial boundaries break Minkowski P_{M,z}", momentum_broken_ok,
         f"pre-Mur drift: full={p_drift_full:.2%}, slabs>={min_p_drift_slab:.2%}"),
        ("Slab spatial reflections mix opposite helicities", helicity_mixing_ok,
         f"chi_- late: full={chi_full_late:.4f}, slabs=[{min_chi_slab_late:.4f}, {max_chi_slab_late:.4f}]"),
        ("Finite-slab gain suppression vs full-volume PTC", gain_ordering_ok and leakage_detected_ok,
         f"U_gain: z=1.0({thin_sum['U_gain']:.2f}x) < z=3.5({thick_sum['U_gain']:.2f}x), full={full_sum['U_gain']:.2f}x"),
    ]

    return {
        "all_passed": all(ok for _, ok, _ in checks),
        "checks": checks,
        "solver_match_err": solver_match_err,
        "max_divB_abs": max_divB_abs,
        "max_divB_drift": max_divB_drift,
        "max_curlA_rel": max_curlA_rel,
        "max_ratio_shift": max_ratio_shift,
    }


# =============================================================================
# 5. 2-Panel Publication Comparison Figure & CLI Entry Point
# =============================================================================


def plot_ptc_slab_comparison(
    exp: dict[str, Any],
    verif: dict[str, Any],
    output_path: Path,
) -> Path:
    """Save 2-panel comparison figure: (a) Energy/Helicity & Trapping, (b) <H_m/U> & Mixing."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=200, constrained_layout=True)

    order, results, floquet = exp["order"], exp["results"], exp["floquet"]
    inv_k_peak = 1.0 / float(floquet["k_peak"])
    styles = {
        "ptc_full": {"color": "#111111", "label": r"Full PTC ($\infty$)", "lw": 2.3},
        "slab_3.5": {"color": "#1f77b4", "label": r"Slab $z_{\mathrm{slab}}=3.5\,L_0$", "lw": 2.0},
        "slab_2.0": {"color": "#ff7f0e", "label": r"Slab $z_{\mathrm{slab}}=2.0\,L_0$", "lw": 2.0},
        "slab_1.0": {"color": "#d62728", "label": r"Slab $z_{\mathrm{slab}}=1.0\,L_0$", "lw": 2.0},
    }
    plot_order = ["ptc_full"] + list(reversed([k for k in order if k != "ptc_full"]))

    ax0 = axes[0]
    y_max = 10.0
    for key in plot_order:
        r, st = results[key], styles[key]
        u_norm = r["U"] / r["U"][0]
        hm_norm = np.maximum(r["H_m"] / r["H_m"][0], 1e-4)
        y_max = max(y_max, float(np.max(u_norm)))
        ax0.semilogy(r["t"], u_norm, color=st["color"], lw=st["lw"], ls="-", label=st["label"])
        ax0.semilogy(r["t"], hm_norm, color=st["color"], lw=1.3, ls="--", alpha=0.78)
    ax0.axhline(1.0, color="#777777", lw=0.9, ls=":")
    ax0.set_ylim(0.025, 3.2 * y_max)
    ax0.set_xlabel(r"Time $t$ ($L_0 / c$)", fontsize=10.5)
    ax0.set_ylabel(r"Normalized $U(t)/U_0$ (solid) & $H_m(t)/H_{m0}$ (dashed)", fontsize=10.0)
    ax0.set_title(r"(a) Parametric Gain Suppression & Boundary Leakage vs. $z_{\mathrm{slab}}$", fontsize=11.0)
    ax0.grid(True, which="both", alpha=0.25)
    ax0.legend(loc="upper left", fontsize=8.3, framealpha=0.92)

    ins0 = ax0.inset_axes([0.50, 0.07, 0.46, 0.33])
    x_pos = np.arange(len(plot_order))
    short_lbls = ["Full" if k == "ptc_full" else f"{results[k]['summary']['z_slab']:.1f}" for k in plot_order]
    f_core_vals = [100.0 * results[k]["summary"]["f_core_late"] for k in plot_order]
    bars = ins0.bar(x_pos, f_core_vals, width=0.58, color=[styles[k]["color"] for k in plot_order], alpha=0.88)
    for b, v in zip(bars, f_core_vals):
        ins0.text(b.get_x() + b.get_width() / 2.0, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0)
    ins0.set_xticks(x_pos)
    ins0.set_xticklabels(short_lbls, fontsize=7.5)
    ins0.set_xlabel(r"$z_{\mathrm{slab}} / L_0$", fontsize=7.8)
    ins0.set_ylabel(r"Core $f_{\mathrm{core}}$ (%)", fontsize=7.5)
    ins0.set_ylim(0.0, max(f_core_vals) * 1.32 + 3.0)
    ins0.set_title(r"Late-Time Core Trapping ($r \leq 2 L_0$)", fontsize=7.8)
    ins0.grid(True, axis="y", alpha=0.25)
    ins0.tick_params(labelsize=7.3)

    ax1 = axes[1]
    for key in plot_order:
        r, st = results[key], styles[key]
        w_cyc = r["n_late"]
        ratio_avg = np.convolve(r["ratio"], np.ones(w_cyc) / w_cyc, mode="valid")
        t_avg = r["t"][w_cyc // 2 : w_cyc // 2 + ratio_avg.size]
        ax1.plot(t_avg, ratio_avg, color=st["color"], lw=st["lw"], label=st["label"])
        ax1.plot(r["t"], r["ratio"], color=st["color"], lw=0.7, alpha=0.14)
    ax1.axhline(0.5, color="#444444", lw=1.1, ls="--", label=r"Vacuum $1/2$")
    ax1.axhline(inv_k_peak, color="#9467bd", lw=1.2, ls="-.", label=rf"Floquet $1/k_p={inv_k_peak:.3f}$")
    ax1.set_ylim(0.02, 0.62)
    ax1.set_xlabel(r"Time $t$ ($L_0 / c$)", fontsize=10.5)
    ax1.set_ylabel(r"1-Cycle Avg. Topological Ratio $\langle H_m(t) / U(t) \rangle$", fontsize=10.0)
    ax1.set_title(r"(b) Topological Ratio Dilution & Opposite-Helicity Mixing", fontsize=11.0)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", fontsize=7.9, framealpha=0.92, ncol=2)

    ins1 = ax1.inset_axes([0.08, 0.08, 0.45, 0.31])
    for key in plot_order:
        r, st = results[key], styles[key]
        ins1.plot(r["fft_t"], 100.0 * r["chi_minus"], color=st["color"], lw=1.6, marker="o", ms=2.2)
    ins1.set_xlabel(r"$t$ ($L_0/c$)", fontsize=7.6)
    ins1.set_ylabel(r"$\chi_-$ (%)", fontsize=7.6)
    ins1.set_title(r"Opposite-Helicity Mixing $\chi_-(t) = U_{B,-}/U_B$", fontsize=7.7)
    ins1.grid(True, alpha=0.25)
    ins1.tick_params(labelsize=7.2)

    div_m, div_e = f"{verif['max_divB_drift']:.1e}".split("e")
    g_m, g_e = f"{verif['max_curlA_rel']:.1e}".split("e")
    badge = (
        f"$\\max|\\Delta\\nabla_h\\cdot\\mathbf{{B}}| = {div_m}\\times 10^{{{int(div_e)}}}$\n"
        f"$\\max|\\mathbf{{B}}-\\nabla_h\\times\\mathbf{{A}}|_\\mathrm{{rel}} = {g_m}\\times 10^{{{int(g_e)}}}$"
    )
    ax1.text(
        0.98, 0.04, badge, transform=ax1.transAxes, va="bottom", ha="right", fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#f7f9fc", "edgecolor": "#99aabb", "alpha": 0.92},
    )

    grid, med = exp["grid"], results["ptc_full"]["medium"]
    fig.suptitle(
        rf"Spatial Symmetry Breaking in Finite PTC Slabs ({grid.n_cells}$^3$ Yee FDTD, "
        rf"$\varepsilon_b={med.eps_base:.1f}, m={med.mod_depth:.2f}, \omega_p={med.omega_p:.2f}$)",
        fontsize=12.0, fontweight="bold",
    )
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Controlled 3D Yee FDTD comparison of full-volume PTC vs. finite-thickness PTC slabs."
    )
    parser.add_argument("--grid", type=int, default=64, help="Cubic grid size N (default: 64)")
    parser.add_argument("--steps", type=int, default=200, help="Number of FDTD steps (default: 200)")
    parser.add_argument("--serial", action="store_true", help="Disable ProcessPoolExecutor parallelism")
    args = parser.parse_args(argv)

    print("=" * 94)
    print("PTC SPATIAL SYMMETRY-BREAKING EXPERIMENT: UNIFORM PTC vs. FINITE-THICKNESS PTC SLABS")
    print("=" * 94)

    print("\n[1] SymPy Symbolic Verification (All residuals reduced to exact 0):")
    sym_checks = verify_symbolic_slab_identities()
    for name, ok in sym_checks.items():
        print(f"    {'PASS' if ok else 'FAIL'}  {name}")

    print(f"\n[2] Running 3D Yee FDTD ({args.grid}^3, {args.steps} steps): ptc_full vs. z_slab in {{1.0, 2.0, 3.5}} L_0...")
    exp = run_ptc_slab_comparison(
        n_cells=args.grid,
        n_steps=args.steps,
        slab_half_widths=(1.0, 2.0, 3.5),
        parallel=not args.serial,
    )
    floq = exp["floquet"]
    print(f"    Floquet k-gap: [{floq['k_gap_bounds'][0]:.3f}, {floq['k_gap_bounds'][1]:.3f}] L_0^-1, "
          f"k_peak = {floq['k_peak']:.3f}, 1/k_peak = {1.0/floq['k_peak']:.4f}, gamma_max = {floq['gamma_max']:.5f}")

    print("\n[3] Quantitative Comparison Table (Late-Time Cycle-Averaged Over Final Modulation Period):")
    hdr = (
        f"    {'Config':<26s} | {'U/U0':>7s} | {'<H/U>':>6s} | {'chi_-':>7s} | {'f_neg':>6s} | "
        f"{'dP_M(pre)':>9s} | {'<kz^2/k2>':>9s} | {'f_core':>6s} | {'U_leak/U0':>9s} | {'z_leak%':>7s}"
    )
    print(hdr)
    print("    " + "-" * (len(hdr) - 4))
    for key in exp["order"]:
        s = exp["results"][key]["summary"]
        print(
            f"    {s['label']:<26s} | {s['U_gain']:6.2f}x | {s['ratio_late_mean']:6.4f} | "
            f"{100*s['chi_minus_late']:6.2f}% | {100*s['f_neg_late']:5.2f}% | "
            f"{100*s['P_Mz_pre_drift']:8.2f}% | {s['kz_asym_late']:9.4f} | "
            f"{100*s['f_core_late']:5.1f}% | {s['U_leak_over_U0']:9.2f} | {100*s['U_leak_z_frac']:6.1f}%"
        )

    print("\n    Per-Run Exact Divergence, Radiation-Gauge & Confinement Audit:")
    for key in exp["order"]:
        s = exp["results"][key]["summary"]
        print(
            f"    {s['label']:<26s} | max|div_h B|={s['max_divB']:.3e} | "
            f"max|d(div_h B)|={s['max_divB_drift']:.3e} | max|B-curl_h A|_rel={s['max_curlA_rel']:.3e} | "
            f"f_slab={100*s['f_slab_late']:.1f}% | Gamma_leak={s['leak_rate_late']:.4f}"
        )

    print("\n[4] Conservation & Spatial Symmetry-Breaking Verification Summary:")
    verif = verify_conservation(sym_checks, exp)
    for label, ok, detail in verif["checks"]:
        print(f"    [{'PASS' if ok else 'FAIL'}] {label:<54s} | {detail}")

    fig_path = Path(__file__).resolve().parents[2] / "figures" / "hopfion_ptc_slab_comparison.png"
    plot_ptc_slab_comparison(exp, verif, fig_path)
    print(f"\n[5] 2-panel comparison figure saved: {fig_path}")
    print("=" * 94)

    if not verif["all_passed"]:
        print("OVERALL STATUS: FAIL (one or more conservation/verification checks failed)")
        return 1
    print("OVERALL STATUS: PASS (all symbolic, conservation, and slab symmetry-breaking checks passed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())






