"""Standalone 3D Yee-ADE Grid-Convergence Audit for the Super-Light-Line Anapole vs. (2, 3) Trefoil.

Performs a 3-level spatial/temporal grid-refinement audit (64^3, 96^3, 128^3) at fixed
physical domain L = 12.8 L_0, Courant S = 0.40, and exact physical end time T = 20.0 L_0/c
inside the open causal Drude-Lorentz photonic time-crystal (PTC) slab at gamma / omega_0 = 0.02:

  - Grid Level 1 (64^3) : dx = 0.2000 L_0, dt = 0.08000 L_0/c, 250 steps ( 6.3 cells / lambda_eff)
  - Grid Level 2 (96^3) : dx = 0.1333 L_0, dt = 0.05333 L_0/c, 375 steps ( 9.4 cells / lambda_eff)
  - Grid Level 3 (128^3): dx = 0.1000 L_0, dt = 0.04000 L_0/c, 500 steps (12.6 cells / lambda_eff)

At each resolution:
  1. Re-calibrates minor core width a_core(dx) of super-light-line anapole N12_R200
     (N = 12, M = 6, R_0 = 2.00 L_0, k_phi = 3.000 = 1.200 k_vac) via 1D brentq so discrete
     RMS k_eff = 5.000 L_0^-1 stays locked as dx -> 0.
  2. Evaluates both headline geometries across unmodulated leakage (m = 0.00) and three
     threshold-bracketing modulation depths at gamma / omega_0 = 0.02:
       * N12_R200 anapole   : m in {0.00, 0.13, 0.155, 0.18}
       * (2, 3) trefoil     : m in {0.00, 0.28, 0.31, 0.34}
  3. Extracts m_crit(dx) via log-linear interpolation of ln(U_EM(T) / U_EM(0)) = 0 at exact
     t = T = 20.0000 L_0/c, measures unmodulated Poynting leakage (Phi_z/U_0, Phi_lat/U_0)
     on a fixed vacuum box (|x|, |y| = 6.00 L_0, |z| = 3.60 L_0), verifies |div_h(B)| < 1e-12
     and CFL < 1 on every run, and computes 2nd-order O(dx^2) Richardson extrapolation
     m_crit(dx -> 0) and threshold reduction Delta m_crit = m_crit^trefoil - m_crit^N12_R200.

Reuses unmodified physics kernels from:
  - src/topology_ptc/hopfion_fdtd.py
  - src/topology_ptc/torus_knot_ptc.py
  - src/topology_ptc/torus_knot_causal_ptc.py
  - src/topology_ptc/anapole_vortex_ring_ptc.py

Units & Conventions
-------------------
- Natural Heaviside-Lorentz units: c = eps_0 = mu_0 = 1, L_0 = 1 (so H = B).
- Temporal / radiation gauge: Phi = 0, dA/dt = -E, B = curl(A).
- Open causal Drude-Lorentz PTC slab (smooth C^1 raised-cosine, 2nd-order Mur ABC):
    * z_slab = 2.6 L_0, taper delta_z = 0.6 L_0; lateral h_xy = 5.4 L_0, delta_xy = 0.8 L_0.
    * eps_inf_slab = 1.5, omega_0 = 3.5, omega_p0^2 = 15.0, Omega_mod = 5.0
      (omega_knot = 2.5 => eps_DL(2.5) = 4.000, k_peak = 5.000 L_0^-1), gamma/omega_0 = 0.02.
- Fixed vacuum Poynting box: |x|, |y| = 6.00 L_0, |z| = 3.60 L_0 (exact shared Yee nodes
  across 64^3, 96^3, and 128^3; outside slab support and >= 2 cells inside Mur boundaries).

Paper Provenance
----------------
- K. S. Yee, IEEE Trans. Antennas Propag. 14(3), 302-307 (1966);
  G. Mur, IEEE Trans. Electromagn. Compat. EMC-23(4), 377-382 (1981).
- A. Taflove & S. C. Hagness, Computational Electrodynamics: FDTD (3rd ed., 2005), Ch. 4 & 9.
- L. F. Richardson, Phil. Trans. R. Soc. Lond. A 210, 307-357 (1911).
- A. E. Miroshnichenko et al., Nat. Commun. 6, 8069 (2015);
  N. Papasimakis et al., Nat. Mater. 15, 263 (2016).
- E. Lustig et al., Optica 5, 1390 (2018); M. Lyubarov et al., Science 377, 425 (2022);
  D. M. Solis, R. Kastner & N. Engheta, Photonics Res. 9, 1842 (2021).
- Repository baselines: Entry #9 and Entry #10 in docs/LAB_NOTEBOOK.md,
  src/topology_ptc/torus_knot_causal_ptc.py, and src/topology_ptc/anapole_vortex_ring_ptc.py.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
import os
from pathlib import Path
import sys
import time
from typing import Any, Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy.optimize import brentq
import sympy as sp

try:
    from . import anapole_vortex_ring_ptc as avr
    from . import hopfion_fdtd as hf
    from . import torus_knot_causal_ptc as tkc
    from . import torus_knot_ptc as tkp
except ImportError:
    import anapole_vortex_ring_ptc as avr
    import hopfion_fdtd as hf
    import torus_knot_causal_ptc as tkc
    import torus_knot_ptc as tkp

DEFAULT_FIG_PATH = Path(__file__).resolve().parents[2] / "figures" / "anapole_grid_convergence.png"

DOMAIN_SIZE = 12.8
COURANT = 0.40
END_TIME = 20.0
GAMMA_RATIO = 0.02
K_TARGET = 5.0
LAMBDA_EFF = 2.0 * np.pi / K_TARGET
POYNTING_XY_TARGET = 6.0
POYNTING_Z_TARGET = 3.6

ANAPOLE_CFG = avr.AnapoleRingConfig(n_vortices=12, r0=2.00, sigma=1.0, k_target=K_TARGET)
ANAPOLE_M_VALUES: tuple[float, ...] = (0.00, 0.13, 0.155, 0.18)
TREFOIL_M_VALUES: tuple[float, ...] = (0.00, 0.28, 0.31, 0.34)


@dataclass(frozen=True)
class GridLevelSpec:
    """Exact grid-refinement level with fixed L = 12.8 L_0, S = 0.40, T = 20.0 L_0/c."""

    n_cells: int
    n_steps: int
    max_workers: int = 1
    domain_size: float = DOMAIN_SIZE
    courant: float = COURANT

    @property
    def dx(self) -> float:
        return self.domain_size / self.n_cells

    @property
    def dt(self) -> float:
        return self.courant * self.dx

    @property
    def t_end(self) -> float:
        return self.n_steps * self.dt

    @property
    def cells_per_lambda(self) -> float:
        return LAMBDA_EFF / self.dx

    def to_yee_config(self) -> hf.YeeGridConfig:
        return hf.YeeGridConfig(
            n_cells=self.n_cells,
            domain_size=self.domain_size,
            courant=self.courant,
            chirality=1,
        )


DEFAULT_GRID_LEVELS: tuple[GridLevelSpec, ...] = (
    GridLevelSpec(n_cells=64, n_steps=250, max_workers=4),
    GridLevelSpec(n_cells=96, n_steps=375, max_workers=1),
    GridLevelSpec(n_cells=128, n_steps=500, max_workers=1),
)


# =============================================================================
# 1. Mandatory SymPy Symbolic Verification Suite
# =============================================================================


def verify_symbolic_grid_convergence() -> dict[str, bool]:
    """Symbolically prove Richardson extrapolation, Yee O(dx^2) dispersion, T parity, and log-linear m_crit."""
    h, Q0, C2, C4 = sp.symbols("h Q0 C2 C4", real=True)
    r = sp.Rational(4, 3)  # h_96 / h_128 = (12.8/96) / (12.8/128) = 4/3

    def q_expr(hv: sp.Expr) -> sp.Expr:
        return Q0 + C2 * hv**2 + C4 * hv**4

    # (1) 2nd-order pairwise Richardson extrapolation for r = 4/3: cancels C2 * h^2 identically
    q_rich2 = sp.simplify((r**2 * q_expr(h) - q_expr(r * h)) / (r**2 - 1))
    rich2_exact = Q0 - sp.Rational(16, 9) * C4 * h**4
    q2_s, q3_s = sp.symbols("q2 q3", real=True)
    rich2_ok = (
        sp.simplify(q_rich2 - rich2_exact) == 0
        and sp.simplify(q_rich2.subs(C4, 0) - Q0) == 0
        and sp.simplify((r**2 * q3_s - q2_s) / (r**2 - 1) - (16 * q3_s - 9 * q2_s) / 7) == 0
    )

    # (2) 3-level quadratic-in-h^2 extrapolation on (2h, (4/3)h, h): cancels O(h^2) and O(h^4)
    hs = (2 * h, sp.Rational(4, 3) * h, h)
    xs = [hv**2 for hv in hs]
    q_rich4 = sp.Integer(0)
    for i in range(3):
        wi = sp.Integer(1)
        for j in range(3):
            if i != j:
                wi *= -xs[j] / (xs[i] - xs[j])
        q_rich4 += wi * q_expr(hs[i])
    rich4_ok = sp.simplify(q_rich4 - Q0) == 0

    # (3) Non-uniform 3-level convergence ratio for p = 2: (h1^2 - h2^2)/(h2^2 - h3^2) == 20/7
    ratio_p2 = sp.simplify((hs[0] ** 2 - hs[1] ** 2) / (hs[1] ** 2 - hs[2] ** 2))
    order_ratio_ok = sp.simplify(ratio_p2 - sp.Rational(20, 7)) == 0

    # (4) 3D staggered Yee numerical dispersion at fixed S = dt/dx: zero O(dx) error, leading O(dx^2)
    S_s, kx, ky, kz, dx_s = sp.symbols("S kx ky kz dx", positive=True)
    rhs_disp = (
        sp.sin(kx * dx_s / 2) ** 2
        + sp.sin(ky * dx_s / 2) ** 2
        + sp.sin(kz * dx_s / 2) ** 2
    )
    omega_num = (2 / (S_s * dx_s)) * sp.asin(S_s * sp.sqrt(rhs_disp))
    k_mag = sp.sqrt(kx**2 + ky**2 + kz**2)
    disp_ser = sp.series(omega_num / k_mag, dx_s, 0, 3).removeO()
    c1_coeff = sp.simplify(sp.diff(disp_ser, dx_s).subs(dx_s, 0))
    c2_coeff = sp.simplify(sp.Rational(1, 2) * sp.diff(disp_ser, dx_s, 2).subs(dx_s, 0))
    target_c2 = (S_s**2 * k_mag**4 - (kx**4 + ky**4 + kz**4)) / (24 * k_mag**2)
    yee_disp_ok = (
        sp.simplify(disp_ser.subs(dx_s, 0) - 1) == 0
        and c1_coeff == 0
        and sp.simplify(c2_coeff - target_c2) == 0
    )

    # (5) Exact physical end-time parity T = 20 L_0/c and shared Poynting box node integers
    L_r, S_r = sp.Rational(64, 5), sp.Rational(2, 5)
    parity_ok = True
    for n_g, n_st in ((64, 250), (96, 375), (128, 500)):
        dx_r = L_r / n_g
        dt_r = S_r * dx_r
        ix_lo_r = (L_r / 2 - sp.Rational(6, 1)) / dx_r
        iz_lo_r = (L_r / 2 - sp.Rational(18, 5)) / dx_r
        if n_st * dt_r != 20 or not ix_lo_r.is_integer or not iz_lo_r.is_integer:
            parity_ok = False

    # (6) Log-linear interpolation exact recovery of m_crit for U(T)/U(0) = exp(alpha*(m - m_c)*T)
    m0, m1, mc_s, alpha_s, T_s = sp.symbols("m0 m1 mc alpha T", real=True, positive=True)
    y0_s = sp.log(sp.exp(alpha_s * (m0 - mc_s) * T_s))
    y1_s = sp.log(sp.exp(alpha_s * (m1 - mc_s) * T_s))
    mc_interp = sp.simplify(m0 + (0 - y0_s) * (m1 - m0) / (y1_s - y0_s))
    loglin_ok = sp.simplify(mc_interp - mc_s) == 0

    checks = {
        "richardson_2nd_order_r4over3_cancels_O_dx2": rich2_ok,
        "richardson_3level_cancels_O_dx2_and_O_dx4": rich4_ok,
        "nonuniform_3level_p2_ratio_20_over_7": order_ratio_ok,
        "yee_3d_dispersion_second_order_O_dx2": yee_disp_ok,
        "exact_T20_parity_and_shared_poynting_nodes": parity_ok,
        "loglinear_m_crit_exact_exponential_recovery": loglin_ok,
    }
    for name, ok in checks.items():
        if not ok:
            raise AssertionError(f"Symbolic grid-convergence proof failed: {name}")
    return checks


# =============================================================================
# 2. Pure Analysis Kernels: Fixed Box, Discrete k_eff, Interpolation & Richardson
# =============================================================================


def build_fixed_poynting_box_spec(
    grid_cfg: hf.YeeGridConfig,
    cfg: tkc.CausalSlabConfig,
    xy_target: float = POYNTING_XY_TARGET,
    z_target: float = POYNTING_Z_TARGET,
) -> avr.PoyntingBoxSpec:
    """Place the vacuum Poynting monitor box at identical physical coordinates across resolutions."""
    nodes, _ = hf._yee_coordinates(grid_cfg)
    n = grid_cfg.n_cells
    ix_hi = int(np.argmin(np.abs(nodes - xy_target)))
    ix_lo = n - ix_hi
    iz_hi = int(np.argmin(np.abs(nodes - z_target)))
    iz_lo = n - iz_hi

    xy_actual = float(nodes[ix_hi])
    z_actual = float(nodes[iz_hi])
    z_slab_edge = cfg.slab_half_width + 0.5 * cfg.taper_width
    xy_slab_edge = (grid_cfg.half_domain - 1.0) + 0.4
    if not (xy_actual > xy_slab_edge and z_actual > z_slab_edge):
        raise ValueError(
            f"Poynting box (xy={xy_actual:.3f}, z={z_actual:.3f}) intersects slab support "
            f"(xy<={xy_slab_edge:.3f}, z<={z_slab_edge:.3f})."
        )
    if not (2 <= ix_lo < ix_hi <= n - 2 and 2 <= iz_lo < iz_hi <= n - 2):
        raise ValueError(f"Poynting box too close to Mur boundary: ix=({ix_lo},{ix_hi}), iz=({iz_lo},{iz_hi})")

    return avr.PoyntingBoxSpec(
        ix_lo=ix_lo, ix_hi=ix_hi, iy_lo=ix_lo, iy_hi=ix_hi,
        iz_lo=iz_lo, iz_hi=iz_hi, xy_coord=xy_actual, z_coord=z_actual,
    )


def compute_field_keff(
    Bx: np.ndarray,
    By: np.ndarray,
    Bz: np.ndarray,
    h: float,
) -> float:
    """Compute exact discrete RMS wavenumber k_eff = sqrt(int |curl_h^*(B)|^2 / int |B|^2)."""
    cBx, cBy, cBz = hf.yee_curl_b_interior(Bx, By, Bz, h)
    b_sq = (
        hf._vdot_face_trapz(Bx, Bx, 0)
        + hf._vdot_face_trapz(By, By, 1)
        + hf._vdot_face_trapz(Bz, Bz, 2)
    )
    cb_sq = float(np.vdot(cBx, cBx) + np.vdot(cBy, cBy) + np.vdot(cBz, cBz))
    return float(np.sqrt(cb_sq / max(b_sq, 1e-30)))


def calibrate_anapole_core_width_physical(
    grid_cfg: hf.YeeGridConfig,
    ring_cfg: avr.AnapoleRingConfig,
) -> tuple[float, float]:
    """Calibrate a_core via 1D brentq on the physical compact-torus branch (k_eff decreasing in a).

    For high-M rings at smaller R_0 (e.g. N=12, M=6, R_0=2.00), k_eff(a) is U-shaped because
    large a_core (> 0.65) leaks onto the cylindrical axis R -> 0 where M/R grows as dx shrinks.
    Bracketing strictly on the compact-torus descending branch a <= min(0.55, 0.28 * R_0)
    isolates the unique physical root smoothly across 64^3, 96^3, and 128^3.
    """
    k_pol_est = float(np.sqrt(max(ring_cfg.k_target**2 - ring_cfg.k_phi**2, 1.0)))
    a_guess = float(np.sqrt(8.0 / 3.0) / k_pol_est)
    a_lo = max(0.18, 0.55 * a_guess)
    a_hi = min(0.55, 0.28 * ring_cfg.r0)

    def _res(a_val: float) -> float:
        return avr.compute_discrete_keff(grid_cfg, ring_cfg, a_val) - ring_cfg.k_target

    f_lo, f_hi = _res(a_lo), _res(a_hi)
    if not (f_lo > 0.0 and f_hi < 0.0):
        raise ValueError(
            f"Physical-branch bracket failed at N={grid_cfg.n_cells}: "
            f"res({a_lo:.3f})={f_lo:+.4f}, res({a_hi:.3f})={f_hi:+.4f}"
        )
    a_opt = float(brentq(_res, a_lo, a_hi, xtol=1e-6, rtol=1e-6))
    k_opt = avr.compute_discrete_keff(grid_cfg, ring_cfg, a_opt)
    return a_opt, k_opt


def extract_m_crit_loglinear(m_vals: np.ndarray, u_gains: np.ndarray) -> dict[str, Any]:
    """Extract m_crit where ln(U_EM(T) / U_EM(0)) = 0 via log-linear interpolation."""
    m_arr = np.asarray(m_vals, dtype=np.float64)
    g_arr = np.asarray(u_gains, dtype=np.float64)
    order = np.argsort(m_arr)
    m_arr, g_arr = m_arr[order], g_arr[order]
    ln_g = np.log(np.maximum(g_arr, 1e-30))

    m_crit = float("nan")
    bracket: tuple[float, float] | None = None
    for j in range(1, m_arr.size):
        if ln_g[j - 1] <= 0.0 <= ln_g[j]:
            y0, y1 = float(ln_g[j - 1]), float(ln_g[j])
            if abs(y1 - y0) < 1e-15:
                m_crit = float(m_arr[j])
            else:
                m_crit = float(m_arr[j - 1] + (0.0 - y0) * (m_arr[j] - m_arr[j - 1]) / (y1 - y0))
            bracket = (float(m_arr[j - 1]), float(m_arr[j]))
            break

    nonzero_mask = m_arr > 0.0
    strict_triplet = False
    if bracket is not None and np.sum(nonzero_mask) >= 2:
        m_nz = m_arr[nonzero_mask]
        strict_triplet = (bracket[0] >= float(m_nz[0]) - 1e-12) and (bracket[1] <= float(m_nz[-1]) + 1e-12)
    return {"m_crit": m_crit, "bracket": bracket, "strict_triplet_bracket": bool(strict_triplet)}


def richardson_extrapolate_2nd(
    q_coarse: float, q_fine: float, dx_coarse: float, dx_fine: float
) -> float:
    """2nd-order O(dx^2) Richardson extrapolation from a coarse/fine grid pair."""
    r = dx_coarse / dx_fine
    return float((r * r * q_fine - q_coarse) / (r * r - 1.0))


def richardson_extrapolate_3level(
    q_vals: tuple[float, float, float], dx_vals: tuple[float, float, float]
) -> float:
    """3-level quadratic-in-dx^2 Richardson extrapolation canceling O(dx^2) and O(dx^4)."""
    xs = [float(dx) ** 2 for dx in dx_vals]
    total = 0.0
    for i in range(3):
        w_i = 1.0
        for j in range(3):
            if i != j:
                w_i *= -xs[j] / (xs[i] - xs[j])
        total += w_i * float(q_vals[i])
    return float(total)


def estimate_observed_order(
    q_vals: tuple[float, float, float], dx_vals: tuple[float, float, float]
) -> float:
    """Estimate observed order p solving (q1 - q2)/(q2 - q3) = (h1^p - h2^p)/(h2^p - h3^p)."""
    q1, q2, q3 = q_vals
    h1, h2, h3 = dx_vals
    d12, d23 = q1 - q2, q2 - q3
    if abs(d23) < 1e-14 or d12 * d23 <= 0.0:
        return float("nan")
    target = d12 / d23

    def _res(p_val: float) -> float:
        return (h1**p_val - h2**p_val) / (h2**p_val - h3**p_val) - target

    if _res(0.05) * _res(12.0) > 0.0:
        return float("nan")
    return float(brentq(_res, 0.05, 12.0, xtol=1e-6))


def analyze_three_level_convergence(
    q_vals: tuple[float, float, float], dx_vals: tuple[float, float, float]
) -> dict[str, float]:
    """Compute 2nd-order (96,128) & (64,128) Richardson, 3-level O(dx^4), p_obs, and h^2 fit."""
    q64, q96, q128 = q_vals
    h64, h96, h128 = dx_vals
    rich_96_128 = richardson_extrapolate_2nd(q96, q128, h96, h128)
    rich_64_128 = richardson_extrapolate_2nd(q64, q128, h64, h128)
    rich_3lvl = richardson_extrapolate_3level(q_vals, dx_vals)
    p_obs = estimate_observed_order(q_vals, dx_vals)
    slope, intercept = np.polyfit(
        np.array([h64**2, h96**2, h128**2]), np.array([q64, q96, q128]), 1
    )
    return {
        "q_64": float(q64), "q_96": float(q96), "q_128": float(q128),
        "rich2_96_128": rich_96_128, "rich2_64_128": rich_64_128, "rich4_3level": rich_3lvl,
        "p_obs": p_obs, "fit_h2_slope": float(slope), "fit_h2_intercept": float(intercept),
        "fine_pair_diff": float(abs(q128 - q96)), "rich_discrepancy": float(abs(rich_96_128 - rich_3lvl)),
    }


def verify_numerical_analysis_kernels() -> dict[str, bool]:
    """Cross-check Richardson & log-linear numerical helpers against exact analytical test functions."""
    dx_t = (0.20, 12.8 / 96.0, 0.10)
    q_exact, c2_t, c4_t = 0.1525, 0.42, -1.75
    q_quad = tuple(q_exact + c2_t * h**2 for h in dx_t)
    q_quart = tuple(q_exact + c2_t * h**2 + c4_t * h**4 for h in dx_t)
    r2 = richardson_extrapolate_2nd(q_quad[1], q_quad[2], dx_t[1], dx_t[2])
    p_q = estimate_observed_order(q_quad, dx_t)
    r4 = richardson_extrapolate_3level(q_quart, dx_t)
    ms = np.array([0.00, 0.13, 0.155, 0.18])
    mc_true = 0.151234
    mc_rec = extract_m_crit_loglinear(ms, np.exp(12.0 * (ms - mc_true)))
    checks = {
        "num_richardson_2nd_exact_on_O_dx2": abs(r2 - q_exact) < 1e-14,
        "num_observed_order_recovers_p2": abs(p_q - 2.0) < 1e-6,
        "num_richardson_3level_exact_on_O_dx4": abs(r4 - q_exact) < 1e-13,
        "num_loglinear_exact_on_exp_gain": (
            abs(mc_rec["m_crit"] - mc_true) < 1e-14 and mc_rec["strict_triplet_bracket"]
        ),
    }
    for name, ok in checks.items():
        if not ok:
            raise AssertionError(f"Numerical kernel self-test failed: {name}")
    return checks


# =============================================================================
# 3. Exact-T = 20.0 L_0/c Causal Drude-Lorentz Slab Runner (Reusing src/ Kernels)
# =============================================================================


def run_convergence_slab_fdtd(
    grid_cfg: hf.YeeGridConfig,
    cfg: tkc.CausalSlabConfig,
    base_init: dict[str, Any],
    n_steps: int,
    bc_mode: Literal["mur", "pec"] = "mur",
    box: avr.PoyntingBoxSpec | None = None,
    track_all_steps: bool = True,
) -> dict[str, Any]:
    """Evolve n_steps intervals through the src/ Yee-ADE slab solver and sample exact t = T."""
    t_wall0 = time.perf_counter()
    h, dt, dV, n = grid_cfg.dx, grid_cfg.dt, grid_cfg.dV, grid_cfg.n_cells
    inv_h, c_dt_h = 1.0 / h, dt / h
    st = tkc._init_slab_fdtd_state(grid_cfg, cfg, base_init, bc_mode)
    sx, sy, sz = st["sx"], st["sy"], st["sz"]
    Ax, Ay, Az = st["Ax"], st["Ay"], st["Az"]
    Bx, By, Bz = st["Bx"], st["By"], st["Bz"]
    Ex, Ey, Ez = st["Ex"], st["Ey"], st["Ez"]
    Dx, Dy, Dz = st["Dx"], st["Dy"], st["Dz"]
    mur_nm1 = st["mur_nm1"]

    g_half = 0.5 * cfg.gamma * dt
    c1_j, c2_j, w0_sq = (1.0 - g_half) / (1.0 + g_half), dt / (1.0 + g_half), cfg.omega_0**2
    if box is None:
        box = build_fixed_poynting_box_spec(grid_cfg, cfg)

    buf_a, buf_b = np.empty((n, n, n)), np.empty((n, n, n))
    tmp_x, tmp_y, tmp_z = np.empty_like(Ex), np.empty_like(Ey), np.empty_like(Ez)
    fx1, fx2 = np.empty_like(Bx), np.empty_like(Bx)
    fy1, fy2 = np.empty_like(By), np.empty_like(By)
    fz1, fz2 = np.empty_like(Bz), np.empty_like(Bz)
    ex1, ex2 = np.empty((n, n - 1, n - 1)), np.empty((n, n - 1, n - 1))
    ey1, ey2 = np.empty((n - 1, n, n - 1)), np.empty((n - 1, n, n - 1))
    ez1, ez2 = np.empty((n - 1, n - 1, n)), np.empty((n - 1, n - 1, n))

    n_pts = n_steps + 1
    times = np.zeros(n_pts)
    U_em_arr, H_m_arr = np.zeros(n_pts), np.zeros(n_pts)
    Phi_z_arr, Phi_lat_arr = np.zeros(n_pts), np.zeros(n_pts)
    divB_max_arr, curlA_err_arr = np.zeros(n_pts), np.zeros(n_pts)

    H_m_prev = hf._fast_helicity_integral(Ax, Ay, Az, Bx, By, Bz, buf_a, buf_b, dV)
    cum_z, cum_lat, p_z_prev, p_lat_prev = 0.0, 0.0, 0.0, 0.0

    for step in range(n_pts):
        t_n = step * dt
        times[step] = t_n
        need_eh = track_all_steps or (step in (0, n_steps - 1, n_steps))

        if need_eh:
            u_e = 0.5 * dV * (
                tkc._vdot_edge_weighted(Ex, Ex, st["einf_x"], tmp_x, 0)
                + tkc._vdot_edge_weighted(Ey, Ey, st["einf_y"], tmp_y, 1)
                + tkc._vdot_edge_weighted(Ez, Ez, st["einf_z"], tmp_z, 2)
            )
        else:
            u_e = 0.0
        np.multiply(Ex, dt, out=tmp_x); Ax -= tmp_x
        np.multiply(Ey, dt, out=tmp_y); Ay -= tmp_y
        np.multiply(Ez, dt, out=tmp_z); Az -= tmp_z

        b_box_prev = avr._sample_b_box_slabs(Bx, By, Bz, box)
        u_b = tkp._step_faraday_and_ub_inplace(
            Bx, By, Bz, Ex, Ey, Ez, fx1, fx2, fy1, fy2, fz1, fz2, c_dt_h, dV
        )
        U_em_arr[step] = u_e + u_b

        p_z, p_lat = avr._compute_poynting_box_flux(Ex, Ey, Ez, Bx, By, Bz, b_box_prev, box, h)
        if step > 0:
            cum_z += 0.5 * (p_z_prev + p_z) * dt
            cum_lat += 0.5 * (p_lat_prev + p_lat) * dt
        p_z_prev, p_lat_prev = p_z, p_lat
        Phi_z_arr[step], Phi_lat_arr[step] = cum_z, cum_lat

        if need_eh:
            H_m_half = hf._fast_helicity_integral(Ax, Ay, Az, Bx, By, Bz, buf_a, buf_b, dV)
            H_m_arr[step], H_m_prev = 0.5 * (H_m_prev + H_m_half), H_m_half

        np.subtract(Bx[1:, :, :], Bx[:-1, :, :], out=buf_a)
        np.subtract(By[:, 1:, :], By[:, :-1, :], out=buf_b); buf_a += buf_b
        np.subtract(Bz[:, :, 1:], Bz[:, :, :-1], out=buf_b); buf_a += buf_b; buf_a *= inv_h
        divB_max_arr[step] = float(np.max(np.abs(buf_a)))

        if step == 0 or step == n_steps or (step % 50 == 0):
            cAx, cAy, cAz = hf.yee_curl_e(Ax, Ay, Az, h)
            curlA_err_arr[step] = max(
                float(np.max(np.abs(Bx - cAx))),
                float(np.max(np.abs(By - cAy))),
                float(np.max(np.abs(Bz - cAz))),
            )

        if step == n_steps:
            break

        mur_n = hf._extract_mur_slabs(Ex, Ey, Ez) if bc_mode == "mur" else None
        tkc._step_causal_ade_interior(
            Ex, Ey, Ez, Dx, Dy, Dz, st["Px"], st["Py"], st["Pz"], st["Jx"], st["Jy"], st["Jz"],
            Bx, By, Bz, sx, sy, sz, st["inv_einf_x"], st["inv_einf_y"], st["inv_einf_z"],
            ex1, ex2, ey1, ey2, ez1, ez2, cfg.wp_sq_t(t_n), w0_sq, c1_j, c2_j, dt, c_dt_h, dV,
        )

        if bc_mode == "mur" and mur_n is not None and mur_nm1 is not None:
            hf._apply_mur_abc_slabs(Ex, Ey, Ez, mur_n, mur_nm1, c_dt_h)
            hf._sync_boundary_d(Dx, Dy, Dz, Ex, Ey, Ez, 1.0)
            mur_nm1 = mur_n

    elapsed = time.perf_counter() - t_wall0
    u0 = max(float(U_em_arr[0]), 1e-30)
    curlA_rel = float(np.max(curlA_err_arr) / max(float(np.sqrt(np.max(U_em_arr))), 1.0))
    cfl = tkc.compute_dl_cfl_ratio(cfg, grid_cfg)
    return {
        "cfg": cfg, "grid": grid_cfg, "box": box, "t": times,
        "U_em": U_em_arr, "H_m": H_m_arr, "Phi_z": Phi_z_arr, "Phi_lat": Phi_lat_arr,
        "max_divB": float(np.max(divB_max_arr)), "max_curlA_rel": curlA_rel,
        "cfl_ratio": cfl, "elapsed_s": elapsed,
        "summary": {
            "name": cfg.name, "m": cfg.mod_depth, "t_end": float(times[-1]),
            "U_0": float(U_em_arr[0]), "U_T": float(U_em_arr[-1]),
            "U_gain": float(U_em_arr[-1] / u0), "U_gain_prev_step": float(U_em_arr[-2] / u0),
            "Phi_z_norm": float(Phi_z_arr[-1] / u0), "Phi_lat_norm": float(Phi_lat_arr[-1] / u0),
            "Phi_rad_norm": float((Phi_z_arr[-1] + Phi_lat_arr[-1]) / u0),
            "H_m0": float(H_m_arr[0]), "H_mT": float(H_m_arr[-1]),
            "max_divB": float(np.max(divB_max_arr)), "max_curlA_rel": curlA_rel,
            "cfl_ratio": cfl, "elapsed_s": elapsed,
        },
    }


def run_solver_equivalence_audit(n_cells: int = 24, n_steps: int = 40) -> dict[str, float]:
    """Verify bit-for-bit match against src/topology_ptc/anapole_vortex_ring_ptc.py on steps 0..n_steps-1."""
    grid_a = hf.YeeGridConfig(n_cells=n_cells, domain_size=9.6, courant=COURANT, chirality=1)
    cfg_a = tkc.CausalSlabConfig(
        name="Equiv Audit", model="causal_dl", mod_depth=0.18, gamma_ratio=GAMMA_RATIO,
        slab_half_width=2.2, taper_width=0.6,
    )
    init_a = avr.build_anapole_yee_init(grid_a, ANAPOLE_CFG, omega_knot=avr.OMEGA_KNOT_REF, eps_eff=avr.EPS_EFF_REF)
    box_ref = avr.build_poynting_box_spec(grid_a, cfg_a)
    ref = avr.run_anapole_causal_slab_fdtd(
        grid_a, cfg_a, base_init=init_a, m_harm=None, r0=ANAPOLE_CFG.r0, n_steps=n_steps, bc_mode="mur"
    )
    conv = run_convergence_slab_fdtd(
        grid_a, cfg_a, base_init=init_a, n_steps=n_steps, bc_mode="mur", box=box_ref
    )
    u_diff = float(np.max(np.abs(ref["U_em"] - conv["U_em"][:n_steps])) / max(float(np.max(ref["U_em"])), 1e-30))
    hm_diff = float(
        np.max(np.abs(ref["H_m"] - conv["H_m"][:n_steps])) / max(float(np.max(np.abs(ref["H_m"]))), 1e-30)
    )
    return {"max_rel_U_diff": u_diff, "max_rel_Hm_diff": hm_diff}


# =============================================================================
# 4. Multi-Resolution Grid-Convergence Sweep Orchestration
# =============================================================================


def _m_tag(m_val: float) -> str:
    return f"m{int(round(1000.0 * m_val)):03d}"


def _run_geometry_sweep_at_level(
    level: GridLevelSpec,
    grid_cfg: hf.YeeGridConfig,
    box: avr.PoyntingBoxSpec,
    geom_label: str,
    m_values: tuple[float, ...],
    base_init: dict[str, Any],
    gamma_ratio: float,
    verbose: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run all modulation depths for one geometry at one grid level with controlled concurrency."""
    jobs = [
        (
            float(mv),
            tkc.CausalSlabConfig(
                name=f"{geom_label} N={level.n_cells} m={mv:.3f} g={gamma_ratio:.2f}",
                model="causal_dl", mod_depth=float(mv), gamma_ratio=gamma_ratio,
            ),
        )
        for mv in m_values
    ]

    def _exec(item: tuple[float, tkc.CausalSlabConfig]) -> tuple[str, dict[str, Any]]:
        mv, cfg = item
        res = run_convergence_slab_fdtd(
            grid_cfg, cfg, base_init=base_init, n_steps=level.n_steps,
            bc_mode="mur", box=box, track_all_steps=False,
        )
        if verbose:
            s = res["summary"]
            print(
                f"      {geom_label:<10s} m={mv:5.3f} | U(T)/U0={s['U_gain']:8.4f} | "
                f"Phi_z/U0={s['Phi_z_norm']:7.4f} | Phi_lat/U0={s['Phi_lat_norm']:7.4f} | "
                f"max|divB|={s['max_divB']:.2e} | CFL={s['cfl_ratio']:.4f} | {s['elapsed_s']:.1f}s",
                flush=True,
            )
        return _m_tag(mv), res

    workers = 1 if level.n_cells >= 96 else max(1, min(level.max_workers, len(jobs), os.cpu_count() or 1))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            pairs = list(ex.map(_exec, jobs))
    else:
        pairs = [_exec(item) for item in jobs]
    return dict(pairs)


def run_single_grid_level(
    level: GridLevelSpec,
    anapole_m_values: tuple[float, ...] = ANAPOLE_M_VALUES,
    trefoil_m_values: tuple[float, ...] = TREFOIL_M_VALUES,
    gamma_ratio: float = GAMMA_RATIO,
    verbose: bool = True,
) -> dict[str, Any]:
    """Calibrate N12_R200, run N12_R200 & (2,3) trefoil sweeps, and extract m_crit at one grid."""
    t0 = time.perf_counter()
    grid_cfg = level.to_yee_config()
    cfg_ref = tkc.CausalSlabConfig(name="ref", model="causal_dl", gamma_ratio=gamma_ratio)
    box = build_fixed_poynting_box_spec(grid_cfg, cfg_ref)
    workers_eff = 1 if level.n_cells >= 96 else max(1, min(level.max_workers, os.cpu_count() or 1))
    if verbose:
        print(
            f"\n  [Grid {level.n_cells}^3] dx={level.dx:.4f} L_0, dt={level.dt:.5f} L_0/c, "
            f"steps={level.n_steps}, T={level.t_end:.4f} L_0/c, "
            f"{level.cells_per_lambda:.2f} cells/lambda_eff, workers={workers_eff}, "
            f"box=(|x|,|y|={box.xy_coord:.2f}, |z|={box.z_coord:.2f})",
            flush=True,
        )

    t_cal = time.perf_counter()
    a_opt, _ = calibrate_anapole_core_width_physical(grid_cfg, ANAPOLE_CFG)
    anapole_init = avr.build_anapole_yee_init(
        grid_cfg, ANAPOLE_CFG, a_core=a_opt, omega_knot=avr.OMEGA_KNOT_REF, eps_eff=avr.EPS_EFF_REF
    )
    anapole_cal = {
        "a_core": float(anapole_init["a_core"]), "k_eff": float(anapole_init["k_eff"]),
        "k_pol_est": float(anapole_init["k_pol_est"]), "divB0_max": float(anapole_init["divB0_max"]),
        "divE0_max": float(anapole_init["divE0_max"]), "cal_s": time.perf_counter() - t_cal,
    }
    if verbose:
        print(
            f"    Calibrated N12_R200 via 1D brentq ({anapole_cal['cal_s']:.1f}s): "
            f"a_core={anapole_cal['a_core']:.5f} L_0, k_eff={anapole_cal['k_eff']:.5f} L_0^-1, "
            f"|divB0|={anapole_cal['divB0_max']:.2e}, |div*E0|={anapole_cal['divE0_max']:.2e}",
            flush=True,
        )
    anapole_runs = _run_geometry_sweep_at_level(
        level, grid_cfg, box, "N12_R200", anapole_m_values, anapole_init, gamma_ratio, verbose=verbose
    )
    del anapole_init
    gc.collect()

    trefoil_init = tkc.build_base_trefoil_init(grid_cfg, eps_eff=avr.EPS_EFF_REF, p=2, q=3)
    trefoil_cal = {
        "k_eff": compute_field_keff(trefoil_init["Bx"], trefoil_init["By"], trefoil_init["Bz"], grid_cfg.dx),
        "divB0_max": float(
            np.max(np.abs(hf.yee_div_b(trefoil_init["Bx"], trefoil_init["By"], trefoil_init["Bz"], grid_cfg.dx)))
        ),
    }
    if verbose:
        print(
            f"    Initialized (2,3) Trefoil: discrete k_eff={trefoil_cal['k_eff']:.5f} L_0^-1, "
            f"|divB0|={trefoil_cal['divB0_max']:.2e}",
            flush=True,
        )
    trefoil_runs = _run_geometry_sweep_at_level(
        level, grid_cfg, box, "Trefoil", trefoil_m_values, trefoil_init, gamma_ratio, verbose=verbose
    )
    del trefoil_init
    gc.collect()

    anapole_gains = np.array([anapole_runs[_m_tag(mv)]["summary"]["U_gain"] for mv in anapole_m_values])
    trefoil_gains = np.array([trefoil_runs[_m_tag(mv)]["summary"]["U_gain"] for mv in trefoil_m_values])
    mc_anapole = extract_m_crit_loglinear(np.asarray(anapole_m_values), anapole_gains)
    mc_trefoil = extract_m_crit_loglinear(np.asarray(trefoil_m_values), trefoil_gains)
    delta_mc = float(mc_trefoil["m_crit"] - mc_anapole["m_crit"])
    reduction_pct = 100.0 * delta_mc / max(mc_trefoil["m_crit"], 1e-30)
    if verbose:
        print(
            f"    => [{level.n_cells}^3 Extracted] m_crit(Trefoil)={mc_trefoil['m_crit']:.4f}, "
            f"m_crit(N12_R200)={mc_anapole['m_crit']:.4f}, "
            f"Delta m_crit={delta_mc:+.4f} (-{reduction_pct:.1f}%) "
            f"[level time: {time.perf_counter() - t0:.1f}s]",
            flush=True,
        )
    return {
        "level": level, "grid": grid_cfg, "box": box, "workers_used": workers_eff,
        "anapole_m_values": np.asarray(anapole_m_values, dtype=np.float64),
        "trefoil_m_values": np.asarray(trefoil_m_values, dtype=np.float64),
        "anapole_cal": anapole_cal, "trefoil_cal": trefoil_cal,
        "anapole_runs": anapole_runs, "trefoil_runs": trefoil_runs,
        "anapole_gains": anapole_gains, "trefoil_gains": trefoil_gains,
        "m_crit_anapole": mc_anapole, "m_crit_trefoil": mc_trefoil,
        "delta_m_crit": delta_mc, "reduction_pct": reduction_pct, "elapsed_s": time.perf_counter() - t0,
    }


def run_grid_convergence_audit(
    levels: tuple[GridLevelSpec, ...] = DEFAULT_GRID_LEVELS,
    gamma_ratio: float = GAMMA_RATIO,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the full grid-convergence audit, solver-equivalence check, and Richardson analysis."""
    equiv_audit = run_solver_equivalence_audit(n_cells=24, n_steps=40)
    m_bulk_verified = avr.verify_bulk_floquet_floor(gamma_ratio=gamma_ratio)
    level_results = {
        lvl.n_cells: run_single_grid_level(lvl, gamma_ratio=gamma_ratio, verbose=verbose)
        for lvl in levels
    }

    richardson: dict[str, dict[str, float]] = {}
    if all(n in level_results for n in (64, 96, 128)):
        dx_t = (
            level_results[64]["level"].dx,
            level_results[96]["level"].dx,
            level_results[128]["level"].dx,
        )
        ns = (64, 96, 128)
        series_map: dict[str, tuple[float, float, float]] = {
            "a_core": (
                level_results[64]["anapole_cal"]["a_core"],
                level_results[96]["anapole_cal"]["a_core"],
                level_results[128]["anapole_cal"]["a_core"],
            ),
            "k_eff_anapole": (
                level_results[64]["anapole_cal"]["k_eff"],
                level_results[96]["anapole_cal"]["k_eff"],
                level_results[128]["anapole_cal"]["k_eff"],
            ),
            "k_eff_trefoil": (
                level_results[64]["trefoil_cal"]["k_eff"],
                level_results[96]["trefoil_cal"]["k_eff"],
                level_results[128]["trefoil_cal"]["k_eff"],
            ),
            "phi_z_anapole": (
                level_results[64]["anapole_runs"]["m000"]["summary"]["Phi_z_norm"],
                level_results[96]["anapole_runs"]["m000"]["summary"]["Phi_z_norm"],
                level_results[128]["anapole_runs"]["m000"]["summary"]["Phi_z_norm"],
            ),
            "phi_lat_anapole": (
                level_results[64]["anapole_runs"]["m000"]["summary"]["Phi_lat_norm"],
                level_results[96]["anapole_runs"]["m000"]["summary"]["Phi_lat_norm"],
                level_results[128]["anapole_runs"]["m000"]["summary"]["Phi_lat_norm"],
            ),
            "phi_z_trefoil": (
                level_results[64]["trefoil_runs"]["m000"]["summary"]["Phi_z_norm"],
                level_results[96]["trefoil_runs"]["m000"]["summary"]["Phi_z_norm"],
                level_results[128]["trefoil_runs"]["m000"]["summary"]["Phi_z_norm"],
            ),
            "phi_lat_trefoil": (
                level_results[64]["trefoil_runs"]["m000"]["summary"]["Phi_lat_norm"],
                level_results[96]["trefoil_runs"]["m000"]["summary"]["Phi_lat_norm"],
                level_results[128]["trefoil_runs"]["m000"]["summary"]["Phi_lat_norm"],
            ),
            "m_crit_trefoil": (
                level_results[64]["m_crit_trefoil"]["m_crit"],
                level_results[96]["m_crit_trefoil"]["m_crit"],
                level_results[128]["m_crit_trefoil"]["m_crit"],
            ),
            "m_crit_anapole": (
                level_results[64]["m_crit_anapole"]["m_crit"],
                level_results[96]["m_crit_anapole"]["m_crit"],
                level_results[128]["m_crit_anapole"]["m_crit"],
            ),
            "delta_m_crit": (
                level_results[64]["delta_m_crit"],
                level_results[96]["delta_m_crit"],
                level_results[128]["delta_m_crit"],
            ),
        }
        del ns
        richardson = {k: analyze_three_level_convergence(v, dx_t) for k, v in series_map.items()}

    return {
        "levels": levels, "gamma_ratio": gamma_ratio, "equiv_audit": equiv_audit,
        "m_bulk_verified": m_bulk_verified, "level_results": level_results, "richardson": richardson,
    }


# =============================================================================
# 5. Mandatory Conservation, Calibration & Convergence Verification Suite
# =============================================================================


def verify_conservation(
    sym_checks: dict[str, bool],
    num_checks: dict[str, bool],
    exp: dict[str, Any],
) -> dict[str, Any]:
    """Assert all symbolic, numerical, conservation, calibration, CFL, and parity checks."""
    level_results: dict[int, dict[str, Any]] = exp["level_results"]
    equiv = exp["equiv_audit"]
    rich = exp["richardson"]

    all_runs: list[dict[str, Any]] = []
    for lr in level_results.values():
        all_runs.extend(lr["anapole_runs"].values())
        all_runs.extend(lr["trefoil_runs"].values())

    max_divB = max(r["max_divB"] for r in all_runs)
    max_curlA = max(r["max_curlA_rel"] for r in all_runs)
    max_cfl = max(r["cfl_ratio"] for r in all_runs)
    max_t_err = max(abs(r["summary"]["t_end"] - END_TIME) for r in all_runs)
    max_divB0 = max(
        max(lr["anapole_cal"]["divB0_max"], lr["trefoil_cal"]["divB0_max"])
        for lr in level_results.values()
    )
    max_divE0 = max(lr["anapole_cal"]["divE0_max"] for lr in level_results.values())
    max_keff_err = max(abs(lr["anapole_cal"]["k_eff"] - K_TARGET) for lr in level_results.values())

    box_parity_ok = all(
        abs(lr["box"].xy_coord - POYNTING_XY_TARGET) < 1e-12
        and abs(lr["box"].z_coord - POYNTING_Z_TARGET) < 1e-12
        for lr in level_results.values()
    )
    seq_highres_ok = all(lr["workers_used"] == 1 for n_g, lr in level_results.items() if n_g >= 96)
    mc_finite_ok = all(
        np.isfinite(lr["m_crit_anapole"]["m_crit"])
        and np.isfinite(lr["m_crit_trefoil"]["m_crit"])
        and lr["delta_m_crit"] > 0.0
        for lr in level_results.values()
    )
    strict_bracket_ok = all(
        lr["m_crit_anapole"]["strict_triplet_bracket"]
        and lr["m_crit_trefoil"]["strict_triplet_bracket"]
        for lr in level_results.values()
    )

    checks: dict[str, bool] = {
        "sympy_all_symbolic_proofs": all(sym_checks.values()),
        "numerical_analysis_kernel_self_tests": all(num_checks.values()),
        "solver_equivalence_vs_anapole_vortex_ring_ptc": (
            equiv["max_rel_U_diff"] < 1e-13 and equiv["max_rel_Hm_diff"] < 1e-13
        ),
        "exact_T20_physical_end_time_parity": max_t_err < 1e-12,
        "fixed_physical_poynting_box_parity": box_parity_ok,
        "sequential_execution_for_96_and_128": seq_highres_ok,
        "init_discrete_divB0_lt_1e-13_all_grids": max_divB0 < 1e-13,
        "init_discrete_dual_divE0_lt_1e-13_all_grids": max_divE0 < 1e-13,
        "brentq_keff_locked_to_5p000_all_grids": max_keff_err < 1e-3,
        "all_runs_discrete_divB_lt_1e-12": max_divB < 1e-12,
        "all_runs_radiation_gauge_lt_1e-12": max_curlA < 1e-12,
        "all_runs_yee_ade_cfl_lt_1": max_cfl < 1.0,
        "bulk_floquet_floor_verified": abs(exp["m_bulk_verified"] - avr.BULK_FLOQUET_M_CRIT_REF) < 0.005,
        "m_crit_finite_and_positive_reduction_all_grids": mc_finite_ok,
        "m_crit_strictly_bracketed_in_target_triplets": strict_bracket_ok,
    }
    if rich:
        lin_err = abs(
            rich["delta_m_crit"]["rich2_96_128"]
            - (rich["m_crit_trefoil"]["rich2_96_128"] - rich["m_crit_anapole"]["rich2_96_128"])
        )
        checks["richardson_linear_consistency_and_positive_reduction"] = (
            lin_err < 1e-14
            and np.isfinite(rich["m_crit_anapole"]["rich2_96_128"])
            and np.isfinite(rich["m_crit_trefoil"]["rich2_96_128"])
            and rich["delta_m_crit"]["rich2_96_128"] > 0.0
        )

    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "metrics": {
            "n_runs": len(all_runs), "max_divB": max_divB, "max_curlA_rel": max_curlA,
            "max_cfl": max_cfl, "max_divB0": max_divB0, "max_divE0": max_divE0,
            "max_keff_err": max_keff_err, "max_t_err": max_t_err,
            "equiv_U_diff": equiv["max_rel_U_diff"], "equiv_Hm_diff": equiv["max_rel_Hm_diff"],
        },
    }


# =============================================================================
# 6. Structured Terminal Tables & 2-Panel Convergence Figure
# =============================================================================


def _print_headline_tables(exp: dict[str, Any]) -> None:
    """Print Table [1] grid-convergence summary and Table [2] unmodulated leakage split."""
    level_results: dict[int, dict[str, Any]] = exp["level_results"]
    rich = exp["richardson"]
    n_order = [lvl.n_cells for lvl in exp["levels"]]

    print("\n[1] Headline Grid-Convergence Table (Unmodulated m=0.00 Leakage & Threshold Reduction)")
    hdr = (
        f"{'Grid':<13} {'dx':>6} {'dt':>7} {'Steps':>5} {'c/lam':>5} | "
        f"{'a_core':>7} {'k_eff':>7} | {'Phi_z/U0':>8} {'Phi_lat':>8} | "
        f"{'m_c(Tref)':>9} {'m_c(N12)':>9} {'Delta m_c':>10} {'Red.%':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for n_g in n_order:
        lr = level_results[n_g]
        lvl = lr["level"]
        s_a0 = lr["anapole_runs"]["m000"]["summary"]
        mc_t, mc_a = lr["m_crit_trefoil"]["m_crit"], lr["m_crit_anapole"]["m_crit"]
        print(
            f"{f'{n_g}^3':<13} {lvl.dx:6.4f} {lvl.dt:7.5f} {lvl.n_steps:5d} {lvl.cells_per_lambda:5.2f} | "
            f"{lr['anapole_cal']['a_core']:7.4f} {lr['anapole_cal']['k_eff']:7.4f} | "
            f"{s_a0['Phi_z_norm']:8.4f} {s_a0['Phi_lat_norm']:8.4f} | "
            f"{mc_t:9.4f} {mc_a:9.4f} {lr['delta_m_crit']:+10.4f} {lr['reduction_pct']:5.1f}%"
        )

    if rich:
        print("-" * len(hdr))
        for tag, rkey in (("Rich O(dx^2)", "rich2_96_128"), ("Rich O(dx^4)", "rich4_3level")):
            mc_t_r = rich["m_crit_trefoil"][rkey]
            mc_a_r = rich["m_crit_anapole"][rkey]
            dm_r = rich["delta_m_crit"][rkey]
            red_r = 100.0 * dm_r / max(mc_t_r, 1e-30)
            print(
                f"{tag:<13} {0.0:6.4f} {0.0:7.5f} {'  inf':>5} {'  inf':>5} | "
                f"{rich['a_core'][rkey]:7.4f} {rich['k_eff_anapole'][rkey]:7.4f} | "
                f"{rich['phi_z_anapole'][rkey]:8.4f} {rich['phi_lat_anapole'][rkey]:8.4f} | "
                f"{mc_t_r:9.4f} {mc_a_r:9.4f} {dm_r:+10.4f} {red_r:5.1f}%"
            )
        print("    (Phi_z/U0 and Phi_lat/U0 above are for unmodulated m=0.00 N12_R200; Trefoil m=0.00 shown in [2].)")
        print("    Richardson O(dx^2) uses the two finest grids (96^3, 128^3): (16*Q_128 - 9*Q_96) / 7.")
        for label, key in (
            ("m_crit(Trefoil)", "m_crit_trefoil"),
            ("m_crit(N12_R200)", "m_crit_anapole"),
            ("Delta m_crit", "delta_m_crit"),
            ("a_core(N12_R200)", "a_core"),
        ):
            r = rich[key]
            p_str = f"{r['p_obs']:.2f}" if np.isfinite(r["p_obs"]) else "non-mono"
            print(
                f"      {label:<18s}: (96,128)={r['rich2_96_128']:.5f} | "
                f"(64,128)={r['rich2_64_128']:.5f} | 3-lvl O(dx^4)={r['rich4_3level']:.5f} | "
                f"|Q_128-Q_96|={r['fine_pair_diff']:.5f} | p_obs={p_str}"
            )


def print_convergence_report(exp: dict[str, Any], ver: dict[str, Any]) -> None:
    """Print the full convergence report: headline table, leakage split, per-run table, and audit."""
    level_results: dict[int, dict[str, Any]] = exp["level_results"]
    rich = exp["richardson"]
    n_order = [lvl.n_cells for lvl in exp["levels"]]

    print("\n" + "=" * 124)
    print("3D YEE-ADE GRID-CONVERGENCE AUDIT: SUPER-LIGHT-LINE ANAPOLE (N12_R200) vs. (2, 3) CAUSAL TREFOIL")
    print(
        f"Domain L={DOMAIN_SIZE:.1f} L_0, Courant S={COURANT:.2f}, Exact T={END_TIME:.1f} L_0/c, "
        f"gamma/omega_0={exp['gamma_ratio']:.2f}, Poynting box |x|,|y|={POYNTING_XY_TARGET:.2f} L_0, "
        f"|z|={POYNTING_Z_TARGET:.2f} L_0, Bulk Floquet floor m_bulk={exp['m_bulk_verified']:.4f}"
    )
    print("=" * 124)

    _print_headline_tables(exp)

    print("\n[2] Unmodulated (m = 0.00, gamma/omega_0 = 0.02) Leakage Comparison: N12_R200 vs. (2, 3) Trefoil")
    print(
        f"{'Grid':<13} | {'N12 k_eff':>9} {'N12 Phi_z':>9} {'N12 Phi_lat':>11} {'N12 U(T)/U0':>11} | "
        f"{'Tref k_eff':>10} {'Tref Phi_z':>10} {'Tref Phi_lat':>12} {'Tref U(T)/U0':>12}"
    )
    print("-" * 108)
    for n_g in n_order:
        lr = level_results[n_g]
        sa, st = lr["anapole_runs"]["m000"]["summary"], lr["trefoil_runs"]["m000"]["summary"]
        print(
            f"{f'{n_g}^3':<13} | {lr['anapole_cal']['k_eff']:9.5f} {sa['Phi_z_norm']:9.4f} "
            f"{sa['Phi_lat_norm']:11.4f} {sa['U_gain']:11.4f} | "
            f"{lr['trefoil_cal']['k_eff']:10.5f} {st['Phi_z_norm']:10.4f} "
            f"{st['Phi_lat_norm']:12.4f} {st['U_gain']:12.4f}"
        )
    if rich:
        print(
            f"{'Rich O(dx^2)':<13} | {rich['k_eff_anapole']['rich2_96_128']:9.5f} "
            f"{rich['phi_z_anapole']['rich2_96_128']:9.4f} {rich['phi_lat_anapole']['rich2_96_128']:11.4f} {'   n/a':>11} | "
            f"{rich['k_eff_trefoil']['rich2_96_128']:10.5f} {rich['phi_z_trefoil']['rich2_96_128']:10.4f} "
            f"{rich['phi_lat_trefoil']['rich2_96_128']:12.4f} {'    n/a':>12}"
        )

    print("\n[3] Full Per-Run Diagnostics Across Resolutions (Exact t = T = 20.0000 L_0/c)")
    print(
        f"{'Grid':<6} {'Geometry':<10} {'m':>6} {'U(T)/U0':>10} {'U(T-dt)/U0':>11} "
        f"{'Phi_z/U0':>9} {'Phi_lat/U0':>10} {'max|divB|':>10} {'|B-cA|_rel':>10} {'CFL':>7} {'Time':>6}"
    )
    print("-" * 106)
    for n_g in n_order:
        lr = level_results[n_g]
        for geom_name, m_vals, runs in (
            ("N12_R200", lr["anapole_m_values"], lr["anapole_runs"]),
            ("Trefoil", lr["trefoil_m_values"], lr["trefoil_runs"]),
        ):
            for mv in m_vals:
                s = runs[_m_tag(float(mv))]["summary"]
                print(
                    f"{f'{n_g}^3':<6} {geom_name:<10} {mv:6.3f} {s['U_gain']:10.4f} {s['U_gain_prev_step']:11.4f} "
                    f"{s['Phi_z_norm']:9.4f} {s['Phi_lat_norm']:10.4f} "
                    f"{s['max_divB']:10.2e} {s['max_curlA_rel']:10.2e} {s['cfl_ratio']:7.4f} {s['elapsed_s']:5.1f}s"
                )

    print("\n[4] Conservation, Calibration & Convergence Verification Summary")
    for k, ok in ver["checks"].items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {k}")
    m = ver["metrics"]
    print(
        f"    Runs={m['n_runs']}, max|div_h B|={m['max_divB']:.2e}, "
        f"max|B-curl A|_rel={m['max_curlA_rel']:.2e}, max CFL={m['max_cfl']:.4f}, "
        f"max|k_eff-5|={m['max_keff_err']:.2e}, max|T-20|={m['max_t_err']:.2e}"
    )
    print(f"    OVERALL STATUS: {'ALL CHECKS PASSED' if ver['all_passed'] else 'VERIFICATION FAILED'}")
    print("=" * 124)


def _plot_panel_a_mcrit(
    ax_a: plt.Axes,
    exp: dict[str, Any],
    n_order: list[int],
    col_t: str,
    col_a: str,
) -> None:
    """Render Panel (a): m_crit vs. (dx / L_0)^2 with 2nd-order Richardson extrapolation."""
    level_results: dict[int, dict[str, Any]] = exp["level_results"]
    rich = exp["richardson"]
    dx2_arr = np.array([level_results[n]["level"].dx ** 2 for n in n_order], dtype=np.float64)
    mc_t_arr = np.array([level_results[n]["m_crit_trefoil"]["m_crit"] for n in n_order], dtype=np.float64)
    mc_a_arr = np.array([level_results[n]["m_crit_anapole"]["m_crit"] for n in n_order], dtype=np.float64)

    ax_a.plot(dx2_arr, mc_t_arr, color=col_t, marker="s", ms=7.5, lw=2.0, zorder=4,
              label=r"$(2,3)$ Causal Trefoil FDTD")
    ax_a.plot(dx2_arr, mc_a_arr, color=col_a, marker="D", ms=7.5, lw=2.0, zorder=4,
              label=r"Super-Light-Line Anapole N12_R200 FDTD")

    if rich:
        x_pair = np.array([0.0, level_results[128]["level"].dx ** 2, level_results[96]["level"].dx ** 2])
        for key, col, lbl_tag in (("m_crit_trefoil", col_t, "Trefoil"), ("m_crit_anapole", col_a, "N12_R200")):
            r_inf = rich[key]["rich2_96_128"]
            y_pair = np.array([r_inf, rich[key]["q_128"], rich[key]["q_96"]])
            ax_a.plot(x_pair, y_pair, color=col, ls="--", lw=1.5, alpha=0.85, zorder=3)
            ax_a.scatter(
                [0.0], [r_inf], marker="*", s=165, color=col, edgecolor="black", lw=0.8, zorder=6,
                label=rf"{lbl_tag} Rich. $\mathcal{{O}}(\Delta x^2)$: $m_c={r_inf:.4f}$",
            )
        rt, ra = rich["m_crit_trefoil"]["rich2_96_128"], rich["m_crit_anapole"]["rich2_96_128"]
        dm_inf = rich["delta_m_crit"]["rich2_96_128"]
        red_inf = 100.0 * dm_inf / max(rt, 1e-30)
        ax_a.annotate(
            "", xy=(0.0022, ra), xytext=(0.0022, rt),
            arrowprops={"arrowstyle": "<->", "color": "#222222", "lw": 1.3},
        )
        ax_a.text(
            0.0036, 0.5 * (ra + rt),
            rf"$\Delta m_{{\mathrm{{crit}}}}(\Delta x \to 0) = {dm_inf:.4f}$" + "\n" + rf"($-{red_inf:.1f}\%$ reduction)",
            fontsize=8.3, va="center", ha="left", color="#111111",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fffbeb", "edgecolor": "#d97706", "alpha": 0.92},
        )

    for x2, yt, ya in zip(dx2_arr, mc_t_arr, mc_a_arr):
        ax_a.annotate(f"{yt:.4f}", (x2, yt), textcoords="offset points", xytext=(0, 8),
                      ha="center", fontsize=7.6, color=col_t, fontweight="bold")
        ax_a.annotate(f"{ya:.4f}", (x2, ya), textcoords="offset points", xytext=(0, -13),
                      ha="center", fontsize=7.6, color=col_a, fontweight="bold")

    ax_a.axhline(
        exp["m_bulk_verified"], color="#333333", ls="-.", lw=1.4,
        label=rf"Bulk $4\times 4$ Floquet floor $m_{{\mathrm{{bulk}}}}={exp['m_bulk_verified']:.4f}$",
    )
    ax_a.axvline(0.0, color="#666666", lw=0.9, ls=":")
    ax_a.set_xlim(-0.003, max(float(np.max(dx2_arr)), 0.04) * 1.12)
    ax_a.set_ylim(0.02, max(float(np.max(mc_t_arr)) + 0.055, 0.37))
    ax_a.set_xlabel(r"Squared Grid Spacing $(\Delta x / L_0)^2$", fontsize=10.0)
    ax_a.set_ylabel(r"Break-Even Parametric Threshold $m_{\mathrm{crit}}(\Delta x)$", fontsize=10.0)
    ax_a.set_title(r"(a) Threshold Convergence vs. $(\Delta x / L_0)^2$ & $\mathcal{O}(\Delta x^2)$ Richardson", fontsize=10.6, pad=20)
    ax_a.grid(True, alpha=0.28)
    ax_a.legend(loc="lower right", fontsize=7.4, framealpha=0.94)

    ax_top = ax_a.twiny()
    ax_top.set_xlim(ax_a.get_xlim())
    ax_top.set_xticks([0.0] + list(dx2_arr))
    ax_top.set_xticklabels([r"$\Delta x\!\to\!0$"] + [rf"${n}^3$" for n in n_order], fontsize=8.4)


def plot_convergence_diagnostics(
    exp: dict[str, Any],
    ver: dict[str, Any],
    out_path: Path = DEFAULT_FIG_PATH,
) -> Path:
    """Save 2-panel convergence figure: (a) m_crit vs. (dx/L_0)^2, (b) U_EM(T)/U_EM(0) across grids."""
    level_results: dict[int, dict[str, Any]] = exp["level_results"]
    n_order = [lvl.n_cells for lvl in exp["levels"]]
    col_t, col_a = "#1f4e79", "#d95f02"

    fig = plt.figure(figsize=(14.4, 6.0), dpi=180)
    gs = GridSpec(1, 2, figure=fig, wspace=0.26, left=0.07, right=0.97, top=0.84, bottom=0.13)

    ax_a = fig.add_subplot(gs[0, 0])
    _plot_panel_a_mcrit(ax_a, exp, n_order, col_t, col_a)

    ax_b = fig.add_subplot(gs[0, 1])
    res_styles = {
        64: (":", "o", 1.7, 5.5, 0.72),
        96: ("--", "^", 1.9, 6.0, 0.88),
        128: ("-", "D", 2.3, 6.3, 1.00),
    }
    for n_g in n_order:
        lr = level_results[n_g]
        ls, mk, lw, ms, alpha = res_styles.get(n_g, ("-", "o", 1.8, 5.5, 0.9))
        ax_b.semilogy(
            lr["anapole_m_values"], lr["anapole_gains"],
            color=col_a, ls=ls, marker=mk, lw=lw, ms=ms, alpha=alpha,
            label=rf"N12_R200 ${n_g}^3$ ($m_c={lr['m_crit_anapole']['m_crit']:.4f}$)",
        )
        ax_b.semilogy(
            lr["trefoil_m_values"], lr["trefoil_gains"],
            color=col_t, ls=ls, marker=mk, lw=lw, ms=ms, alpha=alpha,
            label=rf"Trefoil ${n_g}^3$ ($m_c={lr['m_crit_trefoil']['m_crit']:.4f}$)",
        )

    ax_b.axhline(
        1.0, color="#111111", lw=1.2, ls="-", alpha=0.75,
        label=r"Break-even $U_{\mathrm{EM}}(T)/U_{\mathrm{EM}}(0)=1$",
    )
    ax_b.set_xlabel(r"Plasma-Frequency Modulation Depth $m$", fontsize=10.0)
    ax_b.set_ylabel(r"Final EM Energy Gain $U_{\mathrm{EM}}(T) / U_{\mathrm{EM}}(0)$ ($T = 20.0\,L_0/c$)", fontsize=10.0)
    ax_b.set_title(r"(b) Threshold-Bracketing Energy Gain Across $64^3, 96^3, 128^3$ ($\gamma/\omega_0=0.02$)", fontsize=10.6, pad=20)
    ax_b.grid(True, which="both", alpha=0.25)
    ax_b.legend(loc="lower right", fontsize=7.2, ncol=2, framealpha=0.94)

    m_ver = ver["metrics"]
    badge = (
        f"Exact $T={END_TIME:.1f}\\,L_0/c$, $S={COURANT:.2f}$\n"
        f"$\\max|\\nabla_h\\cdot\\mathbf{{B}}| = {m_ver['max_divB']:.1e}$\n"
        f"$\\max\\mathrm{{CFL}} = {m_ver['max_cfl']:.4f} < 1$\n"
        f"$\\max|k_{{\\mathrm{{eff}}}}-5| = {m_ver['max_keff_err']:.1e}$"
    )
    ax_b.text(
        0.03, 0.96, badge, transform=ax_b.transAxes, va="top", ha="left", fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#f7f9fc", "edgecolor": "#8899aa", "alpha": 0.93},
    )

    status = "ALL CHECKS PASSED" if ver["all_passed"] else "VERIFICATION FAILED"
    fig.suptitle(
        rf"3D Yee-ADE Grid-Convergence Audit ($L=12.8\,L_0, S=0.40, T=20.0\,L_0/c, \gamma/\omega_0=0.02$)  |  {status}",
        fontsize=11.8, fontweight="bold", y=0.965,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


# =============================================================================
# 7. CLI Entry Point
# =============================================================================


def _parse_levels(raw: str) -> tuple[GridLevelSpec, ...]:
    by_n = {lvl.n_cells: lvl for lvl in DEFAULT_GRID_LEVELS}
    out: list[GridLevelSpec] = []
    for tok in raw.split(","):
        n_val = int(tok.strip())
        if n_val not in by_n:
            raise ValueError(f"Unsupported grid level {n_val}; choose from {sorted(by_n)}")
        out.append(by_n[n_val])
    return tuple(out)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: symbolic proofs, 3-level convergence sweep, verification & figure."""
    parser = argparse.ArgumentParser(
        description="Standalone 3D Yee-ADE grid-convergence audit (64^3, 96^3, 128^3)."
    )
    parser.add_argument(
        "--levels", type=str, default="64,96,128",
        help="Comma-separated grid resolutions from {64,96,128} (default: 64,96,128).",
    )
    parser.add_argument(
        "--gamma-ratio", type=float, default=GAMMA_RATIO,
        help="Normalized Drude-Lorentz damping gamma/omega_0 (default: 0.02).",
    )
    parser.add_argument(
        "--fig-path", type=str, default=str(DEFAULT_FIG_PATH),
        help="Output convergence figure path (default: figures/anapole_grid_convergence.png).",
    )
    args = parser.parse_args(argv)
    levels = _parse_levels(args.levels)

    print("[1/4] Running SymPy symbolic proofs & numerical-analysis kernel self-tests...", flush=True)
    sym_checks = verify_symbolic_grid_convergence()
    num_checks = verify_numerical_analysis_kernels()
    for name, ok in {**sym_checks, **num_checks}.items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}", flush=True)

    print(
        f"[2/4] Running targeted threshold-bracketing audit across {[l.n_cells for l in levels]} "
        f"(96^3 & 128^3 strictly sequential max_workers=1)...",
        flush=True,
    )
    exp = run_grid_convergence_audit(levels=levels, gamma_ratio=args.gamma_ratio, verbose=True)

    print("\n[3/4] Running conservation, calibration, CFL, parity, and Richardson verification suite...", flush=True)
    ver = verify_conservation(sym_checks, num_checks, exp)
    print_convergence_report(exp, ver)

    print(f"[4/4] Saving 2-panel convergence figure to {args.fig_path} ...", flush=True)
    fig_path = plot_convergence_diagnostics(exp, ver, out_path=Path(args.fig_path))
    print(f"Saved figure: {fig_path}", flush=True)

    return 0 if ver["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())











