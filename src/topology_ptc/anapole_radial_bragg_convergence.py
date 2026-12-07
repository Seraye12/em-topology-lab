"""Standalone 3-Level 3D Yee-ADE Continuum Grid-Convergence Audit for Radial Bragg N12_R200 Cavity.

Performs a 3-level spatial/temporal grid-refinement audit (64^3, 96^3, 128^3) at fixed
physical domain L = 12.8 L_0, Courant S = 0.40, and exact physical end time T = 20.0 L_0/c
inside the open causal Drude-Lorentz PTC slab at gamma / omega_0 = 0.02, comparing the
unpatterned super-light-line N12_R200 slab (d00_base, delta_DBR = 0.00) against the
winning concentric radial Bragg cavity (d55_G065: delta_DBR = 0.55, G_r = 6.5 L_0^-1):

  - Grid Level 1 (64^3) : dx = 0.2000 L_0, dt = 0.08000 L_0/c, 250 steps (4.83 cells / Lambda_DBR)
  - Grid Level 2 (96^3) : dx = 0.1333 L_0, dt = 0.05333 L_0/c, 375 steps (7.25 cells / Lambda_DBR)
  - Grid Level 3 (128^3): dx = 0.1000 L_0, dt = 0.04000 L_0/c, 500 steps (9.67 cells / Lambda_DBR)

Units & Conventions
-------------------
- Natural Heaviside-Lorentz units: c = eps_0 = mu_0 = 1, L_0 = 1 (so H = B).
- Temporal / radiation gauge: Phi = 0, dA/dt = -E, B = curl(A).
- Open causal Drude-Lorentz PTC slab (smooth C^1 raised-cosine, 2nd-order Mur ABC):
    * z_slab = 2.6 L_0, taper delta_z = 0.6 L_0; lateral h_xy = 5.4 L_0, delta_xy = 0.8 L_0.
    * eps_inf_0 = 1.5, omega_0 = 3.5, omega_p0^2 = 15.0, Omega_mod = 5.0
      (omega_knot = 2.5 => eps_DL(2.5) = 4.000, k_peak = 5.000 L_0^-1), gamma/omega_0 = 0.02.
- Concentric radial Bragg cavity (d/dphi eps = 0) outside the anapole core:
    * w_DBR(r) = 0.5 * [1 + tanh((r - (R_0 + 1.2 * a_core)) / 0.25)],
      g_DBR(r) = w_DBR(r) * cos(G_r * (r - R_0)),
      f_DBR(r) = max(0.0, 1.0 + delta_DBR * g_DBR(r)),
      w_p(x,y,z) = max(0.0, s(x,y,z) * f_DBR(r)),
      eps_inf(x,y,z) = max(1.0, 1.0 + (eps_inf_0 - 1.0) * w_p(x,y,z)).
- Polariton-equilibrated divergence-free initialization on all edges:
    * E_0 = curl_h^*(B_0) / (omega_knot * tilde_eps_eff), tilde_eps_eff = eps_inf + chi_eff * w_p,
      guaranteeing div_h(B_0) = 0 and div_h^*(D_0) = 0 to machine precision on all 24 runs.
- Locked vacuum Poynting box: |x|, |y| = 6.00 L_0, |z| = 3.60 L_0 (exact shared Yee nodes).

Paper Provenance
----------------
- K. S. Yee, IEEE Trans. Antennas Propag. 14(3), 302-307 (1966);
  G. Mur, IEEE Trans. Electromagn. Compat. EMC-23(4), 377-382 (1981).
- A. Taflove & S. C. Hagness, Computational Electrodynamics: FDTD (3rd ed., 2005), Ch. 4 & 9.
- L. F. Richardson, Phil. Trans. R. Soc. Lond. A 210, 307-357 (1911).
- J. Scheuer & A. Yariv, IEEE J. Quantum Electron. 39, 1555-1562 (2003).
- A. E. Miroshnichenko et al., Nat. Commun. 6, 8069 (2015);
  N. Papasimakis et al., Nat. Mater. 15, 263 (2016).
- E. Lustig et al., Optica 5, 1390 (2018); M. Lyubarov et al., Science 377, 425 (2022);
  D. M. Solis, R. Kastner & N. Engheta, Photonics Res. 9, 1842 (2021).
- Repository baselines: Entry #9 & #10 in docs/LAB_NOTEBOOK.md,
  src/topology_ptc/anapole_grid_convergence.py, and src/topology_ptc/anapole_radial_bragg.py.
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
import sympy as sp

try:
    from . import anapole_grid_convergence as agc
    from . import anapole_vortex_ring_ptc as avr
    from . import hopfion_fdtd as hf
    from . import torus_knot_causal_ptc as tkc
    from . import torus_knot_ptc as tkp
except ImportError:
    import anapole_grid_convergence as agc
    import anapole_vortex_ring_ptc as avr
    import hopfion_fdtd as hf
    import torus_knot_causal_ptc as tkc
    import torus_knot_ptc as tkp

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIG_PATH = REPO_ROOT / "figures" / "anapole_radial_bragg_convergence.png"

DOMAIN_SIZE = 12.8
COURANT = 0.40
END_TIME = 20.0
GAMMA_RATIO = 0.02
K_TARGET = 5.0
OMEGA_KNOT_REF = 2.5
EPS_EFF_REF = 4.0
M_BULK_REF = 0.0583
POYNTING_XY_TARGET = 6.0
POYNTING_Z_TARGET = 3.6
DBR_TURNON_CORE_MULT = 1.2
DBR_TURNON_WIDTH = 0.25
WINNING_DELTA_DBR = 0.55
WINNING_G_R = 6.5
LAMBDA_DBR = float(2.0 * np.pi / WINNING_G_R)

ANAPOLE_CFG = avr.AnapoleRingConfig(n_vortices=12, r0=2.00, sigma=1.0, k_target=K_TARGET)
BASE_M_VALUES: tuple[float, ...] = (0.00, 0.145, 0.165, 0.185)
DBR_M_VALUES: tuple[float, ...] = (0.00, 0.125, 0.145, 0.165)


@dataclass(frozen=True)
class RadialBraggSpec:
    """Configuration for a concentric radial Bragg cavity around the N12_R200 anapole."""

    key: str
    label: str
    short_label: str
    delta_dbr: float
    g_r: float
    r0: float = ANAPOLE_CFG.r0
    turnon_core_mult: float = DBR_TURNON_CORE_MULT
    turnon_width: float = DBR_TURNON_WIDTH

    @property
    def radial_pitch(self) -> float:
        return float(2.0 * np.pi / self.g_r) if self.g_r > 0.0 else float("inf")


BASE_SPEC = RadialBraggSpec(
    key="d00_base",
    label="Unpatterned N12_R200 (d=0.00)",
    short_label="d00_base",
    delta_dbr=0.0,
    g_r=WINNING_G_R,
)
DBR_SPEC = RadialBraggSpec(
    key="d55_G065",
    label="Radial DBR d55_G065 (d=0.55, Gr=6.5)",
    short_label="d55_G065",
    delta_dbr=WINNING_DELTA_DBR,
    g_r=WINNING_G_R,
)

DEFAULT_GRID_LEVELS: tuple[agc.GridLevelSpec, ...] = (
    agc.GridLevelSpec(n_cells=64, n_steps=250, max_workers=4, domain_size=DOMAIN_SIZE, courant=COURANT),
    agc.GridLevelSpec(n_cells=96, n_steps=375, max_workers=1, domain_size=DOMAIN_SIZE, courant=COURANT),
    agc.GridLevelSpec(n_cells=128, n_steps=500, max_workers=1, domain_size=DOMAIN_SIZE, courant=COURANT),
)




# =============================================================================
# 1. Mandatory SymPy Symbolic & Numerical Verification Suite
# =============================================================================


def _verify_symbolic_inhomogeneous_yee_identities() -> bool:
    """Prove discrete div_h(B)=0, B=curl_h(A), div_h^*(D_0)=0, and Delta(div_h^* D)=0."""
    h_s, dt_s, w_k = sp.symbols("h_s dt_s w_k", positive=True)

    ex_eps = sp.symbols("eEx00 eEx10 eEx01 eEx11", positive=True)
    ey_eps = sp.symbols("eEy00 eEy10 eEy01 eEy11", positive=True)
    ez_eps = sp.symbols("eEz00 eEz10 eEz01 eEz11", positive=True)
    ex_wp = sp.symbols("wEx00 wEx10 wEx01 wEx11", nonnegative=True)
    ey_wp = sp.symbols("wEy00 wEy10 wEy01 wEy11", nonnegative=True)
    ez_wp = sp.symbols("wEz00 wEz10 wEz01 wEz11", nonnegative=True)

    Dx_r = sp.symbols("Dx00 Dx10 Dx01 Dx11", real=True)
    Dy_r = sp.symbols("Dy00 Dy10 Dy01 Dy11", real=True)
    Dz_r = sp.symbols("Dz00 Dz10 Dz01 Dz11", real=True)
    Px_r = sp.symbols("Px00 Px10 Px01 Px11", real=True)
    Py_r = sp.symbols("Py00 Py10 Py01 Py11", real=True)
    Pz_r = sp.symbols("Pz00 Pz10 Pz01 Pz11", real=True)

    Ex00, Ex10, Ex01, Ex11 = [(d - w * p) / e for d, w, p, e in zip(Dx_r, ex_wp, Px_r, ex_eps)]
    Ey00, Ey10, Ey01, Ey11 = [(d - w * p) / e for d, w, p, e in zip(Dy_r, ey_wp, Py_r, ey_eps)]
    Ez00, Ez10, Ez01, Ez11 = [(d - w * p) / e for d, w, p, e in zip(Dz_r, ez_wp, Pz_r, ez_eps)]

    cEx0 = ((Ez01 - Ez00) - (Ey01 - Ey00)) / h_s
    cEx1 = ((Ez11 - Ez10) - (Ey11 - Ey10)) / h_s
    cEy0 = ((Ex01 - Ex00) - (Ez10 - Ez00)) / h_s
    cEy1 = ((Ex11 - Ex10) - (Ez11 - Ez01)) / h_s
    cEz0 = ((Ey10 - Ey00) - (Ex10 - Ex00)) / h_s
    cEz1 = ((Ey11 - Ey01) - (Ex11 - Ex01)) / h_s
    delta_divB = sp.simplify(-dt_s * ((cEx1 - cEx0) + (cEy1 - cEy0) + (cEz1 - cEz0)) / h_s)

    Az00, Az01, Ay00, Ay01 = sp.symbols("Az00 Az01 Ay00 Ay01", real=True)
    Bx_prev = ((Az01 - Az00) - (Ay01 - Ay00)) / h_s
    Bx_from_A = (
        ((Az01 - dt_s * Ez01) - (Az00 - dt_s * Ez00))
        - ((Ay01 - dt_s * Ey01) - (Ay00 - dt_s * Ey00))
    ) / h_s
    gauge_res = sp.simplify((Bx_prev - dt_s * cEx0) - Bx_from_A)

    Bx00, Bx10, Bx01, Bx11 = sp.symbols("Bx00 Bx10 Bx01 Bx11", real=True)
    By00, By10, By01, By11 = sp.symbols("By00 By10 By01 By11", real=True)
    Bz00, Bz10, Bz01, Bz11 = sp.symbols("Bz00 Bz10 Bz01 Bz11", real=True)
    cBx_p = ((Bz11 - Bz10) - (By11 - By10)) / h_s
    cBx_m = ((Bz01 - Bz00) - (By01 - By00)) / h_s
    cBy_p = ((Bx11 - Bx10) - (Bz11 - Bz01)) / h_s
    cBy_m = ((Bx01 - Bx00) - (Bz10 - Bz00)) / h_s
    cBz_p = ((By11 - By01) - (Bx11 - Bx01)) / h_s
    cBz_m = ((By10 - By00) - (Bx10 - Bx00)) / h_s

    divD0_res = sp.simplify(((cBx_p - cBx_m) + (cBy_p - cBy_m) + (cBz_p - cBz_m)) / (w_k * h_s))
    delta_divD = sp.simplify(dt_s * ((cBx_p - cBx_m) + (cBy_p - cBy_m) + (cBz_p - cBz_m)) / h_s)

    k_d, w_p, einf_l, w0_d, wp2_d = sp.symbols("k_d w_p einf_l w0_d wp2_d", positive=True)
    En, B_m, Pn, J_m = sp.symbols("En B_m Pn J_m", real=True)
    B_p = B_m - dt_s * k_d * En
    J_p = J_m + dt_s * (wp2_d * En - w0_d**2 * Pn)
    P_np1 = Pn + dt_s * J_p
    E_np1 = En + (dt_s / einf_l) * (k_d * B_p - w_p * J_p)
    B_p2 = B_p - dt_s * k_d * E_np1
    J_p2 = J_p + dt_s * (wp2_d * E_np1 - w0_d**2 * P_np1)
    U_n = sp.Rational(1, 2) * (einf_l * En**2 + B_m * B_p) + w_p * (J_m * J_p + w0_d**2 * Pn**2) / (2 * wp2_d)
    U_np1 = sp.Rational(1, 2) * (einf_l * E_np1**2 + B_p * B_p2) + w_p * (J_p * J_p2 + w0_d**2 * P_np1**2) / (2 * wp2_d)
    symp_res = sp.simplify(U_np1 - U_n)

    return (delta_divB == 0) and (gauge_res == 0) and (divD0_res == 0) and (delta_divD == 0) and (symp_res == 0)


def _verify_symbolic_radial_symmetry_and_gap_metric() -> bool:
    """Prove d_phi(eps_DBR) = 0, linear Richardson consistency for Delta m_crit, and gap identity."""
    r, phi, z, R0, a_c, G_r, delta = sp.symbols("r phi z R0 a_c G_r delta", real=True, positive=True)
    s_z = sp.Function("s")(z)
    w_dbr = sp.Rational(1, 2) * (1 + sp.tanh((r - (R0 + sp.Rational(6, 5) * a_c)) / sp.Rational(1, 4)))
    g_dbr = w_dbr * sp.cos(G_r * (r - R0))
    wp_rz = s_z * (1 + delta * g_dbr)
    dphi_ok = sp.diff(wp_rz, phi) == 0

    b1, b2, b3, d1, d2, d3 = sp.symbols("b1 b2 b3 d1 d2 d3", real=True)
    r2_lin = sp.simplify(
        (16 * (b3 - d3) - 9 * (b2 - d2)) / 7
        - ((16 * b3 - 9 * b2) / 7 - (16 * d3 - 9 * d2) / 7)
    ) == 0
    xs = [sp.Rational(4, 1), sp.Rational(16, 9), sp.Rational(1, 1)]
    ws = []
    for i in range(3):
        wi = sp.Integer(1)
        for j in range(3):
            if i != j:
                wi *= -xs[j] / (xs[i] - xs[j])
        ws.append(sp.simplify(wi))
    r4_sum_ok = sp.simplify(sum(ws) - 1) == 0
    r4_lin = sp.simplify(
        sum(w * (bv - dv) for w, bv, dv in zip(ws, (b1, b2, b3), (d1, d2, d3)))
        - (sum(w * bv for w, bv in zip(ws, (b1, b2, b3))) - sum(w * dv for w, dv in zip(ws, (d1, d2, d3))))
    ) == 0

    mb, md, m_bulk = sp.symbols("mb md m_bulk", real=True)
    gap = (mb - md) / (mb - m_bulk)
    gap_ok = (sp.simplify(gap.subs(md, m_bulk) - 1) == 0) and (sp.simplify(gap.subs(md, mb)) == 0)
    return dphi_ok and r2_lin and r4_sum_ok and r4_lin and gap_ok


def verify_symbolic_radial_bragg_convergence() -> dict[str, bool]:
    """Run all mandatory SymPy proofs for the 3-level radial Bragg convergence audit."""
    checks = dict(agc.verify_symbolic_grid_convergence())
    checks["inhomogeneous_yee_divB_gauge_divD_and_symplectic_energy"] = _verify_symbolic_inhomogeneous_yee_identities()
    checks["radial_dbr_azimuthal_symmetry_richardson_linearity_and_gap"] = _verify_symbolic_radial_symmetry_and_gap_metric()
    for name, ok in checks.items():
        if not ok:
            raise AssertionError(f"Symbolic convergence proof failed: {name}")
    return checks


# =============================================================================
# 2. Radial Bragg Profiles, Spatially Resolved CFL & Divergence-Free Init
# =============================================================================


def cells_per_dbr_pitch(dx: float, g_r: float = WINNING_G_R) -> float:
    """Return spatial resolution in Yee cells per radial Bragg pitch Lambda_DBR = 2*pi/G_r."""
    return float((2.0 * np.pi / g_r) / dx)


def eval_radial_bragg_g_2d(
    X: np.ndarray,
    Y: np.ndarray,
    r0: float,
    a_core: float,
    g_r: float,
    turnon_core_mult: float = DBR_TURNON_CORE_MULT,
    turnon_width: float = DBR_TURNON_WIDTH,
) -> np.ndarray:
    """Evaluate radial Bragg modulation g_DBR(r) = w_DBR(r) * cos(G_r * (r - R_0))."""
    R = np.sqrt(X * X + Y * Y)
    r_turnon = r0 + turnon_core_mult * a_core
    w_dbr = 0.5 * (1.0 + np.tanh((R - r_turnon) / turnon_width))
    return w_dbr * np.cos(g_r * (R - r0))


def build_radial_bragg_profiles_on_edges(
    grid_cfg: hf.YeeGridConfig,
    cfg: tkc.CausalSlabConfig,
    dbr: RadialBraggSpec,
    a_core: float,
    lateral_taper: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample clamped plasma weight w_p(x,y,z) and eps_inf(x,y,z) on staggered Yee edges."""
    sx, sy, sz = tkc._build_smooth_slab_edge_profiles(grid_cfg, cfg, lateral_taper=lateral_taper)
    if dbr.delta_dbr == 0.0:
        einf_x = 1.0 + sx * (cfg.eps_inf - 1.0)
        einf_y = 1.0 + sy * (cfg.eps_inf - 1.0)
        einf_z = 1.0 + sz * (cfg.eps_inf - 1.0)
        return sx, sy, sz, einf_x, einf_y, einf_z

    nodes, centers = hf._yee_coordinates(grid_cfg)
    gx = eval_radial_bragg_g_2d(
        centers[:, None], nodes[None, :], dbr.r0, a_core, dbr.g_r, dbr.turnon_core_mult, dbr.turnon_width
    )
    gy = eval_radial_bragg_g_2d(
        nodes[:, None], centers[None, :], dbr.r0, a_core, dbr.g_r, dbr.turnon_core_mult, dbr.turnon_width
    )
    gz = eval_radial_bragg_g_2d(
        nodes[:, None], nodes[None, :], dbr.r0, a_core, dbr.g_r, dbr.turnon_core_mult, dbr.turnon_width
    )
    fx = np.maximum(0.0, 1.0 + dbr.delta_dbr * gx)[:, :, None]
    fy = np.maximum(0.0, 1.0 + dbr.delta_dbr * gy)[:, :, None]
    fz = np.maximum(0.0, 1.0 + dbr.delta_dbr * gz)[:, :, None]

    wp_x = np.maximum(0.0, sx * fx)
    wp_y = np.maximum(0.0, sy * fy)
    wp_z = np.maximum(0.0, sz * fz)
    einf_x = np.maximum(1.0, 1.0 + (cfg.eps_inf - 1.0) * wp_x)
    einf_y = np.maximum(1.0, 1.0 + (cfg.eps_inf - 1.0) * wp_y)
    einf_z = np.maximum(1.0, 1.0 + (cfg.eps_inf - 1.0) * wp_z)
    return wp_x, wp_y, wp_z, einf_x, einf_y, einf_z


def compute_radial_dbr_cfl_ratio(
    cfg: tkc.CausalSlabConfig,
    grid_cfg: hf.YeeGridConfig,
    einf_edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    wp_edges: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> float:
    """Compute exact worst-case spatially resolved 3D Yee-ADE CFL ratio across all Yee edges."""
    h, dt = grid_cfg.dx, grid_cfg.dt
    k2_max = 12.0 / (h**2)
    worst = 3.0 * ((dt / h) ** 2)
    wp2_peak = cfg.omega_p0_sq * (1.0 + abs(cfg.mod_depth))
    w0_sq = cfg.omega_0**2
    for einf_a, wp_a in zip(einf_edges, wp_edges):
        e_safe = np.maximum(einf_a, 1e-6)
        b = e_safe * w0_sq + wp_a * wp2_peak + k2_max
        disc = np.maximum(b * b - 4.0 * e_safe * w0_sq * k2_max, 0.0)
        lam_plus = (b + np.sqrt(disc)) / (2.0 * e_safe)
        loc_max = float(np.max(lam_plus)) * (dt**2) / 4.0
        if loc_max > worst:
            worst = loc_max
    return float(worst)


def build_radial_bragg_anapole_init(
    grid_cfg: hf.YeeGridConfig,
    ring_cfg: avr.AnapoleRingConfig,
    cfg: tkc.CausalSlabConfig,
    dbr: RadialBraggSpec,
    a_core: float,
    k_eff_core: float,
    omega_knot: float = OMEGA_KNOT_REF,
    eps_eff0: float = EPS_EFF_REF,
    theta0: float = 0.25 * np.pi,
    lateral_taper: bool = True,
) -> dict[str, Any]:
    """Build divergence-free polariton-equilibrated staggered Yee init for d00_base or d55_G065.

    Uses E_0 = curl_h^*(B_0) / (omega_knot * tilde_eps_eff) on every interior Yee edge with
    tilde_eps_eff = eps_inf + chi_eff * w_p >= 1.0, guaranteeing div_h(B_0) = 0 and
    div_h^*(D_0) = 0 to machine precision (< 1e-14) for both unpatterned and DBR cavities.
    """
    h, dt, n = grid_cfg.dx, grid_cfg.dt, grid_cfg.n_cells
    wp_x, wp_y, wp_z, einf_x, einf_y, einf_z = build_radial_bragg_profiles_on_edges(
        grid_cfg, cfg, dbr, a_core=a_core, lateral_taper=lateral_taper
    )
    chi0 = cfg.chi_eff
    te_x = einf_x[:, 1:-1, 1:-1] + chi0 * wp_x[:, 1:-1, 1:-1]
    te_y = einf_y[1:-1, :, 1:-1] + chi0 * wp_y[1:-1, :, 1:-1]
    te_z = einf_z[1:-1, 1:-1, :] + chi0 * wp_z[1:-1, 1:-1, :]
    del wp_x, wp_y, wp_z, einf_x, einf_y, einf_z

    A0x, A0y, A0z = avr.eval_anapole_vector_potential_on_edges(grid_cfg, ring_cfg, a_core)
    B0x, B0y, B0z = hf.yee_curl_e(A0x, A0y, A0z, h)
    cBx, cBy, cBz = hf.yee_curl_b_interior(B0x, B0y, B0z, h)

    E0x = np.zeros((n, n + 1, n + 1), dtype=np.float64)
    E0y = np.zeros((n + 1, n, n + 1), dtype=np.float64)
    E0z = np.zeros((n + 1, n + 1, n), dtype=np.float64)
    E0x[:, 1:-1, 1:-1] = cBx / (omega_knot * te_x)
    E0y[1:-1, :, 1:-1] = cBy / (omega_knot * te_y)
    E0z[1:-1, 1:-1, :] = cBz / (omega_knot * te_z)

    dV = grid_cfg.dV
    b_sq = (
        hf._vdot_face_trapz(B0x, B0x, 0)
        + hf._vdot_face_trapz(B0y, B0y, 1)
        + hf._vdot_face_trapz(B0z, B0z, 2)
    )
    cb_w = float(np.vdot(cBx / te_x, cBx) + np.vdot(cBy / te_y, cBy) + np.vdot(cBz / te_z, cBz))
    k_eff_cavity = float(np.sqrt(eps_eff0 * cb_w / max(b_sq, 1e-30)))
    del cBx, cBy, cBz

    scale = 1.0 / float(np.sqrt(max(0.5 * dV * b_sq, 1e-30)))
    A0x *= scale; A0y *= scale; A0z *= scale
    B0x *= scale; B0y *= scale; B0z *= scale
    E0x *= scale; E0y *= scale; E0z *= scale

    D0x = np.zeros_like(E0x); D0y = np.zeros_like(E0y); D0z = np.zeros_like(E0z)
    D0x[:, 1:-1, 1:-1] = te_x * E0x[:, 1:-1, 1:-1]
    D0y[1:-1, :, 1:-1] = te_y * E0y[1:-1, :, 1:-1]
    D0z[1:-1, 1:-1, :] = te_z * E0z[1:-1, 1:-1, :]
    del te_x, te_y, te_z

    divB0_max = float(np.max(np.abs(hf.yee_div_b(B0x, B0y, B0z, h))))
    divD0_max = float(np.max(np.abs(avr.yee_div_e_interior(D0x, D0y, D0z, h))))
    del D0x, D0y, D0z

    c_half = float(np.cos(theta0 - 0.5 * omega_knot * dt))
    s_0 = float(np.sin(theta0))
    s_m1 = float(np.sin(theta0 - omega_knot * dt))

    Ax, Ay, Az = c_half * A0x, c_half * A0y, c_half * A0z
    del A0x, A0y, A0z, B0x, B0y, B0z
    Bx, By, Bz = hf.yee_curl_e(Ax, Ay, Az, h)
    Ex, Ey, Ez = s_0 * E0x, s_0 * E0y, s_0 * E0z
    Ex_nm1, Ey_nm1, Ez_nm1 = s_m1 * E0x, s_m1 * E0y, s_m1 * E0z
    del E0x, E0y, E0z

    return {
        "Ax": Ax, "Ay": Ay, "Az": Az,
        "Bx": Bx, "By": By, "Bz": Bz,
        "Ex": Ex, "Ey": Ey, "Ez": Ez,
        "Ex_nm1": Ex_nm1, "Ey_nm1": Ey_nm1, "Ez_nm1": Ez_nm1,
        "a_core": float(a_core),
        "k_eff_core": float(k_eff_core),
        "k_eff_cavity": k_eff_cavity,
        "divB0_max": divB0_max,
        "divD0_max": divD0_max,
    }


# =============================================================================
# 3. Exact-T = 20.0 L_0/c Radial Bragg Yee-ADE Runner & Parity/PEC Audits
# =============================================================================


def _init_radial_bragg_fdtd_state(
    grid_cfg: hf.YeeGridConfig,
    cfg: tkc.CausalSlabConfig,
    base_init: dict[str, Any],
    dbr: RadialBraggSpec,
    bc_mode: Literal["mur", "pec"],
) -> dict[str, Any]:
    """Build mutable Yee-ADE state with radially modulated eps_inf and plasma weight w_p."""
    dt = grid_cfg.dt
    wp_x, wp_y, wp_z, einf_x, einf_y, einf_z = build_radial_bragg_profiles_on_edges(
        grid_cfg, cfg, dbr, a_core=float(base_init["a_core"]), lateral_taper=(bc_mode == "mur")
    )
    eps_inf_min = float(min(np.min(einf_x), np.min(einf_y), np.min(einf_z)))
    eps_inf_max = float(max(np.max(einf_x), np.max(einf_y), np.max(einf_z)))
    wp_min = float(min(np.min(wp_x), np.min(wp_y), np.min(wp_z)))
    wp_max = float(max(np.max(wp_x), np.max(wp_y), np.max(wp_z)))
    if eps_inf_min < 1.0 - 1e-12:
        raise ValueError(f"Patterned eps_inf dropped below 1.0 ({eps_inf_min:.6f}) for {dbr.key}.")
    if wp_min < -1e-12:
        raise ValueError(f"Patterned plasma weight w_p dropped below 0.0 ({wp_min:.6f}) for {dbr.key}.")

    Ax, Ay, Az = base_init["Ax"].copy(), base_init["Ay"].copy(), base_init["Az"].copy()
    Bx, By, Bz = base_init["Bx"].copy(), base_init["By"].copy(), base_init["Bz"].copy()
    Ex, Ey, Ez = base_init["Ex"].copy(), base_init["Ey"].copy(), base_init["Ez"].copy()
    Ex_nm1, Ey_nm1, Ez_nm1 = (
        base_init["Ex_nm1"].copy(), base_init["Ey_nm1"].copy(), base_init["Ez_nm1"].copy()
    )
    if bc_mode == "pec":
        tkc._zero_pec_tangential(Ex, Ey, Ez)
        tkc._zero_pec_tangential(Ex_nm1, Ey_nm1, Ez_nm1)

    chi0 = cfg.chi_eff
    Px, Py, Pz = chi0 * Ex, chi0 * Ey, chi0 * Ez
    Jx = (chi0 / dt) * (Ex - Ex_nm1)
    Jy = (chi0 / dt) * (Ey - Ey_nm1)
    Jz = (chi0 / dt) * (Ez - Ez_nm1)
    if bc_mode == "pec":
        tkc._zero_pec_tangential(Px, Py, Pz)
        tkc._zero_pec_tangential(Jx, Jy, Jz)

    mur_nm1 = hf._extract_mur_slabs(Ex_nm1, Ey_nm1, Ez_nm1) if bc_mode == "mur" else None
    del Ex_nm1, Ey_nm1, Ez_nm1
    return {
        "wp_x": wp_x, "wp_y": wp_y, "wp_z": wp_z,
        "einf_x": einf_x, "einf_y": einf_y, "einf_z": einf_z,
        "inv_einf_x": 1.0 / einf_x, "inv_einf_y": 1.0 / einf_y, "inv_einf_z": 1.0 / einf_z,
        "eps_inf_min": eps_inf_min, "eps_inf_max": eps_inf_max,
        "wp_min": wp_min, "wp_max": wp_max,
        "Ax": Ax, "Ay": Ay, "Az": Az, "Bx": Bx, "By": By, "Bz": Bz,
        "Ex": Ex, "Ey": Ey, "Ez": Ez,
        "Px": Px, "Py": Py, "Pz": Pz, "Jx": Jx, "Jy": Jy, "Jz": Jz,
        "Dx": einf_x * Ex + wp_x * Px, "Dy": einf_y * Ey + wp_y * Py, "Dz": einf_z * Ez + wp_z * Pz,
        "mur_nm1": mur_nm1,
    }


def run_radial_bragg_convergence_fdtd(
    grid_cfg: hf.YeeGridConfig,
    cfg: tkc.CausalSlabConfig,
    base_init: dict[str, Any],
    dbr: RadialBraggSpec,
    n_steps: int,
    bc_mode: Literal["mur", "pec"] = "mur",
    box: avr.PoyntingBoxSpec | None = None,
    track_all_steps: bool = False,
) -> dict[str, Any]:
    """Evolve n_steps intervals through the radial-DBR Yee-ADE slab and sample exact t = T."""
    t_wall0 = time.perf_counter()
    h, dt, dV, n = grid_cfg.dx, grid_cfg.dt, grid_cfg.dV, grid_cfg.n_cells
    inv_h, c_dt_h = 1.0 / h, dt / h
    st = _init_radial_bragg_fdtd_state(grid_cfg, cfg, base_init, dbr, bc_mode)
    wp_x, wp_y, wp_z = st["wp_x"], st["wp_y"], st["wp_z"]
    Ax, Ay, Az = st["Ax"], st["Ay"], st["Az"]
    Bx, By, Bz = st["Bx"], st["By"], st["Bz"]
    Ex, Ey, Ez = st["Ex"], st["Ey"], st["Ez"]
    Dx, Dy, Dz = st["Dx"], st["Dy"], st["Dz"]
    mur_nm1 = st["mur_nm1"]
    cfl_dbr = compute_radial_dbr_cfl_ratio(
        cfg, grid_cfg, (st["einf_x"], st["einf_y"], st["einf_z"]), (wp_x, wp_y, wp_z)
    )
    eps_inf_min, eps_inf_max = st["eps_inf_min"], st["eps_inf_max"]
    wp_min, wp_max = st["wp_min"], st["wp_max"]

    g_half = 0.5 * cfg.gamma * dt
    c1_j, c2_j, w0_sq = (1.0 - g_half) / (1.0 + g_half), dt / (1.0 + g_half), cfg.omega_0**2
    if box is None:
        box = agc.build_fixed_poynting_box_spec(grid_cfg, cfg, POYNTING_XY_TARGET, POYNTING_Z_TARGET)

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
    U_em_arr, U_tot_arr, H_m_arr = np.zeros(n_pts), np.zeros(n_pts), np.zeros(n_pts)
    Phi_z_arr, Phi_lat_arr = np.zeros(n_pts), np.zeros(n_pts)
    divB_max_arr, curlA_err_arr = np.zeros(n_pts), np.zeros(n_pts)

    divD0 = avr.yee_div_e_interior(Dx, Dy, Dz, h)
    max_divD_abs, max_divD_delta = float(np.max(np.abs(divD0))), 0.0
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
        u_em = u_e + u_b
        U_em_arr[step] = u_em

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
            del cAx, cAy, cAz
            divD_c = avr.yee_div_e_interior(Dx, Dy, Dz, h)
            max_divD_abs = max(max_divD_abs, float(np.max(np.abs(divD_c))))
            max_divD_delta = max(max_divD_delta, float(np.max(np.abs(divD_c - divD0))))
            del divD_c

        if step == n_steps:
            break

        mur_n = hf._extract_mur_slabs(Ex, Ey, Ez) if bc_mode == "mur" else None
        u_mat = tkc._step_causal_ade_interior(
            Ex, Ey, Ez, Dx, Dy, Dz, st["Px"], st["Py"], st["Pz"], st["Jx"], st["Jy"], st["Jz"],
            Bx, By, Bz, wp_x, wp_y, wp_z, st["inv_einf_x"], st["inv_einf_y"], st["inv_einf_z"],
            ex1, ex2, ey1, ey2, ez1, ez2, cfg.wp_sq_t(t_n), w0_sq, c1_j, c2_j, dt, c_dt_h, dV,
        )
        U_tot_arr[step] = u_em + u_mat

        if bc_mode == "mur" and mur_n is not None and mur_nm1 is not None:
            hf._apply_mur_abc_slabs(Ex, Ey, Ez, mur_n, mur_nm1, c_dt_h)
            hf._sync_boundary_d(Dx, Dy, Dz, Ex, Ey, Ez, 1.0)
            mur_nm1 = mur_n

    del st, divD0, wp_x, wp_y, wp_z, Ax, Ay, Az, Bx, By, Bz, Ex, Ey, Ez, Dx, Dy, Dz, mur_nm1
    del buf_a, buf_b, tmp_x, tmp_y, tmp_z, fx1, fx2, fy1, fy2, fz1, fz2, ex1, ex2, ey1, ey2, ez1, ez2

    elapsed = time.perf_counter() - t_wall0
    u0 = max(float(U_em_arr[0]), 1e-30)
    curlA_rel = float(np.max(curlA_err_arr) / max(float(np.sqrt(np.max(U_em_arr))), 1.0))
    return {
        "cfg": cfg, "grid": grid_cfg, "dbr": dbr, "box": box, "t": times,
        "U_em": U_em_arr, "U_tot": U_tot_arr, "H_m": H_m_arr,
        "Phi_z": Phi_z_arr, "Phi_lat": Phi_lat_arr,
        "max_divB": float(np.max(divB_max_arr)),
        "max_divD_abs": max_divD_abs,
        "max_divD_delta": max_divD_delta,
        "max_curlA_rel": curlA_rel,
        "cfl_ratio": cfl_dbr,
        "eps_inf_min": eps_inf_min, "eps_inf_max": eps_inf_max,
        "wp_min": wp_min, "wp_max": wp_max,
        "elapsed_s": elapsed,
        "summary": {
            "name": cfg.name, "dbr_key": dbr.key, "m": cfg.mod_depth, "t_end": float(times[-1]),
            "U_0": float(U_em_arr[0]), "U_T": float(U_em_arr[-1]),
            "U_gain": float(U_em_arr[-1] / u0), "U_gain_prev_step": float(U_em_arr[-2] / u0),
            "Phi_z_norm": float(Phi_z_arr[-1] / u0), "Phi_lat_norm": float(Phi_lat_arr[-1] / u0),
            "Phi_rad_norm": float((Phi_z_arr[-1] + Phi_lat_arr[-1]) / u0),
            "H_m0": float(H_m_arr[0]), "H_mT": float(H_m_arr[-1]),
            "max_divB": float(np.max(divB_max_arr)),
            "max_divD_abs": max_divD_abs, "max_divD_delta": max_divD_delta,
            "max_curlA_rel": curlA_rel, "cfl_ratio": cfl_dbr,
            "eps_inf_min": eps_inf_min, "wp_min": wp_min, "elapsed_s": elapsed,
        },
    }


def run_solver_equivalence_audit(n_cells: int = 24, n_steps: int = 40) -> dict[str, float]:
    """Verify bit-for-bit match at delta_DBR=0 vs src/topology_ptc/anapole_vortex_ring_ptc.py."""
    grid_a = hf.YeeGridConfig(n_cells=n_cells, domain_size=9.6, courant=COURANT, chirality=1)
    cfg_a = tkc.CausalSlabConfig(
        name="Equiv Audit", model="causal_dl", mod_depth=0.165, gamma_ratio=GAMMA_RATIO,
        slab_half_width=2.2, taper_width=0.6,
    )
    init_a = avr.build_anapole_yee_init(grid_a, ANAPOLE_CFG, omega_knot=OMEGA_KNOT_REF, eps_eff=EPS_EFF_REF)
    box_ref = avr.build_poynting_box_spec(grid_a, cfg_a)
    ref = avr.run_anapole_causal_slab_fdtd(
        grid_a, cfg_a, base_init=init_a, m_harm=None, r0=ANAPOLE_CFG.r0, n_steps=n_steps, bc_mode="mur"
    )
    conv = run_radial_bragg_convergence_fdtd(
        grid_a, cfg_a, base_init=init_a, dbr=BASE_SPEC, n_steps=n_steps,
        bc_mode="mur", box=box_ref, track_all_steps=True,
    )
    u_diff = float(np.max(np.abs(ref["U_em"] - conv["U_em"][:n_steps])) / max(float(np.max(ref["U_em"])), 1e-30))
    hm_diff = float(np.max(np.abs(ref["H_m"] - conv["H_m"][:n_steps])) / max(float(np.max(np.abs(ref["H_m"]))), 1e-30))
    return {"max_rel_U_diff": u_diff, "max_rel_Hm_diff": hm_diff}


def run_patterned_pec_energy_audit(n_cells: int = 24, n_steps: int = 60) -> dict[str, float]:
    """Verify exact discrete symplectic energy conservation for d55_G065 in a closed PEC cavity."""
    grid_p = hf.YeeGridConfig(n_cells=n_cells, domain_size=9.6, courant=COURANT, chirality=1)
    cfg_p = tkc.CausalSlabConfig(
        name="DBR PEC Audit", model="causal_dl", mod_depth=0.0, gamma_ratio=0.0,
        slab_half_width=2.2, taper_width=0.6,
    )
    init_p = build_radial_bragg_anapole_init(
        grid_p, ANAPOLE_CFG, cfg_p, DBR_SPEC, a_core=0.45, k_eff_core=K_TARGET, lateral_taper=False
    )
    box_p = avr.build_poynting_box_spec(grid_p, cfg_p)
    res = run_radial_bragg_convergence_fdtd(
        grid_p, cfg_p, base_init=init_p, dbr=DBR_SPEC, n_steps=n_steps,
        bc_mode="pec", box=box_p, track_all_steps=True,
    )
    u_tot = res["U_tot"][:n_steps]
    return {
        "max_rel_energy_err": float(np.max(np.abs(u_tot - u_tot[0])) / max(abs(u_tot[0]), 1e-30)),
        "max_divB": res["max_divB"],
        "max_divD_abs": res["max_divD_abs"],
        "max_divD_delta": res["max_divD_delta"],
        "max_curlA_rel": res["max_curlA_rel"],
        "cfl_ratio": res["cfl_ratio"],
        "eps_inf_min": res["eps_inf_min"],
        "wp_min": res["wp_min"],
    }


# =============================================================================
# 4. Multi-Resolution Continuum Grid-Convergence Sweep Orchestration
# =============================================================================


def _m_tag(m_val: float) -> str:
    return f"m{int(round(1000.0 * m_val)):03d}"


def gap_closed_pct(mc_base: float, mc_dbr: float, m_bulk: float = M_BULK_REF) -> float:
    """Percentage of excess threshold gap (mc_base - m_bulk) closed by radial DBR."""
    if not (np.isfinite(mc_base) and np.isfinite(mc_dbr)):
        return float("nan")
    denom = mc_base - m_bulk
    if abs(denom) < 1e-15:
        return float("nan")
    return float(100.0 * (mc_base - mc_dbr) / denom)


def _run_geometry_sweep_at_level(
    level: agc.GridLevelSpec,
    grid_cfg: hf.YeeGridConfig,
    box: avr.PoyntingBoxSpec,
    dbr: RadialBraggSpec,
    m_values: tuple[float, ...],
    base_init: dict[str, Any],
    gamma_ratio: float,
    verbose: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run all modulation depths for one geometry at one grid level with memory-safe cleanup."""
    jobs = [
        (
            float(mv),
            tkc.CausalSlabConfig(
                name=f"{dbr.key} N={level.n_cells} m={mv:.3f} g={gamma_ratio:.2f}",
                model="causal_dl", mod_depth=float(mv), gamma_ratio=gamma_ratio,
            ),
        )
        for mv in m_values
    ]
    workers = 1 if level.n_cells >= 96 else max(1, min(level.max_workers, len(jobs), os.cpu_count() or 1))

    def _exec(item: tuple[float, tkc.CausalSlabConfig]) -> tuple[str, dict[str, Any]]:
        mv, cfg = item
        res = run_radial_bragg_convergence_fdtd(
            grid_cfg, cfg, base_init=base_init, dbr=dbr, n_steps=level.n_steps,
            bc_mode="mur", box=box, track_all_steps=False,
        )
        if workers == 1:
            gc.collect()
        if verbose:
            s = res["summary"]
            print(
                f"      {dbr.key:<9s} m={mv:5.3f} | U(T)/U0={s['U_gain']:8.4f} | "
                f"Phi_z/U0={s['Phi_z_norm']:7.4f} | Phi_lat/U0={s['Phi_lat_norm']:7.4f} | "
                f"max|divB|={s['max_divB']:.2e} | max|div*D|={s['max_divD_abs']:.2e} | "
                f"CFL={s['cfl_ratio']:.4f} | {s['elapsed_s']:.1f}s",
                flush=True,
            )
        return _m_tag(mv), res

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            pairs = list(ex.map(_exec, jobs))
    else:
        pairs = [_exec(item) for item in jobs]
    return dict(pairs)


def run_single_grid_level(
    level: agc.GridLevelSpec,
    base_m_values: tuple[float, ...] = BASE_M_VALUES,
    dbr_m_values: tuple[float, ...] = DBR_M_VALUES,
    gamma_ratio: float = GAMMA_RATIO,
    verbose: bool = True,
) -> dict[str, Any]:
    """Calibrate a_core(dx), sweep d00_base & d55_G065 sequentially at >=96^3, and extract m_crit."""
    t0 = time.perf_counter()
    grid_cfg = level.to_yee_config()
    cfg_ref = tkc.CausalSlabConfig(name="ref", model="causal_dl", gamma_ratio=gamma_ratio)
    box = agc.build_fixed_poynting_box_spec(grid_cfg, cfg_ref, POYNTING_XY_TARGET, POYNTING_Z_TARGET)
    workers_eff = 1 if level.n_cells >= 96 else max(1, min(level.max_workers, os.cpu_count() or 1))
    c_dbr = cells_per_dbr_pitch(level.dx, WINNING_G_R)

    if verbose:
        print(
            f"\n  [Grid {level.n_cells}^3] dx={level.dx:.4f} L_0, dt={level.dt:.5f} L_0/c, "
            f"steps={level.n_steps}, T={level.t_end:.4f} L_0/c, "
            f"{c_dbr:.2f} cells/Lambda_DBR, workers={workers_eff}, "
            f"box=(|x|,|y|={box.xy_coord:.2f}, |z|={box.z_coord:.2f})",
            flush=True,
        )

    t_cal = time.perf_counter()
    a_opt, k_opt = agc.calibrate_anapole_core_width_physical(grid_cfg, ANAPOLE_CFG)
    cal_s = time.perf_counter() - t_cal
    if verbose:
        print(
            f"    Calibrated N12_R200 via 1D brentq ({cal_s:.1f}s): "
            f"a_core={a_opt:.5f} L_0, k_eff={k_opt:.5f} L_0^-1, "
            f"r_turnon={ANAPOLE_CFG.r0 + DBR_TURNON_CORE_MULT * a_opt:.4f} L_0",
            flush=True,
        )

    base_init = build_radial_bragg_anapole_init(
        grid_cfg, ANAPOLE_CFG, cfg_ref, BASE_SPEC, a_core=a_opt, k_eff_core=k_opt
    )
    base_cal = {
        "a_core": float(base_init["a_core"]),
        "k_eff_core": float(base_init["k_eff_core"]),
        "k_eff_cavity": float(base_init["k_eff_cavity"]),
        "divB0_max": float(base_init["divB0_max"]),
        "divD0_max": float(base_init["divD0_max"]),
        "cal_s": cal_s,
    }
    if verbose:
        print(
            f"    Init d00_base: k_cav={base_cal['k_eff_cavity']:.5f}, "
            f"|divB0|={base_cal['divB0_max']:.2e}, |div*D0|={base_cal['divD0_max']:.2e}",
            flush=True,
        )
    base_runs = _run_geometry_sweep_at_level(
        level, grid_cfg, box, BASE_SPEC, base_m_values, base_init, gamma_ratio, verbose=verbose
    )
    del base_init
    gc.collect()

    dbr_init = build_radial_bragg_anapole_init(
        grid_cfg, ANAPOLE_CFG, cfg_ref, DBR_SPEC, a_core=a_opt, k_eff_core=k_opt
    )
    dbr_cal = {
        "a_core": float(dbr_init["a_core"]),
        "k_eff_core": float(dbr_init["k_eff_core"]),
        "k_eff_cavity": float(dbr_init["k_eff_cavity"]),
        "divB0_max": float(dbr_init["divB0_max"]),
        "divD0_max": float(dbr_init["divD0_max"]),
    }
    if verbose:
        print(
            f"    Init d55_G065: k_cav={dbr_cal['k_eff_cavity']:.5f}, "
            f"|divB0|={dbr_cal['divB0_max']:.2e}, |div*D0|={dbr_cal['divD0_max']:.2e}",
            flush=True,
        )
    dbr_runs = _run_geometry_sweep_at_level(
        level, grid_cfg, box, DBR_SPEC, dbr_m_values, dbr_init, gamma_ratio, verbose=verbose
    )
    del dbr_init
    gc.collect()

    base_gains = np.array([base_runs[_m_tag(mv)]["summary"]["U_gain"] for mv in base_m_values], dtype=np.float64)
    dbr_gains = np.array([dbr_runs[_m_tag(mv)]["summary"]["U_gain"] for mv in dbr_m_values], dtype=np.float64)
    mc_base = agc.extract_m_crit_loglinear(np.asarray(base_m_values), base_gains)
    mc_dbr = agc.extract_m_crit_loglinear(np.asarray(dbr_m_values), dbr_gains)
    delta_mc = float(mc_base["m_crit"] - mc_dbr["m_crit"])
    gap_pct = gap_closed_pct(mc_base["m_crit"], mc_dbr["m_crit"], M_BULK_REF)

    if verbose:
        print(
            f"    => [{level.n_cells}^3 Extracted] m_crit(base)={mc_base['m_crit']:.4f}, "
            f"m_crit(DBR)={mc_dbr['m_crit']:.4f}, Delta m_crit={delta_mc:+.4f}, "
            f"GapClsd={gap_pct:+.1f}% [level time: {time.perf_counter() - t0:.1f}s]",
            flush=True,
        )
    return {
        "level": level, "grid": grid_cfg, "box": box, "workers_used": workers_eff,
        "cells_per_dbr": c_dbr,
        "base_m_values": np.asarray(base_m_values, dtype=np.float64),
        "dbr_m_values": np.asarray(dbr_m_values, dtype=np.float64),
        "base_cal": base_cal, "dbr_cal": dbr_cal,
        "base_runs": base_runs, "dbr_runs": dbr_runs,
        "base_gains": base_gains, "dbr_gains": dbr_gains,
        "m_crit_base": mc_base, "m_crit_dbr": mc_dbr,
        "delta_m_crit": delta_mc, "gap_closed_pct": gap_pct,
        "elapsed_s": time.perf_counter() - t0,
    }


def run_radial_bragg_convergence_audit(
    levels: tuple[agc.GridLevelSpec, ...] = DEFAULT_GRID_LEVELS,
    gamma_ratio: float = GAMMA_RATIO,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run parity/PEC audits, 3-level d00_base vs d55_G065 sweep, and Richardson analysis."""
    t_all0 = time.perf_counter()
    equiv_audit = run_solver_equivalence_audit(n_cells=24, n_steps=40)
    pec_audit = run_patterned_pec_energy_audit(n_cells=24, n_steps=60)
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
            "a_core": tuple(level_results[n]["base_cal"]["a_core"] for n in ns),
            "k_eff_core": tuple(level_results[n]["base_cal"]["k_eff_core"] for n in ns),
            "k_eff_cav_dbr": tuple(level_results[n]["dbr_cal"]["k_eff_cavity"] for n in ns),
            "phi_z_base": tuple(level_results[n]["base_runs"]["m000"]["summary"]["Phi_z_norm"] for n in ns),
            "phi_lat_base": tuple(level_results[n]["base_runs"]["m000"]["summary"]["Phi_lat_norm"] for n in ns),
            "phi_z_dbr": tuple(level_results[n]["dbr_runs"]["m000"]["summary"]["Phi_z_norm"] for n in ns),
            "phi_lat_dbr": tuple(level_results[n]["dbr_runs"]["m000"]["summary"]["Phi_lat_norm"] for n in ns),
            "m_crit_base": tuple(level_results[n]["m_crit_base"]["m_crit"] for n in ns),
            "m_crit_dbr": tuple(level_results[n]["m_crit_dbr"]["m_crit"] for n in ns),
            "delta_m_crit": tuple(level_results[n]["delta_m_crit"] for n in ns),
            "gap_closed_pct": tuple(level_results[n]["gap_closed_pct"] for n in ns),
        }
        richardson = {k: agc.analyze_three_level_convergence(v, dx_t) for k, v in series_map.items()}

    return {
        "levels": levels, "gamma_ratio": gamma_ratio,
        "equiv_audit": equiv_audit, "pec_audit": pec_audit,
        "m_bulk_verified": m_bulk_verified,
        "level_results": level_results, "richardson": richardson,
        "elapsed_s": time.perf_counter() - t_all0,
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
    pec = exp["pec_audit"]
    rich = exp["richardson"]

    all_runs: list[dict[str, Any]] = []
    for lr in level_results.values():
        all_runs.extend(lr["base_runs"].values())
        all_runs.extend(lr["dbr_runs"].values())

    max_divB = max([pec["max_divB"]] + [r["max_divB"] for r in all_runs])
    max_divD_abs = max([pec["max_divD_abs"]] + [r["max_divD_abs"] for r in all_runs])
    max_divD_delta = max([pec["max_divD_delta"]] + [r["max_divD_delta"] for r in all_runs])
    max_curlA = max([pec["max_curlA_rel"]] + [r["max_curlA_rel"] for r in all_runs])
    max_cfl = max([pec["cfl_ratio"]] + [r["cfl_ratio"] for r in all_runs])
    min_eps_inf = min([pec["eps_inf_min"]] + [r["eps_inf_min"] for r in all_runs])
    min_wp = min([pec["wp_min"]] + [r["wp_min"] for r in all_runs])
    max_t_err = max(abs(r["summary"]["t_end"] - END_TIME) for r in all_runs)
    max_divB0 = max(
        max(lr["base_cal"]["divB0_max"], lr["dbr_cal"]["divB0_max"]) for lr in level_results.values()
    )
    max_divD0 = max(
        max(lr["base_cal"]["divD0_max"], lr["dbr_cal"]["divD0_max"]) for lr in level_results.values()
    )
    max_keff_err = max(abs(lr["base_cal"]["k_eff_core"] - K_TARGET) for lr in level_results.values())

    box_parity_ok = all(
        abs(lr["box"].xy_coord - POYNTING_XY_TARGET) < 1e-12
        and abs(lr["box"].z_coord - POYNTING_Z_TARGET) < 1e-12
        for lr in level_results.values()
    )
    seq_highres_ok = all(lr["workers_used"] == 1 for n_g, lr in level_results.items() if n_g >= 96)
    mc_finite_ok = all(
        np.isfinite(lr["m_crit_base"]["m_crit"]) and np.isfinite(lr["m_crit_dbr"]["m_crit"])
        for lr in level_results.values()
    )
    strict_bracket_ok = all(
        lr["m_crit_base"]["strict_triplet_bracket"] and lr["m_crit_dbr"]["strict_triplet_bracket"]
        for lr in level_results.values()
    )

    checks: dict[str, bool] = {
        "sympy_all_symbolic_proofs": all(sym_checks.values()),
        "numerical_analysis_kernel_self_tests": all(num_checks.values()),
        "solver_equivalence_vs_anapole_vortex_ring_ptc": (
            equiv["max_rel_U_diff"] < 1e-13 and equiv["max_rel_Hm_diff"] < 1e-13
        ),
        "patterned_pec_symplectic_energy_lt_1e-12": pec["max_rel_energy_err"] < 1e-12,
        "patterned_eps_inf_ge_1_and_wp_ge_0": (min_eps_inf >= 1.0 - 1e-12) and (min_wp >= -1e-12),
        "exact_T20_physical_end_time_parity": max_t_err < 1e-12,
        "fixed_physical_poynting_box_parity": box_parity_ok,
        "sequential_execution_for_96_and_128": seq_highres_ok,
        "init_discrete_divB0_and_divD0_lt_1e-13": (max_divB0 < 1e-13) and (max_divD0 < 1e-13),
        "brentq_keff_locked_to_5p000_all_grids": max_keff_err < 1e-3,
        "all_runs_discrete_divB_lt_1e-12": max_divB < 1e-12,
        "all_runs_discrete_divD_lt_1e-12": (max_divD_abs < 1e-12) and (max_divD_delta < 1e-12),
        "all_runs_radiation_gauge_lt_1e-12": max_curlA < 1e-12,
        "all_runs_spatially_resolved_cfl_lt_1": max_cfl < 1.0,
        "bulk_floquet_floor_verified_0p0583": abs(exp["m_bulk_verified"] - M_BULK_REF) < 0.002,
        "m_crit_finite_and_strictly_bracketed_all_grids": mc_finite_ok and strict_bracket_ok,
    }
    if rich:
        lin2_err = abs(
            rich["delta_m_crit"]["rich2_96_128"]
            - (rich["m_crit_base"]["rich2_96_128"] - rich["m_crit_dbr"]["rich2_96_128"])
        )
        lin4_err = abs(
            rich["delta_m_crit"]["rich4_3level"]
            - (rich["m_crit_base"]["rich4_3level"] - rich["m_crit_dbr"]["rich4_3level"])
        )
        checks["richardson_linear_consistency_O_dx2_and_O_dx4"] = (
            lin2_err < 1e-14 and lin4_err < 1e-14
            and np.isfinite(rich["m_crit_base"]["rich2_96_128"])
            and np.isfinite(rich["m_crit_dbr"]["rich2_96_128"])
            and np.isfinite(rich["m_crit_base"]["rich4_3level"])
            and np.isfinite(rich["m_crit_dbr"]["rich4_3level"])
        )

    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "metrics": {
            "n_runs": len(all_runs),
            "max_divB": max_divB, "max_divD_abs": max_divD_abs, "max_divD_delta": max_divD_delta,
            "max_curlA_rel": max_curlA, "max_cfl": max_cfl,
            "max_divB0": max_divB0, "max_divD0": max_divD0,
            "max_keff_err": max_keff_err, "max_t_err": max_t_err,
            "equiv_U_diff": equiv["max_rel_U_diff"], "equiv_Hm_diff": equiv["max_rel_Hm_diff"],
            "pec_energy_err": pec["max_rel_energy_err"],
        },
    }


# =============================================================================
# 6. Structured Terminal Convergence Tables
# =============================================================================


def _print_headline_tables(exp: dict[str, Any]) -> None:
    """Print Table [1] headline continuum convergence and Richardson/p_obs summary."""
    level_results: dict[int, dict[str, Any]] = exp["level_results"]
    rich = exp["richardson"]
    n_order = [lvl.n_cells for lvl in exp["levels"]]

    print("\n[1] Headline Grid-Convergence Table (d00_base vs. d55_G065 at gamma/omega_0 = 0.02, T = 20.0 L_0/c)")
    hdr = (
        f"{'Grid':<13} {'dx':>6} {'dt':>7} {'Steps':>5} {'c/L_DBR':>7} | "
        f"{'a_core':>7} | {'Phi_z(D)':>8} {'Phi_lt(D)':>9} | "
        f"{'m_c(base)':>9} {'m_c(DBR)':>9} {'Delta m_c':>10} {'GapClsd':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    for n_g in n_order:
        lr = level_results[n_g]
        lvl = lr["level"]
        s_d0 = lr["dbr_runs"]["m000"]["summary"]
        mc_b, mc_d = lr["m_crit_base"]["m_crit"], lr["m_crit_dbr"]["m_crit"]
        print(
            f"{f'{n_g}^3':<13} {lvl.dx:6.4f} {lvl.dt:7.5f} {lvl.n_steps:5d} {lr['cells_per_dbr']:7.2f} | "
            f"{lr['base_cal']['a_core']:7.4f} | "
            f"{s_d0['Phi_z_norm']:8.4f} {s_d0['Phi_lat_norm']:9.4f} | "
            f"{mc_b:9.4f} {mc_d:9.4f} {lr['delta_m_crit']:+10.4f} {lr['gap_closed_pct']:+7.1f}%"
        )

    if rich:
        print("-" * len(hdr))
        for tag, rkey in (("Rich O(dx^2)", "rich2_96_128"), ("Rich O(dx^4)", "rich4_3level")):
            mc_b_r = rich["m_crit_base"][rkey]
            mc_d_r = rich["m_crit_dbr"][rkey]
            dm_r = rich["delta_m_crit"][rkey]
            gap_r = gap_closed_pct(mc_b_r, mc_d_r, M_BULK_REF)
            print(
                f"{tag:<13} {0.0:6.4f} {0.0:7.5f} {'  inf':>5} {'    inf':>7} | "
                f"{rich['a_core'][rkey]:7.4f} | "
                f"{rich['phi_z_dbr'][rkey]:8.4f} {rich['phi_lat_dbr'][rkey]:9.4f} | "
                f"{mc_b_r:9.4f} {mc_d_r:9.4f} {dm_r:+10.4f} {gap_r:+7.1f}%"
            )
        print(
            f"    (Phi_z(D), Phi_lt(D) above are unmodulated m=0.00 d55_G065; side-by-side base vs. DBR in [2].)\n"
            f"    (GapClsd = (m_c^base - m_c^DBR) / (m_c^base - {M_BULK_REF:.4f}); "
            f"Rich O(dx^2) = (16*Q_128 - 9*Q_96) / 7; Rich O(dx^4) = 3-level quadratic-in-dx^2.)"
        )
        print("\n    Richardson Extrapolations & Observed Convergence Orders (p_obs):")
        for label, key in (
            ("m_crit(d00_base)", "m_crit_base"),
            ("m_crit(d55_G065)", "m_crit_dbr"),
            ("Delta m_crit", "delta_m_crit"),
            ("GapClosed (%)", "gap_closed_pct"),
            ("a_core(N12_R200)", "a_core"),
            ("Phi_z/U0 (base)", "phi_z_base"),
            ("Phi_lat/U0 (base)", "phi_lat_base"),
            ("Phi_z/U0 (DBR)", "phi_z_dbr"),
            ("Phi_lat/U0 (DBR)", "phi_lat_dbr"),
        ):
            r = rich[key]
            p_str = f"{r['p_obs']:.2f}" if np.isfinite(r["p_obs"]) else "non-mono"
            print(
                f"      {label:<18s}: (96,128)={r['rich2_96_128']:9.5f} | "
                f"(64,128)={r['rich2_64_128']:9.5f} | 3-lvl O(dx^4)={r['rich4_3level']:9.5f} | "
                f"|Q_128-Q_96|={r['fine_pair_diff']:.5f} | p_obs={p_str}"
            )


def print_convergence_report(exp: dict[str, Any], ver: dict[str, Any]) -> None:
    """Print full convergence report: headline table, leakage comparison, 24-run table, audit."""
    level_results: dict[int, dict[str, Any]] = exp["level_results"]
    rich = exp["richardson"]
    n_order = [lvl.n_cells for lvl in exp["levels"]]

    print("\n" + "=" * 124)
    print("3D YEE-ADE CONTINUUM GRID-CONVERGENCE AUDIT: UNPATTERNED N12_R200 (d00_base) vs. RADIAL DBR (d55_G065)")
    print(
        f"Domain L={DOMAIN_SIZE:.1f} L_0, Courant S={COURANT:.2f}, Exact T={END_TIME:.1f} L_0/c, "
        f"gamma/omega_0={exp['gamma_ratio']:.2f}, d55_G065=(delta={WINNING_DELTA_DBR:.2f}, G_r={WINNING_G_R:.1f}, "
        f"Lambda_DBR={LAMBDA_DBR:.4f} L_0)"
    )
    print(
        f"Locked Poynting box: |x|,|y|={POYNTING_XY_TARGET:.2f} L_0, |z|={POYNTING_Z_TARGET:.2f} L_0 | "
        f"Bulk Floquet floor m_bulk={exp['m_bulk_verified']:.4f} (ref {M_BULK_REF:.4f})"
    )
    print("=" * 124)

    _print_headline_tables(exp)

    print("\n[2] Unmodulated (m = 0.00, gamma/omega_0 = 0.02) Leakage Split: d00_base vs. d55_G065")
    print(
        f"{'Grid':<13} | {'k_core':>7} {'Base Phi_z':>10} {'Base Phi_lt':>11} {'Base U/U0':>9} | "
        f"{'k_cav':>7} {'DBR Phi_z':>10} {'DBR Phi_lt':>11} {'DBR U/U0':>9} {'dPhi_lat':>9}"
    )
    print("-" * 112)
    for n_g in n_order:
        lr = level_results[n_g]
        sb, sd = lr["base_runs"]["m000"]["summary"], lr["dbr_runs"]["m000"]["summary"]
        dlat = 100.0 * (sd["Phi_lat_norm"] - sb["Phi_lat_norm"]) / max(abs(sb["Phi_lat_norm"]), 1e-30)
        print(
            f"{f'{n_g}^3':<13} | {lr['base_cal']['k_eff_core']:7.4f} {sb['Phi_z_norm']:10.4f} "
            f"{sb['Phi_lat_norm']:11.4f} {sb['U_gain']:9.4f} | "
            f"{lr['dbr_cal']['k_eff_cavity']:7.4f} {sd['Phi_z_norm']:10.4f} "
            f"{sd['Phi_lat_norm']:11.4f} {sd['U_gain']:9.4f} {dlat:+8.1f}%"
        )
    if rich:
        for tag, rkey in (("Rich O(dx^2)", "rich2_96_128"), ("Rich O(dx^4)", "rich4_3level")):
            pb, pd = rich["phi_lat_base"][rkey], rich["phi_lat_dbr"][rkey]
            dlat_r = 100.0 * (pd - pb) / max(abs(pb), 1e-30)
            print(
                f"{tag:<13} | {rich['k_eff_core'][rkey]:7.4f} {rich['phi_z_base'][rkey]:10.4f} "
                f"{pb:11.4f} {'    n/a':>9} | "
                f"{rich['k_eff_cav_dbr'][rkey]:7.4f} {rich['phi_z_dbr'][rkey]:10.4f} "
                f"{pd:11.4f} {'    n/a':>9} {dlat_r:+8.1f}%"
            )

    print("\n[3] Full 24-Run Diagnostics Across Resolutions (Exact t = T = 20.0000 L_0/c)")
    print(
        f"{'Grid':<6} {'Geometry':<9} {'m':>6} {'U(T)/U0':>9} {'Phi_z':>8} {'Phi_lat':>8} "
        f"{'max|divB|':>10} {'max|div*D|':>10} {'|B-cA|_rel':>10} {'CFL':>7} {'Time':>6}"
    )
    print("-" * 102)
    for n_g in n_order:
        lr = level_results[n_g]
        for geom_name, m_vals, runs in (
            ("d00_base", lr["base_m_values"], lr["base_runs"]),
            ("d55_G065", lr["dbr_m_values"], lr["dbr_runs"]),
        ):
            for mv in m_vals:
                s = runs[_m_tag(float(mv))]["summary"]
                print(
                    f"{f'{n_g}^3':<6} {geom_name:<9} {mv:6.3f} {s['U_gain']:9.4f} "
                    f"{s['Phi_z_norm']:8.4f} {s['Phi_lat_norm']:8.4f} "
                    f"{s['max_divB']:10.2e} {s['max_divD_abs']:10.2e} "
                    f"{s['max_curlA_rel']:10.2e} {s['cfl_ratio']:7.4f} {s['elapsed_s']:5.1f}s"
                )

    print("\n[4] Conservation, Calibration & Convergence Verification Summary")
    for k, ok in ver["checks"].items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {k}")
    m = ver["metrics"]
    print(
        f"    Runs={m['n_runs']}, max|div_h B|={m['max_divB']:.2e}, "
        f"max|div_h^* D|={m['max_divD_abs']:.2e} (delta={m['max_divD_delta']:.2e}), "
        f"max|B-curl A|_rel={m['max_curlA_rel']:.2e}, max CFL={m['max_cfl']:.4f}"
    )
    print(
        f"    max|k_eff-5|={m['max_keff_err']:.2e}, max|T-20|={m['max_t_err']:.2e}, "
        f"delta_DBR=0 equiv={m['equiv_U_diff']:.2e}, PEC energy err={m['pec_energy_err']:.2e}, "
        f"Total wall time={exp['elapsed_s']:.1f}s"
    )
    print(f"    OVERALL STATUS: {'ALL CHECKS PASSED' if ver['all_passed'] else 'VERIFICATION FAILED'}")
    print("=" * 124)


# =============================================================================
# 7. 2-Panel Convergence Figure & CLI Entry Point
# =============================================================================


def _plot_panel_a_mcrit(
    ax_a: plt.Axes,
    exp: dict[str, Any],
    n_order: list[int],
    col_b: str,
    col_d: str,
) -> None:
    """Render Panel (a): m_crit vs. (dx/L_0)^2 with O(dx^2) & O(dx^4) Richardson extrapolations."""
    level_results: dict[int, dict[str, Any]] = exp["level_results"]
    rich = exp["richardson"]
    dx2_arr = np.array([level_results[n]["level"].dx ** 2 for n in n_order], dtype=np.float64)
    mc_b_arr = np.array([level_results[n]["m_crit_base"]["m_crit"] for n in n_order], dtype=np.float64)
    mc_d_arr = np.array([level_results[n]["m_crit_dbr"]["m_crit"] for n in n_order], dtype=np.float64)

    ax_a.plot(dx2_arr, mc_b_arr, color=col_b, marker="s", ms=7.2, lw=2.0, zorder=4,
              label=r"Unpatterned N12_R200 ($\delta_{\mathrm{DBR}}=0.00$)")
    ax_a.plot(dx2_arr, mc_d_arr, color=col_d, marker="D", ms=7.2, lw=2.0, zorder=4,
              label=r"Radial DBR d55_G065 ($\delta=0.55, G_r=6.5$)")

    if rich:
        x_pair = np.array([0.0, level_results[128]["level"].dx ** 2, level_results[96]["level"].dx ** 2])
        for key, col, lbl_tag in (("m_crit_base", col_b, "base"), ("m_crit_dbr", col_d, "DBR")):
            r2_inf = rich[key]["rich2_96_128"]
            r4_inf = rich[key]["rich4_3level"]
            y_pair = np.array([r2_inf, rich[key]["q_128"], rich[key]["q_96"]])
            ax_a.plot(x_pair, y_pair, color=col, ls="--", lw=1.5, alpha=0.85, zorder=3)
            ax_a.scatter(
                [0.0], [r2_inf], marker="*", s=175, color=col, edgecolor="black", lw=0.8, zorder=7,
                label=rf"{lbl_tag} $\mathcal{{O}}(\Delta x^2)$: {r2_inf:.4f} | $\mathcal{{O}}(\Delta x^4)$: {r4_inf:.4f}",
            )
            ax_a.scatter(
                [0.0], [r4_inf], marker="o", s=120, facecolors="none", edgecolors=col, lw=1.2, zorder=6,
            )

        rb, rd = rich["m_crit_base"]["rich2_96_128"], rich["m_crit_dbr"]["rich2_96_128"]
        dm_inf = rich["delta_m_crit"]["rich2_96_128"]
        gap_inf = gap_closed_pct(rb, rd, M_BULK_REF)
        ax_a.annotate(
            "", xy=(0.0016, rd), xytext=(0.0016, rb),
            arrowprops={"arrowstyle": "<->", "color": "#222222", "lw": 1.3},
        )
        ax_a.annotate(
            rf"$\Delta m_c(\Delta x\!\to\!0)={dm_inf:+.4f}$" + "\n" + rf"({gap_inf:+.1f}% gap closed toward $m_{{\mathrm{{bulk}}}}$)",
            xy=(0.0019, 0.5 * (rb + rd)),
            xytext=(0.0055, 0.118),
            fontsize=8.1, va="center", ha="left", color="#111111",
            bbox={"boxstyle": "round,pad=0.30", "facecolor": "#fffbeb", "edgecolor": "#d97706", "alpha": 0.95},
            arrowprops={"arrowstyle": "->", "color": "#b45309", "lw": 1.15, "connectionstyle": "arc3,rad=-0.18"},
        )

    for x2, yb, yd in zip(dx2_arr, mc_b_arr, mc_d_arr):
        ax_a.annotate(f"{yb:.4f}", (x2, yb), textcoords="offset points", xytext=(0, 8),
                      ha="center", fontsize=7.5, color=col_b, fontweight="bold")
        ax_a.annotate(f"{yd:.4f}", (x2, yd), textcoords="offset points", xytext=(0, -13),
                      ha="center", fontsize=7.5, color=col_d, fontweight="bold")

    ax_a.axhline(
        M_BULK_REF, color="#222222", ls="-.", lw=1.4,
        label=rf"Bulk $4\times 4$ Floquet floor $m_{{\mathrm{{bulk}}}}={M_BULK_REF:.4f}$",
    )
    ax_a.axvline(0.0, color="#666666", lw=0.9, ls=":")
    y_hi = max(float(np.max(mc_b_arr)), float(np.max(mc_d_arr))) + 0.032
    ax_a.set_xlim(-0.003, max(float(np.max(dx2_arr)), 0.04) * 1.12)
    ax_a.set_ylim(0.04, max(y_hi, 0.21))
    ax_a.set_xlabel(r"Squared Grid Spacing $(\Delta x / L_0)^2$", fontsize=10.0)
    ax_a.set_ylabel(r"Break-Even Parametric Threshold $m_{\mathrm{crit}}(\Delta x)$", fontsize=10.0)
    ax_a.set_title(r"(a) Threshold Convergence vs. $(\Delta x/L_0)^2$ & Richardson Extrapolation", fontsize=10.4, pad=20)
    ax_a.grid(True, alpha=0.28)
    ax_a.legend(loc="lower right", fontsize=7.1, framealpha=0.94)

    ax_top = ax_a.twiny()
    ax_top.set_xlim(ax_a.get_xlim())
    ax_top.set_xticks([0.0] + list(dx2_arr))
    ax_top.set_xticklabels([r"$\Delta x\!\to\!0$"] + [rf"${n}^3$" for n in n_order], fontsize=8.4)


def plot_convergence_diagnostics(
    exp: dict[str, Any],
    ver: dict[str, Any],
    out_path: Path = DEFAULT_FIG_PATH,
) -> Path:
    """Save 2-panel convergence figure to figures/anapole_radial_bragg_convergence.png."""
    level_results: dict[int, dict[str, Any]] = exp["level_results"]
    n_order = [lvl.n_cells for lvl in exp["levels"]]
    col_b, col_d = "#1f4e79", "#dc2626"

    fig = plt.figure(figsize=(14.6, 6.1), dpi=180)
    gs = GridSpec(1, 2, figure=fig, wspace=0.25, left=0.07, right=0.97, top=0.84, bottom=0.13)

    ax_a = fig.add_subplot(gs[0, 0])
    _plot_panel_a_mcrit(ax_a, exp, n_order, col_b, col_d)

    ax_b = fig.add_subplot(gs[0, 1])
    res_styles = {
        64: (":", "o", 1.7, 5.4, 0.72),
        96: ("--", "^", 1.9, 5.9, 0.88),
        128: ("-", "D", 2.3, 6.2, 1.00),
    }
    for n_g in n_order:
        lr = level_results[n_g]
        ls, mk, lw, ms, alpha = res_styles.get(n_g, ("-", "o", 1.8, 5.5, 0.9))
        ax_b.semilogy(
            lr["base_m_values"], lr["base_gains"],
            color=col_b, ls=ls, marker=mk, lw=lw, ms=ms, alpha=alpha,
            label=rf"d00_base ${n_g}^3$ ($m_c={lr['m_crit_base']['m_crit']:.4f}$)",
        )
        ax_b.semilogy(
            lr["dbr_m_values"], lr["dbr_gains"],
            color=col_d, ls=ls, marker=mk, lw=lw, ms=ms, alpha=alpha,
            label=rf"d55_G065 ${n_g}^3$ ($m_c={lr['m_crit_dbr']['m_crit']:.4f}$)",
        )

    ax_b.axhline(
        1.0, color="#111111", lw=1.2, ls="-", alpha=0.75,
        label=r"Break-even $U_{\mathrm{EM}}(T)/U_{\mathrm{EM}}(0)=1$",
    )
    ax_b.set_xlabel(r"Plasma-Frequency Modulation Depth $m$", fontsize=10.0)
    ax_b.set_ylabel(r"Final EM Energy Gain $U_{\mathrm{EM}}(T) / U_{\mathrm{EM}}(0)$ ($T = 20.0\,L_0/c$)", fontsize=10.0)
    ax_b.set_title(r"(b) Threshold-Bracketing Energy Gain Across $64^3, 96^3, 128^3$ ($\gamma/\omega_0=0.02$)", fontsize=10.4, pad=20)
    ax_b.grid(True, which="both", alpha=0.25)
    ax_b.legend(loc="lower right", fontsize=7.1, ncol=2, framealpha=0.94)

    m_ver = ver["metrics"]
    badge = (
        f"Exact $T={END_TIME:.1f}\\,L_0/c$, $S={COURANT:.2f}$\n"
        f"$\\max|\\nabla_h\\cdot\\mathbf{{B}}| = {m_ver['max_divB']:.1e}$\n"
        f"$\\max|\\nabla_h^*\\cdot\\mathbf{{D}}| = {m_ver['max_divD_abs']:.1e}$\n"
        f"$\\max\\mathrm{{CFL}} = {m_ver['max_cfl']:.4f} < 1$\n"
        f"$\\max|k_{{\\mathrm{{eff}}}}-5| = {m_ver['max_keff_err']:.1e}$"
    )
    ax_b.text(
        0.03, 0.96, badge, transform=ax_b.transAxes, va="top", ha="left", fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#f7f9fc", "edgecolor": "#8899aa", "alpha": 0.93},
    )

    status = "ALL CHECKS PASSED" if ver["all_passed"] else "VERIFICATION FAILED"
    fig.suptitle(
        rf"3D Yee-ADE Continuum Convergence: N12_R200 Unpatterned vs. Radial DBR d55_G065 "
        rf"($L=12.8\,L_0, S=0.40, T=20.0\,L_0/c$)  |  {status}",
        fontsize=11.0, fontweight="bold", y=0.965,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _parse_levels(raw: str) -> tuple[agc.GridLevelSpec, ...]:
    by_n = {lvl.n_cells: lvl for lvl in DEFAULT_GRID_LEVELS}
    out: list[agc.GridLevelSpec] = []
    for tok in raw.split(","):
        n_val = int(tok.strip())
        if n_val not in by_n:
            raise ValueError(f"Unsupported grid level {n_val}; choose from {sorted(by_n)}")
        out.append(by_n[n_val])
    return tuple(out)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: symbolic proofs, 3-level convergence sweep, verification & figure."""
    parser = argparse.ArgumentParser(
        description="Standalone 3-level 3D Yee-ADE convergence audit: d00_base vs. d55_G065."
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
        "--fig-path", type=str, default="figures/anapole_radial_bragg_convergence.png",
        help="Output convergence figure path (default: figures/anapole_radial_bragg_convergence.png).",
    )
    args = parser.parse_args(argv)
    levels = _parse_levels(args.levels)

    print("[1/4] Running SymPy symbolic proofs & numerical-analysis kernel self-tests...", flush=True)
    sym_checks = verify_symbolic_radial_bragg_convergence()
    num_checks = agc.verify_numerical_analysis_kernels()
    for name, ok in {**sym_checks, **num_checks}.items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}", flush=True)

    print(
        f"[2/4] Running 3-level continuum audit across {[l.n_cells for l in levels]} "
        f"(d00_base vs. d55_G065; 96^3 & 128^3 strictly sequential max_workers=1)...",
        flush=True,
    )
    exp = run_radial_bragg_convergence_audit(levels=levels, gamma_ratio=args.gamma_ratio, verbose=True)

    print("\n[3/4] Running conservation, calibration, CFL, parity, and Richardson verification suite...", flush=True)
    ver = verify_conservation(sym_checks, num_checks, exp)
    print_convergence_report(exp, ver)

    fig_target = Path(args.fig_path)
    if not fig_target.is_absolute():
        fig_target = REPO_ROOT / fig_target
    print(f"[4/4] Saving 2-panel convergence figure to {args.fig_path} ...", flush=True)
    plot_convergence_diagnostics(exp, ver, out_path=fig_target)
    print(f"Saved figure: {args.fig_path}", flush=True)

    return 0 if ver["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())











