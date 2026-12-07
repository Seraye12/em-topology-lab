"""Stage 2 Research Module: Causal Nonlinear Saturation & Helical Self-Organization of N12_R200 Anapole.

Investigates causal nonlinear parametric saturation and late-time helical self-organization of the
super-light-line N12_R200 alternating 12-vortex toroidal anapole (N = 12, M = 6, R_0 = 2.00 L_0,
k_eff = 5.000 L_0^-1, k_phi = 3.000 L_0^-1 = 1.200 k_vac) pumped above parametric threshold inside
an open causal Drude-Lorentz PTC slab (gamma/omega_0 = 0.02) over T = 50.0 L_0/c (625 Yee steps
on a 64^3 grid).

Reuses N12_R200 initialization, 3D staggered Yee-ADE Drude-Lorentz slab stepping conventions,
radiation-gauge helicity tracking, and radial-Bragg d55_G065 profiles (read-only) from:
  - src/topology_ptc/hopfion_fdtd.py
  - src/topology_ptc/torus_knot_ptc.py
  - src/topology_ptc/torus_knot_causal_ptc.py
  - src/topology_ptc/anapole_vortex_ring_ptc.py
  - src/topology_ptc/anapole_radial_bragg.py

Causal Nonlinear Saturation Models (Inside ADE Polarization Update; Faraday Curl Unmodified)
--------------------------------------------------------------------------------------------
Local intensities |E|^2 and |P|^2 are evaluated symmetrically at Yee cell centers (4-edge averages)
and interpolated back to interior Yee edges (4-cell averages) to avoid any azimuthal staggering bias.

  * Model A -- Parametric Pump-Depletion Saturation:
        m_eff(r, t) = m / (1 + |E(r, t)|^2 / E_sat^2),
        omega_p^2(r, t) = w_p(r) * omega_p0^2 * [1 + m_eff(r, t) * cos(Omega_mod * t)].
  * Model B -- Nonlinear Kerr / Duffing Polariton Detuning:
        omega_{0,eff}^2(r, t) = omega_0^2 * [1 + beta_Kerr * |P(r, t)|^2 / P_sat^2],
    with physical polarization P = w_p(r) * P_tilde and hardening stiffness beta_Kerr > 0.

Units & Conventions
-------------------
- Natural Heaviside-Lorentz units: c = eps_0 = mu_0 = 1, L_0 = 1, so H = B.
- Temporal / radiation gauge: Phi = 0, dA/dt = -E, B = curl(A).
- Grid: 64^3 cubic Yee, L = 12.8 L_0 (dx = 0.20 L_0), S = 0.40 (dt = 0.08 L_0/c), 625 steps
  (T = 50.0 L_0/c), 2nd-order Mur ABCs.
- Drude-Lorentz slab: eps_inf_slab = 1.5, omega_0 = 3.5, omega_p0^2 = 15.0, Omega_mod = 5.0
  (omega_knot = 2.5 => eps_DL(2.5) = 4.000, chi_eff = 2.500), gamma/omega_0 = 0.02.
- Growth rate: Gamma_late = 0.5 * slope(ln U_EM, t in [35, 50] L_0/c) (amplitude rate).
- Relative magnetic helicity: H_hat(t) = H_m(t) / U_B(t) evaluated synchronously at t^{n+1/2}.
- Core force-free Beltrami alignment inside r_min = sqrt((R - R_0)^2 + z^2) < 2 * a_core:
      B_align(t) = 1 - ||J_tot x B||_{L^2(core)} / || |J_tot| |B| ||_{L^2(core)} in [0, 1],
  with J_tot^{n+1/2} = d_t P^{n+1/2} + eps_inf * d_t E^{n+1/2} (= curl_h^*(B^{n+1/2})).
- Exact discrete instantaneous Poynting power balance on Omega_int:
      (U_{EM,int}^{n+1} - U_{EM,int}^n) / dt + Phi_{Poynting}^{n+1/2}
      + <E^{n+1/2}, J_P^{n+1/2}>_{Omega_int} == 0  (< 1e-12 across every step of every run).

Paper Provenance
----------------
- K. S. Yee (1966); G. Mur (1981); A. Taflove & S. C. Hagness, FDTD (3rd ed., 2005), Ch. 9.
- L. Woltjer, PNAS 44, 489 (1958); J. B. Taylor, PRL 33, 1139 (1974) & RMP 58, 741 (1986).
- A. E. Miroshnichenko et al., Nat. Commun. 6, 8069 (2015); N. Papasimakis et al., Nat. Mater. 15, 263 (2016).
- E. Lustig et al., Optica 5, 1390 (2018); M. Lyubarov et al., Science 377, 425 (2022);
  D. M. Solis, R. Kastner & N. Engheta, Photonics Res. 9, 1842 (2021).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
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
    from . import anapole_radial_bragg as arb
    from . import anapole_vortex_ring_ptc as avr
    from . import hopfion_fdtd as hf
    from . import torus_knot_causal_ptc as tkc
    from . import torus_knot_ptc as tkp
except ImportError:
    import anapole_radial_bragg as arb
    import anapole_vortex_ring_ptc as avr
    import hopfion_fdtd as hf
    import torus_knot_causal_ptc as tkc
    import torus_knot_ptc as tkp

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIG_PATH = REPO_ROOT / "figures" / "anapole_nonlinear_saturation.png"

DOMAIN_SIZE = 12.8
COURANT = 0.40
DEFAULT_N_CELLS = 64
DEFAULT_N_STEPS = 625  # 625 * 0.08 = 50.0 L_0/c
GAMMA_RATIO = 0.02
K_TARGET = 5.0
OMEGA_KNOT_REF = 2.5
EPS_EFF_REF = 4.0
CHI_EFF_REF = 2.5
LATE_T_START = 35.0
LATE_T_END = 50.0

DEFAULT_E_SAT = 0.045
DEFAULT_P_SAT = 0.35
DEFAULT_BETA_KERR = 1.00

DEFAULT_M_VALUES: tuple[float, ...] = (0.24, 0.30, 0.38)
ANAPOLE_CFG = avr.AnapoleRingConfig(n_vortices=12, r0=2.00, sigma=1.0, k_target=K_TARGET)
DBR_D55_G065 = arb.RadialBraggSpec(
    key="d55_G065",
    label="Radial DBR (d=0.55, Gr=6.5)",
    short_label="d55_G065",
    delta_dbr=0.55,
    g_r=6.5,
)



@dataclass(frozen=True)
class NonlinearModelConfig:
    """Specification of a local causal nonlinear saturation mechanism in the ADE update."""

    mode: Literal["linear", "pump_depletion", "kerr_duffing"]
    e_sat: float = DEFAULT_E_SAT
    p_sat: float = DEFAULT_P_SAT
    beta_kerr: float = DEFAULT_BETA_KERR

    @property
    def tag(self) -> str:
        if self.mode == "linear":
            return "lin"
        if self.mode == "pump_depletion":
            return "modA"
        return "modB"

    @property
    def label(self) -> str:
        if self.mode == "linear":
            return "Unsaturated Linear"
        if self.mode == "pump_depletion":
            return "Model A (Pump Depl.)"
        return "Model B (Kerr/Duffing)"


@dataclass(frozen=True)
class SaturationRunSpec:
    """Single simulation case in the Stage 2 saturation & helical self-organization matrix."""

    key: str
    label: str
    short_label: str
    mod_depth: float
    nl_cfg: NonlinearModelConfig
    dbr: arb.RadialBraggSpec | None = None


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


def _verify_symbolic_small_signal_reduction() -> bool:
    """Prove exact small-signal reduction of Model A & Model B and Kerr polariton upshift."""
    m, I_E, I_P, E_sat, P_sat, w0, beta_k = sp.symbols(
        "m I_E I_P E_sat P_sat w0 beta_k", positive=True
    )
    einf, wp, k_w, W = sp.symbols("einf wp k_w W", positive=True)

    # Model A: m_eff = m / (1 + I_E / E_sat^2)
    m_eff = m / (1 + I_E / E_sat**2)
    lim_A_inf = sp.limit(m_eff, E_sat, sp.oo)
    lim_A_zero = sp.simplify(m_eff.subs(I_E, 0))
    dm_dI = sp.simplify(sp.diff(m_eff, I_E))
    dm_expected = -m / (E_sat**2 * (1 + I_E / E_sat**2) ** 2)
    model_a_ok = (
        sp.simplify(lim_A_inf - m) == 0
        and sp.simplify(lim_A_zero - m) == 0
        and sp.simplify(dm_dI - dm_expected) == 0
        and bool(dm_expected.is_negative)
    )

    # Model B: w0_eff^2 = w0^2 * (1 + beta_k * I_P / P_sat^2)
    w0_eff_sq = w0**2 * (1 + beta_k * I_P / P_sat**2)
    lim_B_beta0 = sp.simplify(w0_eff_sq.subs(beta_k, 0))
    lim_B_pinf = sp.limit(w0_eff_sq, P_sat, sp.oo)
    dw0_dI = sp.simplify(sp.diff(w0_eff_sq, I_P))
    # Lower polariton branch upshift d(omega_-^2)/dW > 0 identically:
    b_W = einf * W + wp**2 + k_w**2
    Delta = b_W**2 - 4 * einf * k_w**2 * W
    omega_m_sq = (b_W - sp.sqrt(Delta)) / (2 * einf)
    d_om_dW = sp.simplify(sp.diff(omega_m_sq, W))
    d_om_target = (sp.sqrt(Delta) - (b_W - 2 * k_w**2)) / (2 * sp.sqrt(Delta))
    gap_identity = sp.simplify(Delta - (b_W - 2 * k_w**2) ** 2 - 4 * k_w**2 * wp**2)
    model_b_ok = (
        sp.simplify(lim_B_beta0 - w0**2) == 0
        and sp.simplify(lim_B_pinf - w0**2) == 0
        and sp.simplify(dw0_dI - w0**2 * beta_k / P_sat**2) == 0
        and sp.simplify(d_om_dW - d_om_target) == 0
        and gap_identity == 0
    )
    return model_a_ok and model_b_ok


def _verify_symbolic_saturation_scaling() -> bool:
    """Prove Model A steady-state E_eq = E_sat*sqrt(m/m_crit - 1), stability & Model B scaling."""
    m, m_c, E_sat, P_sat, beta_k, kappa, c_det, E, P = sp.symbols(
        "m m_c E_sat P_sat beta_k kappa c_det E P", positive=True
    )
    f_A = kappa * (m / (1 + E**2 / E_sat**2) - m_c) * E
    E_eq = E_sat * sp.sqrt(m / m_c - 1)
    fp_res = sp.simplify(f_A.subs(E, E_eq))
    jac_eq = sp.simplify(sp.diff(f_A, E).subs(E, E_eq))
    jac_target = -2 * kappa * m_c * (m - m_c) / m
    dm = sp.Symbol("dm", positive=True)
    jac_stable = sp.simplify(jac_eq.subs(m, m_c + dm)).is_negative

    dw_B = c_det * beta_k * P**2 / P_sat**2
    P_eq = P_sat * sp.sqrt(kappa / (c_det * beta_k)) * (m**2 - m_c**2) ** sp.Rational(1, 4)
    detune_bal = sp.simplify(
        ((kappa * m) ** 2 - dw_B.subs(P, P_eq) ** 2) - (kappa * m_c) ** 2
    )
    return (
        fp_res == 0
        and sp.simplify(jac_eq - jac_target) == 0
        and bool(jac_stable)
        and detune_bal == 0
    )


def _verify_symbolic_beltrami_extremum() -> bool:
    """Prove Woltjer-Taylor helicity extremum curl(B) = alpha*B => J x B = 0 and H/U_B = 2/alpha."""
    x, y, z = sp.symbols("x y z", real=True)
    alpha = sp.Symbol("alpha", real=True, nonzero=True)
    eps = sp.Symbol("eps", real=True)
    coords = (x, y, z)

    Ax, Ay, Az = [sp.Function(n)(x, y, z) for n in ("Ax", "Ay", "Az")]
    ex, ey, ez = [sp.Function(n)(x, y, z) for n in ("etax", "etay", "etaz")]
    A_v = sp.Matrix([Ax, Ay, Az])
    eta_v = sp.Matrix([ex, ey, ez])

    A_eps = A_v + eps * eta_v
    B_eps = _sym_curl(A_eps, coords)
    L_eps = sp.Rational(1, 2) * B_eps.dot(B_eps) - sp.Rational(1, 2) * alpha * A_eps.dot(B_eps)
    delta_L = sp.diff(L_eps, eps).subs(eps, 0)

    B_v = _sym_curl(A_v, coords)
    curl_B = _sym_curl(B_v, coords)
    el_bulk = eta_v.dot(curl_B - alpha * B_v)
    bnd_div = _sym_div(eta_v.cross(B_v - sp.Rational(1, 2) * alpha * A_v), coords)
    wol_res = sp.simplify(delta_L - (el_bulk + bnd_div))

    # On a Beltrami state curl(B) = alpha*B: J x B == 0, div(alpha*B) == 0, H/U_B == 2/alpha
    Bx_s, By_s, Bz_s = sp.symbols("Bx_s By_s Bz_s", real=True)
    B_s = sp.Matrix([Bx_s, By_s, Bz_s])
    J_bel = alpha * B_s
    jxb_zero = all(sp.simplify(c) == 0 for c in J_bel.cross(B_s))
    div_ab_zero = sp.simplify(_sym_div(alpha * B_v, coords)) == 0
    A_bel = B_s / alpha
    h_hat = sp.simplify(A_bel.dot(B_s) / (sp.Rational(1, 2) * B_s.dot(B_s)))
    h_hat_ok = sp.simplify(h_hat - 2 / alpha) == 0
    return (wol_res == 0) and jxb_zero and div_ab_zero and h_hat_ok


def _verify_symbolic_discrete_yee_poynting() -> bool:
    """Prove exact discrete div_h(B)=0, B=curl_h(A), and nonlinear leapfrog Poynting balance."""
    dt, k_d, einf, h_s = sp.symbols("dt k_d einf h_s", positive=True)
    En, B_m, Jp_h = sp.symbols("En B_m Jp_h", real=True)

    # (a) Exact discrete leapfrog Poynting power balance for arbitrary nonlinear Jp^{n+1/2}
    B_p = B_m - dt * k_d * En
    E_np1 = En + (dt / einf) * (k_d * B_p - Jp_h)
    B_p2 = B_p - dt * k_d * E_np1
    U_em_n = sp.Rational(1, 2) * (einf * En**2 + B_m * B_p)
    U_em_np1 = sp.Rational(1, 2) * (einf * E_np1**2 + B_p * B_p2)
    E_mid = sp.Rational(1, 2) * (En + E_np1)
    poynting_mode_res = sp.simplify((U_em_np1 - U_em_n) / dt + E_mid * Jp_h)

    # (b) Exact 3D staggered Yee summation-by-parts boundary Poynting flux for interior Ex edge
    Ex_i = sp.Symbol("Ex_i", real=True)
    Bz_p, Bz_m, By_p, By_m = sp.symbols("Bz_p Bz_m By_p By_m", real=True)
    Ex_b_yp, Ex_b_ym, Ex_b_zp, Ex_b_zm = sp.symbols("Ex_b_yp Ex_b_ym Ex_b_zp Ex_b_zm", real=True)
    b_dot_ce_ex = h_s**2 * (
        Bz_p * (-(Ex_b_yp - Ex_i)) + Bz_m * (-(Ex_i - Ex_b_ym))
        + By_p * (Ex_b_zp - Ex_i) + By_m * (Ex_i - Ex_b_zm)
    )
    e_dot_cb_ex = h_s**2 * Ex_i * ((Bz_p - Bz_m) - (By_p - By_m))
    phi_ex_faces = h_s**2 * (
        (Ex_b_zp * By_p - Ex_b_zm * By_m) + (-Ex_b_yp * Bz_p + Ex_b_ym * Bz_m)
    )
    sbp_res = sp.simplify((b_dot_ce_ex - e_dot_cb_ex) - phi_ex_faces)

    # (c) Unmodified Faraday preserves div_h(B) == 0 and B = curl_h(A) for arbitrary nonlinear E^n
    Ex00, Ex10, Ex01, Ex11 = sp.symbols("Ex00 Ex10 Ex01 Ex11", real=True)
    Ey00, Ey10, Ey01, Ey11 = sp.symbols("Ey00 Ey10 Ey01 Ey11", real=True)
    Ez00, Ez10, Ez01, Ez11 = sp.symbols("Ez00 Ez10 Ez01 Ez11", real=True)
    cEx0, cEx1 = ((Ez01 - Ez00) - (Ey01 - Ey00)) / h_s, ((Ez11 - Ez10) - (Ey11 - Ey10)) / h_s
    cEy0, cEy1 = ((Ex01 - Ex00) - (Ez10 - Ez00)) / h_s, ((Ex11 - Ex10) - (Ez11 - Ez01)) / h_s
    cEz0, cEz1 = ((Ey10 - Ey00) - (Ex10 - Ex00)) / h_s, ((Ey11 - Ey01) - (Ex11 - Ex01)) / h_s
    divB_res = sp.simplify(-dt * ((cEx1 - cEx0) + (cEy1 - cEy0) + (cEz1 - cEz0)) / h_s)
    Az00, Az01, Ay00, Ay01 = sp.symbols("Az00 Az01 Ay00 Ay01", real=True)
    Bx0 = ((Az01 - Az00) - (Ay01 - Ay00)) / h_s
    Bx1_A = (((Az01 - dt * Ez01) - (Az00 - dt * Ez00)) - ((Ay01 - dt * Ey01) - (Ay00 - dt * Ey00))) / h_s
    gauge_res = sp.simplify((Bx0 - dt * cEx0) - Bx1_A)

    return (poynting_mode_res == 0) and (sbp_res == 0) and (divB_res == 0) and (gauge_res == 0)


def verify_symbolic_nonlinear_saturation() -> dict[str, bool]:
    """Run all mandatory SymPy proofs for Stage 2 nonlinear saturation & Beltrami relaxation."""
    checks = {
        "small_signal_reduction_and_kerr_polariton_upshift": _verify_symbolic_small_signal_reduction(),
        "analytical_saturation_amplitude_scaling_and_stability": _verify_symbolic_saturation_scaling(),
        "beltrami_force_free_helicity_extremum_and_JxB_zero": _verify_symbolic_beltrami_extremum(),
        "discrete_yee_divB_gauge_and_nonlinear_poynting_balance": _verify_symbolic_discrete_yee_poynting(),
    }
    for name, ok in checks.items():
        if not ok:
            raise AssertionError(f"Symbolic nonlinear saturation proof failed: {name}")
    return checks


# =============================================================================
# 2. Symmetric Cell-Centered Norms, Beltrami Alignment & Exact Poynting Balance
# =============================================================================


def compute_symmetric_edge_intensity(
    Fx: np.ndarray,
    Fy: np.ndarray,
    Fz: np.ndarray,
    buf_c: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Evaluate isotropic |F|^2 at Yee cell centers and interpolate symmetrically to interior edges.

    Uses exact 4-edge averages (edges -> cell centers) followed by exact 4-cell averages
    (cell centers -> interior Yee edges), preserving full 90-degree cubic rotational symmetry
    with zero grid-staggering bias on the azimuthal M = 6 anapole mode.
    """
    n = Fx.shape[0]
    I_c = np.empty((n, n, n), dtype=np.float64) if buf_c is None else buf_c

    fc = 0.25 * (Fx[:, :-1, :-1] + Fx[:, 1:, :-1] + Fx[:, :-1, 1:] + Fx[:, 1:, 1:])
    np.multiply(fc, fc, out=I_c)
    fc = 0.25 * (Fy[:-1, :, :-1] + Fy[1:, :, :-1] + Fy[:-1, :, 1:] + Fy[1:, :, 1:])
    I_c += fc * fc
    fc = 0.25 * (Fz[:-1, :-1, :] + Fz[1:, :-1, :] + Fz[:-1, 1:, :] + Fz[1:, 1:, :])
    I_c += fc * fc

    Ix_in = 0.25 * (I_c[:, :-1, :-1] + I_c[:, 1:, :-1] + I_c[:, :-1, 1:] + I_c[:, 1:, 1:])
    Iy_in = 0.25 * (I_c[:-1, :, :-1] + I_c[1:, :, :-1] + I_c[:-1, :, 1:] + I_c[1:, :, 1:])
    Iz_in = 0.25 * (I_c[:-1, :-1, :] + I_c[1:, :-1, :] + I_c[:-1, 1:, :] + I_c[1:, 1:, :])
    return Ix_in, Iy_in, Iz_in, float(np.max(I_c))


def verify_intensity_rotational_isotropy(base_init: dict[str, Any]) -> dict[str, float]:
    """Verify 90-degree xy-rotation invariance (< 1e-14) of the symmetric cell-centered norm."""
    Ex, Ey, Ez = base_init["Ex"], base_init["Ey"], base_init["Ez"]
    Ix, Iy, Iz, _ = compute_symmetric_edge_intensity(Ex, Ey, Ez)

    # Exact 90-degree counterclockwise rotation (x, y) -> (-y, x) on staggered Yee edges
    Ex_rot = -np.swapaxes(Ey[:, ::-1, :], 0, 1)
    Ey_rot = np.swapaxes(Ex[:, ::-1, :], 0, 1)
    Ez_rot = np.swapaxes(Ez[:, ::-1, :], 0, 1)
    Ix_r, Iy_r, Iz_r, _ = compute_symmetric_edge_intensity(Ex_rot, Ey_rot, Ez_rot)

    Ix_exp = np.swapaxes(Iy[:, ::-1, :], 0, 1)
    Iy_exp = np.swapaxes(Ix[:, ::-1, :], 0, 1)
    Iz_exp = np.swapaxes(Iz[:, ::-1, :], 0, 1)
    scale = max(float(np.max(Ix)), float(np.max(Iy)), float(np.max(Iz)), 1e-30)
    err = max(
        float(np.max(np.abs(Ix_r - Ix_exp))),
        float(np.max(np.abs(Iy_r - Iy_exp))),
        float(np.max(np.abs(Iz_r - Iz_exp))),
    ) / scale
    return {"rot90_rel_err": err}


def build_core_cell_mask(
    grid_cfg: hf.YeeGridConfig,
    r0: float,
    a_core: float,
    radius_mult: float = 2.0,
) -> np.ndarray:
    """Boolean mask on (N, N, N) cell centers for the toroidal anapole core r_min < 2*a_core."""
    _, centers = hf._yee_coordinates(grid_cfg)
    Xc, Yc, Zc = np.meshgrid(centers, centers, centers, indexing="ij")
    R_c = np.sqrt(Xc * Xc + Yc * Yc)
    r_min = np.sqrt((R_c - r0) ** 2 + Zc * Zc)
    return r_min < (radius_mult * a_core)


def compute_core_beltrami_alignment(
    Jtot_x_in: np.ndarray,
    Jtot_y_in: np.ndarray,
    Jtot_z_in: np.ndarray,
    Bx: np.ndarray,
    By: np.ndarray,
    Bz: np.ndarray,
    core_mask: np.ndarray,
) -> float:
    """Compute core force-free Beltrami alignment B_align = 1 - ||J_tot x B||_2 / || |J_tot| |B| ||_2."""
    n = Bx.shape[1]
    Jx_full = np.zeros((n, n + 1, n + 1), dtype=np.float64)
    Jy_full = np.zeros((n + 1, n, n + 1), dtype=np.float64)
    Jz_full = np.zeros((n + 1, n + 1, n), dtype=np.float64)
    Jx_full[:, 1:-1, 1:-1] = Jtot_x_in
    Jy_full[1:-1, :, 1:-1] = Jtot_y_in
    Jz_full[1:-1, 1:-1, :] = Jtot_z_in

    Jx_c = 0.25 * (Jx_full[:, :-1, :-1] + Jx_full[:, 1:, :-1] + Jx_full[:, :-1, 1:] + Jx_full[:, 1:, 1:])
    Jy_c = 0.25 * (Jy_full[:-1, :, :-1] + Jy_full[1:, :, :-1] + Jy_full[:-1, :, 1:] + Jy_full[1:, :, 1:])
    Jz_c = 0.25 * (Jz_full[:-1, :-1, :] + Jz_full[1:, :-1, :] + Jz_full[:-1, 1:, :] + Jz_full[1:, 1:, :])

    Bx_c = 0.5 * (Bx[:-1, :, :] + Bx[1:, :, :])
    By_c = 0.5 * (By[:, :-1, :] + By[:, 1:, :])
    Bz_c = 0.5 * (Bz[:, :, :-1] + Bz[:, :, 1:])

    jx, jy, jz = Jx_c[core_mask], Jy_c[core_mask], Jz_c[core_mask]
    bx, by, bz = Bx_c[core_mask], By_c[core_mask], Bz_c[core_mask]

    cx = jy * bz - jz * by
    cy = jz * bx - jx * bz
    cz = jx * by - jy * bx
    cross_sq = float(np.sum(cx * cx + cy * cy + cz * cz))
    prod_sq = float(np.sum((jx * jx + jy * jy + jz * jz) * (bx * bx + by * by + bz * bz)))
    if prod_sq <= 1e-30:
        return 0.0
    return float(1.0 - math.sqrt(cross_sq / prod_sq))


def _extract_boundary_e_tangential(
    Ex: np.ndarray, Ey: np.ndarray, Ez: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Copy the 12 tangential E boundary slices needed for exact discrete Poynting flux."""
    return (
        Ex[:, 0, 1:-1].copy(), Ex[:, -1, 1:-1].copy(),
        Ex[:, 1:-1, 0].copy(), Ex[:, 1:-1, -1].copy(),
        Ey[0, :, 1:-1].copy(), Ey[-1, :, 1:-1].copy(),
        Ey[1:-1, :, 0].copy(), Ey[1:-1, :, -1].copy(),
        Ez[0, 1:-1, :].copy(), Ez[-1, 1:-1, :].copy(),
        Ez[1:-1, 0, :].copy(), Ez[1:-1, -1, :].copy(),
    )


def _compute_exact_interior_poynting_flux(
    bnd_e_prev: tuple[np.ndarray, ...],
    Ex_next: np.ndarray,
    Ey_next: np.ndarray,
    Ez_next: np.ndarray,
    Bx: np.ndarray,
    By: np.ndarray,
    Bz: np.ndarray,
    h: float,
) -> float:
    """Exact discrete 6-face outward Poynting flux matching Yee summation-by-parts on Omega_int."""
    dS = h * h
    (
        ex_ym, ex_yp, ex_zm, ex_zp,
        ey_xm, ey_xp, ey_zm, ey_zp,
        ez_xm, ez_xp, ez_ym, ez_yp,
    ) = bnd_e_prev

    ex_ym_m = 0.5 * (ex_ym + Ex_next[:, 0, 1:-1])
    ex_yp_m = 0.5 * (ex_yp + Ex_next[:, -1, 1:-1])
    ex_zm_m = 0.5 * (ex_zm + Ex_next[:, 1:-1, 0])
    ex_zp_m = 0.5 * (ex_zp + Ex_next[:, 1:-1, -1])

    ey_xm_m = 0.5 * (ey_xm + Ey_next[0, :, 1:-1])
    ey_xp_m = 0.5 * (ey_xp + Ey_next[-1, :, 1:-1])
    ey_zm_m = 0.5 * (ey_zm + Ey_next[1:-1, :, 0])
    ey_zp_m = 0.5 * (ey_zp + Ey_next[1:-1, :, -1])

    ez_xm_m = 0.5 * (ez_xm + Ez_next[0, 1:-1, :])
    ez_xp_m = 0.5 * (ez_xp + Ez_next[-1, 1:-1, :])
    ez_ym_m = 0.5 * (ez_ym + Ez_next[1:-1, 0, :])
    ez_yp_m = 0.5 * (ez_yp + Ez_next[1:-1, -1, :])

    phi_x = (
        (float(np.vdot(ey_xp_m, Bz[-1, :, 1:-1])) - float(np.vdot(ez_xp_m, By[-1, 1:-1, :])))
        - (float(np.vdot(ey_xm_m, Bz[0, :, 1:-1])) - float(np.vdot(ez_xm_m, By[0, 1:-1, :])))
    )
    phi_y = (
        (float(np.vdot(ez_yp_m, Bx[1:-1, -1, :])) - float(np.vdot(ex_yp_m, Bz[:, -1, 1:-1])))
        - (float(np.vdot(ez_ym_m, Bx[1:-1, 0, :])) - float(np.vdot(ex_ym_m, Bz[:, 0, 1:-1])))
    )
    phi_z = (
        (float(np.vdot(ex_zp_m, By[:, 1:-1, -1])) - float(np.vdot(ey_zp_m, Bx[1:-1, :, -1])))
        - (float(np.vdot(ex_zm_m, By[:, 1:-1, 0])) - float(np.vdot(ey_zm_m, Bx[1:-1, :, 0])))
    )
    return dS * (phi_x + phi_y + phi_z)


def compute_nonlinear_dl_cfl_ratio(
    cfg: tkc.CausalSlabConfig,
    grid_cfg: hf.YeeGridConfig,
    einf_edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    wp_edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    w0_sq_max_factor: float = 1.0,
) -> float:
    """Compute exact worst-case spatially & nonlinearly resolved 3D Yee-ADE CFL ratio (< 1)."""
    h, dt = grid_cfg.dx, grid_cfg.dt
    k2_max = 12.0 / (h**2)
    vac_ratio = 3.0 * ((dt / h) ** 2)
    wp2_peak = cfg.omega_p0_sq * (1.0 + abs(cfg.mod_depth))
    w0_sq_eff = (cfg.omega_0**2) * max(1.0, w0_sq_max_factor)

    worst = vac_ratio
    for einf_a, wp_a in zip(einf_edges, wp_edges):
        e_safe = np.maximum(einf_a, 1e-6)
        wp2_loc = wp_a * wp2_peak
        b = e_safe * w0_sq_eff + wp2_loc + k2_max
        disc = np.maximum(b * b - 4.0 * e_safe * w0_sq_eff * k2_max, 0.0)
        lam_plus = (b + np.sqrt(disc)) / (2.0 * e_safe)
        loc_max = float(np.max(lam_plus)) * (dt**2) / 4.0
        if loc_max > worst:
            worst = loc_max
    return float(worst)


# =============================================================================
# 3. Causal Nonlinear Yee-ADE Interior Stepper & Instrumented FDTD Runner
# =============================================================================


def _init_nonlinear_fdtd_state(
    grid_cfg: hf.YeeGridConfig,
    cfg: tkc.CausalSlabConfig,
    base_init: dict[str, Any],
    dbr: arb.RadialBraggSpec | None,
    bc_mode: Literal["mur", "pec"],
) -> dict[str, Any]:
    """Build mutable Yee-ADE state matching tkc._init_slab_fdtd_state (or radial DBR)."""
    if dbr is not None:
        return arb._init_radial_bragg_fdtd_state(grid_cfg, cfg, base_init, dbr, bc_mode)
    st = tkc._init_slab_fdtd_state(grid_cfg, cfg, base_init, bc_mode)
    st["wp_x"], st["wp_y"], st["wp_z"] = st["sx"], st["sy"], st["sz"]
    return st


def _step_nonlinear_causal_ade_interior(
    Ex: np.ndarray, Ey: np.ndarray, Ez: np.ndarray,
    Dx: np.ndarray, Dy: np.ndarray, Dz: np.ndarray,
    Px: np.ndarray, Py: np.ndarray, Pz: np.ndarray,
    Jx: np.ndarray, Jy: np.ndarray, Jz: np.ndarray,
    Bx: np.ndarray, By: np.ndarray, Bz: np.ndarray,
    wp_x: np.ndarray, wp_y: np.ndarray, wp_z: np.ndarray,
    einf_x: np.ndarray, einf_y: np.ndarray, einf_z: np.ndarray,
    inv_einf_x: np.ndarray, inv_einf_y: np.ndarray, inv_einf_z: np.ndarray,
    ex1: np.ndarray, ex2: np.ndarray, ey1: np.ndarray, ey2: np.ndarray, ez1: np.ndarray, ez2: np.ndarray,
    tmp_x: np.ndarray, tmp_y: np.ndarray, tmp_z: np.ndarray, buf_c: np.ndarray,
    cfg: tkc.CausalSlabConfig,
    nl_cfg: NonlinearModelConfig,
    t_n: float, w0_sq: float, c1_j: float, c2_j: float, dt: float, c_dt_h: float, dV: float,
    compute_jtot: bool = False,
) -> dict[str, Any]:
    """Advance interior (J_tilde, P_tilde, D, E) with Model A or Model B saturation."""
    wp2_lin = cfg.wp_sq_t(t_n)
    w0_factor_max = 1.0
    m_eff_min = cfg.mod_depth
    peak_i_e = 0.0
    peak_i_p = 0.0

    if nl_cfg.mode == "pump_depletion":
        Ix_in, Iy_in, Iz_in, peak_i_e = compute_symmetric_edge_intensity(Ex, Ey, Ez, buf_c)
        inv_esat2 = 0.0 if math.isinf(nl_cfg.e_sat) else 1.0 / (nl_cfg.e_sat * nl_cfg.e_sat)
        cos_omt = math.cos(cfg.omega_mod * t_n)
        m_eff_x = cfg.mod_depth / (1.0 + Ix_in * inv_esat2)
        m_eff_y = cfg.mod_depth / (1.0 + Iy_in * inv_esat2)
        m_eff_z = cfg.mod_depth / (1.0 + Iz_in * inv_esat2)
        m_eff_min = float(min(np.min(m_eff_x), np.min(m_eff_y), np.min(m_eff_z)))
        wp2_args: tuple[Any, Any, Any] = (
            cfg.omega_p0_sq * (1.0 + m_eff_x * cos_omt),
            cfg.omega_p0_sq * (1.0 + m_eff_y * cos_omt),
            cfg.omega_p0_sq * (1.0 + m_eff_z * cos_omt),
        )
        w0_args: tuple[Any, Any, Any] = (w0_sq, w0_sq, w0_sq)
    elif nl_cfg.mode == "kerr_duffing":
        np.multiply(wp_x, Px, out=tmp_x)
        np.multiply(wp_y, Py, out=tmp_y)
        np.multiply(wp_z, Pz, out=tmp_z)
        Ix_in, Iy_in, Iz_in, peak_i_p = compute_symmetric_edge_intensity(tmp_x, tmp_y, tmp_z, buf_c)
        kerr_c = (
            0.0
            if (nl_cfg.beta_kerr == 0.0 or math.isinf(nl_cfg.p_sat))
            else nl_cfg.beta_kerr / (nl_cfg.p_sat * nl_cfg.p_sat)
        )
        f_x, f_y, f_z = 1.0 + kerr_c * Ix_in, 1.0 + kerr_c * Iy_in, 1.0 + kerr_c * Iz_in
        w0_factor_max = float(max(np.max(f_x), np.max(f_y), np.max(f_z)))
        wp2_args = (wp2_lin, wp2_lin, wp2_lin)
        w0_args = (w0_sq * f_x, w0_sq * f_y, w0_sq * f_z)
    else:
        wp2_args = (wp2_lin, wp2_lin, wp2_lin)
        w0_args = (w0_sq, w0_sq, w0_sq)

    cEx = ((Bz[:, 1:, 1:-1] - Bz[:, :-1, 1:-1]) - (By[:, 1:-1, 1:] - By[:, 1:-1, :-1])) * c_dt_h
    cEy = ((Bx[1:-1, :, 1:] - Bx[1:-1, :, :-1]) - (Bz[1:, :, 1:-1] - Bz[:-1, :, 1:-1])) * c_dt_h
    cEz = ((By[1:, 1:-1, :] - By[:-1, 1:-1, :]) - (Bx[1:-1, 1:, :] - Bx[1:-1, :-1, :])) * c_dt_h

    inv_dt = 1.0 / dt
    w_pol_sum = 0.0
    jtot_list: list[np.ndarray] = []
    ampere_rel_err = 0.0

    def _upd_comp(E, D, P, J, s_arr, ei_arr, inv_ei, sl, buf1, buf2, curl_rhs, wp2_loc, w0_loc):
        nonlocal w_pol_sum, ampere_rel_err
        E_in, P_in, J_in, s_in = E[sl], P[sl], J[sl], s_arr[sl]
        e_old = E_in.copy()

        np.multiply(E_in, wp2_loc, out=buf1)
        np.multiply(P_in, w0_loc, out=buf2)
        buf1 -= buf2
        buf1 *= c2_j
        np.multiply(J_in, c1_j, out=buf2)
        buf1 += buf2

        J_in[...] = buf1
        buf1 *= dt
        P_in += buf1
        D[sl] += curl_rhs
        np.multiply(s_in, P_in, out=buf2)
        np.subtract(D[sl], buf2, out=buf1)
        np.multiply(buf1, inv_ei[sl], out=E_in)

        np.multiply(s_in, J_in, out=buf2)  # J_P^{n+1/2}
        np.add(e_old, E_in, out=buf1)
        buf1 *= 0.5
        w_pol_sum += float(np.vdot(buf1, buf2))

        if compute_jtot:
            j_tot = buf2 + ei_arr[sl] * ((E_in - e_old) * inv_dt)
            curl_b = curl_rhs * inv_dt
            denom = max(float(np.max(np.abs(j_tot))), 1e-30)
            ampere_rel_err = max(ampere_rel_err, float(np.max(np.abs(j_tot - curl_b))) / denom)
            jtot_list.append(j_tot)

    _upd_comp(Ex, Dx, Px, Jx, wp_x, einf_x, inv_einf_x, (slice(None), slice(1, -1), slice(1, -1)), ex1, ex2, cEx, wp2_args[0], w0_args[0])
    _upd_comp(Ey, Dy, Py, Jy, wp_y, einf_y, inv_einf_y, (slice(1, -1), slice(None), slice(1, -1)), ey1, ey2, cEy, wp2_args[1], w0_args[1])
    _upd_comp(Ez, Dz, Pz, Jz, wp_z, einf_z, inv_einf_z, (slice(1, -1), slice(1, -1), slice(None)), ez1, ez2, cEz, wp2_args[2], w0_args[2])

    return {
        "W_pol": dV * w_pol_sum,
        "w0_factor_max": w0_factor_max,
        "m_eff_min": m_eff_min,
        "peak_i_e": peak_i_e,
        "peak_i_p": peak_i_p,
        "jtot": tuple(jtot_list) if compute_jtot else None,
        "ampere_rel_err": ampere_rel_err,
    }


def compute_late_growth_rate(
    times: np.ndarray,
    u_em: np.ndarray,
    t_start: float = LATE_T_START,
    t_end: float = LATE_T_END,
) -> tuple[float, float]:
    """Fit late-window amplitude growth rate Gamma_late = 0.5*d(ln U_EM)/dt & mean U/U0."""
    mask = (times >= t_start - 1e-9) & (times <= t_end + 1e-9)
    if int(np.sum(mask)) < 4:
        mask = np.arange(times.size) >= max(0, int(0.7 * times.size))
    t_w = times[mask]
    u_w = np.maximum(u_em[mask], 1e-30)
    slope, _ = np.polyfit(t_w, np.log(u_w), 1)
    return 0.5 * float(slope), float(np.mean(u_w) / max(float(u_em[0]), 1e-30))


def _pack_nonlinear_result(
    cfg: tkc.CausalSlabConfig,
    grid_cfg: hf.YeeGridConfig,
    nl_cfg: NonlinearModelConfig,
    dbr: arb.RadialBraggSpec | None,
    st: dict[str, Any],
    times: np.ndarray,
    U_em_arr: np.ndarray,
    U_b_half_arr: np.ndarray,
    H_m_arr: np.ndarray,
    H_hat_arr: np.ndarray,
    diag_t_l: list[float],
    wm_l: list[float],
    b_align_l: list[float],
    divB_max_arr: np.ndarray,
    curlA_err_arr: np.ndarray,
    poynting_err_arr: np.ndarray,
    max_w0_factor: float,
    min_m_eff: float,
    peak_i_e_all: float,
    peak_i_p_all: float,
    max_ampere_err: float,
    elapsed_s: float,
) -> dict[str, Any]:
    """Assemble full time-series and summary metrics for one nonlinear FDTD simulation."""
    u0 = max(float(U_em_arr[0]), 1e-30)
    gamma_late, u_late_norm = compute_late_growth_rate(times, U_em_arr)
    late_mask = (times >= LATE_T_START - 1e-9) & (times <= LATE_T_END + 1e-9)
    if int(np.sum(late_mask)) < 4:
        late_mask = np.arange(times.size) >= max(0, int(0.7 * times.size))

    diag_t = np.asarray(diag_t_l, dtype=np.float64)
    w6_arr = np.asarray(wm_l, dtype=np.float64)
    ba_arr = np.asarray(b_align_l, dtype=np.float64)
    d_late = (diag_t >= LATE_T_START - 1e-9) & (diag_t <= LATE_T_END + 1e-9)
    if int(np.sum(d_late)) < 2:
        d_late = np.arange(diag_t.size) >= max(0, int(0.7 * diag_t.size))

    curlA_rel = float(np.max(curlA_err_arr) / max(float(np.sqrt(np.max(U_em_arr))), 1.0))
    cfl = compute_nonlinear_dl_cfl_ratio(
        cfg,
        grid_cfg,
        (st["einf_x"], st["einf_y"], st["einf_z"]),
        (st["wp_x"], st["wp_y"], st["wp_z"]),
        w0_sq_max_factor=max_w0_factor,
    )
    return {
        "cfg": cfg, "grid": grid_cfg, "nl_cfg": nl_cfg, "dbr": dbr,
        "t": times, "U_em": U_em_arr, "U_norm": U_em_arr / u0,
        "U_b_half": U_b_half_arr, "H_m": H_m_arr, "H_hat": H_hat_arr,
        "diag_t": diag_t, "W_6": w6_arr, "B_align": ba_arr,
        "max_divB": float(np.max(divB_max_arr)),
        "max_curlA_rel": curlA_rel,
        "max_poynting_err": float(np.max(poynting_err_arr)),
        "max_ampere_err": float(max_ampere_err),
        "cfl_ratio": cfl,
        "elapsed_s": elapsed_s,
        "summary": {
            "name": cfg.name,
            "mode": nl_cfg.mode,
            "m": cfg.mod_depth,
            "dbr_key": dbr.key if dbr is not None else "open",
            "U_gain": float(U_em_arr[-1] / u0),
            "U_late_norm": u_late_norm,
            "Gamma_late": gamma_late,
            "W6_0": float(w6_arr[0]) if w6_arr.size else np.nan,
            "W6_T": float(w6_arr[-1]) if w6_arr.size else np.nan,
            "W6_late": float(np.mean(w6_arr[d_late])) if w6_arr.size else np.nan,
            "H_hat_0": float(H_hat_arr[0]),
            "H_hat_T": float(H_hat_arr[-1]),
            "H_hat_late": float(np.mean(H_hat_arr[late_mask])),
            "B_align_0": float(ba_arr[0]) if ba_arr.size else np.nan,
            "B_align_T": float(ba_arr[-1]) if ba_arr.size else np.nan,
            "B_align_late": float(np.mean(ba_arr[d_late])) if ba_arr.size else np.nan,
            "min_m_eff": float(min_m_eff),
            "max_w0_factor": float(max_w0_factor),
            "peak_E": float(math.sqrt(max(peak_i_e_all, 0.0))),
            "peak_P": float(math.sqrt(max(peak_i_p_all, 0.0))),
            "max_divB": float(np.max(divB_max_arr)),
            "max_curlA_rel": curlA_rel,
            "max_poynting_err": float(np.max(poynting_err_arr)),
            "max_ampere_err": float(max_ampere_err),
            "cfl_ratio": cfl,
            "elapsed_s": elapsed_s,
        },
    }


def _alloc_yee_scratch(
    n: int,
    Ex: np.ndarray, Ey: np.ndarray, Ez: np.ndarray,
    Bx: np.ndarray, By: np.ndarray, Bz: np.ndarray,
) -> dict[str, np.ndarray]:
    """Allocate reusable 3D Yee scratch buffers to avoid per-step heap allocations."""
    return {
        "buf_a": np.empty((n, n, n)), "buf_b": np.empty((n, n, n)), "buf_c": np.empty((n, n, n)),
        "tmp_x": np.empty_like(Ex), "tmp_y": np.empty_like(Ey), "tmp_z": np.empty_like(Ez),
        "fx1": np.empty_like(Bx), "fx2": np.empty_like(Bx),
        "fy1": np.empty_like(By), "fy2": np.empty_like(By),
        "fz1": np.empty_like(Bz), "fz2": np.empty_like(Bz),
        "ex1": np.empty((n, n - 1, n - 1)), "ex2": np.empty((n, n - 1, n - 1)),
        "ey1": np.empty((n - 1, n, n - 1)), "ey2": np.empty((n - 1, n, n - 1)),
        "ez1": np.empty((n - 1, n - 1, n)), "ez2": np.empty((n - 1, n - 1, n)),
    }


def _compute_interior_ue(
    Ex: np.ndarray, Ey: np.ndarray, Ez: np.ndarray,
    einf_x: np.ndarray, einf_y: np.ndarray, einf_z: np.ndarray,
    ex1: np.ndarray, ey1: np.ndarray, ez1: np.ndarray, dV: float,
) -> float:
    """Compute exact interior-edge electric energy U_{E,int}^n on Omega_int."""
    np.multiply(einf_x[:, 1:-1, 1:-1], Ex[:, 1:-1, 1:-1], out=ex1)
    u = float(np.vdot(ex1, Ex[:, 1:-1, 1:-1]))
    np.multiply(einf_y[1:-1, :, 1:-1], Ey[1:-1, :, 1:-1], out=ey1)
    u += float(np.vdot(ey1, Ey[1:-1, :, 1:-1]))
    np.multiply(einf_z[1:-1, 1:-1, :], Ez[1:-1, 1:-1, :], out=ez1)
    u += float(np.vdot(ez1, Ez[1:-1, 1:-1, :]))
    return 0.5 * dV * u


def _compute_interior_ub_symplectic(
    Bx: np.ndarray, By: np.ndarray, Bz: np.ndarray,
    fx1: np.ndarray, fy1: np.ndarray, fz1: np.ndarray, dV: float,
) -> float:
    """Compute exact interior-face symplectic magnetic energy U_{B,int}^n = 0.5*dV*<B^{n-1/2}, B^{n+1/2}>."""
    return 0.5 * dV * (
        float(np.vdot(Bx[1:-1, :, :], Bx[1:-1, :, :])) + float(np.vdot(fx1[1:-1, :, :], Bx[1:-1, :, :]))
        + float(np.vdot(By[:, 1:-1, :], By[:, 1:-1, :])) + float(np.vdot(fy1[:, 1:-1, :], By[:, 1:-1, :]))
        + float(np.vdot(Bz[:, :, 1:-1], Bz[:, :, 1:-1])) + float(np.vdot(fz1[:, :, 1:-1], Bz[:, :, 1:-1]))
    )


def _compute_divb_max(
    Bx: np.ndarray, By: np.ndarray, Bz: np.ndarray,
    buf_a: np.ndarray, buf_b: np.ndarray, inv_h: float,
) -> float:
    np.subtract(Bx[1:, :, :], Bx[:-1, :, :], out=buf_a)
    np.subtract(By[:, 1:, :], By[:, :-1, :], out=buf_b); buf_a += buf_b
    np.subtract(Bz[:, :, 1:], Bz[:, :, :-1], out=buf_b); buf_a += buf_b; buf_a *= inv_h
    return float(np.max(np.abs(buf_a)))


def _step_faraday_and_diagnostics(
    step: int, n_steps: int, do_diag: bool, m_harm: int | None, r0: float,
    cfg: tkc.CausalSlabConfig, h: float, dt: float, dV: float, inv_h: float, c_dt_h: float,
    st: dict[str, Any], sc: dict[str, np.ndarray],
    prev_u_em_int: float, prev_phi_poynting: float, prev_w_pol: float, H_m_prev: float,
) -> dict[str, Any]:
    """Run unmodified Faraday & A update, Poynting balance check, helicity, W_6, divB & gauge."""
    Ax, Ay, Az, Bx, By, Bz = st["Ax"], st["Ay"], st["Az"], st["Bx"], st["By"], st["Bz"]
    Ex, Ey, Ez = st["Ex"], st["Ey"], st["Ez"]
    einf_x, einf_y, einf_z = st["einf_x"], st["einf_y"], st["einf_z"]
    buf_a, buf_b = sc["buf_a"], sc["buf_b"]
    tmp_x, tmp_y, tmp_z = sc["tmp_x"], sc["tmp_y"], sc["tmp_z"]
    fx1, fx2, fy1, fy2, fz1, fz2 = sc["fx1"], sc["fx2"], sc["fy1"], sc["fy2"], sc["fz1"], sc["fz2"]

    u_e = 0.5 * dV * (
        tkc._vdot_edge_weighted(Ex, Ex, einf_x, tmp_x, 0)
        + tkc._vdot_edge_weighted(Ey, Ey, einf_y, tmp_y, 1)
        + tkc._vdot_edge_weighted(Ez, Ez, einf_z, tmp_z, 2)
    )
    u_e_int = _compute_interior_ue(Ex, Ey, Ez, einf_x, einf_y, einf_z, sc["ex1"], sc["ey1"], sc["ez1"], dV)

    np.multiply(Ex, dt, out=tmp_x); Ax -= tmp_x
    np.multiply(Ey, dt, out=tmp_y); Ay -= tmp_y
    np.multiply(Ez, dt, out=tmp_z); Az -= tmp_z

    Bx_p, By_p, Bz_p = (Bx.copy(), By.copy(), Bz.copy()) if (do_diag and m_harm is not None) else (None, None, None)
    u_b = tkp._step_faraday_and_ub_inplace(Bx, By, Bz, Ex, Ey, Ez, fx1, fx2, fy1, fy2, fz1, fz2, c_dt_h, dV)

    u_em_int = u_e_int + _compute_interior_ub_symplectic(Bx, By, Bz, fx1, fy1, fz1, dV)
    poynting_err = 0.0
    if step > 0:
        dU_dt = (u_em_int - prev_u_em_int) / dt
        p_scale = max(
            0.5 * (abs(u_em_int) + abs(prev_u_em_int)) / dt,
            abs(dU_dt) + abs(prev_phi_poynting) + abs(prev_w_pol),
            1e-30,
        )
        poynting_err = abs(dU_dt + prev_phi_poynting + prev_w_pol) / p_scale

    u_b_half = 0.5 * dV * (
        hf._vdot_face_trapz(Bx, Bx, 0) + hf._vdot_face_trapz(By, By, 1) + hf._vdot_face_trapz(Bz, Bz, 2)
    )
    wm_val: float | None = None
    if do_diag and m_harm is not None and Bx_p is not None and By_p is not None and Bz_p is not None:
        wm_val = avr.compute_azimuthal_mode_purity(
            Ex, Ey, Ez, Bx_p, By_p, Bz_p, Bx, By, Bz, st["centers"], m_harm=m_harm, r0=r0, eps_eff=cfg.eps_eff
        )

    H_m_half = hf._fast_helicity_integral(Ax, Ay, Az, Bx, By, Bz, buf_a, buf_b, dV)
    curlA_err = 0.0
    if step == 0 or step == n_steps - 1 or (step % 25 == 0):
        cAx, cAy, cAz = hf.yee_curl_e(Ax, Ay, Az, h)
        curlA_err = max(
            float(np.max(np.abs(Bx - cAx))), float(np.max(np.abs(By - cAy))), float(np.max(np.abs(Bz - cAz)))
        )

    return {
        "u_em": u_e + u_b,
        "u_em_int": u_em_int,
        "u_b_half": u_b_half,
        "H_m_sync": 0.5 * (H_m_prev + H_m_half),
        "H_m_half": H_m_half,
        "H_hat": H_m_half / max(u_b_half, 1e-30),
        "poynting_err": poynting_err,
        "divB_max": _compute_divb_max(Bx, By, Bz, buf_a, buf_b, inv_h),
        "curlA_err": curlA_err,
        "wm_val": wm_val,
    }


def run_nonlinear_anapole_fdtd(
    grid_cfg: hf.YeeGridConfig,
    cfg: tkc.CausalSlabConfig,
    base_init: dict[str, Any],
    nl_cfg: NonlinearModelConfig,
    dbr: arb.RadialBraggSpec | None = None,
    m_harm: int | None = 6,
    r0: float = ANAPOLE_CFG.r0,
    n_steps: int = DEFAULT_N_STEPS,
    bc_mode: Literal["mur", "pec"] = "mur",
    diag_stride: int = 5,
    core_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evolve N12_R200 through the causal nonlinear Drude-Lorentz PTC slab solver."""
    t_wall0 = time.perf_counter()
    h, dt, dV, n = grid_cfg.dx, grid_cfg.dt, grid_cfg.dV, grid_cfg.n_cells
    inv_h, c_dt_h = 1.0 / h, dt / h

    st = _init_nonlinear_fdtd_state(grid_cfg, cfg, base_init, dbr, bc_mode)
    Ex, Ey, Ez, Dx, Dy, Dz = st["Ex"], st["Ey"], st["Ez"], st["Dx"], st["Dy"], st["Dz"]
    Bx, By, Bz, mur_nm1 = st["Bx"], st["By"], st["Bz"], st["mur_nm1"]

    if core_mask is None:
        core_mask = build_core_cell_mask(grid_cfg, r0=r0, a_core=float(base_init["a_core"]))

    g_half = 0.5 * cfg.gamma * dt
    c1_j, c2_j, w0_sq = (1.0 - g_half) / (1.0 + g_half), dt / (1.0 + g_half), cfg.omega_0**2
    sc = _alloc_yee_scratch(n, Ex, Ey, Ez, Bx, By, Bz)

    times = np.zeros(n_steps)
    U_em_arr, U_b_half_arr = np.zeros(n_steps), np.zeros(n_steps)
    H_m_arr, H_hat_arr = np.zeros(n_steps), np.zeros(n_steps)
    divB_max_arr, curlA_err_arr, poynting_err_arr = np.zeros(n_steps), np.zeros(n_steps), np.zeros(n_steps)
    diag_t_l: list[float] = []
    wm_l: list[float] = []
    b_align_l: list[float] = []

    H_m_prev = hf._fast_helicity_integral(st["Ax"], st["Ay"], st["Az"], Bx, By, Bz, sc["buf_a"], sc["buf_b"], dV)
    max_w0_factor, min_m_eff = 1.0, cfg.mod_depth
    peak_i_e_all = peak_i_p_all = max_ampere_err = 0.0
    prev_u_em_int = prev_phi_poynting = prev_w_pol = 0.0

    for step in range(n_steps):
        t_n = step * dt
        times[step] = t_n
        do_diag = (step == 0) or (step == n_steps - 1) or (step % diag_stride == 0)

        fd = _step_faraday_and_diagnostics(
            step, n_steps, do_diag, m_harm, r0, cfg, h, dt, dV, inv_h, c_dt_h,
            st, sc, prev_u_em_int, prev_phi_poynting, prev_w_pol, H_m_prev,
        )
        U_em_arr[step], U_b_half_arr[step] = fd["u_em"], fd["u_b_half"]
        H_m_arr[step], H_hat_arr[step], H_m_prev = fd["H_m_sync"], fd["H_hat"], fd["H_m_half"]
        poynting_err_arr[step], divB_max_arr[step], curlA_err_arr[step] = (
            fd["poynting_err"], fd["divB_max"], fd["curlA_err"]
        )
        if fd["wm_val"] is not None:
            diag_t_l.append(t_n)
            wm_l.append(fd["wm_val"])

        mur_n = hf._extract_mur_slabs(Ex, Ey, Ez) if bc_mode == "mur" else None
        bnd_e_prev = _extract_boundary_e_tangential(Ex, Ey, Ez)

        ade_out = _step_nonlinear_causal_ade_interior(
            Ex, Ey, Ez, Dx, Dy, Dz, st["Px"], st["Py"], st["Pz"], st["Jx"], st["Jy"], st["Jz"],
            Bx, By, Bz, st["wp_x"], st["wp_y"], st["wp_z"], st["einf_x"], st["einf_y"], st["einf_z"],
            st["inv_einf_x"], st["inv_einf_y"], st["inv_einf_z"],
            sc["ex1"], sc["ex2"], sc["ey1"], sc["ey2"], sc["ez1"], sc["ez2"],
            sc["tmp_x"], sc["tmp_y"], sc["tmp_z"], sc["buf_c"],
            cfg, nl_cfg, t_n, w0_sq, c1_j, c2_j, dt, c_dt_h, dV, compute_jtot=do_diag,
        )
        max_w0_factor = max(max_w0_factor, ade_out["w0_factor_max"])
        min_m_eff = min(min_m_eff, ade_out["m_eff_min"])
        peak_i_e_all = max(peak_i_e_all, ade_out["peak_i_e"])
        peak_i_p_all = max(peak_i_p_all, ade_out["peak_i_p"])
        max_ampere_err = max(max_ampere_err, ade_out["ampere_rel_err"])

        if do_diag and ade_out["jtot"] is not None:
            jtx, jty, jtz = ade_out["jtot"]
            b_align_l.append(compute_core_beltrami_alignment(jtx, jty, jtz, Bx, By, Bz, core_mask))
            if m_harm is None:
                diag_t_l.append(t_n)

        if bc_mode == "mur" and mur_n is not None and mur_nm1 is not None:
            hf._apply_mur_abc_slabs(Ex, Ey, Ez, mur_n, mur_nm1, c_dt_h)
            hf._sync_boundary_d(Dx, Dy, Dz, Ex, Ey, Ez, 1.0)
            mur_nm1 = mur_n

        prev_phi_poynting = _compute_exact_interior_poynting_flux(bnd_e_prev, Ex, Ey, Ez, Bx, By, Bz, h)
        prev_w_pol = ade_out["W_pol"]
        prev_u_em_int = fd["u_em_int"]

    return _pack_nonlinear_result(
        cfg, grid_cfg, nl_cfg, dbr, st, times, U_em_arr, U_b_half_arr, H_m_arr, H_hat_arr,
        diag_t_l, wm_l, b_align_l, divB_max_arr, curlA_err_arr, poynting_err_arr,
        max_w0_factor, min_m_eff, peak_i_e_all, peak_i_p_all, max_ampere_err,
        time.perf_counter() - t_wall0,
    )


def run_small_signal_parity_audit(n_cells: int = 24, n_steps: int = 40) -> dict[str, Any]:
    """Verify exact 0.00e+00 small-signal parity vs. anapole_vortex_ring_ptc.py."""
    grid_a = hf.YeeGridConfig(n_cells=n_cells, domain_size=9.6, courant=COURANT, chirality=1)
    cfg_a = tkc.CausalSlabConfig(
        name="Small-Signal Parity", model="causal_dl", mod_depth=0.24, gamma_ratio=GAMMA_RATIO,
        slab_half_width=2.2, taper_width=0.6,
    )
    init_a = avr.build_anapole_yee_init(grid_a, ANAPOLE_CFG, omega_knot=OMEGA_KNOT_REF, eps_eff=EPS_EFF_REF)
    iso = verify_intensity_rotational_isotropy(init_a)
    ref = avr.run_anapole_causal_slab_fdtd(
        grid_a, cfg_a, base_init=init_a, m_harm=6, r0=ANAPOLE_CFG.r0,
        n_steps=n_steps, bc_mode="mur", diag_stride=10,
    )
    cases = {
        "linear": NonlinearModelConfig(mode="linear"),
        "model_a_esat_inf": NonlinearModelConfig(mode="pump_depletion", e_sat=math.inf),
        "model_b_beta_zero": NonlinearModelConfig(mode="kerr_duffing", beta_kerr=0.0, p_sat=1.0),
    }
    diffs: dict[str, dict[str, float]] = {}
    for tag, nl_c in cases.items():
        res = run_nonlinear_anapole_fdtd(
            grid_a, cfg_a, base_init=init_a, nl_cfg=nl_c, dbr=None, m_harm=6,
            r0=ANAPOLE_CFG.r0, n_steps=n_steps, bc_mode="mur", diag_stride=10,
        )
        diffs[tag] = {
            "U_em_diff": float(np.max(np.abs(ref["U_em"] - res["U_em"])) / max(float(np.max(ref["U_em"])), 1e-30)),
            "H_m_diff": float(np.max(np.abs(ref["H_m"] - res["H_m"])) / max(float(np.max(np.abs(ref["H_m"]))), 1e-30)),
            "W6_diff": float(np.max(np.abs(ref["W_M"] - res["W_6"]))),
            "max_poynting_err": res["max_poynting_err"],
            "max_ampere_err": res["max_ampere_err"],
            "max_divB": res["max_divB"],
            "max_curlA_rel": res["max_curlA_rel"],
        }
    return {"rot90_rel_err": iso["rot90_rel_err"], "cases": diffs}


# =============================================================================
# 4. Extended Saturation & Helical Self-Organization Sweep Orchestration
# =============================================================================


def build_saturation_run_specs(
    m_values: tuple[float, ...] = DEFAULT_M_VALUES,
    e_sat: float = DEFAULT_E_SAT,
    p_sat: float = DEFAULT_P_SAT,
    beta_kerr: float = DEFAULT_BETA_KERR,
) -> tuple[SaturationRunSpec, ...]:
    """Construct the 10-run Stage 2 matrix: 3 models x 3 pumps + d55_G065 Model A at m=0.24."""
    nl_lin = NonlinearModelConfig(mode="linear")
    nl_a = NonlinearModelConfig(mode="pump_depletion", e_sat=e_sat)
    nl_b = NonlinearModelConfig(mode="kerr_duffing", p_sat=p_sat, beta_kerr=beta_kerr)
    specs: list[SaturationRunSpec] = []
    for mv in m_values:
        mt = int(round(100.0 * mv))
        specs.append(SaturationRunSpec(f"lin_m{mt:02d}", f"Linear m={mv:.2f}", f"Lin m={mv:.2f}", float(mv), nl_lin, None))
        specs.append(SaturationRunSpec(f"modA_m{mt:02d}", f"Model A m={mv:.2f}", f"ModA m={mv:.2f}", float(mv), nl_a, None))
        specs.append(SaturationRunSpec(f"modB_m{mt:02d}", f"Model B m={mv:.2f}", f"ModB m={mv:.2f}", float(mv), nl_b, None))
    m_dbr = float(m_values[0])
    specs.append(
        SaturationRunSpec(
            key=f"dbr_modA_m{int(round(100.0 * m_dbr)):02d}",
            label=f"d55_G065 Model A m={m_dbr:.2f}",
            short_label=f"DBR+ModA m={m_dbr:.2f}",
            mod_depth=m_dbr,
            nl_cfg=nl_a,
            dbr=DBR_D55_G065,
        )
    )
    return tuple(specs)


def run_nonlinear_saturation_sweep(
    n_cells: int = DEFAULT_N_CELLS,
    n_steps: int = DEFAULT_N_STEPS,
    courant: float = COURANT,
    m_values: tuple[float, ...] = DEFAULT_M_VALUES,
    gamma_ratio: float = GAMMA_RATIO,
    e_sat: float = DEFAULT_E_SAT,
    p_sat: float = DEFAULT_P_SAT,
    beta_kerr: float = DEFAULT_BETA_KERR,
    diag_stride: int = 5,
    parallel: bool = True,
    max_workers: int = 6,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run parity/isotropy audits and the full 10-run nonlinear saturation & self-organization sweep."""
    t_all0 = time.perf_counter()
    grid_cfg = hf.YeeGridConfig(n_cells=n_cells, domain_size=DOMAIN_SIZE, courant=courant, chirality=1)
    cfg_ref = tkc.CausalSlabConfig(name="ref", model="causal_dl", gamma_ratio=gamma_ratio)

    parity_audit = run_small_signal_parity_audit(n_cells=24, n_steps=40)

    a_core, k_eff = avr.calibrate_anapole_core_width(grid_cfg, ANAPOLE_CFG)
    init_open = avr.build_anapole_yee_init(
        grid_cfg, ANAPOLE_CFG, a_core=a_core, omega_knot=OMEGA_KNOT_REF, eps_eff=EPS_EFF_REF
    )
    init_dbr = arb.build_radial_bragg_anapole_init(
        grid_cfg, ANAPOLE_CFG, cfg_ref, DBR_D55_G065, a_core=a_core, k_eff_core=k_eff
    )
    core_mask = build_core_cell_mask(grid_cfg, r0=ANAPOLE_CFG.r0, a_core=a_core)
    _, _, _, init_ie_max = compute_symmetric_edge_intensity(init_open["Ex"], init_open["Ey"], init_open["Ez"])
    init_e_peak = float(math.sqrt(init_ie_max))

    specs = build_saturation_run_specs(m_values=m_values, e_sat=e_sat, p_sat=p_sat, beta_kerr=beta_kerr)
    workers = 1 if not parallel else max(1, min(max_workers, len(specs), os.cpu_count() or 4))
    if verbose:
        print(
            f"    Core lock: a_core={a_core:.5f} L_0, k_eff={k_eff:.5f} L_0^-1, core_cells={int(np.sum(core_mask))}, "
            f"|E(0)|_max={init_e_peak:.4f}, E_sat={e_sat:.3f}, P_sat={p_sat:.3f}, beta_Kerr={beta_kerr:.2f}",
            flush=True,
        )
        print(
            f"    Dispatching {len(specs)} FDTD runs ({n_cells}^3 x {n_steps} steps, T={n_steps * grid_cfg.dt:.1f} L_0/c) "
            f"with max_workers={workers} ...",
            flush=True,
        )

    def _exec(spec: SaturationRunSpec) -> tuple[str, dict[str, Any]]:
        cfg_s = tkc.CausalSlabConfig(
            name=spec.label, model="causal_dl", mod_depth=spec.mod_depth, gamma_ratio=gamma_ratio,
        )
        ini = init_dbr if spec.dbr is not None else init_open
        res = run_nonlinear_anapole_fdtd(
            grid_cfg, cfg_s, base_init=ini, nl_cfg=spec.nl_cfg, dbr=spec.dbr,
            m_harm=ANAPOLE_CFG.m_harm, r0=ANAPOLE_CFG.r0, n_steps=n_steps,
            bc_mode="mur", diag_stride=diag_stride, core_mask=core_mask,
        )
        return spec.key, res

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            pairs = list(ex.map(_exec, specs))
    else:
        pairs = [_exec(spec) for spec in specs]

    return {
        "grid": grid_cfg, "a_core": a_core, "k_eff": k_eff,
        "core_cells": int(np.sum(core_mask)), "init_e_peak": init_e_peak,
        "e_sat": e_sat, "p_sat": p_sat, "beta_kerr": beta_kerr,
        "m_values": np.asarray(m_values, dtype=np.float64),
        "gamma_ratio": gamma_ratio, "workers_used": workers,
        "specs": specs, "init_open": init_open, "init_dbr": init_dbr,
        "results": dict(pairs), "parity_audit": parity_audit,
        "elapsed_s": time.perf_counter() - t_all0,
    }


# =============================================================================
# 5. Mandatory Conservation Audits & Structured Summary Tables
# =============================================================================


def verify_conservation(
    sym_checks: dict[str, bool],
    exp: dict[str, Any],
) -> dict[str, Any]:
    """Assert all symbolic, small-signal parity, divB, gauge, CFL, Poynting & clamping checks."""
    results = exp["results"]
    specs: tuple[SaturationRunSpec, ...] = exp["specs"]
    parity = exp["parity_audit"]
    p_cases = parity["cases"]
    all_runs = [results[s.key] for s in specs]

    parity_exact_zero = all(
        c["U_em_diff"] == 0.0 and c["H_m_diff"] == 0.0 and c["W6_diff"] == 0.0
        for c in p_cases.values()
    )
    max_divB0 = max(exp["init_open"]["divB0_max"], exp["init_dbr"]["divB0_max"])
    max_divB = max([c["max_divB"] for c in p_cases.values()] + [r["max_divB"] for r in all_runs])
    max_curlA = max([c["max_curlA_rel"] for c in p_cases.values()] + [r["max_curlA_rel"] for r in all_runs])
    max_cfl = max(r["cfl_ratio"] for r in all_runs)
    max_poynting = max([c["max_poynting_err"] for c in p_cases.values()] + [r["max_poynting_err"] for r in all_runs])
    max_ampere = max([c["max_ampere_err"] for c in p_cases.values()] + [r["max_ampere_err"] for r in all_runs])
    min_W6_0 = min(r["summary"]["W6_0"] for r in all_runs)

    t_end = float(all_runs[0]["t"][-1] + exp["grid"].dt)
    clamp_energy_ok = True
    clamp_gamma_ok = True
    m_vals = exp["m_values"]
    for idx_m, mv in enumerate(m_vals):
        mt = int(round(100.0 * mv))
        s_lin = results[f"lin_m{mt:02d}"]["summary"]
        s_a = results[f"modA_m{mt:02d}"]["summary"]
        s_b = results[f"modB_m{mt:02d}"]["summary"]
        if not (s_a["U_gain"] < s_lin["U_gain"] and s_b["U_gain"] < s_lin["U_gain"]):
            clamp_energy_ok = False
        if not (s_a["U_late_norm"] < s_lin["U_late_norm"] and s_b["U_late_norm"] < s_lin["U_late_norm"]):
            clamp_energy_ok = False
        if t_end >= LATE_T_START + 5.0:
            if not (s_a["Gamma_late"] < s_lin["Gamma_late"] and s_b["Gamma_late"] < s_lin["Gamma_late"]):
                clamp_gamma_ok = False
            if abs(s_a["Gamma_late"]) >= 0.025:
                clamp_gamma_ok = False
            if idx_m == m_vals.size - 1 and abs(s_b["Gamma_late"]) >= 0.025:
                clamp_gamma_ok = False
    if t_end >= LATE_T_START + 5.0:
        m0_tag = int(round(100.0 * float(m_vals[0])))
        s_dbr = results[f"dbr_modA_m{m0_tag:02d}"]["summary"]
        if abs(s_dbr["Gamma_late"]) >= 0.025:
            clamp_gamma_ok = False

    checks: dict[str, bool] = {
        "sympy_all_symbolic_proofs": all(sym_checks.values()),
        "small_signal_bit_for_bit_parity_0p00e00": parity_exact_zero,
        "cell_centered_intensity_rot90_isotropy_lt_1e-14": parity["rot90_rel_err"] < 1e-14,
        "init_discrete_divB0_lt_1e-13": max_divB0 < 1e-13,
        "core_keff_calibration_locked_to_5p000": abs(exp["k_eff"] - K_TARGET) < 1e-3,
        "all_runs_discrete_divB_lt_1e-12": max_divB < 1e-12,
        "all_runs_radiation_gauge_lt_1e-12": max_curlA < 1e-12,
        "all_runs_yee_ade_cfl_lt_1": max_cfl < 1.0,
        "all_runs_exact_poynting_balance_lt_1e-12": max_poynting < 1e-12,
        "all_runs_ampere_jtot_consistency_lt_1e-12": max_ampere < 1e-12,
        "all_runs_W6_init_gt_0p95": min_W6_0 > 0.95,
        "nonlinear_clamps_energy_below_linear": clamp_energy_ok,
        "nonlinear_late_growth_rate_clamped": clamp_gamma_ok,
    }
    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "metrics": {
            "n_runs": len(all_runs),
            "rot90_rel_err": parity["rot90_rel_err"],
            "max_divB0": max_divB0,
            "max_divB": max_divB,
            "max_curlA_rel": max_curlA,
            "max_cfl": max_cfl,
            "max_poynting_err": max_poynting,
            "max_ampere_err": max_ampere,
            "min_W6_0": min_W6_0,
        },
    }


def print_summary_tables(exp: dict[str, Any], ver: dict[str, Any]) -> None:
    """Print small-signal parity audit, 10-run saturation & helical self-organization table, and verdict."""
    grid: hf.YeeGridConfig = exp["grid"]
    specs: tuple[SaturationRunSpec, ...] = exp["specs"]
    results = exp["results"]
    parity = exp["parity_audit"]
    t_end = float(results[specs[0].key]["t"][-1] + grid.dt)

    print("\n" + "=" * 126)
    print("STAGE 2: CAUSAL NONLINEAR SATURATION & HELICAL SELF-ORGANIZATION OF SUPER-LIGHT-LINE N12_R200 ANAPOLE")
    print(
        f"Grid: {grid.n_cells}^3, L={grid.domain_size:.1f} L_0, dx={grid.dx:.2f}, dt={grid.dt:.3f}, "
        f"T={t_end:.1f} L_0/c, gamma/w0={exp['gamma_ratio']:.2f} | "
        f"a_core={exp['a_core']:.5f} L_0, k_eff={exp['k_eff']:.5f} L_0^-1, core_cells={exp['core_cells']}"
    )
    print(
        f"Saturation scales: |E(0)|_max={exp['init_e_peak']:.4f}, E_sat={exp['e_sat']:.3f}, "
        f"P_sat={exp['p_sat']:.3f}, beta_Kerr={exp['beta_kerr']:.2f} | "
        f"Late fit window: t in [{LATE_T_START:.0f}, {LATE_T_END:.0f}] L_0/c"
    )
    print("=" * 126)

    print("\n[1] Small-Signal Exact Parity & Rotational Isotropy Audit (24^3 x 40 vs. anapole_vortex_ring_ptc.py)")
    print(f"    Symmetric cell-centered intensity 90-deg rotation rel err: {parity['rot90_rel_err']:.2e}")
    print(f"    {'Case':<20} {'U_em diff':>10} {'H_m diff':>10} {'W6 diff':>10} {'Poynting':>10} {'Ampere':>10}")
    print("    " + "-" * 74)
    for tag, c in parity["cases"].items():
        print(
            f"    {tag:<20} {c['U_em_diff']:10.2e} {c['H_m_diff']:10.2e} {c['W6_diff']:10.2e} "
            f"{c['max_poynting_err']:10.2e} {c['max_ampere_err']:10.2e}"
        )

    print("\n[2] Extended Saturation & Helical Self-Organization Summary (T = 50.0 L_0/c, gamma/omega_0 = 0.02)")
    print(
        f"{'Run Key':<14} {'Model':<11} {'m':>5} | {'U(T)/U0':>10} {'U_late/U0':>10} {'Gam_late':>9} | "
        f"{'W6(0)':>6} {'W6(T)':>6} | {'H^(0)':>7} {'H^late':>7} | {'Bal(0)':>6} {'Bal(T)':>6} {'Bal_lt':>6} | "
        f"{'PoyntErr':>8} {'CFL':>6}"
    )
    print("-" * 126)
    for sp_c in specs:
        s = results[sp_c.key]["summary"]
        u_t_str = f"{s['U_gain']:10.3e}" if s["U_gain"] >= 1e4 else f"{s['U_gain']:10.3f}"
        u_l_str = f"{s['U_late_norm']:10.3e}" if s["U_late_norm"] >= 1e4 else f"{s['U_late_norm']:10.3f}"
        print(
            f"{sp_c.key:<14} {sp_c.nl_cfg.tag:<11} {sp_c.mod_depth:5.2f} | {u_t_str} {u_l_str} {s['Gamma_late']:+9.4f} | "
            f"{s['W6_0']:6.4f} {s['W6_T']:6.4f} | {s['H_hat_0']:7.4f} {s['H_hat_late']:7.4f} | "
            f"{s['B_align_0']:6.4f} {s['B_align_T']:6.4f} {s['B_align_late']:6.4f} | "
            f"{s['max_poynting_err']:8.2e} {s['cfl_ratio']:6.4f}"
        )

    print("\n[3] Nonlinear Operating Diagnostics (Pump Clamping & Kerr Detuning Peak Factors)")
    print(f"    {'Run Key':<14} {'min m_eff':>10} {'max w0^2/w0_0^2':>16} {'peak |E|':>10} {'peak |P|':>10} {'Wall(s)':>8}")
    print("    " + "-" * 72)
    for sp_c in specs:
        s = results[sp_c.key]["summary"]
        pe_s = f"{s['peak_E']:10.4f}" if sp_c.nl_cfg.mode == "pump_depletion" else "       ---"
        pp_s = f"{s['peak_P']:10.4f}" if sp_c.nl_cfg.mode == "kerr_duffing" else "       ---"
        print(
            f"    {sp_c.key:<14} {s['min_m_eff']:10.4f} {s['max_w0_factor']:16.4f} "
            f"{pe_s} {pp_s} {s['elapsed_s']:8.1f}"
        )

    print("\n[4] Conservation & Verification Audit Summary")
    for k, ok in ver["checks"].items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {k}")
    m = ver["metrics"]
    print(
        f"    Runs={m['n_runs']}, max|div_h B|={m['max_divB']:.2e}, max|B-curl A|_rel={m['max_curlA_rel']:.2e}, "
        f"max Poynting err={m['max_poynting_err']:.2e}, max Ampere err={m['max_ampere_err']:.2e}, "
        f"max CFL={m['max_cfl']:.4f}, Wall={exp['elapsed_s']:.1f}s"
    )
    print(f"    OVERALL STATUS: {'ALL CHECKS PASSED' if ver['all_passed'] else 'VERIFICATION FAILED'}")
    print("=" * 126)


# =============================================================================
# 6. 4-Panel Diagnostic Figure & CLI Entry Point
# =============================================================================


def _m_color(mv: float) -> str:
    if abs(mv - 0.24) < 0.02:
        return "#2563eb"
    if abs(mv - 0.30) < 0.02:
        return "#d97706"
    return "#dc2626"


def _plot_panel_a_energy(ax: plt.Axes, exp: dict[str, Any]) -> None:
    """Panel (a): Semilogy U_EM(t)/U_0 across Linear, Model A, Model B, and d55_G065."""
    results = exp["results"]
    m_vals = exp["m_values"]
    ax.axvspan(LATE_T_START, LATE_T_END, color="#e2e8f0", alpha=0.55, label=f"Late window [{LATE_T_START:.0f}, {LATE_T_END:.0f}]")

    for mv in m_vals:
        col = _m_color(float(mv))
        mt = int(round(100.0 * mv))
        r_lin = results[f"lin_m{mt:02d}"]
        r_a = results[f"modA_m{mt:02d}"]
        r_b = results[f"modB_m{mt:02d}"]
        ax.semilogy(r_lin["t"], r_lin["U_norm"], color=col, ls=":", lw=1.3, alpha=0.75, label=f"Linear $m={mv:.2f}$")
        ax.semilogy(r_a["t"], r_a["U_norm"], color=col, ls="-", lw=2.0, label=f"Model A $m={mv:.2f}$")
        ax.semilogy(r_b["t"], r_b["U_norm"], color=col, ls="--", lw=1.7, label=f"Model B $m={mv:.2f}$")

    m0_tag = int(round(100.0 * float(m_vals[0])))
    r_dbr = results[f"dbr_modA_m{m0_tag:02d}"]
    ax.semilogy(r_dbr["t"], r_dbr["U_norm"], color="#059669", ls="-.", lw=2.2, label=f"d55_G065 + ModA ($m={m_vals[0]:.2f}$)")

    ax.axhline(1.0, color="black", lw=0.9, alpha=0.5)
    ax.set_title("(a) Causal Nonlinear Energy Saturation $U_{\\mathrm{EM}}(t)/U_0$", fontsize=10.3)
    ax.set_xlabel("Time $t$ [$L_0/c$]")
    ax.set_ylabel("Normalized Energy $U_{\\mathrm{EM}}(t)/U_0$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", ncol=2, fontsize=6.5, framealpha=0.90)


def _plot_panel_b_scaling(ax: plt.Axes, exp: dict[str, Any]) -> None:
    """Panel (b): Late-window growth rate Gamma_late comparison & saturated energy scaling."""
    results = exp["results"]
    m_vals = exp["m_values"]
    x_pos = np.arange(m_vals.size)
    w = 0.25

    g_lin = [results[f"lin_m{int(round(100 * mv)):02d}"]["summary"]["Gamma_late"] for mv in m_vals]
    g_a = [results[f"modA_m{int(round(100 * mv)):02d}"]["summary"]["Gamma_late"] for mv in m_vals]
    g_b = [results[f"modB_m{int(round(100 * mv)):02d}"]["summary"]["Gamma_late"] for mv in m_vals]
    m0_tag = int(round(100.0 * float(m_vals[0])))
    g_dbr = results[f"dbr_modA_m{m0_tag:02d}"]["summary"]["Gamma_late"]

    ax.bar(x_pos - w, g_lin, width=w, color="#64748b", edgecolor="#1e293b", label="Unsaturated Linear")
    ax.bar(x_pos, g_a, width=w, color="#2563eb", edgecolor="#1e3a8a", label="Model A (Pump Depl.)")
    ax.bar(x_pos + w, g_b, width=w, color="#d97706", edgecolor="#78350f", label="Model B (Kerr/Duffing)")
    ax.scatter(
        [0.0], [g_dbr], marker="*", s=140, color="#059669", edgecolor="black", lw=0.7, zorder=6,
        label=f"d55_G065 + ModA ($\\Gamma={g_dbr:+.4f}$)",
    )
    for i in range(m_vals.size):
        ax.text(x_pos[i] - w, g_lin[i] + 0.004, f"{g_lin[i]:+.3f}", ha="center", va="bottom", fontsize=7.0)
        ax.text(x_pos[i], max(g_a[i], 0.0) + 0.004, f"{g_a[i]:+.3f}", ha="center", va="bottom", fontsize=7.0, color="#1e3a8a")
        ax.text(x_pos[i] + w, max(g_b[i], 0.0) + 0.004, f"{g_b[i]:+.3f}", ha="center", va="bottom", fontsize=7.0, color="#92400e")

    ax.axhline(0.0, color="black", lw=1.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"$m = {mv:.2f}$" for mv in m_vals], fontsize=8.8)
    ax.set_ylabel("Late-Window Growth Rate $\\Gamma_{\\mathrm{late}}$ [$c/L_0$]")
    ax.set_title("(b) Amplitude Clamping $\\Gamma_{\\mathrm{late}}$ ($t \\in [35, 50]$) & Plateau Scaling", fontsize=10.3)
    ax.set_ylim(min(-0.012, min(g_a + g_b + [g_dbr]) - 0.012), max(g_lin) * 1.62 + 0.018)
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.92)

    ax_in = ax.inset_axes([0.07, 0.48, 0.42, 0.46])
    ua = np.array([results[f"modA_m{int(round(100 * mv)):02d}"]["summary"]["U_late_norm"] for mv in m_vals])
    ub = np.array([results[f"modB_m{int(round(100 * mv)):02d}"]["summary"]["U_late_norm"] for mv in m_vals])
    u_dbr = results[f"dbr_modA_m{m0_tag:02d}"]["summary"]["U_late_norm"]
    ax_in.plot(m_vals, ua, color="#2563eb", marker="o", lw=1.6, ms=4.5, label="ModA")
    ax_in.plot(m_vals, ub, color="#d97706", marker="s", ls="--", lw=1.5, ms=4.5, label="ModB")
    ax_in.scatter([m_vals[0]], [u_dbr], color="#059669", marker="*", s=70, edgecolor="black", lw=0.5, zorder=5, label="DBR")
    if m_vals.size >= 2:
        c_fit = np.polyfit(m_vals, ua, 1)
        m_dense = np.linspace(float(m_vals[0]) - 0.01, float(m_vals[-1]) + 0.01, 40)
        ax_in.plot(m_dense, np.polyval(c_fit, m_dense), color="#1e3a8a", ls=":", lw=1.1, alpha=0.8)
    ax_in.set_title("$U_{\\mathrm{late}}/U_0$ vs. $m$", fontsize=7.6)
    ax_in.set_xticks(m_vals)
    ax_in.set_xticklabels([f"{mv:.2f}" for mv in m_vals], fontsize=6.8)
    ax_in.tick_params(axis="y", labelsize=6.8)
    ax_in.grid(True, alpha=0.25)
    ax_in.legend(loc="upper left", fontsize=6.2, framealpha=0.88)


def _plot_panel_c_purity(ax: plt.Axes, exp: dict[str, Any]) -> None:
    """Panel (c): Azimuthal 12-vortex mode purity W_6(t) testing modulational stability."""
    results = exp["results"]
    m_vals = exp["m_values"]
    ax.axvspan(LATE_T_START, LATE_T_END, color="#e2e8f0", alpha=0.55)

    for mv in m_vals:
        col = _m_color(float(mv))
        mt = int(round(100.0 * mv))
        r_lin, r_a, r_b = results[f"lin_m{mt:02d}"], results[f"modA_m{mt:02d}"], results[f"modB_m{mt:02d}"]
        ax.plot(r_lin["diag_t"], r_lin["W_6"], color=col, ls=":", lw=1.3, alpha=0.75, label=f"Linear $m={mv:.2f}$")
        ax.plot(r_a["diag_t"], r_a["W_6"], color=col, ls="-", lw=2.0, label=f"Model A $m={mv:.2f}$")
        ax.plot(r_b["diag_t"], r_b["W_6"], color=col, ls="--", lw=1.7, label=f"Model B $m={mv:.2f}$")

    m0_tag = int(round(100.0 * float(m_vals[0])))
    r_dbr = results[f"dbr_modA_m{m0_tag:02d}"]
    ax.plot(r_dbr["diag_t"], r_dbr["W_6"], color="#059669", ls="-.", lw=2.2, label=f"d55_G065 + ModA ($m={m_vals[0]:.2f}$)")

    w_min = min(float(np.min(results[s.key]["W_6"])) for s in exp["specs"] if results[s.key]["W_6"].size)
    ax.set_ylim(max(0.0, min(0.85, w_min - 0.05)), 1.02)
    ax.set_title("(c) Azimuthal 12-Vortex Mode Purity $W_6(t)$ (Modulational Stability)", fontsize=10.3)
    ax.set_xlabel("Time $t$ [$L_0/c$]")
    ax.set_ylabel("Azimuthal $M=6$ Purity $W_6(t)$")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="lower left", ncol=2, fontsize=6.5, framealpha=0.90)


def _cycle_smooth(t_arr: np.ndarray, y_arr: np.ndarray, window_t: float = 2.5133) -> np.ndarray:
    """Centered rolling cycle average over window_t (2 modulation periods) to suppress 2w ripples."""
    if t_arr.size < 3:
        return y_arr
    dt_s = max(float(np.median(np.diff(t_arr))), 1e-12)
    win = max(1, int(round(window_t / dt_s)))
    if win <= 1 or win >= y_arr.size:
        return y_arr
    half = win // 2
    out = np.empty_like(y_arr)
    for i in range(y_arr.size):
        lo = max(0, i - half)
        hi = min(y_arr.size, i + half + 1)
        out[i] = float(np.mean(y_arr[lo:hi]))
    return out


def _plot_panel_d_beltrami(ax: plt.Axes, exp: dict[str, Any]) -> None:
    """Panel (d): Cycle-averaged core Beltrami alignment <B_align>(t) & relative helicity <H_hat>(t)."""
    results = exp["results"]
    m_vals = exp["m_values"]
    ax.axvspan(LATE_T_START, LATE_T_END, color="#e2e8f0", alpha=0.55)
    ax_r = ax.twinx()

    m_rep = float(m_vals[0])
    m_mid = float(m_vals[1]) if m_vals.size > 2 else m_rep
    m_hi = float(m_vals[-1])
    handles: list[Any] = []

    plot_items = [
        (f"lin_m{int(round(100 * m_hi)):02d}", "#64748b", ":", f"Linear $m={m_hi:.2f}$"),
        (f"modA_m{int(round(100 * m_rep)):02d}", "#2563eb", "-", f"ModA $m={m_rep:.2f}$"),
        (f"modA_m{int(round(100 * m_hi)):02d}", "#dc2626", "-", f"ModA $m={m_hi:.2f}$"),
        (f"modB_m{int(round(100 * m_mid)):02d}", "#d97706", "--", f"ModB $m={m_mid:.2f}$"),
        (f"modB_m{int(round(100 * m_hi)):02d}", "#9333ea", "--", f"ModB $m={m_hi:.2f}$"),
        (f"dbr_modA_m{int(round(100 * m_rep)):02d}", "#059669", "-.", f"d55_G065+ModA $m={m_rep:.2f}$"),
    ]
    for key, col, ls, lbl in plot_items:
        r = results[key]
        ba_sm = _cycle_smooth(r["diag_t"], r["B_align"], window_t=2.5133)
        hh_sm = _cycle_smooth(r["t"], r["H_hat"], window_t=2.5133)
        l1, = ax.plot(r["diag_t"], ba_sm, color=col, ls=ls, lw=2.1, label=lbl)
        handles.append(l1)
        ax_r.plot(r["t"], hh_sm, color=col, ls=ls, lw=1.1, alpha=0.45)

    ax.set_xlabel("Time $t$ [$L_0/c$]")
    ax.set_ylabel("Cycle-Avg Core Beltrami $\\langle\\mathcal{B}_{\\mathrm{align}}\\rangle(t)$ (thick)", color="#1e293b")
    ax.set_ylim(0.30, 0.88)
    ax_r.set_ylabel("Cycle-Avg Rel. Helicity $\\langle\\hat{\\mathcal{H}}\\rangle = \\mathcal{H}/U_B$ (thin)", color="#475569")
    ax_r.set_ylim(0.15, 0.42)
    ax.set_title("(d) Helical Self-Organization: Cycle-Avg Core $\\mathcal{B}_{\\mathrm{align}}(t)$ & $\\hat{\\mathcal{H}}(t)$", fontsize=10.1)
    ax.grid(True, alpha=0.28)
    ax.legend(handles=handles, loc="upper left", ncol=2, fontsize=6.6, framealpha=0.92)


def plot_nonlinear_saturation_diagnostics(
    exp: dict[str, Any],
    ver: dict[str, Any],
    out_path: Path = DEFAULT_FIG_PATH,
) -> Path:
    """Render the 4-panel Stage 2 diagnostic figure to figures/anapole_nonlinear_saturation.png."""
    fig = plt.figure(figsize=(15.6, 10.6), dpi=160)
    gs = GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.30)

    _plot_panel_a_energy(fig.add_subplot(gs[0, 0]), exp)
    _plot_panel_b_scaling(fig.add_subplot(gs[0, 1]), exp)
    _plot_panel_c_purity(fig.add_subplot(gs[1, 0]), exp)
    _plot_panel_d_beltrami(fig.add_subplot(gs[1, 1]), exp)

    status = "ALL CHECKS PASSED" if ver["all_passed"] else "CHECK FAILED"
    m = ver["metrics"]
    t_end = float(exp["results"][exp["specs"][0].key]["t"][-1] + exp["grid"].dt)
    fig.suptitle(
        f"Stage 2: Causal Nonlinear Saturation & Helical Self-Organization of N12_R200 Anapole "
        f"({exp['grid'].n_cells}$^3$, $T={t_end:.1f}\\,L_0/c$, $\\gamma/\\omega_0={exp['gamma_ratio']:.2f}$)  |  "
        f"{status} ($\\max|\\nabla_h\\cdot\\mathbf{{B}}|={m['max_divB']:.1e}$, Poynting={m['max_poynting_err']:.1e})",
        fontsize=10.6, fontweight="bold", y=0.982,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> int:
    """CLI entry point: SymPy proofs, 64^3 x 625 nonlinear saturation sweep, audits, tables & plot."""
    parser = argparse.ArgumentParser(
        description="Stage 2 causal nonlinear saturation & helical self-organization of N12_R200 anapole."
    )
    parser.add_argument("--n-cells", type=int, default=DEFAULT_N_CELLS, help="Cubic Yee grid size (default: 64).")
    parser.add_argument("--n-steps", type=int, default=DEFAULT_N_STEPS, help="FDTD steps (default: 625 -> T=50.0 L_0/c).")
    parser.add_argument("--gamma-ratio", type=float, default=GAMMA_RATIO, help="Drude-Lorentz damping gamma/omega_0.")
    parser.add_argument("--e-sat", type=float, default=DEFAULT_E_SAT, help="Model A saturation field E_sat.")
    parser.add_argument("--p-sat", type=float, default=DEFAULT_P_SAT, help="Model B saturation polarization P_sat.")
    parser.add_argument("--beta-kerr", type=float, default=DEFAULT_BETA_KERR, help="Model B Kerr stiffening coefficient.")
    parser.add_argument("--diag-stride", type=int, default=5, help="Diagnostic sampling stride in steps (default: 5).")
    parser.add_argument("--max-workers", type=int, default=6, help="ThreadPoolExecutor worker cap (default: 6).")
    parser.add_argument("--no-parallel", action="store_true", help="Run FDTD sweep sequentially.")
    parser.add_argument("--fig-path", type=str, default="figures/anapole_nonlinear_saturation.png", help="Output PNG path.")
    args = parser.parse_args()

    print("[1/4] Running SymPy symbolic proofs (small-signal limits, saturation scaling, Beltrami extremum, Poynting)...")
    sym_checks = verify_symbolic_nonlinear_saturation()
    for name, ok in sym_checks.items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}")

    print(
        f"[2/4] Running {args.n_cells}^3 x {args.n_steps} Stage 2 nonlinear saturation & self-organization sweep "
        f"(m in {DEFAULT_M_VALUES} x [Linear, Model A, Model B] + d55_G065 Model A @ m=0.24)..."
    )
    exp = run_nonlinear_saturation_sweep(
        n_cells=args.n_cells,
        n_steps=args.n_steps,
        gamma_ratio=args.gamma_ratio,
        e_sat=args.e_sat,
        p_sat=args.p_sat,
        beta_kerr=args.beta_kerr,
        diag_stride=args.diag_stride,
        parallel=not args.no_parallel,
        max_workers=args.max_workers,
    )

    print("[3/4] Running conservation, small-signal parity, Poynting power balance, CFL & clamping audits...")
    ver = verify_conservation(sym_checks, exp)
    print_summary_tables(exp, ver)

    fig_target = Path(args.fig_path)
    if not fig_target.is_absolute():
        fig_target = REPO_ROOT / fig_target
    print(f"[4/4] Saving 4-panel diagnostic figure to {args.fig_path} ...")
    plot_nonlinear_saturation_diagnostics(exp, ver, out_path=fig_target)
    print(f"Saved figure: {args.fig_path}")
    return 0 if ver["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())


