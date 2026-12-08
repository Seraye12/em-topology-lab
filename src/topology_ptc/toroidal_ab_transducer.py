"""Entry #13 (v1.5.0): Driven Toroidal Flux Anapole Quantum Aharonov-Bohm Transducer.

Promotes the verified exploratory Test 1 (toroidal flux anapole central-hole AB channel) and
Test 2 (quantum AB interferometer & Track 2 Josephson quadrupole readout) workflows into a
canonical, self-contained module following the repository's two-tier SymPy + numerical
conservation standard.

Physical System & Architecture
------------------------------
1. Pure Axisymmetric Toroidal Flux Anapole (`T00`):
       A_tor(r) = [1 - exp(-r_min^2 / (2 a_core^2))] * A_fil(R, z; R_0),
   calibrated to the causal Drude-Lorentz PTC slab operating point omega_knot = 1.50
   (Omega_mod = 3.00, eps_DL(1.50) = 3.000, k_eff = 2.59808 L_0^-1). Its magnetic field is
   purely toroidal (B_0 = B_phi e_phi), enforcing exact central-axis magnetic nulling
   B(0, 0, z, t) == 0 for all t while concentrating poloidal AB holonomy along the R = 0
   beamline.
2. Five-Case 3D Yee-ADE Comparison (reusing v1.4.0 kernels read-only):
     - T00_stat     : Unpumped toroidal flux anapole (m=0.00)
     - T00_lin_m35  : Linearly pumped PTC toroidal anapole (m=0.35)
     - T00_modA_m35 : Model A pump-depleted PTC toroidal anapole (m=0.35)
     - T00_dbr_m35  : Concentric radial DBR (d=0.55, Gr=5.0) + Model A (m=0.35)
     - N12_dbr_m24  : v1.4.0 super-light-line N12_R200 + d55_G065 + Model A (m=0.24)
3. Dual Quantum Phase Readout & Continuum Finite-Aperture Audit:
     - Dynamic Aharonov-Bohm Interferometer: Delta_phi_AB(t) = g_AB * Phi_AB(t),
       quadrature fringe I_Q(t) = 0.5 * [1 + sin(Delta_phi_AB(t))], and finite-beam-aperture
       AB/Lorentz SNR audit at R = 0, R <= 0.20 L_0, and R <= 0.40 L_0.
     - Finite-aperture magnetic RMS noise is evaluated with bilinear field interpolation on
       2-point radial Gauss-Legendre x 16-angle disk quadrature nodes (exact R_rms = R_ap/sqrt(2)
       on linear displacement-current fields B_phi ~ R with zero grid-mask staircasing).
     - Coupled Superconducting Josephson Quadrupole Sensor (Entry #2, arXiv:2307.00503v2):
       nonlinear two-level Cooper-pair density-phase ODEs (DOP853) driven by
       Phi_A(t) = alpha_J * Phi_axis(t), verifying Eq. (24) carrier-envelope modulation.
4. Multi-Level Grid-Resolution Convergence Audit:
     - Evaluates headline `T00_dbr_m35` across 2 or 3 cubic Yee resolutions (default: 64^3, 96^3)
       at fixed physical duration T = 20.0 L_0/c and Courant S = 0.40, applying exact O(dx^2)
       Richardson extrapolation to Swing_IQ, JQ_Mod, and finite-aperture AB/Lorentz.

Units & Conventions
-------------------
- Natural Heaviside-Lorentz units: c = eps_0 = mu_0 = 1, characteristic length L_0 = 1.
- Temporal / radiation gauge: Phi = 0, dA/dt = -E, B = curl(A).
- 3D staggered Yee-ADE Drude-Lorentz slab with 2nd-order Mur ABCs (L = 12.8 L_0, S = 0.40).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import dataclasses
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.signal import hilbert
from scipy.special import ellipe, ellipk
import sympy as sp

try:
    from . import anapole_nonlinear_saturation as ans
    from . import anapole_radial_bragg as arb
    from . import anapole_vortex_ring_ptc as avr
    from . import hopfion_fdtd as hf
    from . import torus_knot_causal_ptc as tkc
except ImportError:
    import anapole_nonlinear_saturation as ans
    import anapole_radial_bragg as arb
    import anapole_vortex_ring_ptc as avr
    import hopfion_fdtd as hf
    import torus_knot_causal_ptc as tkc

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIG_PATH = REPO_ROOT / "figures" / "toroidal_ab_transducer.png"

OMEGA_TOR_REF = 1.50
OMEGA_MOD_TOR = 2.0 * OMEGA_TOR_REF  # 3.00
EPS_EFF_TOR = 1.5 + 15.0 / (3.5**2 - OMEGA_TOR_REF**2)  # exact 3.000
K_EFF_TOR_TARGET = OMEGA_TOR_REF * math.sqrt(EPS_EFF_TOR)  # 2.59807621135
R0_TOR = 2.00
DEFAULT_T_END = 20.0
DEFAULT_G_AB = 10.0
DEFAULT_ALPHA_J = 11.0
APERTURE_RADII: tuple[float, float] = (0.20, 0.40)

DBR_TOR_G050 = arb.RadialBraggSpec(
    key="d55_G050",
    label="Radial DBR (d=0.55, Gr=5.0)",
    short_label="d55_G050",
    delta_dbr=0.55,
    g_r=5.0,
    r0=R0_TOR,
)


# =============================================================================
# 1. Mandatory SymPy Symbolic Verification Suite (7 Exact 0-Residual Proofs)
# =============================================================================


def verify_symbolic_toroidal_ab_transducer() -> dict[str, bool]:
    """Verify toroidal-flux potential, finite-aperture B=O(R), Yee Stokes/Faraday & quantum laws."""
    R, z, R0, a, r_m, h, dt = sp.symbols("R z R0 a r_m h dt", real=True, positive=True)

    # (1) Small-R expansion of filament potential: div(A)=0, unit axis holonomy, and B_phi = O(R)
    D0 = R0**2 + z**2
    Az_ax = R0**2 / (2 * D0**sp.Rational(3, 2))
    Ar_ax = 3 * R0**2 * R * z / (4 * D0**sp.Rational(5, 2))
    div_ax = sp.simplify(sp.diff(R * Ar_ax, R) / R + sp.diff(Az_ax, z))
    axis_flux_int = sp.simplify(sp.integrate(Az_ax, (z, -sp.oo, sp.oo)))
    # On axis, B_phi = dA_R/dz - dA_z/dR vanishes identically at R=0 (scales linearly with R)
    B_phi_small_R = sp.simplify(sp.diff(Ar_ax, z) - sp.diff(Az_ax, R))
    axis_b_zero = sp.simplify(B_phi_small_R.subs(R, 0)) == 0

    # (2) Near-filament core regularization: smooth Gaussian B_phi integrating to unit flux
    g_reg = 1 - sp.exp(-r_m**2 / (2 * a**2))
    A_theta_core = g_reg / (2 * sp.pi * r_m)
    lim_core = sp.limit(A_theta_core, r_m, 0)
    B_phi_core = sp.simplify(sp.diff(r_m * A_theta_core, r_m) / r_m)
    B_phi_target = sp.exp(-r_m**2 / (2 * a**2)) / (2 * sp.pi * a**2)
    flux_core = sp.simplify(2 * sp.pi * sp.integrate(B_phi_core * r_m, (r_m, 0, sp.oo)))

    # (3) Drude-Lorentz operating point at omega=1.50: eps_DL(1.50) = 3
    eps_dl_15 = sp.Rational(3, 2) + sp.Rational(15, 1) / (sp.Rational(7, 2) ** 2 - sp.Rational(3, 2) ** 2)
    dl_ok = sp.simplify(eps_dl_15 - 3) == 0

    # (4) Discrete Yee Stokes & Faraday-AB law
    Ax0, Ax1, Az0, Az1, Ex0, Ex1, Ez0, Ez1 = sp.symbols("Ax0 Ax1 Az0 Az1 Ex0 Ex1 Ez0 Ez1", real=True)
    By_c = ((Ax1 - Ax0) - (Az1 - Az0)) / h
    loop_A = h * (Ax1 - Ax0 + Az0 - Az1)
    loop_A_n = h * ((Ax1 - dt * Ex1) - (Ax0 - dt * Ex0) + (Az0 - dt * Ez0) - (Az1 - dt * Ez1))
    loop_E = h * (Ex1 - Ex0 + Ez0 - Ez1)
    stokes_ok = (sp.simplify(loop_A - h**2 * By_c) == 0) and (sp.simplify((loop_A_n - loop_A) / dt + loop_E) == 0)

    # (5) 1D Dynamic AB Schrodinger gauge transformation & EMF phase
    t_s, q, hbar, g_ab, phi0 = sp.symbols("t_s q hbar g_ab phi0", real=True, positive=True)
    Az_f = sp.Function("Az")(z, t_s)
    psi0 = sp.Function("psi0")(z, t_s)
    Lambda = (q / hbar) * sp.Integral(Az_f, (z, 0, z))
    phase_fac = sp.exp(sp.I * Lambda)
    psi = phase_fac * psi0
    D_z_psi = -sp.I * hbar * sp.diff(psi, z) - q * Az_f * psi
    D_z2_psi = -sp.I * hbar * sp.diff(D_z_psi, z) - q * Az_f * D_z_psi
    kin_res = sp.simplify((D_z2_psi - phase_fac * (-hbar**2 * sp.diff(psi0, z, 2))) / phase_fac)
    dt_psi = sp.I * hbar * sp.diff(psi, t_s)
    dt_target = phase_fac * (sp.I * hbar * sp.diff(psi0, t_s) - hbar * sp.diff(Lambda, t_s) * psi0)
    time_res = sp.simplify((dt_psi - dt_target) / phase_fac)

    # (6) Two-arm AB interferometer visibility law
    psi_arm1 = sp.exp(sp.I * (phi0 + g_ab)) / sp.sqrt(2)
    psi_arm2 = sp.Integer(1) / sp.sqrt(2)
    I_out = sp.simplify(sp.expand_complex(sp.Abs(psi_arm1 + psi_arm2) ** 2) / 2)
    I_target = sp.Rational(1, 2) * (1 + sp.cos(phi0 + g_ab))
    interf_ok = sp.simplify(I_out - I_target) == 0

    # (7) Track 2 Josephson quadrupole Eq. (24) carrier-envelope identity
    j0, dR, dL, Phi_V, Phi_A = sp.symbols("j0 dR dL Phi_V Phi_A", real=True)
    j_sum = j0 * sp.sin(dR + Phi_V + Phi_A) + j0 * sp.sin(dL + Phi_V - Phi_A)
    j_env = 2 * j0 * sp.sin((dR + dL) / 2 + Phi_V) * sp.cos((dR - dL) / 2 + Phi_A)
    jq_ok = sp.simplify(sp.expand_trig(j_sum - j_env)) == 0

    checks = {
        "axis_divA_zero_unit_holonomy_and_B_O_R": (div_ax == 0) and (axis_flux_int == 1) and axis_b_zero,
        "core_regularization_smooth_gaussian_Bphi_unit_flux": (
            lim_core == 0 and sp.simplify(B_phi_core - B_phi_target) == 0 and flux_core == 1
        ),
        "dl_operating_point_omega_1p5_eps_3": dl_ok,
        "discrete_yee_stokes_and_faraday_ab_law": stokes_ok,
        "dynamic_ab_schrodinger_gauge_and_emf_phase": (kin_res == 0) and (time_res == 0),
        "two_arm_ab_interferometer_visibility_law": interf_ok,
        "josephson_quadrupole_eq24_carrier_envelope": jq_ok,
    }
    for name, ok in checks.items():
        if not ok:
            raise AssertionError(f"Symbolic toroidal AB transducer proof failed: {name}")
    return checks


# =============================================================================
# 2. Smooth Finite-Core Toroidal Flux Vector Potential on Staggered Yee Edges
# =============================================================================


def _eval_toroidal_flux_Ar_over_R_and_Az(
    R: np.ndarray,
    Z: np.ndarray,
    r0: float,
    a_core: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate regularized (A_R / R, A_z) of a unit-flux toroidal solenoid everywhere smoothly."""
    rho = R - r0
    alpha2 = rho * rho + Z * Z
    beta2 = (R + r0) ** 2 + Z * Z
    beta = np.sqrt(beta2)
    g_reg = -np.expm1(-0.5 * alpha2 / (a_core * a_core))

    small_r = R < (1e-3 * r0)
    near_fil = alpha2 < (1e-10 * r0 * r0)

    R_safe = np.where(small_r, r0, R)
    a2_safe = np.where(near_fil, 1.0, alpha2)
    m_param = np.clip(4.0 * R_safe * r0 / np.maximum(beta2, 1e-30), 0.0, 1.0 - 1e-14)

    K_m = ellipk(m_param)
    E_m = ellipe(m_param)

    inv_2pi_b = 1.0 / (2.0 * np.pi * beta)
    Az_fil = inv_2pi_b * (K_m + ((r0 * r0 - R_safe * R_safe - Z * Z) / a2_safe) * E_m)
    Ar_over_R_fil = (Z * inv_2pi_b / (R_safe * R_safe)) * (
        -K_m + ((r0 * r0 + R_safe * R_safe + Z * Z) / a2_safe) * E_m
    )

    D0 = r0 * r0 + Z * Z
    Az_ax = 0.5 * (r0 * r0) / (D0 * np.sqrt(D0))
    Ar_over_R_ax = 0.75 * (r0 * r0) * Z / (D0 * D0 * np.sqrt(D0))

    Az_fil = np.where(small_r, Az_ax, Az_fil)
    Ar_over_R_fil = np.where(small_r, Ar_over_R_ax, Ar_over_R_fil)

    Az = g_reg * Az_fil
    Ar_over_R = g_reg * Ar_over_R_fil

    inv_4pi_a2 = 1.0 / (4.0 * np.pi * a_core * a_core)
    Az = np.where(near_fil, -rho * inv_4pi_a2, Az)
    Ar_over_R = np.where(near_fil, (Z / max(r0, 1e-12)) * inv_4pi_a2, Ar_over_R)
    return Ar_over_R, Az


def eval_toroidal_flux_A_on_edges(
    grid_cfg: hf.YeeGridConfig,
    r0: float,
    a_core: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate smooth unit-flux toroidal vector potential A_tor on staggered Yee edges."""
    nodes, centers = hf._yee_coordinates(grid_cfg)

    Xc, Yn, Zn = np.meshgrid(centers, nodes, nodes, indexing="ij")
    ar_over_r_x, _ = _eval_toroidal_flux_Ar_over_R_and_Az(np.sqrt(Xc * Xc + Yn * Yn), Zn, r0, a_core)
    Ax = ar_over_r_x * Xc

    Xn, Yc, Zn2 = np.meshgrid(nodes, centers, nodes, indexing="ij")
    ar_over_r_y, _ = _eval_toroidal_flux_Ar_over_R_and_Az(np.sqrt(Xn * Xn + Yc * Yc), Zn2, r0, a_core)
    Ay = ar_over_r_y * Yc

    Xn2, Yn2, Zc = np.meshgrid(nodes, nodes, centers, indexing="ij")
    _, Az = _eval_toroidal_flux_Ar_over_R_and_Az(np.sqrt(Xn2 * Xn2 + Yn2 * Yn2), Zc, r0, a_core)
    return Ax, Ay, Az


def compute_toroidal_flux_keff(
    grid_cfg: hf.YeeGridConfig,
    r0: float,
    a_core: float,
) -> float:
    """Discrete RMS wavenumber k_eff = sqrt(int |curl_h^*(B0)|^2 / int |B0|^2)."""
    h = grid_cfg.dx
    Ax, Ay, Az = eval_toroidal_flux_A_on_edges(grid_cfg, r0, a_core)
    Bx, By, Bz = hf.yee_curl_e(Ax, Ay, Az, h)
    cBx, cBy, cBz = hf.yee_curl_b_interior(Bx, By, Bz, h)
    b_sq = (
        hf._vdot_face_trapz(Bx, Bx, 0)
        + hf._vdot_face_trapz(By, By, 1)
        + hf._vdot_face_trapz(Bz, Bz, 2)
    )
    cb_sq = float(np.vdot(cBx, cBx) + np.vdot(cBy, cBy) + np.vdot(cBz, cBz))
    return float(np.sqrt(cb_sq / max(b_sq, 1e-30)))


def calibrate_toroidal_flux_core(
    grid_cfg: hf.YeeGridConfig,
    r0: float = R0_TOR,
    k_target: float = K_EFF_TOR_TARGET,
) -> tuple[float, float]:
    """Solve for core radius a_core so discrete k_eff matches k_target."""
    a_opt = float(brentq(lambda a: compute_toroidal_flux_keff(grid_cfg, r0, a) - k_target, 0.22, 0.90, xtol=1e-5))
    return a_opt, compute_toroidal_flux_keff(grid_cfg, r0, a_opt)


def build_toroidal_flux_yee_init(
    grid_cfg: hf.YeeGridConfig,
    cfg: tkc.CausalSlabConfig,
    r0: float,
    a_core: float,
    k_eff: float,
    dbr: arb.RadialBraggSpec | None = None,
    omega_knot: float = OMEGA_TOR_REF,
    theta0: float = 0.25 * np.pi,
) -> dict[str, Any]:
    """Build divergence-free staggered Yee init for the pure toroidal flux anapole."""
    h, dt, n = grid_cfg.dx, grid_cfg.dt, grid_cfg.n_cells
    A0x, A0y, A0z = eval_toroidal_flux_A_on_edges(grid_cfg, r0, a_core)
    B0x, B0y, B0z = hf.yee_curl_e(A0x, A0y, A0z, h)
    cBx, cBy, cBz = hf.yee_curl_b_interior(B0x, B0y, B0z, h)

    E0x = np.zeros((n, n + 1, n + 1), dtype=np.float64)
    E0y = np.zeros((n + 1, n, n + 1), dtype=np.float64)
    E0z = np.zeros((n + 1, n + 1, n), dtype=np.float64)

    if dbr is not None and dbr.delta_dbr > 0.0:
        wp_x, wp_y, wp_z, einf_x, einf_y, einf_z = arb.build_radial_bragg_profiles_on_edges(
            grid_cfg, cfg, dbr, a_core=a_core, lateral_taper=True
        )
        chi0 = cfg.chi_eff
        te_x = einf_x[:, 1:-1, 1:-1] + chi0 * wp_x[:, 1:-1, 1:-1]
        te_y = einf_y[1:-1, :, 1:-1] + chi0 * wp_y[1:-1, :, 1:-1]
        te_z = einf_z[1:-1, 1:-1, :] + chi0 * wp_z[1:-1, 1:-1, :]
        E0x[:, 1:-1, 1:-1] = cBx / (omega_knot * te_x)
        E0y[1:-1, :, 1:-1] = cBy / (omega_knot * te_y)
        E0z[1:-1, 1:-1, :] = cBz / (omega_knot * te_z)
    else:
        inv_we = 1.0 / (omega_knot * cfg.eps_eff)
        E0x[:, 1:-1, 1:-1] = inv_we * cBx
        E0y[1:-1, :, 1:-1] = inv_we * cBy
        E0z[1:-1, 1:-1, :] = inv_we * cBz

    u_b0 = 0.5 * grid_cfg.dV * (
        hf._vdot_face_trapz(B0x, B0x, 0)
        + hf._vdot_face_trapz(B0y, B0y, 1)
        + hf._vdot_face_trapz(B0z, B0z, 2)
    )
    scale = 1.0 / math.sqrt(max(u_b0, 1e-30))
    A0x *= scale; A0y *= scale; A0z *= scale
    B0x *= scale; B0y *= scale; B0z *= scale
    E0x *= scale; E0y *= scale; E0z *= scale

    c_half = math.cos(theta0 - 0.5 * omega_knot * dt)
    s_0 = math.sin(theta0)
    s_m1 = math.sin(theta0 - omega_knot * dt)

    Ax, Ay, Az = c_half * A0x, c_half * A0y, c_half * A0z
    Bx, By, Bz = hf.yee_curl_e(Ax, Ay, Az, h)
    return {
        "Ax": Ax, "Ay": Ay, "Az": Az,
        "Bx": Bx, "By": By, "Bz": Bz,
        "Ex": s_0 * E0x, "Ey": s_0 * E0y, "Ez": s_0 * E0z,
        "Ex_nm1": s_m1 * E0x, "Ey_nm1": s_m1 * E0y, "Ez_nm1": s_m1 * E0z,
        "a_core": float(a_core), "k_eff": float(k_eff),
        "divB0_max": float(np.max(np.abs(hf.yee_div_b(B0x, B0y, B0z, h)))),
    }


# =============================================================================
# 3. Central-Hole, Continuum Gauss-Legendre Aperture & Exterior-Vacuum Probes
# =============================================================================


@dataclass(frozen=True)
class DiskQuadratureStencil:
    """Precomputed bilinear interpolation stencil on 2-pt radial GL x n_phi disk nodes."""

    r_ap: float
    ix: np.ndarray
    iy: np.ndarray
    w00: np.ndarray
    w10: np.ndarray
    w01: np.ndarray
    w11: np.ndarray


@dataclass(frozen=True)
class HoleProbeGeometry:
    i_in: int
    i_out: int
    j_mid: int
    k_bot: int
    k_top: int
    vac_lo: int
    vac_hi: int
    hole_mask: np.ndarray
    z_ap_slice: slice
    ap20_stencil: DiskQuadratureStencil
    ap40_stencil: DiskQuadratureStencil
    z_vac: float
    x_out: float


def _build_disk_quadrature_stencil(
    centers: np.ndarray,
    h: float,
    r_ap: float,
    n_phi: int = 16,
) -> DiskQuadratureStencil:
    """Build bilinear cell-center stencil for continuum disk R <= r_ap (exact R_rms = r_ap/sqrt(2))."""
    u_gl = np.array([0.5 * (1.0 - 1.0 / math.sqrt(3.0)), 0.5 * (1.0 + 1.0 / math.sqrt(3.0))])
    radii = r_ap * np.sqrt(u_gl)
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    xs = (radii[:, None] * np.cos(phis)[None, :]).ravel()
    ys = (radii[:, None] * np.sin(phis)[None, :]).ravel()

    fx = (xs - centers[0]) / h
    fy = (ys - centers[0]) / h
    ix = np.floor(fx).astype(int)
    iy = np.floor(fy).astype(int)
    n = centers.size
    if np.any(ix < 0) or np.any(ix + 1 >= n) or np.any(iy < 0) or np.any(iy + 1 >= n):
        raise ValueError(f"Aperture radius {r_ap} L_0 exceeds interior cell-center bounds.")

    wx = (fx - ix)[:, None]
    wy = (fy - iy)[:, None]
    return DiskQuadratureStencil(
        r_ap=r_ap,
        ix=ix,
        iy=iy,
        w00=(1.0 - wx) * (1.0 - wy),
        w10=wx * (1.0 - wy),
        w01=(1.0 - wx) * wy,
        w11=wx * wy,
    )


def _sample_disk_b_rms(
    Bx_c: np.ndarray,
    By_c: np.ndarray,
    Bz_c: np.ndarray,
    stencil: DiskQuadratureStencil,
    z_slice: slice,
) -> float:
    """Evaluate continuum disk-averaged |B|_rms over R <= stencil.r_ap with zero staircasing."""
    ix, iy = stencil.ix, stencil.iy
    w00, w10, w01, w11 = stencil.w00, stencil.w10, stencil.w01, stencil.w11

    bx = (
        w00 * Bx_c[ix, iy, z_slice]
        + w10 * Bx_c[ix + 1, iy, z_slice]
        + w01 * Bx_c[ix, iy + 1, z_slice]
        + w11 * Bx_c[ix + 1, iy + 1, z_slice]
    )
    by = (
        w00 * By_c[ix, iy, z_slice]
        + w10 * By_c[ix + 1, iy, z_slice]
        + w01 * By_c[ix, iy + 1, z_slice]
        + w11 * By_c[ix + 1, iy + 1, z_slice]
    )
    bz = (
        w00 * Bz_c[ix, iy, z_slice]
        + w10 * Bz_c[ix + 1, iy, z_slice]
        + w01 * Bz_c[ix, iy + 1, z_slice]
        + w11 * Bz_c[ix + 1, iy + 1, z_slice]
    )
    return math.sqrt(float(np.mean(bx * bx + by * by + bz * bz)))


def build_hole_probe_geometry(grid_cfg: hf.YeeGridConfig) -> HoleProbeGeometry:
    nodes, centers = hf._yee_coordinates(grid_cfg)
    n = grid_cfg.n_cells
    idx = lambda v: int(np.argmin(np.abs(nodes - v)))
    j_mid = n // 2
    i_in = j_mid
    i_out = min(idx(5.6), n - 2)
    k_top = min(idx(3.4), n - 2)
    k_bot = n - k_top
    half_vac = min(idx(4.0) - j_mid, j_mid - 2)
    z_vac = float(nodes[k_top])

    Xc, Yc, Zc = np.meshgrid(centers, centers, centers, indexing="ij")
    R_c = np.sqrt(Xc * Xc + Yc * Yc)
    hole_mask = (R_c <= 0.80) & (np.abs(Zc) <= 1.00)

    ap20_stencil = _build_disk_quadrature_stencil(centers, grid_cfg.dx, APERTURE_RADII[0])
    ap40_stencil = _build_disk_quadrature_stencil(centers, grid_cfg.dx, APERTURE_RADII[1])
    return HoleProbeGeometry(
        i_in=i_in, i_out=i_out, j_mid=j_mid, k_bot=k_bot, k_top=k_top,
        vac_lo=j_mid - half_vac, vac_hi=j_mid + half_vac,
        hole_mask=hole_mask, z_ap_slice=slice(k_bot, k_top),
        ap20_stencil=ap20_stencil, ap40_stencil=ap40_stencil,
        z_vac=z_vac, x_out=float(nodes[i_out]),
    )


def verify_disk_aperture_quadrature(grid_cfg: hf.YeeGridConfig, geom: HoleProbeGeometry) -> float:
    """Verify exact recovery of |B|_rms = R_ap/sqrt(2) on a synthetic linear B_phi = R field."""
    _, centers = hf._yee_coordinates(grid_cfg)
    Xc, Yc, _ = np.meshgrid(centers, centers, centers, indexing="ij")
    Bx_lin = -Yc
    By_lin = Xc
    Bz_lin = np.zeros_like(Xc)
    err20 = abs(_sample_disk_b_rms(Bx_lin, By_lin, Bz_lin, geom.ap20_stencil, geom.z_ap_slice) - APERTURE_RADII[0] / math.sqrt(2.0))
    err40 = abs(_sample_disk_b_rms(Bx_lin, By_lin, Bz_lin, geom.ap40_stencil, geom.z_ap_slice) - APERTURE_RADII[1] / math.sqrt(2.0))
    return max(err20, err40)


def sample_hole_and_aperture_metrics(
    Ax: np.ndarray, Ay: np.ndarray, Az: np.ndarray,
    Bx: np.ndarray, By: np.ndarray, Bz: np.ndarray,
    Ex: np.ndarray, Ey: np.ndarray, Ez: np.ndarray,
    geom: HoleProbeGeometry, h: float,
) -> dict[str, float]:
    """Sample exact z-axis (R=0), continuum finite apertures (R<=0.2, R<=0.4), hole (R<=0.8), and vacuum."""
    m = geom.j_mid

    # 1. Exact z-axis (x=0, y=0) AB line integral & origin fields
    phi_axis = h * float(np.sum(Az[m, m, geom.k_bot : geom.k_top]))
    Az_origin = 0.5 * float(Az[m, m, m - 1] + Az[m, m, m])
    Ez_origin = 0.5 * float(Ez[m, m, m - 1] + Ez[m, m, m])
    Bx_0 = 0.25 * float(Bx[m, m - 1, m - 1] + Bx[m, m, m - 1] + Bx[m, m - 1, m] + Bx[m, m, m])
    By_0 = 0.25 * float(By[m - 1, m, m - 1] + By[m, m, m - 1] + By[m - 1, m, m] + By[m, m, m])
    Bz_0 = 0.25 * float(Bz[m - 1, m - 1, m] + Bz[m, m - 1, m] + Bz[m - 1, m, m] + Bz[m, m, m])
    B_origin = math.sqrt(Bx_0**2 + By_0**2 + Bz_0**2)

    # 2. Cell-centered fields for central hole & continuum disk-quadrature beam apertures
    Ax_c = 0.25 * (Ax[:, :-1, :-1] + Ax[:, 1:, :-1] + Ax[:, :-1, 1:] + Ax[:, 1:, 1:])
    Ay_c = 0.25 * (Ay[:-1, :, :-1] + Ay[1:, :, :-1] + Ay[:-1, :, 1:] + Ay[1:, :, 1:])
    Az_c = 0.25 * (Az[:-1, :-1, :] + Az[1:, :-1, :] + Az[:-1, 1:, :] + Az[1:, 1:, :])
    Bx_c = 0.5 * (Bx[:-1, :, :] + Bx[1:, :, :])
    By_c = 0.5 * (By[:, :-1, :] + By[:, 1:, :])
    Bz_c = 0.5 * (Bz[:, :, :-1] + Bz[:, :, 1:])

    B2_c = Bx_c * Bx_c + By_c * By_c + Bz_c * Bz_c
    A2_c = Ax_c * Ax_c + Ay_c * Ay_c + Az_c * Az_c

    hm = geom.hole_mask
    a_hole = math.sqrt(float(np.mean(A2_c[hm])))
    b_hole = math.sqrt(float(np.mean(B2_c[hm])))
    b_ap20 = _sample_disk_b_rms(Bx_c, By_c, Bz_c, geom.ap20_stencil, geom.z_ap_slice)
    b_ap40 = _sample_disk_b_rms(Bx_c, By_c, Bz_c, geom.ap40_stencil, geom.z_ap_slice)

    # 3. Quiet exterior vacuum plane z = +z_vac
    lo, hi, kt = geom.vac_lo, geom.vac_hi, geom.k_top
    Ax_v = 0.5 * (Ax[lo - 1 : hi - 1, lo:hi, kt] + Ax[lo:hi, lo:hi, kt])
    Ay_v = 0.5 * (Ay[lo:hi, lo - 1 : hi - 1, kt] + Ay[lo:hi, lo:hi, kt])
    Az_v = 0.5 * (Az[lo:hi, lo:hi, kt - 1] + Az[lo:hi, lo:hi, kt])
    Bx_v = 0.25 * (
        Bx[lo:hi, lo - 1 : hi - 1, kt - 1] + Bx[lo:hi, lo:hi, kt - 1]
        + Bx[lo:hi, lo - 1 : hi - 1, kt] + Bx[lo:hi, lo:hi, kt]
    )
    By_v = 0.25 * (
        By[lo - 1 : hi - 1, lo:hi, kt - 1] + By[lo:hi, lo:hi, kt - 1]
        + By[lo - 1 : hi - 1, lo:hi, kt] + By[lo:hi, lo:hi, kt]
    )
    Bz_v = 0.25 * (
        Bz[lo - 1 : hi - 1, lo - 1 : hi - 1, kt] + Bz[lo:hi, lo - 1 : hi - 1, kt]
        + Bz[lo - 1 : hi - 1, lo:hi, kt] + Bz[lo:hi, lo:hi, kt]
    )
    a_ext = math.sqrt(float(np.mean(Ax_v**2 + Ay_v**2 + Az_v**2)))
    b_ext = math.sqrt(float(np.mean(Bx_v**2 + By_v**2 + Bz_v**2)))

    return {
        "phi_axis": phi_axis, "Az_origin": Az_origin, "Ez_origin": Ez_origin, "B_origin": B_origin,
        "A_hole": a_hole, "B_hole": b_hole, "B_ap20": b_ap20, "B_ap40": b_ap40,
        "ell_hole": a_hole / max(b_hole, 1e-30),
        "A_ext": a_ext, "B_ext": b_ext, "ell_ext": a_ext / max(b_ext, 1e-30),
    }


def poloidal_loop_integral(Fx: np.ndarray, Fz: np.ndarray, geom: HoleProbeGeometry, h: float) -> float:
    top = float(np.sum(Fx[geom.i_in : geom.i_out, geom.j_mid, geom.k_top]))
    bot = float(np.sum(Fx[geom.i_in : geom.i_out, geom.j_mid, geom.k_bot]))
    left = float(np.sum(Fz[geom.i_in, geom.j_mid, geom.k_bot : geom.k_top]))
    right = float(np.sum(Fz[geom.i_out, geom.j_mid, geom.k_bot : geom.k_top]))
    return h * ((top - bot) + (left - right))


def poloidal_loop_flux(By: np.ndarray, geom: HoleProbeGeometry, h: float) -> float:
    return (h * h) * float(np.sum(By[geom.i_in : geom.i_out, geom.j_mid, geom.k_bot : geom.k_top]))


# =============================================================================
# 4. Read-Only 3D Yee-ADE Runner Wrapping v1.4.0 Kernels
# =============================================================================


@dataclass(frozen=True)
class ToroidalCase:
    key: str
    label: str
    short_label: str
    color: str
    ls: str
    kind: str  # "toroidal_flux" or "n12_anapole"
    omega_knot: float
    mod_depth: float
    nl_cfg: ans.NonlinearModelConfig
    dbr: arb.RadialBraggSpec | None = None


def _make_slab_cfg(
    name: str,
    mod_depth: float,
    omega_knot: float,
    gamma_ratio: float,
) -> tkc.CausalSlabConfig:
    """Construct CausalSlabConfig evaluated at the target carrier frequency omega_knot."""
    field_names = {f.name for f in dataclasses.fields(tkc.CausalSlabConfig)}
    kwargs: dict[str, Any] = {
        "name": name,
        "model": "causal_dl",
        "mod_depth": mod_depth,
        "gamma_ratio": gamma_ratio,
    }
    if "omega_mod" in field_names:
        kwargs["omega_mod"] = 2.0 * omega_knot
    if "omega_knot" in field_names:
        kwargs["omega_knot"] = omega_knot
    cfg = tkc.CausalSlabConfig(**kwargs)
    target_eps = cfg.eps_inf + cfg.omega_p0_sq / (cfg.omega_0**2 - omega_knot**2)
    if abs(cfg.eps_eff - target_eps) > 1e-9:
        class _CustomFreqSlabConfig(tkc.CausalSlabConfig):
            @property
            def eps_eff(self) -> float:
                return float(self.eps_inf + self.omega_p0_sq / (self.omega_0**2 - omega_knot**2))

            @eps_eff.setter
            def eps_eff(self, _val: float) -> None:
                pass

            @property
            def chi_eff(self) -> float:
                return float(self.eps_eff - 1.0)

            @chi_eff.setter
            def chi_eff(self, _val: float) -> None:
                pass

        cfg = _CustomFreqSlabConfig(**kwargs)
    return cfg


def run_fdtd_case(
    case: ToroidalCase,
    grid_cfg: hf.YeeGridConfig,
    geom: HoleProbeGeometry,
    base_init: dict[str, Any],
    n_steps: int,
) -> dict[str, Any]:
    """Evolve a single toroidal-flux or N12_R200 case and record holonomy & aperture probes."""
    t0 = time.perf_counter()
    h, dt, dV, n = grid_cfg.dx, grid_cfg.dt, grid_cfg.dV, grid_cfg.n_cells
    inv_h, c_dt_h = 1.0 / h, dt / h

    cfg = _make_slab_cfg(case.label, case.mod_depth, case.omega_knot, ans.GAMMA_RATIO)
    st = ans._init_nonlinear_fdtd_state(grid_cfg, cfg, base_init, case.dbr, "mur")
    Ex, Ey, Ez, Dx, Dy, Dz = st["Ex"], st["Ey"], st["Ez"], st["Dx"], st["Dy"], st["Dz"]
    Bx, By, Bz, mur_nm1 = st["Bx"], st["By"], st["Bz"], st["mur_nm1"]
    Ax, Ay, Az = st["Ax"], st["Ay"], st["Az"]

    g_half = 0.5 * cfg.gamma * dt
    c1_j, c2_j, w0_sq = (1.0 - g_half) / (1.0 + g_half), dt / (1.0 + g_half), cfg.omega_0**2
    sc = ans._alloc_yee_scratch(n, Ex, Ey, Ez, Bx, By, Bz)

    times = np.zeros(n_steps)
    U_em = np.zeros(n_steps)
    phi_AB = np.zeros(n_steps)
    phi_axis = np.zeros(n_steps)
    B_origin = np.zeros(n_steps)
    B_ap20 = np.zeros(n_steps)
    B_ap40 = np.zeros(n_steps)
    ell_hole = np.zeros(n_steps)
    B_ext = np.zeros(n_steps)

    max_stokes_err = max_faraday_err = max_poynting_err = max_divB = 0.0
    phi_A_prev = poloidal_loop_integral(Ax, Az, geom, h)
    H_m_prev = hf._fast_helicity_integral(Ax, Ay, Az, Bx, By, Bz, sc["buf_a"], sc["buf_b"], dV)
    prev_u_em_int = prev_phi_poynting = prev_w_pol = 0.0

    for step in range(n_steps):
        t_n = step * dt
        times[step] = t_n

        emf_E_n = poloidal_loop_integral(Ex, Ez, geom, h)
        fd = ans._step_faraday_and_diagnostics(
            step, n_steps, False, None, R0_TOR, cfg, h, dt, dV, inv_h, c_dt_h,
            st, sc, prev_u_em_int, prev_phi_poynting, prev_w_pol, H_m_prev,
        )
        H_m_prev = fd["H_m_half"]
        U_em[step] = fd["u_em"]
        max_poynting_err = max(max_poynting_err, fd["poynting_err"])
        max_divB = max(max_divB, fd["divB_max"])

        pA = poloidal_loop_integral(Ax, Az, geom, h)
        pB = poloidal_loop_flux(By, geom, h)
        max_stokes_err = max(max_stokes_err, abs(pA - pB) / max(abs(pA), abs(pB), 1.0))
        dphi_dt = (pA - phi_A_prev) / dt
        max_faraday_err = max(max_faraday_err, abs(dphi_dt + emf_E_n) / max(abs(dphi_dt), abs(emf_E_n), 1.0))
        phi_A_prev = pA
        phi_AB[step] = pA

        hm = sample_hole_and_aperture_metrics(Ax, Ay, Az, Bx, By, Bz, Ex, Ey, Ez, geom, h)
        phi_axis[step] = hm["phi_axis"]
        B_origin[step] = hm["B_origin"]
        B_ap20[step] = hm["B_ap20"]
        B_ap40[step] = hm["B_ap40"]
        ell_hole[step] = hm["ell_hole"]
        B_ext[step] = hm["B_ext"]

        mur_n = hf._extract_mur_slabs(Ex, Ey, Ez)
        bnd_e_prev = ans._extract_boundary_e_tangential(Ex, Ey, Ez)
        ade_out = ans._step_nonlinear_causal_ade_interior(
            Ex, Ey, Ez, Dx, Dy, Dz, st["Px"], st["Py"], st["Pz"], st["Jx"], st["Jy"], st["Jz"],
            Bx, By, Bz, st["wp_x"], st["wp_y"], st["wp_z"], st["einf_x"], st["einf_y"], st["einf_z"],
            st["inv_einf_x"], st["inv_einf_y"], st["inv_einf_z"],
            sc["ex1"], sc["ex2"], sc["ey1"], sc["ey2"], sc["ez1"], sc["ez2"],
            sc["tmp_x"], sc["tmp_y"], sc["tmp_z"], sc["buf_c"],
            cfg, case.nl_cfg, t_n, w0_sq, c1_j, c2_j, dt, c_dt_h, dV, compute_jtot=False,
        )
        hf._apply_mur_abc_slabs(Ex, Ey, Ez, mur_n, mur_nm1, c_dt_h)
        hf._sync_boundary_d(Dx, Dy, Dz, Ex, Ey, Ez, 1.0)
        mur_nm1 = mur_n

        prev_phi_poynting = ans._compute_exact_interior_poynting_flux(bnd_e_prev, Ex, Ey, Ez, Bx, By, Bz, h)
        prev_w_pol = ade_out["W_pol"]
        prev_u_em_int = fd["u_em_int"]

    late = times >= 0.5 * times[-1]
    k_vac = case.omega_knot
    phi_ab_rms = float(np.sqrt(np.mean(phi_AB[late] ** 2)))
    phi_ax_rms = float(np.sqrt(np.mean(phi_axis[late] ** 2)))
    return {
        "case": case, "t": times, "U_em": U_em,
        "phi_AB": phi_AB, "phi_axis": phi_axis,
        "B_origin": B_origin, "B_ap20": B_ap20, "B_ap40": B_ap40,
        "ell_hole": ell_hole, "B_ext": B_ext,
        "summary": {
            "U_gain": float(U_em[-1] / max(U_em[0], 1e-30)),
            "phi_AB_rms_late": phi_ab_rms,
            "phi_axis_rms_late": phi_ax_rms,
            "axis_holonomy_frac": phi_ax_rms / max(phi_ab_rms, 1e-30),
            "B0_max": float(np.max(B_origin)),
            "B_ap20_rms_late": float(np.sqrt(np.mean(B_ap20[late] ** 2))),
            "B_ap40_rms_late": float(np.sqrt(np.mean(B_ap40[late] ** 2))),
            "ell_hole_kvac_late": float(np.mean(ell_hole[late]) * k_vac),
            "B2_ext_over_U_late": float(np.mean((B_ext**2 / np.maximum(U_em, 1e-30))[late])),
            "max_stokes_err": max_stokes_err,
            "max_faraday_err": max_faraday_err,
            "max_poynting_err": max_poynting_err,
            "max_divB": max_divB,
            "elapsed_s": time.perf_counter() - t0,
        },
    }


# =============================================================================
# 5. Quantum AB Interferometer & Track 2 Josephson Quadrupole Readout
# =============================================================================


def evaluate_interferometer_readout(
    fdtd_res: dict[str, Any],
    g_ab: float = DEFAULT_G_AB,
) -> dict[str, Any]:
    """Compute dynamic AB fringe swing and exact + finite-aperture AB/Lorentz SNR."""
    t = fdtd_res["t"]
    late = t >= 0.5 * t[-1]
    dphi = g_ab * fdtd_res["phi_AB"]
    iq_signal = 0.5 * (1.0 + np.sin(dphi))
    dphi_rms_late = float(np.sqrt(np.mean(dphi[late] ** 2)))
    strobe_swing = float(np.max(iq_signal[late]) - np.min(iq_signal[late]))
    async_vis = float(np.abs(np.mean(np.exp(1j * dphi[late]))))

    s = fdtd_res["summary"]
    return {
        "dphi": dphi,
        "iq_signal": iq_signal,
        "dphi_rms_late": dphi_rms_late,
        "strobe_swing": strobe_swing,
        "async_vis": async_vis,
        "b_axis_max": s["B0_max"],
        "b_ap20_rms_late": s["B_ap20_rms_late"],
        "b_ap40_rms_late": s["B_ap40_rms_late"],
        "ab_lorentz_axis": dphi_rms_late / max(s["B0_max"], 1e-16),
        "ab_lorentz_ap20": dphi_rms_late / max(s["B_ap20_rms_late"], 1e-16),
        "ab_lorentz_ap40": dphi_rms_late / max(s["B_ap40_rms_late"], 1e-16),
    }


def simulate_josephson_quadrupole_readout(
    t_grid: np.ndarray,
    phi_axis: np.ndarray,
    alpha_j: float = DEFAULT_ALPHA_J,
    beta_v: float = 25.0,
    a_rate: float = 1.0,
) -> dict[str, Any]:
    """Integrate opposing two-level superconducting junctions driven by Phi_A(t) = alpha_j * phi_axis(t)."""
    t_min, t_max = float(t_grid[0]), float(t_grid[-1])
    t_dense = np.linspace(t_min, t_max, 2500)
    phi_a_coarse = alpha_j * phi_axis
    dphi_a_coarse = np.gradient(phi_a_coarse, t_grid)

    pa0 = float(phi_a_coarse[0])
    y0 = np.array([0.495, 0.505, +pa0, 0.495, 0.505, -pa0], dtype=np.float64)

    def rhs(t_val: float, y: np.ndarray) -> np.ndarray:
        dpa = float(np.interp(t_val, t_grid, dphi_a_coarse))
        out = np.empty(6, dtype=np.float64)
        for idx, sgn in ((0, +1.0), (3, -1.0)):
            r1 = max(float(y[idx]), 1e-12)
            r2 = max(float(y[idx + 1]), 1e-12)
            ph = float(y[idx + 2])
            sq = math.sqrt(r1 * r2)
            dr = a_rate * sq * math.sin(ph)
            out[idx] = dr
            out[idx + 1] = -dr
            out[idx + 2] = -a_rate * ((r2 - r1) / (2.0 * sq)) * math.cos(ph) + a_rate * beta_v + sgn * dpa
        return out

    sol = solve_ivp(rhs, (t_min, t_max), y0, t_eval=t_dense, method="DOP853", rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(f"Josephson quadrupole ODE failed: {sol.message}")

    r1_R, r2_R, ph_R, r1_L, r2_L, ph_L = sol.y
    mass_err = max(float(np.max(np.abs(r1_R + r2_R - 1.0))), float(np.max(np.abs(r1_L + r2_L - 1.0))))
    j_quad = (
        2.0 * np.sqrt(np.maximum(r1_R * r2_R, 0.0)) * np.sin(ph_R)
        + 2.0 * np.sqrt(np.maximum(r1_L * r2_L, 0.0)) * np.sin(ph_L)
    )
    phi_a_dense = np.interp(t_dense, t_grid, phi_a_coarse)
    env_ode = np.abs(hilbert(j_quad))
    env_analytic = 2.0 * np.abs(np.cos(phi_a_dense))

    i0, i1 = int(0.10 * t_dense.size), int(0.90 * t_dense.size)
    e_num, e_th = env_ode[i0:i1], env_analytic[i0:i1]
    corr_r = float(np.corrcoef(e_num, e_th)[0, 1]) if (np.std(e_num) > 1e-12 and np.std(e_th) > 1e-12) else 1.0
    return {
        "t_dense": t_dense, "env_ode": env_ode, "env_analytic": env_analytic,
        "mass_err": mass_err, "corr_r": corr_r,
        "mod_depth_env": float((np.max(e_num) - np.min(e_num)) / 2.0),
    }


# =============================================================================
# 6. Multi-Level Grid-Resolution Convergence Audit (O(dx^2) Richardson)
# =============================================================================


def richardson_2nd_order(q_coarse: float, q_fine: float, h_coarse: float, h_fine: float) -> float:
    """Exact 2-level O(dx^2) Richardson continuum extrapolation for arbitrary refinement ratio."""
    r2 = (h_coarse / h_fine) ** 2
    return float((r2 * q_fine - q_coarse) / (r2 - 1.0))


def run_grid_convergence_audit(
    headline_case: ToroidalCase,
    conv_grids: tuple[int, ...],
    t_end: float,
    g_ab: float,
    alpha_j: float,
    cached_runs: dict[int, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run headline T00_dbr_m35 across multiple grid resolutions at fixed T and S = 0.40."""
    levels: list[dict[str, Any]] = []
    cached = cached_runs or {}
    for n_c in sorted(set(conv_grids)):
        grid_c = hf.YeeGridConfig(n_cells=n_c, domain_size=ans.DOMAIN_SIZE, courant=ans.COURANT, chirality=1)
        n_steps_c = int(round(t_end / grid_c.dt))
        geom_c = build_hole_probe_geometry(grid_c)
        quad_err = verify_disk_aperture_quadrature(grid_c, geom_c)
        if n_c in cached:
            fdtd_r, itf_r, jq_r = cached[n_c]
        else:
            cfg_ref = _make_slab_cfg("conv_ref", 0.0, headline_case.omega_knot, ans.GAMMA_RATIO)
            a_c, k_c = calibrate_toroidal_flux_core(grid_c, r0=R0_TOR, k_target=K_EFF_TOR_TARGET)
            init_c = build_toroidal_flux_yee_init(
                grid_c, cfg_ref, R0_TOR, a_c, k_c, dbr=headline_case.dbr, omega_knot=headline_case.omega_knot
            )
            fdtd_r = run_fdtd_case(headline_case, grid_c, geom_c, init_c, n_steps_c)
            itf_r = evaluate_interferometer_readout(fdtd_r, g_ab=g_ab)
            jq_r = simulate_josephson_quadrupole_readout(fdtd_r["t"], fdtd_r["phi_axis"], alpha_j=alpha_j)

        levels.append({
            "n_cells": n_c, "dx": grid_c.dx, "n_steps": n_steps_c,
            "swing_iq": itf_r["strobe_swing"],
            "jq_mod": jq_r["mod_depth_env"],
            "eq24_r": jq_r["corr_r"],
            "ab_lorentz_ap20": itf_r["ab_lorentz_ap20"],
            "ab_lorentz_ap40": itf_r["ab_lorentz_ap40"],
            "b0_max": fdtd_r["summary"]["B0_max"],
            "max_divB": fdtd_r["summary"]["max_divB"],
            "max_stokes_err": fdtd_r["summary"]["max_stokes_err"],
            "max_poynting_err": fdtd_r["summary"]["max_poynting_err"],
            "mass_err": jq_r["mass_err"],
            "quad_err": quad_err,
        })

    rich: dict[str, float] = {}
    if len(levels) >= 2:
        c_lv, f_lv = levels[-2], levels[-1]
        for key in ("swing_iq", "jq_mod", "ab_lorentz_ap20", "ab_lorentz_ap40"):
            rich[key] = richardson_2nd_order(c_lv[key], f_lv[key], c_lv["dx"], f_lv["dx"])
    return {"levels": levels, "richardson": rich}


# =============================================================================
# 7. Publication-Grade 6-Panel Figure & CLI Entry Point
# =============================================================================


def plot_transducer_figure(
    fdtd_results: list[dict[str, Any]],
    interf_map: dict[str, dict[str, Any]],
    jq_map: dict[str, dict[str, Any]],
    conv: dict[str, Any],
    geom: HoleProbeGeometry,
    g_ab: float,
    alpha_j: float,
    all_ok: bool,
    out_path: Path,
) -> Path:
    """Render 6-panel publication figure to figures/toroidal_ab_transducer.png."""
    fig = plt.figure(figsize=(17.2, 10.6), dpi=160)
    gs = GridSpec(2, 3, figure=fig, hspace=0.34, wspace=0.28)
    ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    ax4, ax5, ax6 = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])

    for r in fdtd_results:
        c: ToroidalCase = r["case"]
        t = r["t"]
        itf = interf_map[c.key]
        jq = jq_map[c.key]
        ax1.plot(t, r["phi_axis"], color=c.color, ls=c.ls, lw=1.8, label=c.short_label)
        ax2.semilogy(t, np.maximum(r["ell_hole"] * c.omega_knot, 1e-3), color=c.color, ls=c.ls, lw=1.8, label=c.short_label)
        ax3.plot(t, itf["iq_signal"], color=c.color, ls=c.ls, lw=1.6, label=f"{c.short_label} ({itf['strobe_swing']:.2f})")
        if c.key in ("T00_stat", "T00_lin_m35", "T00_dbr_m35"):
            ax4.plot(jq["t_dense"], jq["env_ode"], color=c.color, ls=c.ls, lw=1.8, label=f"{c.short_label} ($r={jq['corr_r']:.4f}$)")
            ax4.plot(jq["t_dense"], jq["env_analytic"], color=c.color, ls=":", lw=1.0, alpha=0.7)

    # Panel (e): Finite-beam-aperture AB/Lorentz SNR audit (T00_dbr_m35 vs N12_dbr_m24)
    ap_labels = ["Exact Axis\n($R = 0$)", "Finite Beam\n($R \\leq 0.2\\,L_0$)", "Wide Beam\n($R \\leq 0.4\\,L_0$)"]
    x_ap = np.arange(3)
    w = 0.34
    t00_snr = [interf_map["T00_dbr_m35"][k] for k in ("ab_lorentz_axis", "ab_lorentz_ap20", "ab_lorentz_ap40")]
    n12_snr = [interf_map["N12_dbr_m24"][k] for k in ("ab_lorentz_axis", "ab_lorentz_ap20", "ab_lorentz_ap40")]
    ax5.bar(x_ap - 0.5 * w, t00_snr, width=w, color="#d97706", edgecolor="#78350f", label="T00_dbr_m35")
    ax5.bar(x_ap + 0.5 * w, n12_snr, width=w, color="#059669", edgecolor="#064e3b", label="N12_dbr_m24")
    ax5.set_yscale("log")
    for i in range(3):
        ax5.text(x_ap[i] - 0.5 * w, t00_snr[i] * 1.35, f"{t00_snr[i]:.1e}", ha="center", va="bottom", fontsize=7.0)
        ax5.text(x_ap[i] + 0.5 * w, n12_snr[i] * 1.35, f"{n12_snr[i]:.1e}", ha="center", va="bottom", fontsize=7.0)

    # Panel (f): Grid-resolution convergence vs (dx/L_0)^2
    levels = conv["levels"]
    rich = conv["richardson"]
    dx2 = np.array([lv["dx"] ** 2 for lv in levels])
    sw_c = np.array([lv["swing_iq"] for lv in levels])
    jq_c = np.array([lv["jq_mod"] for lv in levels])
    ap20_c = np.array([lv["ab_lorentz_ap20"] for lv in levels])

    ax6_r = ax6.twinx()
    l1, = ax6.plot(dx2, sw_c, color="#2563eb", marker="o", lw=1.9, label="AB Swing $\\Delta I_Q$")
    l2, = ax6.plot(dx2, jq_c, color="#d97706", marker="s", ls="--", lw=1.8, label="Josephson Mod.")
    l3, = ax6_r.plot(dx2, ap20_c, color="#059669", marker="^", ls="-.", lw=1.8, label="AB/Lorentz ($R\\leq 0.2$)")
    if rich:
        ax6.scatter([0.0], [rich["swing_iq"]], color="#2563eb", marker="*", s=110, edgecolor="black", zorder=6)
        ax6.scatter([0.0], [rich["jq_mod"]], color="#d97706", marker="*", s=110, edgecolor="black", zorder=6)
        ax6_r.scatter([0.0], [rich["ab_lorentz_ap20"]], color="#059669", marker="*", s=110, edgecolor="black", zorder=6)

    ax1.axhline(0.0, color="black", lw=0.7, alpha=0.5)
    ax1.set_title(rf"(a) Central-Hole $z$-Axis Integral $\Phi_{{\mathrm{{axis}}}}(t)$ ($|z|\leq {geom.z_vac:.1f}\,L_0$)", fontsize=9.8)
    ax1.set_xlabel(r"Time $t$ [$L_0/c$]"); ax1.set_ylabel(r"$\Phi_{\mathrm{axis}}(t)$")
    ax1.grid(True, alpha=0.26); ax1.legend(loc="upper left", fontsize=7.0)

    ax2.axhline(1.0, color="#111111", ls=":", lw=1.3, label="Free radiation ($=1$)")
    ax2.set_title(r"(b) Central-Hole Curl-Free AB Excess $k_{\mathrm{vac}}\|\mathbf{A}_{\mathrm{hole}}\|/\|\mathbf{B}_{\mathrm{hole}}\|$", fontsize=9.8)
    ax2.set_xlabel(r"Time $t$ [$L_0/c$]"); ax2.set_ylabel(r"$k_{\mathrm{vac}} \ell_{\mathrm{AB,hole}}(t)$")
    ax2.grid(True, which="both", alpha=0.24); ax2.legend(loc="upper right", fontsize=7.0)

    ax3.set_title(rf"(c) Dynamic AB Fringe Readout $I_Q(t)$ ($g_{{\mathrm{{AB}}}}={g_ab:.0f}$)", fontsize=9.8)
    ax3.set_xlabel(r"Time $t$ [$L_0/c$]"); ax3.set_ylabel(r"$I_Q(t) = \frac{1}{2}[1 + \sin\Delta\varphi_{\mathrm{AB}}]$")
    ax3.set_ylim(-0.05, 1.12); ax3.grid(True, alpha=0.26); ax3.legend(loc="upper right", fontsize=6.8)

    ax4.set_title(rf"(d) Track 2 Josephson Quadrupole vs. Eq. (24) ($\alpha_J={alpha_j:.0f}$)", fontsize=9.8)
    ax4.set_xlabel(r"Time $t$ [$L_0/c$]"); ax4.set_ylabel("Supercurrent Envelope")
    ax4.set_ylim(0.0, 2.25); ax4.grid(True, alpha=0.26); ax4.legend(loc="lower right", fontsize=7.0)

    ax5.set_xticks(x_ap); ax5.set_xticklabels(ap_labels, fontsize=8.0)
    ax5.set_ylabel("AB / Lorentz SNR (log scale)")
    ax5.set_title("(e) Finite-Beam-Aperture Audit ($R=0, 0.2, 0.4\\,L_0$)", fontsize=9.8)
    ax5.set_ylim(1.0, max(t00_snr) * 25.0)
    ax5.grid(True, which="both", axis="y", alpha=0.25); ax5.legend(loc="upper right", fontsize=7.4)

    ap20_ymax = max(list(ap20_c) + ([rich["ab_lorentz_ap20"]] if rich else [1.0]))
    ax6.set_xlabel(r"Squared Grid Spacing $(\Delta x / L_0)^2$")
    ax6.set_ylabel("Quantum Contrast ($\\Delta I_Q$, JQ Mod.)", color="#1e3a8a")
    ax6_r.set_ylabel("AB / Lorentz ($R\\leq 0.2\\,L_0$)", color="#065f46")
    ax6.set_title("(f) Continuum Grid Convergence (`T00_dbr_m35`, $\\star$ Rich.)", fontsize=9.8)
    ax6.set_xlim(-0.004, max(dx2) * 1.15)
    ax6.set_ylim(0.50, 1.08)
    ax6_r.set_ylim(0.0, ap20_ymax * 1.30)
    ax6.grid(True, alpha=0.26)
    ax6.legend(handles=[l1, l2, l3], loc="lower right", fontsize=6.8)

    status = "ALL CHECKS PASSED" if all_ok else "CHECK FAILED"
    fig.suptitle(
        f"Entry #13 (v1.5.0): Driven Toroidal Flux Anapole Quantum AB Transducer & Josephson Readout  |  {status}",
        fontsize=11.4, fontweight="bold", y=0.985,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Entry #13: Driven toroidal flux anapole quantum AB transducer.")
    parser.add_argument("--n-cells", type=int, default=64, help="Primary cubic Yee grid size (default: 64).")
    parser.add_argument("--t-end", type=float, default=DEFAULT_T_END, help="Physical duration T [L_0/c] (default: 20.0).")
    parser.add_argument("--g-ab", type=float, default=DEFAULT_G_AB, help="Dimensionless AB coupling (default: 10.0).")
    parser.add_argument("--alpha-j", type=float, default=DEFAULT_ALPHA_J, help="Josephson quadrupole coupling (default: 11.0).")
    parser.add_argument("--conv-grids", type=int, nargs="+", default=[64, 96], help="Grid sizes for convergence audit.")
    parser.add_argument("--skip-convergence", action="store_true", help="Skip multi-level grid convergence audit.")
    parser.add_argument("--no-parallel", action="store_true", help="Run 5-case FDTD sweep sequentially.")
    parser.add_argument("--fig-path", type=str, default="figures/toroidal_ab_transducer.png", help="Output PNG path.")
    args = parser.parse_args()

    print("[1/5] Running 7 SymPy symbolic proofs (toroidal flux, B=O(R), Yee Stokes/Faraday, AB & Josephson)...")
    sym_checks = verify_symbolic_toroidal_ab_transducer()
    for k, ok in sym_checks.items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {k}")

    grid_cfg = hf.YeeGridConfig(n_cells=args.n_cells, domain_size=ans.DOMAIN_SIZE, courant=ans.COURANT, chirality=1)
    n_steps = int(round(args.t_end / grid_cfg.dt))
    geom = build_hole_probe_geometry(grid_cfg)
    quad_err_base = verify_disk_aperture_quadrature(grid_cfg, geom)
    print(f"    [PASS] continuum_disk_quadrature_linear_B_exactness (err={quad_err_base:.2e})")

    cfg_tor_ref = _make_slab_cfg("tor_ref", 0.0, OMEGA_TOR_REF, ans.GAMMA_RATIO)
    a_tor, k_tor = calibrate_toroidal_flux_core(grid_cfg, r0=R0_TOR, k_target=K_EFF_TOR_TARGET)
    init_tor = build_toroidal_flux_yee_init(grid_cfg, cfg_tor_ref, R0_TOR, a_tor, k_tor, dbr=None, omega_knot=OMEGA_TOR_REF)
    init_tor_dbr = build_toroidal_flux_yee_init(grid_cfg, cfg_tor_ref, R0_TOR, a_tor, k_tor, dbr=DBR_TOR_G050, omega_knot=OMEGA_TOR_REF)

    cfg_n12_ref = _make_slab_cfg("n12_ref", 0.0, ans.OMEGA_KNOT_REF, ans.GAMMA_RATIO)
    a_n12, k_n12 = avr.calibrate_anapole_core_width(grid_cfg, ans.ANAPOLE_CFG)
    init_n12_dbr = arb.build_radial_bragg_anapole_init(
        grid_cfg, ans.ANAPOLE_CFG, cfg_n12_ref, ans.DBR_D55_G065, a_core=a_n12, k_eff_core=k_n12
    )

    cases = [
        ToroidalCase("T00_stat", "T00 Flux Static (m=0.00)", "T00_stat", "#64748b", ":", "toroidal_flux", OMEGA_TOR_REF, 0.00, ans.NonlinearModelConfig("linear"), None),
        ToroidalCase("T00_lin_m35", "T00 Flux Linear PTC (m=0.35)", "T00_lin_m35", "#dc2626", "--", "toroidal_flux", OMEGA_TOR_REF, 0.35, ans.NonlinearModelConfig("linear"), None),
        ToroidalCase("T00_modA_m35", "T00 Flux Model A (m=0.35)", "T00_modA_m35", "#2563eb", "-", "toroidal_flux", OMEGA_TOR_REF, 0.35, ans.NonlinearModelConfig("pump_depletion"), None),
        ToroidalCase("T00_dbr_m35", "T00 Flux + DBR + ModA (m=0.35)", "T00_dbr_m35", "#d97706", "-.", "toroidal_flux", OMEGA_TOR_REF, 0.35, ans.NonlinearModelConfig("pump_depletion"), DBR_TOR_G050),
        ToroidalCase("N12_dbr_m24", "N12_R200 + DBR + ModA (m=0.24)", "N12_dbr_m24", "#059669", "-", "n12_anapole", ans.OMEGA_KNOT_REF, 0.24, ans.NonlinearModelConfig("pump_depletion"), ans.DBR_D55_G065),
    ]
    init_map = {
        "T00_stat": init_tor, "T00_lin_m35": init_tor, "T00_modA_m35": init_tor,
        "T00_dbr_m35": init_tor_dbr, "N12_dbr_m24": init_n12_dbr,
    }

    print(f"[2/5] Running {len(cases)} 3D Yee-ADE cases ({args.n_cells}^3 x {n_steps} steps, T={args.t_end:.1f} L_0/c)...")
    workers = 1 if args.no_parallel else max(1, min(5, os.cpu_count() or 4))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            fdtd_results = list(ex.map(lambda c: run_fdtd_case(c, grid_cfg, geom, init_map[c.key], n_steps), cases))
    else:
        fdtd_results = [run_fdtd_case(c, grid_cfg, geom, init_map[c.key], n_steps) for c in cases]

    print("[3/5] Evaluating quantum AB interferometer, finite-beam-aperture SNR & Josephson quadrupole ODEs...")
    interf_map = {r["case"].key: evaluate_interferometer_readout(r, g_ab=args.g_ab) for r in fdtd_results}
    jq_map = {r["case"].key: simulate_josephson_quadrupole_readout(r["t"], r["phi_axis"], alpha_j=args.alpha_j) for r in fdtd_results}

    headline_case = cases[3]  # T00_dbr_m35
    headline_fdtd = fdtd_results[3]
    conv_grids = (args.n_cells,) if args.skip_convergence else tuple(args.conv_grids)
    print(f"[4/5] Running grid-resolution convergence audit on {headline_case.key} across {conv_grids}...")
    conv = run_grid_convergence_audit(
        headline_case, conv_grids, args.t_end, args.g_ab, args.alpha_j,
        cached_runs={args.n_cells: (headline_fdtd, interf_map[headline_case.key], jq_map[headline_case.key])},
    )

    # Print unified tables & conservation audit
    print("\n" + "=" * 138)
    print(
        f"{'Case':<13} | {'U(T)/U0':>7} {'Ax/AB':>6} {'kv*ell':>7} | {'SwingIQ':>7} {'JQ_Mod':>7} {'Eq24_r':>7} | "
        f"{'AB/L(R=0)':>10} {'AB/L(.2)':>9} {'AB/L(.4)':>9} | {'Stokes':>8} {'Poynt':>8} {'MassErr':>8}"
    )
    print("-" * 138)
    all_ok = all(sym_checks.values()) and (quad_err_base < 1e-14)
    for r in fdtd_results:
        c, s = r["case"], r["summary"]
        itf, jq = interf_map[c.key], jq_map[c.key]
        ok_c = (
            s["max_stokes_err"] < 1e-12 and s["max_faraday_err"] < 1e-12
            and s["max_poynting_err"] < 1e-12 and s["max_divB"] < 1e-12
            and jq["mass_err"] < 1e-11
            and (c.kind != "toroidal_flux" or s["B0_max"] < 1e-13)
        )
        all_ok = all_ok and ok_c
        print(
            f"{c.key:<13} | {s['U_gain']:7.3f} {100*s['axis_holonomy_frac']:5.1f}% {s['ell_hole_kvac_late']:6.2f}x | "
            f"{itf['strobe_swing']:7.4f} {jq['mod_depth_env']:7.4f} {jq['corr_r']:7.4f} | "
            f"{itf['ab_lorentz_axis']:10.2e} {itf['ab_lorentz_ap20']:9.2e} {itf['ab_lorentz_ap40']:9.2e} | "
            f"{s['max_stokes_err']:8.1e} {s['max_poynting_err']:8.1e} {jq['mass_err']:8.1e}"
        )

    print("\n[Grid-Resolution Continuum Audit: T00_dbr_m35]")
    print(f"{'Grid':<12} {'dx/L0':>7} {'Steps':>6} | {'SwingIQ':>8} {'JQ_Mod':>8} {'AB/L(.2)':>10} {'AB/L(.4)':>10} | {'|B(0)|max':>10} {'max|divB|':>10}")
    print("-" * 96)
    for lv in conv["levels"]:
        all_ok = (
            all_ok
            and (lv["max_divB"] < 1e-12)
            and (lv["max_stokes_err"] < 1e-12)
            and (lv["b0_max"] < 1e-13)
            and (lv["quad_err"] < 1e-14)
        )
        print(
            f"{lv['n_cells']}^3{'':<8} {lv['dx']:7.4f} {lv['n_steps']:6d} | "
            f"{lv['swing_iq']:8.4f} {lv['jq_mod']:8.4f} {lv['ab_lorentz_ap20']:10.2e} {lv['ab_lorentz_ap40']:10.2e} | "
            f"{lv['b0_max']:10.2e} {lv['max_divB']:10.2e}"
        )
    if conv["richardson"]:
        rc = conv["richardson"]
        print(
            f"{'Rich O(dx^2)':<12} {'0.0000':>7} {'inf':>6} | "
            f"{rc['swing_iq']:8.4f} {rc['jq_mod']:8.4f} {rc['ab_lorentz_ap20']:10.2e} {rc['ab_lorentz_ap40']:10.2e} |"
        )
    print("=" * 138)
    print(f"OVERALL VERIFICATION & CONSERVATION STATUS: {'ALL CHECKS PASSED' if all_ok else 'VERIFICATION FAILED'}")

    fig_target = Path(args.fig_path)
    if not fig_target.is_absolute():
        fig_target = REPO_ROOT / fig_target
    print(f"[5/5] Saving 6-panel publication figure to {args.fig_path} ...")
    plot_transducer_figure(fdtd_results, interf_map, jq_map, conv, geom, args.g_ab, args.alpha_j, all_ok, fig_target)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
