"""Causal Dispersive Drude-Lorentz Photonic Time Crystal for a 3D (2, 3) Torus Knot.

Tests whether a 3D (2, 3) Bateman-Ranada electromagnetic trefoil torus knot survives
parametric k-gap amplification inside a causal, dispersive, and damped Drude-Lorentz
photonic time crystal (PTC) slab — replacing the unphysical instantaneous eps(t)
approximation — and maps the exact breakdown threshold across modulation depth m and
material damping gamma / omega_0.

Reuses the exact (2, 3) torus-knot radiation-gauge potentials and fields, magnetic
helicity H_m = int(A . B dV) diagnostics, and 3D staggered Yee FDTD conventions from:
  - src/topology_ptc/hopfion_potentials.py
  - src/topology_ptc/hopfion_fdtd.py
  - src/topology_ptc/torus_knot_ptc.py

Units & Conventions
-------------------
- Natural Heaviside-Lorentz units: c = eps_0 = mu_0 = 1, knot length scale L_0 = 1,
  so H = B in the numerical FDTD kernels. Explicit eps_0 and mu_0 are retained in the
  SymPy symbolic proofs of susceptibility and energy balance.
- Radiation / temporal gauge: Phi = 0, dA/dt = -E, B = curl(A).
- Causal Auxiliary Differential Equation (ADE) Drude-Lorentz medium inside a smooth
  C^1 raised-cosine slab profile s(z) in [0, 1] (s = 1 in core, s = 0 near Mur ABC):
      dB/dt = -curl(E),    dD/dt = curl(B),    D = eps_inf(z) * E + P,
      d^2 P / dt^2 + gamma * dP / dt + omega_0^2 * P = omega_p^2(z, t) * E,
  where eps_inf(z) = 1 + s(z) * (eps_inf_slab - 1) and
      omega_p^2(z, t) = s(z) * omega_p0^2 * [1 + m * cos(Omega_mod * t)].
  Factoring P = s(z) * P_tilde and J_P = dP/dt = s(z) * J_tilde eliminates any 0/0
  singularity at smooth slab edges when evaluating material energy density:
      u_EM  = 0.5 * (eps_inf(z) * |E|^2 + |B|^2),
      u_mat = s(z) * (|J_tilde|^2 + omega_0^2 * |P_tilde|^2) / (2 * omega_p^2(t)).
- Operating point tuned to the (2, 3) trefoil harmonic-mean wavenumber k_harm = p+q = 5:
  eps_inf_slab = 1.5, omega_0 = 3.5, omega_p0^2 = 15.0, Omega_mod = 2*omega_knot = 5.0
  (omega_knot = 2.5 => eps_DL(omega_knot) = 1.5 + 15/(12.25 - 6.25) = 4.000 exactly,
  k_peak = 5.00 L_0^-1, group velocity v_g = 0.303 c).
- Instantaneous baseline: identical smooth slab s(z), eps_slab(t) = eps_b * [1 + m *
  cos(Omega_mod * t)] with eps_b = 4.0, Omega_mod = 5.0.

Paper Provenance
----------------
- A. F. Ranada, Lett. Math. Phys. 18, 97 (1989); H. Kedia et al., Phys. Rev. Lett.
  111, 150404 (2013); M. Arrayas, D. Bouwmeester & J. L. Trueba, Phys. Rep. 667 (2017).
- K. S. Yee, IEEE Trans. Antennas Propag. 14(3), 302-307 (1966); G. Mur, IEEE Trans.
  Electromagn. Compat. EMC-23(4), 377-382 (1981).
- A. Taflove & S. C. Hagness, Computational Electrodynamics: FDTD (3rd ed., 2005), Ch. 9.
- E. Lustig et al., Optica 5, 1390 (2018); M. Lyubarov et al., Science 377, 425 (2022);
  D. M. Solis, R. Kastner & N. Engheta, Photonics Res. 9, 1842 (2021).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Any, Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp

try:
    from . import hopfion_fdtd as hf
    from . import hopfion_potentials as hp
    from . import torus_knot_ptc as tkp
except ImportError:
    import hopfion_fdtd as hf
    import hopfion_potentials as hp
    import torus_knot_ptc as tkp

DEFAULT_FIG_PATH = Path(__file__).resolve().parents[2] / "figures" / "torus_knot_causal_ptc.png"



# =============================================================================
# 1. Configuration Dataclasses & Smooth Spatial Slab Profile
# =============================================================================


@dataclass(frozen=True)
class CausalSlabConfig:
    """Configuration for a smooth-bounded causal Drude-Lorentz or instantaneous PTC slab."""

    name: str
    model: Literal["causal_dl", "instantaneous"]
    eps_inf: float = 1.5
    omega_0: float = 3.5
    omega_p0_sq: float = 15.0
    eps_eff: float = 4.0
    omega_mod: float = 5.0
    mod_depth: float = 0.0
    gamma_ratio: float = 0.0
    slab_half_width: float = 2.6
    taper_width: float = 0.6

    @property
    def gamma(self) -> float:
        return self.gamma_ratio * self.omega_0

    @property
    def omega_knot(self) -> float:
        return 0.5 * self.omega_mod

    @property
    def chi_eff(self) -> float:
        return self.omega_p0_sq / (self.omega_0**2 - self.omega_knot**2)

    @property
    def period(self) -> float:
        return 2.0 * np.pi / self.omega_mod

    def wp_sq_t(self, t: float) -> float:
        """Temporal plasma-frequency squared omega_p^2(t) = omega_p0^2*(1 + m*cos(Omega*t))."""
        return float(self.omega_p0_sq * (1.0 + self.mod_depth * np.cos(self.omega_mod * t)))

    def eps_inst_t(self, t: float) -> float:
        """Instantaneous slab permittivity eps(t) = eps_eff*(1 + m*cos(Omega*t))."""
        return float(self.eps_eff * (1.0 + self.mod_depth * np.cos(self.omega_mod * t)))


def smooth_slab_profile(z: np.ndarray, half_width: float, taper_width: float) -> np.ndarray:
    """Return C^1 raised-cosine slab indicator s(z) in [0, 1] with compact support."""
    az = np.abs(np.asarray(z, dtype=np.float64))
    z_in = half_width - 0.5 * taper_width
    z_out = half_width + 0.5 * taper_width
    s = np.zeros_like(az)
    s[az <= z_in] = 1.0
    mid = (az > z_in) & (az < z_out)
    if np.any(mid):
        xi = (az[mid] - z_in) / max(taper_width, 1e-12)
        s[mid] = 0.5 * (1.0 + np.cos(np.pi * xi))
    return s


def compute_dl_cfl_ratio(cfg: CausalSlabConfig, grid_cfg: hf.YeeGridConfig) -> float:
    """Compute exact 3D Yee-ADE worst-case CFL stability ratio Lambda_+ * dt^2 / 4 (< 1)."""
    h, dt = grid_cfg.dx, grid_cfg.dt
    k2_max = 12.0 / (h**2)
    vac_ratio = 3.0 * ((dt / h) ** 2)
    if cfg.model == "instantaneous":
        eps_min = min(1.0, cfg.eps_eff * (1.0 - abs(cfg.mod_depth)))
        return float(max(vac_ratio, 3.0 * ((dt / h) ** 2) / eps_min))
    wp2_max = cfg.omega_p0_sq * (1.0 + abs(cfg.mod_depth))
    b = cfg.eps_inf * (cfg.omega_0**2) + wp2_max + k2_max
    disc = b**2 - 4.0 * cfg.eps_inf * (cfg.omega_0**2) * k2_max
    lam_plus = (b + float(np.sqrt(disc))) / (2.0 * cfg.eps_inf)
    return float(max(vac_ratio, lam_plus * (dt**2) / 4.0))


# =============================================================================
# 2. Mandatory SymPy Symbolic Verification Suite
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


def _verify_symbolic_continuum_dl() -> dict[str, bool]:
    """Verify Drude-Lorentz susceptibility, pole causality & time-varying energy balance."""
    omega, omega_0, omega_p, gamma, eps_0, mu_0, eps_inf = sp.symbols(
        "omega omega_0 omega_p gamma eps_0 mu_0 eps_inf", positive=True
    )
    t_s = sp.symbols("t", real=True)
    E0, P0 = sp.symbols("E0 P0")
    E_h, P_h = E0 * sp.exp(-sp.I * omega * t_s), P0 * sp.exp(-sp.I * omega * t_s)
    ade_h = sp.simplify(
        (sp.diff(P_h, t_s, 2) + gamma * sp.diff(P_h, t_s) + omega_0**2 * P_h - eps_0 * omega_p**2 * E_h)
        * sp.exp(sp.I * omega * t_s)
    )
    chi_derived = sp.simplify(sp.solve(sp.Eq(ade_h, 0), P0)[0] / (eps_0 * E0))
    chi_target = omega_p**2 / (omega_0**2 - omega**2 - sp.I * gamma * omega)
    chi_ok = (sp.simplify(chi_derived - chi_target) == 0)

    g_u, w_u, delta_u, beta_o = sp.symbols("g_u w_u delta_u beta_o", positive=True)
    p_under = [-sp.I * g_u / 2 + delta_u, -sp.I * g_u / 2 - delta_u]
    p_over = [-sp.I * (g_u / 2 + beta_o), -sp.I * (g_u / 2 - beta_o)]
    poles_ok = (
        all(
            sp.simplify((w_u**2 - p**2 - sp.I * g_u * p).subs(delta_u**2, w_u**2 - g_u**2 / 4)) == 0
            and sp.simplify(sp.im(p) + g_u / 2) == 0
            for p in p_under
        )
        and all(
            sp.simplify((w_u**2 - p**2 - sp.I * g_u * p).subs(beta_o**2, g_u**2 / 4 - w_u**2)) == 0
            for p in p_over
        )
    )

    x, y, z = sp.symbols("x y z", real=True)
    coords = (x, y, z)
    wp2_t = sp.Function("wp2")(t_s)
    Ex, Ey, Ez = [sp.Function(n)(x, y, z, t_s) for n in ("Ex", "Ey", "Ez")]
    Hx, Hy, Hz = [sp.Function(n)(x, y, z, t_s) for n in ("Hx", "Hy", "Hz")]
    Px, Py, Pz = [sp.Function(n)(x, y, z, t_s) for n in ("Px", "Py", "Pz")]
    E_v, H_v, P_v = sp.Matrix([Ex, Ey, Ez]), sp.Matrix([Hx, Hy, Hz]), sp.Matrix([Px, Py, Pz])
    Pdot_v = sp.diff(P_v, t_s)
    cE, cH = _sym_curl(E_v, coords), _sym_curl(H_v, coords)

    subs_dyn = {
        sp.diff(Hx, t_s): -cE[0] / mu_0, sp.diff(Hy, t_s): -cE[1] / mu_0, sp.diff(Hz, t_s): -cE[2] / mu_0,
        sp.diff(Ex, t_s): (cH[0] - Pdot_v[0]) / (eps_0 * eps_inf),
        sp.diff(Ey, t_s): (cH[1] - Pdot_v[1]) / (eps_0 * eps_inf),
        sp.diff(Ez, t_s): (cH[2] - Pdot_v[2]) / (eps_0 * eps_inf),
        sp.diff(Px, t_s, 2): eps_0 * wp2_t * Ex - gamma * Pdot_v[0] - omega_0**2 * Px,
        sp.diff(Py, t_s, 2): eps_0 * wp2_t * Ey - gamma * Pdot_v[1] - omega_0**2 * Py,
        sp.diff(Pz, t_s, 2): eps_0 * wp2_t * Ez - gamma * Pdot_v[2] - omega_0**2 * Pz,
    }
    u_em = sp.Rational(1, 2) * (eps_0 * eps_inf * E_v.dot(E_v) + mu_0 * H_v.dot(H_v))
    u_mat = (Pdot_v.dot(Pdot_v) + omega_0**2 * P_v.dot(P_v)) / (2 * eps_0 * wp2_t)
    lhs = sp.diff(u_em + u_mat, t_s).subs(subs_dyn) + _sym_div(E_v.cross(H_v), coords)
    rhs = (
        -gamma * Pdot_v.dot(Pdot_v) / (eps_0 * wp2_t)
        - sp.diff(wp2_t, t_s) * (Pdot_v.dot(Pdot_v) + omega_0**2 * P_v.dot(P_v)) / (2 * eps_0 * wp2_t**2)
    )
    energy_bal_ok = (sp.simplify(lhs - rhs) == 0)

    s_z, einf_z = sp.Function("s")(z), sp.Function("einf")(z)
    subs_in = {
        **subs_dyn,
        sp.diff(Ex, t_s): (cH[0] - s_z * Pdot_v[0]) / (eps_0 * einf_z),
        sp.diff(Ey, t_s): (cH[1] - s_z * Pdot_v[1]) / (eps_0 * einf_z),
        sp.diff(Ez, t_s): (cH[2] - s_z * Pdot_v[2]) / (eps_0 * einf_z),
    }
    u_em_in = sp.Rational(1, 2) * (eps_0 * einf_z * E_v.dot(E_v) + mu_0 * H_v.dot(H_v))
    u_mat_in = s_z * (Pdot_v.dot(Pdot_v) + omega_0**2 * P_v.dot(P_v)) / (2 * eps_0 * wp2_t)
    inhom_ok = (
        sp.simplify(sp.diff(u_em_in + u_mat_in, t_s).subs(subs_in) + _sym_div(E_v.cross(H_v), coords) - s_z * rhs) == 0
    )
    return {
        "drude_lorentz_chi_and_pole_causality": chi_ok and poles_ok,
        "time_varying_poynting_medium_energy_balance": energy_bal_ok,
        "inhomogeneous_factored_slab_energy_balance": inhom_ok,
    }


def _verify_symbolic_discrete_yee_ade() -> dict[str, bool]:
    """Verify discrete Yee-ADE symplectic energy conservation, CFL polynomial & div/gauge."""
    dt, k_d, s_loc, einf_loc, w0_d, wp2_d = sp.symbols(
        "dt k_d s_loc einf_loc w0_d wp2_d", positive=True
    )
    En, B_m, Pn, J_m = sp.symbols("En B_m Pn J_m", real=True)
    B_p = B_m - dt * k_d * En
    J_p = J_m + dt * (wp2_d * En - w0_d**2 * Pn)
    P_np1 = Pn + dt * J_p
    E_np1 = En + (dt / einf_loc) * (k_d * B_p - s_loc * J_p)
    B_p2 = B_p - dt * k_d * E_np1
    J_p2 = J_p + dt * (wp2_d * E_np1 - w0_d**2 * P_np1)

    U_n = (
        sp.Rational(1, 2) * (einf_loc * En**2 + B_m * B_p)
        + s_loc * (J_m * J_p + w0_d**2 * Pn**2) / (2 * wp2_d)
    )
    U_np1 = (
        sp.Rational(1, 2) * (einf_loc * E_np1**2 + B_p * B_p2)
        + s_loc * (J_p * J_p2 + w0_d**2 * P_np1**2) / (2 * wp2_d)
    )
    symplectic_ok = (sp.simplify(U_np1 - U_n) == 0)

    Lam, k2_s, eps_inf, omega_0, omega_p = sp.symbols("Lam k2_s eps_inf omega_0 omega_p", positive=True)
    disp_poly = sp.expand(-sp.fraction(sp.together(Lam * (eps_inf + omega_p**2 / (omega_0**2 - Lam)) - k2_s))[0])
    target_poly = sp.expand(eps_inf * Lam**2 - (eps_inf * omega_0**2 + omega_p**2 + k2_s) * Lam + omega_0**2 * k2_s)
    disc_res = sp.simplify(
        (eps_inf * omega_0**2 + omega_p**2 + k2_s) ** 2 - 4 * eps_inf * omega_0**2 * k2_s
        - ((eps_inf * omega_0**2 - k2_s) ** 2 + omega_p**2 * (omega_p**2 + 2 * eps_inf * omega_0**2 + 2 * k2_s))
    )
    cfl_ok = (sp.simplify(disp_poly - target_poly) == 0) and (disc_res == 0)

    h_s = sp.symbols("h_s", positive=True)
    Ex00, Ex10, Ex01, Ex11 = sp.symbols("Ex00 Ex10 Ex01 Ex11")
    Ey00, Ey10, Ey01, Ey11 = sp.symbols("Ey00 Ey10 Ey01 Ey11")
    Ez00, Ez10, Ez01, Ez11 = sp.symbols("Ez00 Ez10 Ez01 Ez11")
    cBx0, cBx1 = ((Ez01 - Ez00) - (Ey01 - Ey00)) / h_s, ((Ez11 - Ez10) - (Ey11 - Ey10)) / h_s
    cBy0, cBy1 = ((Ex01 - Ex00) - (Ez10 - Ez00)) / h_s, ((Ex11 - Ex10) - (Ez11 - Ez01)) / h_s
    cBz0, cBz1 = ((Ey10 - Ey00) - (Ex10 - Ex00)) / h_s, ((Ey11 - Ey01) - (Ex11 - Ex01)) / h_s
    Az00, Az01, Ay00_a, Ay01_a = sp.symbols("Az00 Az01 Ay00_a Ay01_a")
    Bx_prev = ((Az01 - Az00) - (Ay01_a - Ay00_a)) / h_s
    Bx_from_A = (((Az01 - dt * Ez01) - (Az00 - dt * Ez00)) - ((Ay01_a - dt * Ey01) - (Ay00_a - dt * Ey00))) / h_s
    yee_ok = (
        sp.simplify(((cBx1 - cBx0) + (cBy1 - cBy0) + (cBz1 - cBz0)) / h_s) == 0
        and sp.simplify((Bx_prev - dt * cBx0) - Bx_from_A) == 0
    )
    return {
        "discrete_yee_ade_symplectic_energy_conservation": symplectic_ok,
        "discrete_dl_yee_dispersion_and_cfl_polynomial": cfl_ok,
        "discrete_yee_div_curl_and_radiation_gauge": yee_ok,
    }


def verify_symbolic_causal_ptc() -> dict[str, bool]:
    """Run all mandatory SymPy proofs for the causal Drude-Lorentz Yee-ADE system."""
    checks = {**_verify_symbolic_continuum_dl(), **_verify_symbolic_discrete_yee_ade()}
    for name, ok in checks.items():
        if not ok:
            raise AssertionError(f"Symbolic causal PTC check failed: {name}")
    return checks


# =============================================================================
# 3. Exact 4x4 Causal Drude-Lorentz Floquet Analyzer & Breakdown Threshold Map
# =============================================================================


def compute_causal_floquet_growth(
    k_vals: np.ndarray,
    eps_inf: float,
    omega_0: float,
    omega_p0_sq: float,
    omega_mod: float,
    mod_depth: float,
    gamma: float,
) -> tuple[np.ndarray, float]:
    """Compute exact 4x4 Floquet growth/decay rate Gamma(k) for modulated Drude-Lorentz."""
    period = 2.0 * np.pi / omega_mod
    gammas = np.zeros_like(k_vals, dtype=np.float64)
    max_det_err = 0.0
    expected_det = float(np.exp(-gamma * period))

    for idx, k_val in enumerate(k_vals):
        kv = float(k_val)

        def rhs(t_val: float, y: np.ndarray) -> list[float]:
            b, e, p_pol, j_pol = y
            wp2 = omega_p0_sq * (1.0 + mod_depth * np.cos(omega_mod * t_val))
            return [
                -kv * e,
                (kv * b - j_pol) / eps_inf,
                j_pol,
                -gamma * j_pol - (omega_0**2) * p_pol + wp2 * e,
            ]

        M = np.zeros((4, 4), dtype=np.float64)
        for col in range(4):
            y0 = np.zeros(4, dtype=np.float64)
            y0[col] = 1.0
            sol = solve_ivp(rhs, (0.0, period), y0, rtol=1e-9, atol=1e-11)
            M[:, col] = sol.y[:, -1]
        det_val = float(np.linalg.det(M))
        max_det_err = max(max_det_err, abs(det_val - expected_det) / max(expected_det, 1e-12))
        rho = float(np.max(np.abs(np.linalg.eigvals(M))))
        gammas[idx] = np.log(max(rho, 1e-30)) / period

    return gammas, max_det_err


def compute_floquet_threshold_map(
    base_cfg: CausalSlabConfig,
    m_grid: np.ndarray,
    g_ratio_grid: np.ndarray,
    k_probe: np.ndarray | None = None,
) -> dict[str, Any]:
    """Map bulk causal Floquet peak growth rate Gamma_max(m, gamma/w0) and threshold curve."""
    ks = np.linspace(4.5, 5.5, 9) if k_probe is None else k_probe
    gamma_map = np.zeros((g_ratio_grid.size, m_grid.size), dtype=np.float64)
    max_det_err = 0.0

    for ig, gr in enumerate(g_ratio_grid):
        gamma = float(gr) * base_cfg.omega_0
        for im, mv in enumerate(m_grid):
            g_k, det_err = compute_causal_floquet_growth(
                ks, base_cfg.eps_inf, base_cfg.omega_0, base_cfg.omega_p0_sq,
                base_cfg.omega_mod, float(mv), gamma,
            )
            gamma_map[ig, im] = float(np.max(g_k))
            max_det_err = max(max_det_err, det_err)

    m_crit = np.full(g_ratio_grid.size, np.nan, dtype=np.float64)
    for ig in range(g_ratio_grid.size):
        row = gamma_map[ig]
        if row[0] >= 0.0:
            m_crit[ig] = 0.0
            continue
        pos = np.where(row > 0.0)[0]
        if pos.size > 0:
            j = int(pos[0])
            if j > 0:
                y0, y1 = row[j - 1], row[j]
                m_crit[ig] = m_grid[j - 1] + (0.0 - y0) * (m_grid[j] - m_grid[j - 1]) / (y1 - y0)

    return {
        "m_grid": m_grid,
        "g_ratio_grid": g_ratio_grid,
        "gamma_map": gamma_map,
        "m_crit": m_crit,
        "max_det_err": max_det_err,
    }


# =============================================================================
# 4. (2, 3) Core Phase-Winding Integrity & 3D Yee-ADE FDTD Physics Kernels
# =============================================================================


def _interp_2d_bilinear(
    field_xy: np.ndarray,
    xs_q: np.ndarray,
    ys_q: np.ndarray,
    c0: float,
    inv_dx: float,
) -> np.ndarray:
    """Vectorized bilinear interpolation on an (N, N) z=0 midplane grid."""
    fx = (xs_q - c0) * inv_dx
    fy = (ys_q - c0) * inv_dx
    ix = np.clip(np.floor(fx).astype(int), 0, field_xy.shape[0] - 2)
    iy = np.clip(np.floor(fy).astype(int), 0, field_xy.shape[1] - 2)
    tx, ty = fx - ix, fy - iy
    return (
        field_xy[ix, iy] * (1.0 - tx) * (1.0 - ty)
        + field_xy[ix + 1, iy] * tx * (1.0 - ty)
        + field_xy[ix, iy + 1] * (1.0 - tx) * ty
        + field_xy[ix + 1, iy + 1] * tx * ty
    )


def compute_core_phase_winding_integrity(
    Ez: np.ndarray,
    Bz_prev: np.ndarray,
    Bz_next: np.ndarray,
    centers: np.ndarray,
    n_eff: float = 2.0,
    q_wind: int = 3,
    n_phi: int = 96,
) -> tuple[float, float]:
    """Compute energy-weighted azimuthal m=+q chiral purity W_{2,3} and winding number nu_phi."""
    n = centers.size
    k_lo, k_hi = n // 2 - 1, n // 2
    Ez_c_mid = 0.125 * (
        Ez[:-1, :-1, k_lo] + Ez[1:, :-1, k_lo] + Ez[:-1, 1:, k_lo] + Ez[1:, 1:, k_lo]
        + Ez[:-1, :-1, k_hi] + Ez[1:, :-1, k_hi] + Ez[:-1, 1:, k_hi] + Ez[1:, 1:, k_hi]
    )
    Bz_n = 0.5 * (Bz_prev + Bz_next)
    Bz_c_mid = 0.25 * (
        Bz_n[:, :, k_lo] + Bz_n[:, :, k_lo + 1] + Bz_n[:, :, k_hi] + Bz_n[:, :, k_hi + 1]
    )

    c0 = float(centers[0])
    inv_dx = 1.0 / float(centers[1] - centers[0])
    rhos = np.linspace(0.45, 2.05, 17)
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    RR, PP = np.meshgrid(rhos, phis, indexing="ij")
    XX, YY = RR * np.cos(PP), RR * np.sin(PP)

    Ez_ring = _interp_2d_bilinear(Ez_c_mid, XX, YY, c0, inv_dx)
    Bz_ring = _interp_2d_bilinear(Bz_c_mid, XX, YY, c0, inv_dx)
    Fz_ring = n_eff * Ez_ring + 1.0j * Bz_ring

    c_fft = np.fft.fft(Fz_ring, axis=1)
    p_tot = np.sum(np.abs(c_fft) ** 2, axis=1)
    p_q = np.abs(c_fft[:, q_wind]) ** 2
    w_purity = float(np.sum(rhos * p_q) / max(float(np.sum(rhos * p_tot)), 1e-30))

    i_peak = int(np.argmax(p_tot))
    fz_p = Fz_ring[i_peak]
    dphi = np.angle(fz_p * np.conj(np.roll(fz_p, 1)))
    nu_phi = float(np.sum(dphi) / (2.0 * np.pi))
    return w_purity, nu_phi


def build_base_trefoil_init(
    grid_cfg: hf.YeeGridConfig,
    eps_eff: float = 4.0,
    p: int = 2,
    q: int = 3,
) -> dict[str, np.ndarray]:
    """Precompute exact (2, 3) torus-knot Yee initial fields (A^{-1/2}, B^{-1/2}, E^0, E^{-1})."""
    h, dt = grid_cfg.dx, grid_cfg.dt
    v0 = 1.0 / float(np.sqrt(eps_eff))

    Ax, Ay, Az = tkp._eval_torus_knot_on_edges(grid_cfg, -0.5 * v0 * dt, "A", p, q)
    Bx, By, Bz = hf.yee_curl_e(Ax, Ay, Az, h)
    Ex0, Ey0, Ez0 = tkp._eval_torus_knot_on_edges(grid_cfg, 0.0, "E", p, q)
    Ex_m1, Ey_m1, Ez_m1 = tkp._eval_torus_knot_on_edges(grid_cfg, -v0 * dt, "E", p, q)

    return {
        "Ax": Ax, "Ay": Ay, "Az": Az,
        "Bx": Bx, "By": By, "Bz": Bz,
        "Ex": v0 * Ex0, "Ey": v0 * Ey0, "Ez": v0 * Ez0,
        "Ex_nm1": v0 * Ex_m1, "Ey_nm1": v0 * Ey_m1, "Ez_nm1": v0 * Ez_m1,
    }


def _zero_pec_tangential(
    Fx: np.ndarray, Fy: np.ndarray, Fz: np.ndarray,
) -> None:
    """Zero tangential edge components on all 6 outer box faces (exact PEC boundary)."""
    Fx[:, 0, :] = 0.0; Fx[:, -1, :] = 0.0; Fx[:, :, 0] = 0.0; Fx[:, :, -1] = 0.0
    Fy[0, :, :] = 0.0; Fy[-1, :, :] = 0.0; Fy[:, :, 0] = 0.0; Fy[:, :, -1] = 0.0
    Fz[0, :, :] = 0.0; Fz[-1, :, :] = 0.0; Fz[:, 0, :] = 0.0; Fz[:, -1, :] = 0.0


def _build_smooth_slab_edge_profiles(
    grid_cfg: hf.YeeGridConfig,
    cfg: CausalSlabConfig,
    lateral_taper: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build smooth C^1 slab profile s(x, y, z) in [0, 1] on Yee (Ex, Ey, Ez) edges."""
    nodes, centers = hf._yee_coordinates(grid_cfg)
    sz_n = smooth_slab_profile(nodes, cfg.slab_half_width, cfg.taper_width)
    sz_c = smooth_slab_profile(centers, cfg.slab_half_width, cfg.taper_width)
    if lateral_taper:
        hw_xy = grid_cfg.half_domain - 1.0
        tw_xy = 0.8
        sxy_n = smooth_slab_profile(nodes, hw_xy, tw_xy)
        sxy_c = smooth_slab_profile(centers, hw_xy, tw_xy)
    else:
        sxy_n = np.ones_like(nodes)
        sxy_c = np.ones_like(centers)

    sx = sxy_c[:, None, None] * sxy_n[None, :, None] * sz_n[None, None, :]
    sy = sxy_n[:, None, None] * sxy_c[None, :, None] * sz_n[None, None, :]
    sz = sxy_n[:, None, None] * sxy_n[None, :, None] * sz_c[None, None, :]
    return sx, sy, sz


def _vdot_edge_weighted(
    a: np.ndarray,
    b: np.ndarray,
    w: np.ndarray,
    tmp: np.ndarray,
    axis_cell: int,
) -> float:
    """Exact trapezoidal weighted inner product <w * a, b> on Yee edges using scratch tmp."""
    np.multiply(w, a, out=tmp)
    return hf._vdot_edge_trapz(tmp, b, axis_cell)


def _step_causal_ade_interior(
    Ex: np.ndarray, Ey: np.ndarray, Ez: np.ndarray,
    Dx: np.ndarray, Dy: np.ndarray, Dz: np.ndarray,
    Px: np.ndarray, Py: np.ndarray, Pz: np.ndarray,
    Jx: np.ndarray, Jy: np.ndarray, Jz: np.ndarray,
    Bx: np.ndarray, By: np.ndarray, Bz: np.ndarray,
    sx: np.ndarray, sy: np.ndarray, sz: np.ndarray,
    inv_einf_x: np.ndarray, inv_einf_y: np.ndarray, inv_einf_z: np.ndarray,
    ex1: np.ndarray, ex2: np.ndarray, ey1: np.ndarray, ey2: np.ndarray, ez1: np.ndarray, ez2: np.ndarray,
    wp2_n: float, w0_sq: float, c1_j: float, c2_j: float, dt: float, c_dt_h: float, dV: float,
) -> float:
    """Advance interior (J_tilde, P_tilde, D, E) one step; return exact symplectic U_mat^n."""
    # Compute U_mat^n = (dV / (2*wp2_n)) * (<s*J_old, J_new> + w0^2 * <s*P_old, P_old>)
    # on interior edges (tangential boundary edges have s == 0 or E_tan == 0).
    def _upd_comp(E, D, P, J, s_arr, inv_ei, sl, buf1, buf2, curl_rhs):
        E_in, P_in, J_in, s_in = E[sl], P[sl], J[sl], s_arr[sl]
        # buf1 = J_new
        np.multiply(E_in, wp2_n, out=buf1)
        np.multiply(P_in, w0_sq, out=buf2)
        buf1 -= buf2
        buf1 *= c2_j
        np.multiply(J_in, c1_j, out=buf2)
        buf1 += buf2
        # Symplectic kinetic + potential material energy contribution
        np.multiply(s_in, J_in, out=buf2)
        u_kin = float(np.vdot(buf2, buf1))
        np.multiply(s_in, P_in, out=buf2)
        u_pot = w0_sq * float(np.vdot(buf2, P_in))
        # Commit J_new, P_np1, D_np1, E_np1
        J_in[...] = buf1
        buf1 *= dt
        P_in += buf1
        D[sl] += curl_rhs
        np.multiply(s_in, P_in, out=buf2)
        np.subtract(D[sl], buf2, out=buf1)
        np.multiply(buf1, inv_ei[sl], out=E_in)
        return u_kin + u_pot

    # Compute (dt/h) * curl_h(B) in-place into curl buffers before overwriting
    cEx = ((Bz[:, 1:, 1:-1] - Bz[:, :-1, 1:-1]) - (By[:, 1:-1, 1:] - By[:, 1:-1, :-1])) * c_dt_h
    cEy = ((Bx[1:-1, :, 1:] - Bx[1:-1, :, :-1]) - (Bz[1:, :, 1:-1] - Bz[:-1, :, 1:-1])) * c_dt_h
    cEz = ((By[1:, 1:-1, :] - By[:-1, 1:-1, :]) - (Bx[1:-1, 1:, :] - Bx[1:-1, :-1, :])) * c_dt_h

    u_m_sum = _upd_comp(Ex, Dx, Px, Jx, sx, inv_einf_x, (slice(None), slice(1, -1), slice(1, -1)), ex1, ex2, cEx)
    u_m_sum += _upd_comp(Ey, Dy, Py, Jy, sy, inv_einf_y, (slice(1, -1), slice(None), slice(1, -1)), ey1, ey2, cEy)
    u_m_sum += _upd_comp(Ez, Dz, Pz, Jz, sz, inv_einf_z, (slice(1, -1), slice(1, -1), slice(None)), ez1, ez2, cEz)
    return 0.5 * dV * u_m_sum / max(wp2_n, 1e-30)


def _step_instantaneous_interior(
    Ex: np.ndarray, Ey: np.ndarray, Ez: np.ndarray,
    Dx: np.ndarray, Dy: np.ndarray, Dz: np.ndarray,
    Bx: np.ndarray, By: np.ndarray, Bz: np.ndarray,
    sx: np.ndarray, sy: np.ndarray, sz: np.ndarray,
    ex1: np.ndarray, ex2: np.ndarray, ey1: np.ndarray, ey2: np.ndarray, ez1: np.ndarray, ez2: np.ndarray,
    eps_np1: float, c_dt_h: float,
) -> None:
    """Advance interior (D, E) one step for the instantaneous smooth-slab eps(r, t) baseline."""
    np.subtract(Bz[:, 1:, 1:-1], Bz[:, :-1, 1:-1], out=ex1)
    np.subtract(By[:, 1:-1, 1:], By[:, 1:-1, :-1], out=ex2); ex1 -= ex2; ex1 *= c_dt_h
    Dx[:, 1:-1, 1:-1] += ex1
    np.subtract(Bx[1:-1, :, 1:], Bx[1:-1, :, :-1], out=ey1)
    np.subtract(Bz[1:, :, 1:-1], Bz[:-1, :, 1:-1], out=ey2); ey1 -= ey2; ey1 *= c_dt_h
    Dy[1:-1, :, 1:-1] += ey1
    np.subtract(By[1:, 1:-1, :], By[:-1, 1:-1, :], out=ez1)
    np.subtract(Bx[1:-1, 1:, :], Bx[1:-1, :-1, :], out=ez2); ez1 -= ez2; ez1 *= c_dt_h
    Dz[1:-1, 1:-1, :] += ez1

    dm = eps_np1 - 1.0
    Ex[:, 1:-1, 1:-1] = Dx[:, 1:-1, 1:-1] / (1.0 + sx[:, 1:-1, 1:-1] * dm)
    Ey[1:-1, :, 1:-1] = Dy[1:-1, :, 1:-1] / (1.0 + sy[1:-1, :, 1:-1] * dm)
    Ez[1:-1, 1:-1, :] = Dz[1:-1, 1:-1, :] / (1.0 + sz[1:-1, 1:-1, :] * dm)


def _init_slab_fdtd_state(
    grid_cfg: hf.YeeGridConfig,
    cfg: CausalSlabConfig,
    base_init: dict[str, np.ndarray] | None,
    bc_mode: Literal["mur", "pec"],
) -> dict[str, Any]:
    """Prepare mutable Yee fields, smooth slab masks, and polariton-matched (P, J) state."""
    dt = grid_cfg.dt
    _, centers = hf._yee_coordinates(grid_cfg)
    sx, sy, sz = _build_smooth_slab_edge_profiles(grid_cfg, cfg, lateral_taper=(bc_mode == "mur"))
    st = build_base_trefoil_init(grid_cfg, eps_eff=cfg.eps_eff) if base_init is None else base_init

    Ax, Ay, Az = st["Ax"].copy(), st["Ay"].copy(), st["Az"].copy()
    Bx, By, Bz = st["Bx"].copy(), st["By"].copy(), st["Bz"].copy()
    Ex, Ey, Ez = st["Ex"].copy(), st["Ey"].copy(), st["Ez"].copy()
    Ex_nm1, Ey_nm1, Ez_nm1 = st["Ex_nm1"].copy(), st["Ey_nm1"].copy(), st["Ez_nm1"].copy()
    if bc_mode == "pec":
        _zero_pec_tangential(Ex, Ey, Ez)
        _zero_pec_tangential(Ex_nm1, Ey_nm1, Ez_nm1)

    state: dict[str, Any] = {
        "centers": centers, "sx": sx, "sy": sy, "sz": sz,
        "Ax": Ax, "Ay": Ay, "Az": Az, "Bx": Bx, "By": By, "Bz": Bz,
        "Ex": Ex, "Ey": Ey, "Ez": Ez,
        "mur_nm1": hf._extract_mur_slabs(Ex_nm1, Ey_nm1, Ez_nm1) if bc_mode == "mur" else None,
    }
    if cfg.model == "causal_dl":
        einf_x = 1.0 + sx * (cfg.eps_inf - 1.0)
        einf_y = 1.0 + sy * (cfg.eps_inf - 1.0)
        einf_z = 1.0 + sz * (cfg.eps_inf - 1.0)
        chi0 = cfg.chi_eff
        Px, Py, Pz = chi0 * Ex, chi0 * Ey, chi0 * Ez
        Jx = (chi0 / dt) * (Ex - Ex_nm1)
        Jy = (chi0 / dt) * (Ey - Ey_nm1)
        Jz = (chi0 / dt) * (Ez - Ez_nm1)
        if bc_mode == "pec":
            _zero_pec_tangential(Px, Py, Pz)
            _zero_pec_tangential(Jx, Jy, Jz)
        state.update({
            "einf_x": einf_x, "einf_y": einf_y, "einf_z": einf_z,
            "inv_einf_x": 1.0 / einf_x, "inv_einf_y": 1.0 / einf_y, "inv_einf_z": 1.0 / einf_z,
            "Px": Px, "Py": Py, "Pz": Pz, "Jx": Jx, "Jy": Jy, "Jz": Jz,
            "Dx": einf_x * Ex + sx * Px, "Dy": einf_y * Ey + sy * Py, "Dz": einf_z * Ez + sz * Pz,
        })
    else:
        dm0 = cfg.eps_inst_t(0.0) - 1.0
        state.update({
            "Dx": (1.0 + sx * dm0) * Ex, "Dy": (1.0 + sy * dm0) * Ey, "Dz": (1.0 + sz * dm0) * Ez,
        })
    return state


def _pack_fdtd_result(
    cfg: CausalSlabConfig,
    grid_cfg: hf.YeeGridConfig,
    times: np.ndarray,
    U_em_arr: np.ndarray,
    U_mat_arr: np.ndarray,
    U_tot_arr: np.ndarray,
    H_m_arr: np.ndarray,
    ratio_arr: np.ndarray,
    diag_t_l: list[float],
    w23_l: list[float],
    nu_l: list[float],
    divB_max_arr: np.ndarray,
    curlA_err_arr: np.ndarray,
    topo_init: dict[str, Any],
    topo_end: dict[str, Any],
) -> dict[str, Any]:
    """Assemble time-series and summary metrics dictionary for one FDTD simulation."""
    n_steps = times.size
    n_cyc = max(8, int(round(cfg.period / grid_cfg.dt)))
    late_sl = slice(max(0, n_steps - n_cyc), n_steps)
    curlA_rel = float(np.max(curlA_err_arr) / max(float(np.sqrt(np.max(U_em_arr))), 1.0))
    cfl = compute_dl_cfl_ratio(cfg, grid_cfg)
    return {
        "cfg": cfg, "grid": grid_cfg, "t": times, "n_cyc": n_cyc,
        "U_em": U_em_arr, "U_mat": U_mat_arr, "U_tot": U_tot_arr,
        "H_m": H_m_arr, "H_norm": ratio_arr,
        "diag_t": np.asarray(diag_t_l), "W_23": np.asarray(w23_l), "nu_phi": np.asarray(nu_l),
        "max_divB": float(np.max(divB_max_arr)), "max_curlA_rel": curlA_rel,
        "cfl_ratio": cfl, "topo_init": topo_init, "topo_end": topo_end,
        "summary": {
            "name": cfg.name, "model": cfg.model, "m": cfg.mod_depth, "gamma_ratio": cfg.gamma_ratio,
            "U_gain": float(U_em_arr[-1] / U_em_arr[0]),
            "U_tot_gain": float(U_tot_arr[-1] / max(U_tot_arr[0], 1e-30)),
            "Hm_gain": float(H_m_arr[-1] / H_m_arr[0]),
            "purity": float(ratio_arr[-1] / ratio_arr[0]),
            "purity_late": float(np.mean(ratio_arr[late_sl]) / ratio_arr[0]),
            "H_norm_0": float(ratio_arr[0]), "H_norm_T": float(ratio_arr[-1]),
            "W_23_0": float(w23_l[0]), "W_23_T": float(w23_l[-1]),
            "nu_0": float(nu_l[0]), "nu_T": float(nu_l[-1]),
            "closed_T": float(topo_end.get("closed_frac", np.nan)),
            "max_divB": float(np.max(divB_max_arr)), "max_curlA_rel": curlA_rel,
            "cfl_ratio": cfl,
        },
    }


def run_causal_slab_fdtd(
    grid_cfg: hf.YeeGridConfig,
    cfg: CausalSlabConfig,
    n_steps: int = 250,
    base_init: dict[str, np.ndarray] | None = None,
    bc_mode: Literal["mur", "pec"] = "mur",
    diag_stride: int = 10,
    compute_fission: bool = True,
) -> dict[str, Any]:
    """Evolve a 3D (2, 3) torus knot through a causal Drude-Lorentz or instantaneous PTC slab."""
    h, dt, dV, n = grid_cfg.dx, grid_cfg.dt, grid_cfg.dV, grid_cfg.n_cells
    inv_h, c_dt_h = 1.0 / h, dt / h
    st = _init_slab_fdtd_state(grid_cfg, cfg, base_init, bc_mode)
    centers, sx, sy, sz = st["centers"], st["sx"], st["sy"], st["sz"]
    Ax, Ay, Az = st["Ax"], st["Ay"], st["Az"]
    Bx, By, Bz = st["Bx"], st["By"], st["Bz"]
    Ex, Ey, Ez = st["Ex"], st["Ey"], st["Ez"]
    Dx, Dy, Dz = st["Dx"], st["Dy"], st["Dz"]
    mur_nm1 = st["mur_nm1"]

    if cfg.model == "causal_dl":
        g_half = 0.5 * cfg.gamma * dt
        c1_j, c2_j, w0_sq = (1.0 - g_half) / (1.0 + g_half), dt / (1.0 + g_half), cfg.omega_0**2

    buf_a, buf_b = np.empty((n, n, n)), np.empty((n, n, n))
    tmp_x, tmp_y, tmp_z = np.empty_like(Ex), np.empty_like(Ey), np.empty_like(Ez)
    fx1, fx2 = np.empty_like(Bx), np.empty_like(Bx)
    fy1, fy2 = np.empty_like(By), np.empty_like(By)
    fz1, fz2 = np.empty_like(Bz), np.empty_like(Bz)
    ex1, ex2 = np.empty((n, n - 1, n - 1)), np.empty((n, n - 1, n - 1))
    ey1, ey2 = np.empty((n - 1, n, n - 1)), np.empty((n - 1, n, n - 1))
    ez1, ez2 = np.empty((n - 1, n - 1, n)), np.empty((n - 1, n - 1, n))

    times = np.zeros(n_steps)
    U_em_arr, U_mat_arr, U_tot_arr = np.zeros(n_steps), np.zeros(n_steps), np.zeros(n_steps)
    H_m_arr, ratio_arr = np.zeros(n_steps), np.zeros(n_steps)
    divB_max_arr, curlA_err_arr = np.zeros(n_steps), np.zeros(n_steps)
    diag_t_l: list[float] = []
    w23_l: list[float] = []
    nu_l: list[float] = []
    topo_init: dict[str, Any] = {}
    topo_end: dict[str, Any] = {}

    H_m_prev = hf._fast_helicity_integral(Ax, Ay, Az, Bx, By, Bz, buf_a, buf_b, dV)
    n_eff = float(np.sqrt(cfg.eps_eff))

    for step in range(n_steps):
        t_n = step * dt
        times[step] = t_n
        do_diag = (step == 0) or (step == n_steps - 1) or (step % diag_stride == 0)

        if cfg.model == "causal_dl":
            u_e = 0.5 * dV * (
                _vdot_edge_weighted(Ex, Ex, st["einf_x"], tmp_x, 0)
                + _vdot_edge_weighted(Ey, Ey, st["einf_y"], tmp_y, 1)
                + _vdot_edge_weighted(Ez, Ez, st["einf_z"], tmp_z, 2)
            )
        else:
            u_e = 0.5 * dV * (
                hf._vdot_edge_trapz(Dx, Ex, 0) + hf._vdot_edge_trapz(Dy, Ey, 1) + hf._vdot_edge_trapz(Dz, Ez, 2)
            )

        np.multiply(Ex, dt, out=tmp_x); Ax -= tmp_x
        np.multiply(Ey, dt, out=tmp_y); Ay -= tmp_y
        np.multiply(Ez, dt, out=tmp_z); Az -= tmp_z

        Bz_prev = Bz.copy() if do_diag else None
        u_b = tkp._step_faraday_and_ub_inplace(Bx, By, Bz, Ex, Ey, Ez, fx1, fx2, fy1, fy2, fz1, fz2, c_dt_h, dV)
        u_em = u_e + u_b

        if do_diag:
            w23, nu_phi = compute_core_phase_winding_integrity(Ez, Bz_prev, Bz, centers, n_eff=n_eff, q_wind=3)
            diag_t_l.append(t_n); w23_l.append(w23); nu_l.append(nu_phi)

        if compute_fission and (step == 0 or step == n_steps - 1):
            H_m_half, hm_dens, Bx_c, By_c, Bz_c = hf.compute_cell_helicity_and_B(Ax, Ay, Az, Bx, By, Bz, dV)
            tm = tkp.compute_topological_fission_metrics(Bx_c, By_c, Bz_c, hm_dens, centers, 2, 3, grid_cfg.chirality)
            if step == 0:
                topo_init = tm
            else:
                topo_end = tm
        else:
            H_m_half = hf._fast_helicity_integral(Ax, Ay, Az, Bx, By, Bz, buf_a, buf_b, dV)

        H_m_sync = 0.5 * (H_m_prev + H_m_half)
        H_m_arr[step], ratio_arr[step], H_m_prev = H_m_sync, H_m_sync / max(u_em, 1e-30), H_m_half

        np.subtract(Bx[1:, :, :], Bx[:-1, :, :], out=buf_a)
        np.subtract(By[:, 1:, :], By[:, :-1, :], out=buf_b); buf_a += buf_b
        np.subtract(Bz[:, :, 1:], Bz[:, :, :-1], out=buf_b); buf_a += buf_b; buf_a *= inv_h
        divB_max_arr[step] = float(np.max(np.abs(buf_a)))

        if step == 0 or step == n_steps - 1 or (step % 25 == 0):
            cAx, cAy, cAz = hf.yee_curl_e(Ax, Ay, Az, h)
            curlA_err_arr[step] = max(
                float(np.max(np.abs(Bx - cAx))),
                float(np.max(np.abs(By - cAy))),
                float(np.max(np.abs(Bz - cAz))),
            )

        mur_n = hf._extract_mur_slabs(Ex, Ey, Ez) if bc_mode == "mur" else None
        if cfg.model == "causal_dl":
            u_mat = _step_causal_ade_interior(
                Ex, Ey, Ez, Dx, Dy, Dz, st["Px"], st["Py"], st["Pz"], st["Jx"], st["Jy"], st["Jz"],
                Bx, By, Bz, sx, sy, sz, st["inv_einf_x"], st["inv_einf_y"], st["inv_einf_z"],
                ex1, ex2, ey1, ey2, ez1, ez2, cfg.wp_sq_t(t_n), w0_sq, c1_j, c2_j, dt, c_dt_h, dV,
            )
        else:
            u_mat = 0.0
            _step_instantaneous_interior(
                Ex, Ey, Ez, Dx, Dy, Dz, Bx, By, Bz, sx, sy, sz,
                ex1, ex2, ey1, ey2, ez1, ez2, cfg.eps_inst_t((step + 1) * dt), c_dt_h,
            )

        U_em_arr[step], U_mat_arr[step], U_tot_arr[step] = u_em, u_mat, u_em + u_mat

        if bc_mode == "mur" and mur_n is not None and mur_nm1 is not None:
            hf._apply_mur_abc_slabs(Ex, Ey, Ez, mur_n, mur_nm1, c_dt_h)
            hf._sync_boundary_d(Dx, Dy, Dz, Ex, Ey, Ez, 1.0)
            mur_nm1 = mur_n

    return _pack_fdtd_result(
        cfg, grid_cfg, times, U_em_arr, U_mat_arr, U_tot_arr, H_m_arr, ratio_arr,
        diag_t_l, w23_l, nu_l, divB_max_arr, curlA_err_arr, topo_init, topo_end,
    )


# =============================================================================
# 5. Parameter Sweep, Lossless Static PEC Audit & Verification Suite
# =============================================================================


def run_lossless_static_energy_audit(n_cells: int = 24, n_steps: int = 80) -> dict[str, Any]:
    """Verify exact machine-precision energy conservation in lossless static (m=0, gamma=0) limit."""
    grid_audit = hf.YeeGridConfig(n_cells=n_cells, domain_size=9.6, courant=0.40, chirality=1)
    cfg_static = CausalSlabConfig(
        name="Lossless Static PEC Audit",
        model="causal_dl",
        mod_depth=0.0,
        gamma_ratio=0.0,
        slab_half_width=2.2,
        taper_width=0.6,
    )
    res = run_causal_slab_fdtd(
        grid_audit, cfg_static, n_steps=n_steps, bc_mode="pec", diag_stride=20, compute_fission=False
    )
    u_tot = res["U_tot"]
    rel_drift = float(np.max(np.abs(u_tot - u_tot[0])) / max(abs(u_tot[0]), 1e-30))
    return {
        "U_tot_0": float(u_tot[0]),
        "U_tot_end": float(u_tot[-1]),
        "max_rel_energy_err": rel_drift,
        "max_divB": res["max_divB"],
        "max_curlA_rel": res["max_curlA_rel"],
        "cfl_ratio": res["cfl_ratio"],
    }


def build_sweep_configs() -> list[tuple[str, CausalSlabConfig]]:
    """Construct the full instantaneous vs. causal dispersive/damped experimental matrix."""
    cfgs: list[tuple[str, CausalSlabConfig]] = []
    for mv in (0.15, 0.30, 0.45):
        cfgs.append((
            f"inst_m{int(round(100 * mv)):02d}",
            CausalSlabConfig(name=f"Inst eps(t) m={mv:.2f}", model="instantaneous", mod_depth=mv, gamma_ratio=0.0),
        ))
    cfgs.append((
        "ctrl_m00_g02",
        CausalSlabConfig(name="Causal ctrl m=0.00 g=0.02", model="causal_dl", mod_depth=0.0, gamma_ratio=0.02),
    ))
    for gr in (0.00, 0.02, 0.08):
        for mv in (0.15, 0.30, 0.45):
            tag = f"causal_m{int(round(100 * mv)):02d}_g{int(round(100 * gr)):02d}"
            cfgs.append((
                tag,
                CausalSlabConfig(
                    name=f"Causal m={mv:.2f} g={gr:.2f}",
                    model="causal_dl",
                    mod_depth=mv,
                    gamma_ratio=gr,
                ),
            ))
    return cfgs


def run_causal_ptc_sweep(
    n_cells: int = 64,
    n_steps: int = 250,
    courant: float = 0.40,
    parallel: bool = True,
) -> dict[str, Any]:
    """Execute the full 64^3 sweep, 4x4 Floquet breakdown map, and lossless static audit."""
    grid_cfg = hf.YeeGridConfig(n_cells=n_cells, domain_size=12.8, courant=courant, chirality=1)
    cfgs = build_sweep_configs()
    base_init = build_base_trefoil_init(grid_cfg, eps_eff=4.0, p=2, q=3)

    pec_audit = run_lossless_static_energy_audit(n_cells=24, n_steps=80)
    floquet_map = compute_floquet_threshold_map(
        CausalSlabConfig(name="ref", model="causal_dl"),
        m_grid=np.linspace(0.0, 0.50, 11),
        g_ratio_grid=np.linspace(0.0, 0.10, 11),
    )

    def _exec(item: tuple[str, CausalSlabConfig]) -> tuple[str, dict[str, Any]]:
        key, cfg = item
        return key, run_causal_slab_fdtd(
            grid_cfg, cfg, n_steps=n_steps, base_init=base_init, bc_mode="mur", diag_stride=10, compute_fission=True
        )

    if parallel:
        n_workers = min(6, len(cfgs), os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            pairs_out = list(ex.map(_exec, cfgs))
    else:
        pairs_out = [_exec(item) for item in cfgs]

    return {
        "grid": grid_cfg,
        "order": [k for k, _ in cfgs],
        "results": dict(pairs_out),
        "pec_audit": pec_audit,
        "floquet_map": floquet_map,
    }


def verify_conservation(
    sym_checks: dict[str, bool],
    exp: dict[str, Any],
) -> dict[str, Any]:
    """Assert all symbolic, machine-precision static energy, div_h(B), CFL & regime checks."""
    results = exp["results"]
    order = exp["order"]
    pec = exp["pec_audit"]
    fmap = exp["floquet_map"]

    max_divB = max([pec["max_divB"]] + [results[k]["max_divB"] for k in order])
    max_curlA = max([pec["max_curlA_rel"]] + [results[k]["max_curlA_rel"] for k in order])
    max_cfl = max([pec["cfl_ratio"]] + [results[k]["cfl_ratio"] for k in order])
    pec_err = pec["max_rel_energy_err"]

    s_inst45 = results["inst_m45"]["summary"]
    s_ctrl = results["ctrl_m00_g02"]["summary"]
    s_loss45 = results["causal_m45_g00"]["summary"]
    s_d02_45 = results["causal_m45_g02"]["summary"]
    s_d08_45 = results["causal_m45_g08"]["summary"]
    s_d08_15 = results["causal_m15_g08"]["summary"]

    dispersion_supp_ok = s_loss45["U_gain"] < s_inst45["U_gain"]
    damping_mono_ok = (s_loss45["U_gain"] > s_d02_45["U_gain"] > s_d08_45["U_gain"]) and (s_ctrl["U_gain"] < 1.0)
    breakdown_ok = (s_loss45["U_gain"] > 1.0) and (s_d08_15["U_gain"] < 1.0)
    winding_init_ok = abs(s_loss45["nu_0"] - 3.0) < 0.05 and s_loss45["W_23_0"] > 0.90

    checks: list[tuple[str, bool, str]] = [
        (f"SymPy symbolic identities ({len(sym_checks)}/{len(sym_checks)})", all(sym_checks.values()), "all residuals == 0"),
        ("Lossless static (m=0,g=0) PEC energy balance", pec_err < 1e-13, f"max |dU/U0|={pec_err:.3e}"),
        ("Discrete Yee |div_h(B)| < 1e-12 across all runs", max_divB < 1e-12, f"max={max_divB:.3e}"),
        ("Radiation-gauge |B - curl_h(A)|_rel < 1e-12", max_curlA < 1e-12, f"max rel={max_curlA:.3e}"),
        ("CFL stability Lambda_+*dt^2/4 < 1 across sweep", max_cfl < 1.0, f"max ratio={max_cfl:.4f}"),
        ("4x4 Floquet Liouville det(M)=exp(-gamma*T)", fmap["max_det_err"] < 1e-5, f"max err={fmap['max_det_err']:.2e}"),
        ("Initial (2,3) core phase winding nu=+3 & W_23>0.9", winding_init_ok, f"nu0={s_loss45['nu_0']:+.3f}, W0={s_loss45['W_23_0']:.4f}"),
        ("Causal dispersion suppresses gain vs inst eps(t)", dispersion_supp_ok, f"causal={s_loss45['U_gain']:.2f}x < inst={s_inst45['U_gain']:.2f}x"),
        ("Monotonic damping attenuation at m=0.45 & ctrl<1", damping_mono_ok, f"g=0:{s_loss45['U_gain']:.2f}x > .02:{s_d02_45['U_gain']:.2f}x > .08:{s_d08_45['U_gain']:.2f}x"),
        ("Parametric gain vs damped breakdown observed", breakdown_ok, f"m=.45,g=0:{s_loss45['U_gain']:.2f}x vs m=.15,g=.08:{s_d08_15['U_gain']:.2f}x"),
    ]
    return {
        "all_passed": all(ok for _, ok, _ in checks),
        "checks": checks,
        "max_divB": max_divB,
        "max_curlA": max_curlA,
        "max_cfl": max_cfl,
        "pec_err": pec_err,
    }


# =============================================================================
# 6. Multi-Panel Diagnostic Figure & CLI Entry Point
# =============================================================================


def _curve_styles() -> list[tuple[str, str, str, float, str]]:
    """Consistent curve styling across panels (a), (b), and (c)."""
    return [
        ("inst_m45", "#111111", "--", 2.1, r"Inst. $\varepsilon(t)$, $m=0.45$"),
        ("causal_m45_g00", "#d62728", "-", 2.3, r"Causal $m=0.45, \gamma/\omega_0=0.00$"),
        ("causal_m30_g00", "#ff7f0e", "-", 1.9, r"Causal $m=0.30, \gamma/\omega_0=0.00$"),
        ("causal_m15_g00", "#2ca02c", "-", 1.7, r"Causal $m=0.15, \gamma/\omega_0=0.00$"),
        ("causal_m45_g02", "#9467bd", "-.", 2.0, r"Causal $m=0.45, \gamma/\omega_0=0.02$"),
        ("causal_m45_g08", "#1f77b4", "-.", 2.0, r"Causal $m=0.45, \gamma/\omega_0=0.08$"),
        ("causal_m15_g08", "#17becf", ":", 1.8, r"Causal $m=0.15, \gamma/\omega_0=0.08$"),
        ("ctrl_m00_g02", "#7f7f7f", ":", 1.8, r"Control $m=0.00, \gamma/\omega_0=0.02$"),
    ]


def _plot_energy_and_helicity_row(
    fig: plt.Figure,
    gs: GridSpec,
    results: dict[str, dict[str, Any]],
    styles: list[tuple[str, str, str, float, str]],
) -> None:
    """Render panels (a) EM energy gain and (b) magnetic helicity retention."""
    ax_a = fig.add_subplot(gs[0, 0])
    for key, col, ls, lw, lbl in styles:
        r = results[key]
        ax_a.semilogy(r["t"], np.maximum(r["U_em"] / r["U_em"][0], 1e-5), color=col, ls=ls, lw=lw, label=lbl)
    ax_a.axhline(1.0, color="#555555", lw=0.9, ls=":")
    ax_a.set_xlabel(r"Time $t$ ($L_0 / c$)", fontsize=10.0)
    ax_a.set_ylabel(r"EM Energy Gain $U_{\mathrm{EM}}(t) / U_{\mathrm{EM}}(0)$", fontsize=9.8)
    ax_a.set_title(r"(a) Parametric Energy Amplification: Instantaneous vs. Causal ADE", fontsize=11.0)
    ax_a.grid(True, which="both", alpha=0.25)
    ax_a.legend(loc="upper left", fontsize=7.6, ncol=2, framealpha=0.92)

    ax_b = fig.add_subplot(gs[0, 1])
    for key, col, ls, lw, lbl in styles:
        r = results[key]
        hm_norm = r["H_m"] / r["H_m"][0]
        ax_b.semilogy(r["t"], np.maximum(hm_norm, 1e-5), color=col, ls=ls, lw=lw, label=lbl)
    ax_b.axhline(1.0, color="#555555", lw=0.9, ls=":")
    ax_b.set_xlabel(r"Time $t$ ($L_0 / c$)", fontsize=10.0)
    ax_b.set_ylabel(r"Magnetic Helicity $H_m(t) / H_m(0)$", fontsize=9.8)
    ax_b.set_title(r"(b) Magnetic Helicity Amplification vs. Dissipative Decay", fontsize=11.0)
    ax_b.grid(True, which="both", alpha=0.25)
    ax_b.legend(loc="upper left", fontsize=7.6, ncol=2, framealpha=0.92)


def plot_causal_ptc_diagnostics(
    exp: dict[str, Any],
    verif: dict[str, Any],
    output_path: Path,
) -> Path:
    """Save 4-panel diagnostic figure comparing instantaneous vs. causal Drude-Lorentz regimes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results, fmap, grid = exp["results"], exp["floquet_map"], exp["grid"]
    styles = _curve_styles()

    fig = plt.figure(figsize=(15.6, 10.6), dpi=200)
    gs = GridSpec(2, 2, figure=fig, hspace=0.31, wspace=0.25, left=0.06, right=0.92, top=0.91, bottom=0.07)
    _plot_energy_and_helicity_row(fig, gs, results, styles)

    ax_c = fig.add_subplot(gs[1, 0])
    for key, col, ls, lw, lbl in styles:
        r = results[key]
        h_rel = r["H_norm"] / r["H_norm"][0]
        w = r["n_cyc"]
        h_sm = np.convolve(h_rel, np.ones(w) / w, mode="valid")
        t_sm = r["t"][w // 2 : w // 2 + h_sm.size]
        ax_c.plot(t_sm, h_sm, color=col, ls=ls, lw=lw, label=lbl)
        ax_c.plot(r["t"], h_rel, color=col, lw=0.5, alpha=0.14)
    ax_c.axhline(1.0, color="#555555", lw=0.9, ls=":")
    ax_c.set_ylim(0.05, 2.55)
    ax_c.set_xlabel(r"Time $t$ ($L_0 / c$)", fontsize=10.0)
    ax_c.set_ylabel(r"Topological Purity $\mathcal{H}(t) / \mathcal{H}(0)$", fontsize=9.8)
    ax_c.set_title(r"(c) Normalized Helicity Retention $\mathcal{H}=H_m/U_{\mathrm{EM}}$ & Core Winding", fontsize=11.0)
    ax_c.grid(True, alpha=0.25)
    ax_c.legend(loc="lower left", fontsize=7.1, ncol=2, framealpha=0.92)

    ins_c = ax_c.inset_axes([0.55, 0.60, 0.42, 0.36])
    for key, col, ls, lw, _ in styles[:6]:
        r = results[key]
        ins_c.plot(r["diag_t"], r["W_23"], color=col, ls=ls, lw=1.4)
    ins_c.set_ylim(-0.02, 1.05)
    ins_c.set_xlabel(r"$t$", fontsize=7.2, labelpad=1); ins_c.set_ylabel(r"$W_{2,3}(t)$", fontsize=7.2)
    ins_c.set_title(r"$(2,3)$ Core $m_\phi=+3$ Integrity", fontsize=7.5)
    ins_c.grid(True, alpha=0.25); ins_c.tick_params(labelsize=6.7)

    badge = (
        f"$\\max|\\nabla_h\\cdot\\mathbf{{B}}| = {verif['max_divB']:.1e}$\n"
        f"Static PEC $|\\Delta U/U_0| = {verif['pec_err']:.1e}$"
    )
    ax_c.text(
        0.98, 0.04, badge, transform=ax_c.transAxes, va="bottom", ha="right", fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#f7f9fc", "edgecolor": "#99aabb", "alpha": 0.92},
    )

    ax_d = fig.add_subplot(gs[1, 1])
    MG, GG = np.meshgrid(fmap["m_grid"], fmap["g_ratio_grid"])
    vmax = float(np.max(np.abs(fmap["gamma_map"])))
    im = ax_d.contourf(MG, GG, fmap["gamma_map"], levels=21, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    cb = fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.03)
    cb.set_label(r"Bulk Causal Floquet $\Gamma_{\max}(m, \gamma)$", fontsize=8.8)

    valid_mc = np.isfinite(fmap["m_crit"])
    ax_d.plot(
        fmap["m_crit"][valid_mc], fmap["g_ratio_grid"][valid_mc],
        color="#111111", lw=2.2, ls="--", label=r"Bulk Floquet $\Gamma_{\max}=0$ threshold",
    )

    for key in exp["order"]:
        s = results[key]["summary"]
        if s["model"] != "causal_dl":
            continue
        surv = s["U_gain"] >= 1.0
        marker = "o" if surv else "X"
        mcol = "#006d2c" if surv else "#a50f15"
        ax_d.scatter([s["m"]], [s["gamma_ratio"]], s=95, marker=marker, color=mcol, edgecolor="white", lw=1.1, zorder=5)
        y_off = -15 if (abs(s["m"] - 0.15) < 1e-6 and abs(s["gamma_ratio"] - 0.08) < 1e-6) else 8
        ax_d.annotate(
            f"{s['U_gain']:.2f}x", (s["m"], s["gamma_ratio"]),
            textcoords="offset points", xytext=(0, y_off), ha="center", fontsize=7.6, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "alpha": 0.82, "edgecolor": "none"},
        )

    ax_d.scatter([], [], s=80, marker="o", color="#006d2c", edgecolor="white", label=r"3D FDTD Gain ($U_T/U_0 \geq 1$)")
    ax_d.scatter([], [], s=80, marker="X", color="#a50f15", edgecolor="white", label=r"3D FDTD Breakdown ($U_T/U_0 < 1$)")
    ax_d.set_xlim(-0.03, 0.50); ax_d.set_ylim(-0.008, 0.114)
    ax_d.set_xlabel(r"Plasma-Frequency Modulation Depth $m$", fontsize=10.0)
    ax_d.set_ylabel(r"Normalized Material Damping $\gamma / \omega_0$", fontsize=9.8)
    ax_d.set_title(r"(d) Causal PTC Breakdown Map ($64^3$ FDTD vs. $4\times4$ Floquet)", fontsize=11.0)
    ax_d.grid(True, alpha=0.25)
    ax_d.legend(loc="upper left", fontsize=7.4, framealpha=0.92)

    fig.suptitle(
        rf"3D $(2,3)$ Torus Knot in a Causal Dispersive Drude-Lorentz PTC Slab "
        rf"({grid.n_cells}$^3$ Yee-ADE FDTD, $\varepsilon_\infty=1.5, \omega_0=3.5, \omega_{{p0}}^2=15, \Omega=5.0$)",
        fontsize=12.4, fontweight="bold",
    )
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="3D (2, 3) torus knot inside a causal dispersive Drude-Lorentz PTC slab."
    )
    parser.add_argument("--grid", type=int, default=64, help="Cubic Yee grid size N (default: 64)")
    parser.add_argument("--steps", type=int, default=250, help="Number of FDTD time steps (default: 250)")
    parser.add_argument("--courant", type=float, default=0.40, help="Courant number dt/dx (default: 0.40)")
    parser.add_argument("--serial", action="store_true", help="Disable ThreadPoolExecutor parallelism")
    args = parser.parse_args(argv)

    print("=" * 108)
    print("3D (2, 3) TORUS KNOT IN A CAUSAL DISPERSIVE DRUDE-LORENTZ PHOTONIC TIME CRYSTAL SLAB")
    print("=" * 108)

    print("\n[1] SymPy Symbolic Verification (All residuals reduced to exact 0):")
    sym_checks = verify_symbolic_causal_ptc()
    for name, ok in sym_checks.items():
        print(f"    {'PASS' if ok else 'FAIL'}  {name}")

    print(
        f"\n[2] Running 3D Yee-ADE FDTD Sweep ({args.grid}^3, {args.steps} steps, S={args.courant:.2f}, "
        f"T={args.steps * args.courant * (12.8 / args.grid):.2f} L_0/c)..."
    )
    exp = run_causal_ptc_sweep(
        n_cells=args.grid, n_steps=args.steps, courant=args.courant, parallel=not args.serial
    )
    pec = exp["pec_audit"]
    print(
        f"    Lossless Static PEC Audit (m=0, g=0, 24^3): U_tot(0)={pec['U_tot_0']:.6f}, "
        f"max|dU/U0|={pec['max_rel_energy_err']:.3e}, max|divB|={pec['max_divB']:.3e}"
    )

    fmap = exp["floquet_map"]
    print("    Bulk 4x4 Causal Floquet Threshold m_crit(gamma/omega_0):")
    for gr_t in (0.00, 0.02, 0.04, 0.06, 0.08, 0.10):
        idx = int(np.argmin(np.abs(fmap["g_ratio_grid"] - gr_t)))
        mc = fmap["m_crit"][idx]
        mc_str = f"{mc:.3f}" if np.isfinite(mc) else ">0.50"
        print(f"      gamma/w0 = {fmap['g_ratio_grid'][idx]:.2f}  =>  m_crit = {mc_str}")

    print("\n[3] Quantitative Summary Table: Instantaneous Baseline vs. Causal Drude-Lorentz Regimes")
    hdr = (
        f"    {'Regime / (m, g/w0)':<26s} | {'U(T)/U(0)':>9s} | {'Hm(T)/Hm(0)':>11s} | "
        f"{'H(T)/H(0)':>9s} | {'<H/H0>L':>7s} | {'W23(T)':>6s} | {'nu(T)':>6s} | {'max|divB|':>9s} | {'Status':<9s}"
    )
    print(hdr)
    print("    " + "-" * (len(hdr) - 4))
    for key in exp["order"]:
        s = exp["results"][key]["summary"]
        status = "GAIN" if s["U_gain"] >= 1.0 else "BREAKDOWN"
        print(
            f"    {s['name']:<26s} | {s['U_gain']:8.3f}x | {s['Hm_gain']:10.3f}x | "
            f"{s['purity']:9.4f} | {s['purity_late']:7.4f} | {s['W_23_T']:6.3f} | "
            f"{s['nu_T']:+6.2f} | {s['max_divB']:9.2e} | {status:<9s}"
        )

    print("\n[4] Conservation, Stability & Physics Verification Summary:")
    verif = verify_conservation(sym_checks, exp)
    for label, ok, detail in verif["checks"]:
        print(f"    [{'PASS' if ok else 'FAIL'}] {label:<50s} | {detail}")

    fig_path = DEFAULT_FIG_PATH
    plot_causal_ptc_diagnostics(exp, verif, fig_path)
    print(f"\n[5] Multi-panel diagnostic figure saved: {fig_path}")
    print("=" * 108)

    if not verif["all_passed"]:
        print("OVERALL STATUS: FAIL (one or more symbolic, conservation, or stability checks failed)")
        return 1
    print("OVERALL STATUS: PASS (all symbolic, conservation, CFL, divergence, and regime checks passed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())













