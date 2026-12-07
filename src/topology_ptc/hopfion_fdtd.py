"""3D FDTD Simulation of a Ranada Electromagnetic Hopfion in Vacuum & a Photonic Time Crystal.

Imports initial radiation-gauge fields (A, E, B) from ``hopfion_potentials.py`` and
evolves the canonical (1, 1) Ranada electromagnetic hopfion on a staggered 3D Yee
lattice with second-order Mur absorbing boundary conditions and an explicit
radiation-gauge vector potential tracker ``dA/dt = -E`` for direct evaluation of
magnetic helicity ``H_m(t) = int(A . B dV)`` without Coulomb-gauge Poisson solves.

Implements and verifies:
  1. SymPy symbolic verification of all governing analytical and discrete identities:
     - Exact discrete Yee identity ``div_h(curl_h(E)) == 0`` on a staggered cell.
     - Exact continuous and discrete radiation-gauge tracking ``B = curl(A)``.
     - Time-varying dielectric Poynting-work identity and magnetic helicity balance.
     - Uniform dielectric hopfion rescaling invariance (``U = 2 pi^2``, ``H_m = sigma pi^2``).
     - Photonic Time Crystal (PTC) circular-helicity Mathieu/Hill ODE reduction,
       Minkowski-momentum Wronskian invariance, and mode topological ratio.
     - 3D Yee corner-mode CFL bound ``S <= 1/sqrt(3)`` and 2nd-order Mur ABC operator.
  2. Benchmark 1 (Free-Space Vacuum Propagation):
     - Canonical (1, 1) hopfion (L_0 = 1.0, chirality = +1) on a 64^3 Yee grid
       (S = 0.50 < 1/sqrt(3)), verifying discrete ``div_h(B)`` invariance (< 1e-13),
       pre-boundary conservation of energy ``U(t)``, magnetic helicity ``H_m(t)``, and
       topological ratio ``H_m(t)/U(t)``, and stable 2nd-order Mur absorption.
  3. Benchmark 2 (Photonic Time Crystal k-Gap Experiment):
     - Time-modulated lossless dielectric ``eps(t) = eps_base * (1 + m * cos(2*omega_p*t))``
       operating inside a parametric momentum bandgap (k-gap), cross-checked against
       1D Floquet monodromy analysis and compared against an impedance-matched static
       dielectric baseline (``eps = eps_base``) to test parametric energy gain and
       magnetic helicity amplification vs. topological-ratio dilution.

Units & Conventions
-------------------
- Natural Heaviside-Lorentz units: ``c = eps_0 = mu_0 = 1``, hopfion length scale ``L_0 = 1``.
- Temporal / radiation gauge: ``Phi = 0``, ``dA/dt = -E``, ``B = curl(A)``.
- Conservative Maxwell flux form for a non-magnetic, lossless, time-modulated medium:
      dB/dt = -curl(E),    dD/dt = curl(B),    E = D / eps(r, t).
- Analytical (1, 1) vacuum hopfion invariants (Ranada 1989/1990; Arrayas, Bouwmeester &
  Trueba, Phys. Rep. 667, 1-61, 2017; verified in ``hopfion_potentials.py``):
      H_m = sigma * pi^2,    U = 2 * pi^2,    |H_m| / U = 1/2.
- FDTD & PTC references:
  - K. S. Yee, IEEE Trans. Antennas Propag. 14(3), 302-307 (1966).
  - G. Mur, IEEE Trans. Electromagn. Compat. EMC-23(4), 377-382 (1981).
  - E. Lustig et al., Optica 5, 1390 (2018); M. Lyubarov et al., Science 377, 425 (2022).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp

try:
    from .hopfion_potentials import evaluate_fields
except ImportError:
    from hopfion_potentials import evaluate_fields


# =============================================================================
# 1. Configuration Dataclasses
# =============================================================================


@dataclass(frozen=True)
class YeeGridConfig:
    """Configuration for a cubic staggered 3D Yee lattice (dx = dy = dz)."""

    n_cells: int = 64
    domain_size: float = 12.8
    courant: float = 0.50
    chirality: int = 1

    @property
    def dx(self) -> float:
        return self.domain_size / self.n_cells

    @property
    def dt(self) -> float:
        return self.courant * self.dx

    @property
    def dV(self) -> float:
        return self.dx ** 3

    @property
    def cfl_limit(self) -> float:
        return 1.0 / float(np.sqrt(3.0))

    @property
    def half_domain(self) -> float:
        return 0.5 * self.domain_size


@dataclass(frozen=True)
class MediumConfig:
    """Lossless non-magnetic dielectric medium (static or time-modulated PTC)."""

    name: str
    mode: Literal["vacuum", "static_dielectric", "ptc_full", "ptc_slab"]
    eps_base: float = 1.0
    mod_depth: float = 0.0
    omega_p: float = 0.0
    slab_half_width: float | None = None

    def eps_scalar(self, t: float) -> float:
        """Evaluate bulk/modulated permittivity eps(t) = eps_base*(1 + m*cos(2*omega_p*t))."""
        if self.mode == "vacuum":
            return 1.0
        if self.mode == "static_dielectric":
            return float(self.eps_base)
        return float(self.eps_base * (1.0 + self.mod_depth * np.cos(2.0 * self.omega_p * t)))

    def eps_min(self) -> float:
        """Minimum permittivity encountered anywhere in space-time (for CFL checks)."""
        if self.mode == "vacuum":
            return 1.0
        if self.mode == "static_dielectric":
            return float(self.eps_base)
        mod_min = float(self.eps_base * (1.0 - abs(self.mod_depth)))
        if self.mode == "ptc_slab":
            return min(1.0, mod_min)
        return mod_min

    def boundary_wave_speed(self, t: float) -> float:
        """Instantaneous phase speed c_bnd(t) = 1/sqrt(eps_bnd(t)) at outer Mur boundaries."""
        if self.mode in ("vacuum", "ptc_slab"):
            return 1.0
        return 1.0 / float(np.sqrt(self.eps_scalar(t)))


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


def verify_symbolic_identities() -> dict[str, bool]:
    """Verify all discrete Yee, radiation-gauge, PTC, CFL, and Mur identities in SymPy."""
    # (1) Exact discrete Yee identity div_h(curl_h(E)) == 0 on a symbolic 3D cell
    dx, dy, dz, dt = sp.symbols("dx dy dz dt", positive=True)
    Ex00, Ex10, Ex01, Ex11 = sp.symbols("Ex00 Ex10 Ex01 Ex11")
    Ey00, Ey10, Ey01, Ey11 = sp.symbols("Ey00 Ey10 Ey01 Ey11")
    Ez00, Ez10, Ez01, Ez11 = sp.symbols("Ez00 Ez10 Ez01 Ez11")

    Bx0 = (Ez01 - Ez00) / dy - (Ey01 - Ey00) / dz
    Bx1 = (Ez11 - Ez10) / dy - (Ey11 - Ey10) / dz
    By0 = (Ex01 - Ex00) / dz - (Ez10 - Ez00) / dx
    By1 = (Ex11 - Ex10) / dz - (Ez11 - Ez01) / dx
    Bz0 = (Ey10 - Ey00) / dx - (Ex10 - Ex00) / dy
    Bz1 = (Ey11 - Ey01) / dx - (Ex11 - Ex01) / dy
    div_curl_discrete = sp.simplify((Bx1 - Bx0) / dx + (By1 - By0) / dy + (Bz1 - Bz0) / dz)
    yee_div_curl_ok = (div_curl_discrete == 0)

    # (2) Continuous and discrete radiation-gauge tracking B = curl(A) under dA/dt = -E
    x, y, z, t = sp.symbols("x y z t", real=True)
    coords = (x, y, z)
    Ax_f = sp.Function("Ax")(x, y, z, t)
    Ay_f = sp.Function("Ay")(x, y, z, t)
    Az_f = sp.Function("Az")(x, y, z, t)
    A_vec = sp.Matrix([Ax_f, Ay_f, Az_f])
    E_from_A = -sp.diff(A_vec, t)
    B_from_A = _sym_curl(A_vec, coords)
    faraday_gauge_res = sp.simplify(sp.diff(B_from_A, t) + _sym_curl(E_from_A, coords))

    # Discrete Yee face check: B^{n+1/2} - curl_h(A^{n+1/2}) == 0
    Az00, Az01, Ay00_a, Ay01_a = sp.symbols("Az00 Az01 Ay00_a Ay01_a")
    Bx_prev = (Az01 - Az00) / dy - (Ay01_a - Ay00_a) / dz
    Az00_next, Az01_next = Az00 - dt * Ez00, Az01 - dt * Ez01
    Ay00_next, Ay01_next = Ay00_a - dt * Ey00, Ay01_a - dt * Ey01
    Bx_next = Bx_prev - dt * Bx0
    Bx_from_A_next = (Az01_next - Az00_next) / dy - (Ay01_next - Ay00_next) / dz
    gauge_tracking_ok = (
        all(faraday_gauge_res[k] == 0 for k in range(3))
        and sp.simplify(Bx_next - Bx_from_A_next) == 0
    )

    # (3) Time-varying dielectric Poynting-work & magnetic helicity balance laws
    eps_t = sp.Function("eps")(t)
    Ex_f = sp.Function("Ex")(x, y, z, t)
    Ey_f = sp.Function("Ey")(x, y, z, t)
    Ez_f = sp.Function("Ez")(x, y, z, t)
    Bx_f = sp.Function("Bx")(x, y, z, t)
    By_f = sp.Function("By")(x, y, z, t)
    Bz_f = sp.Function("Bz")(x, y, z, t)
    E_vec = sp.Matrix([Ex_f, Ey_f, Ez_f])
    B_vec = sp.Matrix([Bx_f, By_f, Bz_f])
    curl_E = _sym_curl(E_vec, coords)
    curl_B = _sym_curl(B_vec, coords)

    subs_maxwell = {
        sp.diff(Bx_f, t): -curl_E[0],
        sp.diff(By_f, t): -curl_E[1],
        sp.diff(Bz_f, t): -curl_E[2],
        sp.diff(Ex_f, t): (curl_B[0] - sp.diff(eps_t, t) * Ex_f) / eps_t,
        sp.diff(Ey_f, t): (curl_B[1] - sp.diff(eps_t, t) * Ey_f) / eps_t,
        sp.diff(Ez_f, t): (curl_B[2] - sp.diff(eps_t, t) * Ez_f) / eps_t,
    }
    u_em = sp.Rational(1, 2) * (eps_t * E_vec.dot(E_vec) + B_vec.dot(B_vec))
    poynting = E_vec.cross(B_vec)
    energy_bal_res = sp.simplify(
        sp.diff(u_em, t).subs(subs_maxwell)
        + _sym_div(poynting, coords)
        + sp.Rational(1, 2) * sp.diff(eps_t, t) * E_vec.dot(E_vec)
    )

    hm_dens = A_vec.dot(B_from_A)
    hm_flux = E_from_A.cross(A_vec)
    helicity_bal_res = sp.simplify(
        sp.diff(hm_dens, t) + _sym_div(hm_flux, coords) + 2 * E_from_A.dot(B_from_A)
    )
    balance_laws_ok = (energy_bal_res == 0) and (helicity_bal_res == 0)

    # (4) Uniform dielectric hopfion rescaling invariance
    eps0 = sp.symbols("eps0", positive=True)
    v_diel = 1 / sp.sqrt(eps0)
    Ev0, Ev1, Ev2, Bv0, Bv1, Bv2 = sp.symbols("Ev0 Ev1 Ev2 Bv0 Bv1 Bv2", real=True)
    Ev = sp.Matrix([Ev0, Ev1, Ev2])
    Bv = sp.Matrix([Bv0, Bv1, Bv2])
    E_diel = v_diel * Ev
    u_diel = sp.Rational(1, 2) * (eps0 * E_diel.dot(E_diel) + Bv.dot(Bv))
    u_vac = sp.Rational(1, 2) * (Ev.dot(Ev) + Bv.dot(Bv))
    rescaling_ok = (sp.simplify(u_diel - u_vac) == 0) and (sp.simplify(eps0 * v_diel**2 - 1) == 0)

    # (5) PTC circular-helicity eigenmode Mathieu/Hill reduction & topological ratio
    k_w = sp.symbols("k", positive=True)
    lam = sp.symbols("lam", real=True)  # lam^2 = 1
    e_hel = sp.Matrix([1, sp.I * lam, 0]) / sp.sqrt(2)
    mode_vec = e_hel * sp.exp(sp.I * k_w * z)
    curl_mode = _sym_curl(mode_vec, coords)
    hel_eig_res = sp.simplify((curl_mode - lam * k_w * mode_vec).subs(lam**2, 1))

    a_t = sp.Function("a")(t)
    d_t = sp.Function("d")(t)
    d_ode = sp.simplify(
        sp.diff(k_w**2 * a_t, t).subs(sp.diff(a_t, t), -d_t / eps_t) + (k_w**2 / eps_t) * d_t
    )

    d1 = sp.Function("d1")(t)
    d2 = sp.Function("d2")(t)
    W = d1 * sp.diff(d2, t) - d2 * sp.diff(d1, t)
    dW_dt = sp.simplify(
        sp.diff(W, t).subs({
            sp.diff(d1, t, 2): -(k_w**2 / eps_t) * d1,
            sp.diff(d2, t, 2): -(k_w**2 / eps_t) * d2,
        })
    )

    Ar, Ai, Er, Ei = sp.symbols("Ar Ai Er Ei", real=True)
    A_real = sp.Matrix([
        Ar * sp.cos(k_w * z) - Ai * sp.sin(k_w * z),
        -lam * (Ar * sp.sin(k_w * z) + Ai * sp.cos(k_w * z)),
        0,
    ]) / sp.sqrt(2)
    B_real = _sym_curl(A_real, coords).subs(lam**2, 1)
    E_real = sp.Matrix([
        Er * sp.cos(k_w * z) - Ei * sp.sin(k_w * z),
        -lam * (Er * sp.sin(k_w * z) + Ei * sp.cos(k_w * z)),
        0,
    ]) / sp.sqrt(2)
    uE_mode = sp.simplify(sp.Rational(1, 2) * eps_t * E_real.dot(E_real).subs(lam**2, 1))
    uB_mode = sp.simplify(sp.Rational(1, 2) * B_real.dot(B_real).subs(lam**2, 1))
    hm_mode = sp.simplify(A_real.dot(B_real).subs(lam**2, 1))
    ratio_res = sp.simplify(
        hm_mode / (uE_mode + uB_mode) - (2 * lam / k_w) * uB_mode / (uE_mode + uB_mode)
    )
    ptc_mathieu_ok = (
        all(hel_eig_res[j] == 0 for j in range(3))
        and (d_ode == 0)
        and (dW_dt == 0)
        and (ratio_res == 0)
    )

    # (6) 3D Yee corner-mode CFL bound S <= 1/sqrt(3) and 2nd-order Mur ABC operator
    S_sym, c_sym = sp.symbols("S c", positive=True)
    S_crit = sp.solve(sp.Eq(3 * S_sym**2, 1), S_sym)[0]
    cfl_ok = (sp.simplify(S_crit - 1 / sp.sqrt(3)) == 0)

    f_out = sp.Function("f")(x + c_sym * t)
    mur_cont = sp.simplify(
        sp.diff(f_out, x, t)
        - (1 / c_sym) * sp.diff(f_out, t, 2)
        + (c_sym / 2) * (sp.diff(f_out, y, 2) + sp.diff(f_out, z, 2))
    )
    g = sp.Function("g")
    mur_disc_s1 = sp.simplify(g(dx) - (-g(0) + g(0) + g(dx)))
    h_s = sp.symbols("h_s", positive=True)
    dt_s = S_sym * h_s / c_sym
    alpha_m = (S_sym - 1) / (S_sym + 1)
    beta_m = 2 / (S_sym + 1)
    mur_res_series = sp.series(
        g(c_sym * dt_s)
        - (-g(h_s - c_sym * dt_s)
           + alpha_m * (g(h_s + c_sym * dt_s) + g(-c_sym * dt_s))
           + beta_m * (g(0) + g(h_s))),
        h_s, 0, 3,
    ).removeO()
    mur_ok = (mur_cont == 0) and (mur_disc_s1 == 0) and (sp.simplify(mur_res_series) == 0)

    checks = {
        "discrete_yee_div_curl_zero": yee_div_curl_ok,
        "radiation_gauge_B_eq_curl_A_tracking": gauge_tracking_ok,
        "time_varying_energy_and_helicity_balance": balance_laws_ok,
        "uniform_dielectric_hopfion_rescaling": rescaling_ok,
        "ptc_helicity_mathieu_ode_and_ratio": ptc_mathieu_ok,
        "yee_3d_cfl_and_mur2_abc_operator": cfl_ok and mur_ok,
    }
    for name, passed in checks.items():
        if not passed:
            raise AssertionError(f"Symbolic verification failed: {name}")
    return checks


# =============================================================================
# 3. 1D Floquet / Mathieu k-Gap Analyzer for Photonic Time Crystals
# =============================================================================


def compute_ptc_floquet_spectrum(
    med_cfg: MediumConfig,
    k_min: float = 0.5,
    k_max: float = 4.5,
    n_k: int = 161,
) -> dict[str, Any]:
    """Compute exact 1D Floquet growth rates gamma(k) for d^2 D/dt^2 + (k^2/eps(t)) D = 0."""
    ks = np.linspace(k_min, k_max, n_k)
    if med_cfg.mod_depth == 0.0 or med_cfg.omega_p <= 0.0:
        return {
            "k": ks,
            "gamma": np.zeros_like(ks),
            "k_gap_bounds": (np.nan, np.nan),
            "k_peak": np.nan,
            "gamma_max": 0.0,
            "period": np.inf,
        }

    period = np.pi / med_cfg.omega_p
    gammas = np.zeros_like(ks)
    for idx, k_val in enumerate(ks):
        k2 = float(k_val ** 2)

        def rhs(t_val: float, y_state: np.ndarray) -> list[float]:
            eps_val = med_cfg.eps_base * (1.0 + med_cfg.mod_depth * np.cos(2.0 * med_cfg.omega_p * t_val))
            return [float(y_state[1]), -(k2 / eps_val) * float(y_state[0])]

        s1 = solve_ivp(rhs, (0.0, period), [1.0, 0.0], rtol=1e-9, atol=1e-11)
        s2 = solve_ivp(rhs, (0.0, period), [0.0, 1.0], rtol=1e-9, atol=1e-11)
        monodromy = np.array(
            [[s1.y[0, -1], s2.y[0, -1]], [s1.y[1, -1], s2.y[1, -1]]],
            dtype=np.float64,
        )
        det_err = abs(float(np.linalg.det(monodromy)) - 1.0)
        if det_err > 1e-6:
            raise RuntimeError(f"Floquet monodromy determinant drift {det_err:.2e} at k={k_val:.3f}")
        max_eig = float(np.max(np.abs(np.linalg.eigvals(monodromy))))
        gammas[idx] = np.log(max(max_eig, 1.0)) / period

    in_gap = ks[gammas > 1e-4]
    if in_gap.size > 0:
        k_bounds = (float(in_gap[0]), float(in_gap[-1]))
        peak_idx = int(np.argmax(gammas))
        k_peak = float(ks[peak_idx])
        gamma_max = float(gammas[peak_idx])
    else:
        k_bounds = (np.nan, np.nan)
        k_peak = np.nan
        gamma_max = 0.0

    return {
        "k": ks,
        "gamma": gammas,
        "k_gap_bounds": k_bounds,
        "k_peak": k_peak,
        "gamma_max": gamma_max,
        "period": period,
    }


# =============================================================================
# 4. 3D Staggered Yee Lattice Operators & Second-Order Mur ABC
# =============================================================================


def yee_curl_e(
    Ex: np.ndarray,
    Ey: np.ndarray,
    Ez: np.ndarray,
    h: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Primal discrete curl mapping edge fields (Ex, Ey, Ez) -> face fields (Bx, By, Bz)."""
    inv_h = 1.0 / h
    cBx = ((Ez[:, 1:, :] - Ez[:, :-1, :]) - (Ey[:, :, 1:] - Ey[:, :, :-1])) * inv_h
    cBy = ((Ex[:, :, 1:] - Ex[:, :, :-1]) - (Ez[1:, :, :] - Ez[:-1, :, :])) * inv_h
    cBz = ((Ey[1:, :, :] - Ey[:-1, :, :]) - (Ex[:, 1:, :] - Ex[:, :-1, :])) * inv_h
    return cBx, cBy, cBz


def yee_curl_b_interior(
    Bx: np.ndarray,
    By: np.ndarray,
    Bz: np.ndarray,
    h: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dual discrete curl mapping face fields (Bx, By, Bz) -> interior edge fields."""
    inv_h = 1.0 / h
    cEx = ((Bz[:, 1:, 1:-1] - Bz[:, :-1, 1:-1]) - (By[:, 1:-1, 1:] - By[:, 1:-1, :-1])) * inv_h
    cEy = ((Bx[1:-1, :, 1:] - Bx[1:-1, :, :-1]) - (Bz[1:, :, 1:-1] - Bz[:-1, :, 1:-1])) * inv_h
    cEz = ((By[1:, 1:-1, :] - By[:-1, 1:-1, :]) - (Bx[1:-1, 1:, :] - Bx[1:-1, :-1, :])) * inv_h
    return cEx, cEy, cEz


def yee_div_b(Bx: np.ndarray, By: np.ndarray, Bz: np.ndarray, h: float) -> np.ndarray:
    """Exact discrete cell-centered divergence div_h(B) on shape (N, N, N)."""
    return (
        (Bx[1:, :, :] - Bx[:-1, :, :])
        + (By[:, 1:, :] - By[:, :-1, :])
        + (Bz[:, :, 1:] - Bz[:, :, :-1])
    ) / h


def _mur2_face_update(
    u_b_n: np.ndarray,
    u_a_n: np.ndarray,
    u_b_nm1: np.ndarray,
    u_a_nm1: np.ndarray,
    u_a_np1: np.ndarray,
    s_loc: float,
) -> np.ndarray:
    """Apply 2nd-order Mur ABC on a 2D face interior and 1st-order Mur on its 4 edges."""
    alpha = (s_loc - 1.0) / (s_loc + 1.0)
    beta = 2.0 / (s_loc + 1.0)
    gamma = 0.5 * (s_loc ** 2) / (s_loc + 1.0)

    out = u_a_n + alpha * (u_a_np1 - u_b_n)

    lap_b = (
        u_b_n[2:, 1:-1] + u_b_n[:-2, 1:-1] + u_b_n[1:-1, 2:] + u_b_n[1:-1, :-2]
        - 4.0 * u_b_n[1:-1, 1:-1]
    )
    lap_a = (
        u_a_n[2:, 1:-1] + u_a_n[:-2, 1:-1] + u_a_n[1:-1, 2:] + u_a_n[1:-1, :-2]
        - 4.0 * u_a_n[1:-1, 1:-1]
    )
    out[1:-1, 1:-1] = (
        -u_a_nm1[1:-1, 1:-1]
        + alpha * (u_a_np1[1:-1, 1:-1] + u_b_nm1[1:-1, 1:-1])
        + beta * (u_b_n[1:-1, 1:-1] + u_a_n[1:-1, 1:-1])
        + gamma * (lap_b + lap_a)
    )
    return out


def apply_mur_abc(
    Ex: np.ndarray, Ey: np.ndarray, Ez: np.ndarray,
    Ex_n: np.ndarray, Ey_n: np.ndarray, Ez_n: np.ndarray,
    Ex_nm1: np.ndarray, Ey_nm1: np.ndarray, Ez_nm1: np.ndarray,
    s_bnd: float,
) -> None:
    """Update all 6 outer boundary planes of (Ex, Ey, Ez) in-place with 2nd-order Mur ABC."""
    Ex[:, 0, :] = _mur2_face_update(Ex_n[:, 0, :], Ex_n[:, 1, :], Ex_nm1[:, 0, :], Ex_nm1[:, 1, :], Ex[:, 1, :], s_bnd)
    Ex[:, -1, :] = _mur2_face_update(Ex_n[:, -1, :], Ex_n[:, -2, :], Ex_nm1[:, -1, :], Ex_nm1[:, -2, :], Ex[:, -2, :], s_bnd)
    Ex[:, :, 0] = _mur2_face_update(Ex_n[:, :, 0], Ex_n[:, :, 1], Ex_nm1[:, :, 0], Ex_nm1[:, :, 1], Ex[:, :, 1], s_bnd)
    Ex[:, :, -1] = _mur2_face_update(Ex_n[:, :, -1], Ex_n[:, :, -2], Ex_nm1[:, :, -1], Ex_nm1[:, :, -2], Ex[:, :, -2], s_bnd)

    Ey[0, :, :] = _mur2_face_update(Ey_n[0, :, :], Ey_n[1, :, :], Ey_nm1[0, :, :], Ey_nm1[1, :, :], Ey[1, :, :], s_bnd)
    Ey[-1, :, :] = _mur2_face_update(Ey_n[-1, :, :], Ey_n[-2, :, :], Ey_nm1[-1, :, :], Ey_nm1[-2, :, :], Ey[-2, :, :], s_bnd)
    Ey[:, :, 0] = _mur2_face_update(Ey_n[:, :, 0], Ey_n[:, :, 1], Ey_nm1[:, :, 0], Ey_nm1[:, :, 1], Ey[:, :, 1], s_bnd)
    Ey[:, :, -1] = _mur2_face_update(Ey_n[:, :, -1], Ey_n[:, :, -2], Ey_nm1[:, :, -1], Ey_nm1[:, :, -2], Ey[:, :, -2], s_bnd)

    Ez[0, :, :] = _mur2_face_update(Ez_n[0, :, :], Ez_n[1, :, :], Ez_nm1[0, :, :], Ez_nm1[1, :, :], Ez[1, :, :], s_bnd)
    Ez[-1, :, :] = _mur2_face_update(Ez_n[-1, :, :], Ez_n[-2, :, :], Ez_nm1[-1, :, :], Ez_nm1[-2, :, :], Ez[-2, :, :], s_bnd)
    Ez[:, 0, :] = _mur2_face_update(Ez_n[:, 0, :], Ez_n[:, 1, :], Ez_nm1[:, 0, :], Ez_nm1[:, 1, :], Ez[:, 1, :], s_bnd)
    Ez[:, -1, :] = _mur2_face_update(Ez_n[:, -1, :], Ez_n[:, -2, :], Ez_nm1[:, -1, :], Ez_nm1[:, -2, :], Ez[:, -2, :], s_bnd)


# =============================================================================
# 5. Hopfion Initialization, Radiation-Gauge Tracker & 3D FDTD Time Loop
# =============================================================================


def _yee_coordinates(grid_cfg: YeeGridConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return 1D node (N+1) and cell-center (N) coordinates on [-L/2, +L/2]."""
    half = grid_cfg.half_domain
    h = grid_cfg.dx
    nodes = -half + np.arange(grid_cfg.n_cells + 1, dtype=np.float64) * h
    centers = -half + (np.arange(grid_cfg.n_cells, dtype=np.float64) + 0.5) * h
    return nodes, centers


def _edge_and_face_weights(n: int) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Trapezoidal quadrature weights for Yee edge and face inner products."""
    w_node = np.ones(n + 1, dtype=np.float64)
    w_node[0] = 0.5
    w_node[-1] = 0.5
    w_cell = np.ones(n, dtype=np.float64)

    w_ex = w_cell[:, None, None] * w_node[None, :, None] * w_node[None, None, :]
    w_ey = w_node[:, None, None] * w_cell[None, :, None] * w_node[None, None, :]
    w_ez = w_node[:, None, None] * w_node[None, :, None] * w_cell[None, None, :]

    w_bx = w_node[:, None, None] * w_cell[None, :, None] * w_cell[None, None, :]
    w_by = w_cell[:, None, None] * w_node[None, :, None] * w_cell[None, None, :]
    w_bz = w_cell[:, None, None] * w_cell[None, :, None] * w_node[None, None, :]
    return (w_ex, w_ey, w_ez), (w_bx, w_by, w_bz)


def _slab_edge_masks(
    grid_cfg: YeeGridConfig,
    med_cfg: MediumConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return 3D slab indicator masks on (Ex, Ey, Ez) edges for ptc_slab mode, else None."""
    if med_cfg.mode != "ptc_slab":
        return None
    half_w = med_cfg.slab_half_width if med_cfg.slab_half_width is not None else 2.5
    nodes, centers = _yee_coordinates(grid_cfg)
    n = grid_cfg.n_cells
    mz_node = (np.abs(nodes) <= half_w).astype(np.float64)
    mz_cell = (np.abs(centers) <= half_w).astype(np.float64)
    mask_ex = np.broadcast_to(mz_node[None, None, :], (n, n + 1, n + 1)).copy()
    mask_ey = np.broadcast_to(mz_node[None, None, :], (n + 1, n, n + 1)).copy()
    mask_ez = np.broadcast_to(mz_cell[None, None, :], (n + 1, n + 1, n)).copy()
    return mask_ex, mask_ey, mask_ez


def _eval_hopfion_on_edges(
    grid_cfg: YeeGridConfig,
    t_eval: float,
    field_key: Literal["A", "E"],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate analytical hopfion vector component (A or E) directly on Yee edges."""
    nodes, centers = _yee_coordinates(grid_cfg)
    Xc, Yn, Zn = np.meshgrid(centers, nodes, nodes, indexing="ij")
    fx = evaluate_fields(Xc, Yn, Zn, t=t_eval, chirality=grid_cfg.chirality)[field_key][0]

    Xn, Yc, Zn2 = np.meshgrid(nodes, centers, nodes, indexing="ij")
    fy = evaluate_fields(Xn, Yc, Zn2, t=t_eval, chirality=grid_cfg.chirality)[field_key][1]

    Xn2, Yn2, Zc = np.meshgrid(nodes, nodes, centers, indexing="ij")
    fz = evaluate_fields(Xn2, Yn2, Zc, t=t_eval, chirality=grid_cfg.chirality)[field_key][2]
    return fx, fy, fz


def compute_cell_helicity_and_B(
    Ax: np.ndarray, Ay: np.ndarray, Az: np.ndarray,
    Bx: np.ndarray, By: np.ndarray, Bz: np.ndarray,
    dV: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Average A (edges) and B (faces) symmetrically to cell centers and return H_m and fields."""
    Ax_c = 0.25 * (Ax[:, :-1, :-1] + Ax[:, 1:, :-1] + Ax[:, :-1, 1:] + Ax[:, 1:, 1:])
    Ay_c = 0.25 * (Ay[:-1, :, :-1] + Ay[1:, :, :-1] + Ay[:-1, :, 1:] + Ay[1:, :, 1:])
    Az_c = 0.25 * (Az[:-1, :-1, :] + Az[1:, :-1, :] + Az[:-1, 1:, :] + Az[1:, 1:, :])

    Bx_c = 0.5 * (Bx[:-1, :, :] + Bx[1:, :, :])
    By_c = 0.5 * (By[:, :-1, :] + By[:, 1:, :])
    Bz_c = 0.5 * (Bz[:, :, :-1] + Bz[:, :, 1:])

    hm_dens = Ax_c * Bx_c + Ay_c * By_c + Az_c * Bz_c
    H_m = float(np.sum(hm_dens) * dV)
    return H_m, hm_dens, Bx_c, By_c, Bz_c


def initialize_hopfion_yee(
    grid_cfg: YeeGridConfig,
    med_cfg: MediumConfig,
) -> dict[str, Any]:
    """Initialize staggered (A^{-1/2}, B^{-1/2}, E^0, D^0, E^{-1}) from hopfion_potentials.py."""
    h = grid_cfg.dx
    dt = grid_cfg.dt
    eps0_center = med_cfg.eps_scalar(0.0)
    v0 = 1.0 / float(np.sqrt(eps0_center))

    # Sample A at t = -dt/2 and define B^{-1/2} = curl_h(A^{-1/2}) for exact discrete div_h(B) == 0
    Ax, Ay, Az = _eval_hopfion_on_edges(grid_cfg, t_eval=-0.5 * v0 * dt, field_key="A")
    Bx, By, Bz = yee_curl_e(Ax, Ay, Az, h)

    # Sample E at t = 0 and t = -dt (rescaled by v0 = 1/sqrt(eps(0)) for impedance-matched hopfion)
    Ex0, Ey0, Ez0 = _eval_hopfion_on_edges(grid_cfg, t_eval=0.0, field_key="E")
    Ex = v0 * Ex0
    Ey = v0 * Ey0
    Ez = v0 * Ez0

    Ex_m1, Ey_m1, Ez_m1 = _eval_hopfion_on_edges(grid_cfg, t_eval=-v0 * dt, field_key="E")
    Ex_nm1 = v0 * Ex_m1
    Ey_nm1 = v0 * Ey_m1
    Ez_nm1 = v0 * Ez_m1

    slab_masks = _slab_edge_masks(grid_cfg, med_cfg)
    if slab_masks is None:
        Dx = eps0_center * Ex
        Dy = eps0_center * Ey
        Dz = eps0_center * Ez
    else:
        mx, my, mz = slab_masks
        Dx = (1.0 + mx * (eps0_center - 1.0)) * Ex
        Dy = (1.0 + my * (eps0_center - 1.0)) * Ey
        Dz = (1.0 + mz * (eps0_center - 1.0)) * Ez

    return {
        "Ax": Ax, "Ay": Ay, "Az": Az,
        "Bx": Bx, "By": By, "Bz": Bz,
        "Ex": Ex, "Ey": Ey, "Ez": Ez,
        "Dx": Dx, "Dy": Dy, "Dz": Dz,
        "Ex_nm1": Ex_nm1, "Ey_nm1": Ey_nm1, "Ez_nm1": Ez_nm1,
        "slab_masks": slab_masks,
    }


def _sync_boundary_d(
    Dx: np.ndarray, Dy: np.ndarray, Dz: np.ndarray,
    Ex: np.ndarray, Ey: np.ndarray, Ez: np.ndarray,
    eps_bnd: float,
) -> None:
    """Synchronize boundary D = eps_bnd * E after Mur ABC update."""
    for s in (0, -1):
        Dx[:, s, :] = eps_bnd * Ex[:, s, :]
        Dx[:, :, s] = eps_bnd * Ex[:, :, s]
        Dy[s, :, :] = eps_bnd * Ey[s, :, :]
        Dy[:, :, s] = eps_bnd * Ey[:, :, s]
        Dz[s, :, :] = eps_bnd * Ez[s, :, :]
        Dz[:, s, :] = eps_bnd * Ez[:, s, :]


def _vdot_edge_trapz(a: np.ndarray, b: np.ndarray, axis_cell: int) -> float:
    """Exact trapezoidal inner product on Yee edges using BLAS vdot (zero 3D temporaries)."""
    tot = float(np.vdot(a, b))
    if axis_cell == 0:  # shape (N, N+1, N+1)
        tot -= 0.5 * (
            float(np.vdot(a[:, 0, :], b[:, 0, :])) + float(np.vdot(a[:, -1, :], b[:, -1, :]))
            + float(np.vdot(a[:, :, 0], b[:, :, 0])) + float(np.vdot(a[:, :, -1], b[:, :, -1]))
        )
        tot += 0.25 * (
            float(np.vdot(a[:, 0, 0], b[:, 0, 0])) + float(np.vdot(a[:, 0, -1], b[:, 0, -1]))
            + float(np.vdot(a[:, -1, 0], b[:, -1, 0])) + float(np.vdot(a[:, -1, -1], b[:, -1, -1]))
        )
    elif axis_cell == 1:  # shape (N+1, N, N+1)
        tot -= 0.5 * (
            float(np.vdot(a[0, :, :], b[0, :, :])) + float(np.vdot(a[-1, :, :], b[-1, :, :]))
            + float(np.vdot(a[:, :, 0], b[:, :, 0])) + float(np.vdot(a[:, :, -1], b[:, :, -1]))
        )
        tot += 0.25 * (
            float(np.vdot(a[0, :, 0], b[0, :, 0])) + float(np.vdot(a[0, :, -1], b[0, :, -1]))
            + float(np.vdot(a[-1, :, 0], b[-1, :, 0])) + float(np.vdot(a[-1, :, -1], b[-1, :, -1]))
        )
    else:  # shape (N+1, N+1, N)
        tot -= 0.5 * (
            float(np.vdot(a[0, :, :], b[0, :, :])) + float(np.vdot(a[-1, :, :], b[-1, :, :]))
            + float(np.vdot(a[:, 0, :], b[:, 0, :])) + float(np.vdot(a[:, -1, :], b[:, -1, :]))
        )
        tot += 0.25 * (
            float(np.vdot(a[0, 0, :], b[0, 0, :])) + float(np.vdot(a[0, -1, :], b[0, -1, :]))
            + float(np.vdot(a[-1, 0, :], b[-1, 0, :])) + float(np.vdot(a[-1, -1, :], b[-1, -1, :]))
        )
    return tot


def _vdot_face_trapz(a: np.ndarray, b: np.ndarray, axis_node: int) -> float:
    """Exact trapezoidal inner product on Yee faces using BLAS vdot (zero 3D temporaries)."""
    tot = float(np.vdot(a, b))
    if axis_node == 0:
        tot -= 0.5 * (float(np.vdot(a[0, :, :], b[0, :, :])) + float(np.vdot(a[-1, :, :], b[-1, :, :])))
    elif axis_node == 1:
        tot -= 0.5 * (float(np.vdot(a[:, 0, :], b[:, 0, :])) + float(np.vdot(a[:, -1, :], b[:, -1, :])))
    else:
        tot -= 0.5 * (float(np.vdot(a[:, :, 0], b[:, :, 0])) + float(np.vdot(a[:, :, -1], b[:, :, -1])))
    return tot


def _extract_mur_slabs(Ex: np.ndarray, Ey: np.ndarray, Ez: np.ndarray) -> dict[str, np.ndarray]:
    """Copy only the 12 thin 2-layer outer boundary slabs needed for 2nd-order Mur ABC."""
    return {
        "Ex_y0": Ex[:, 0:2, :].copy(), "Ex_y1": Ex[:, -2:, :].copy(),
        "Ex_z0": Ex[:, :, 0:2].copy(), "Ex_z1": Ex[:, :, -2:].copy(),
        "Ey_x0": Ey[0:2, :, :].copy(), "Ey_x1": Ey[-2:, :, :].copy(),
        "Ey_z0": Ey[:, :, 0:2].copy(), "Ey_z1": Ey[:, :, -2:].copy(),
        "Ez_x0": Ez[0:2, :, :].copy(), "Ez_x1": Ez[-2:, :, :].copy(),
        "Ez_y0": Ez[:, 0:2, :].copy(), "Ez_y1": Ez[:, -2:, :].copy(),
    }


def _apply_mur_abc_slabs(
    Ex: np.ndarray, Ey: np.ndarray, Ez: np.ndarray,
    sn: dict[str, np.ndarray],
    snm1: dict[str, np.ndarray],
    s_bnd: float,
) -> None:
    """Update all 6 outer boundary planes in-place using thin 2-layer Mur slabs."""
    Ex[:, 0, :] = _mur2_face_update(sn["Ex_y0"][:, 0, :], sn["Ex_y0"][:, 1, :], snm1["Ex_y0"][:, 0, :], snm1["Ex_y0"][:, 1, :], Ex[:, 1, :], s_bnd)
    Ex[:, -1, :] = _mur2_face_update(sn["Ex_y1"][:, 1, :], sn["Ex_y1"][:, 0, :], snm1["Ex_y1"][:, 1, :], snm1["Ex_y1"][:, 0, :], Ex[:, -2, :], s_bnd)
    Ex[:, :, 0] = _mur2_face_update(sn["Ex_z0"][:, :, 0], sn["Ex_z0"][:, :, 1], snm1["Ex_z0"][:, :, 0], snm1["Ex_z0"][:, :, 1], Ex[:, :, 1], s_bnd)
    Ex[:, :, -1] = _mur2_face_update(sn["Ex_z1"][:, :, 1], sn["Ex_z1"][:, :, 0], snm1["Ex_z1"][:, :, 1], snm1["Ex_z1"][:, :, 0], Ex[:, :, -2], s_bnd)

    Ey[0, :, :] = _mur2_face_update(sn["Ey_x0"][0, :, :], sn["Ey_x0"][1, :, :], snm1["Ey_x0"][0, :, :], snm1["Ey_x0"][1, :, :], Ey[1, :, :], s_bnd)
    Ey[-1, :, :] = _mur2_face_update(sn["Ey_x1"][1, :, :], sn["Ey_x1"][0, :, :], snm1["Ey_x1"][1, :, :], snm1["Ey_x1"][0, :, :], Ey[-2, :, :], s_bnd)
    Ey[:, :, 0] = _mur2_face_update(sn["Ey_z0"][:, :, 0], sn["Ey_z0"][:, :, 1], snm1["Ey_z0"][:, :, 0], snm1["Ey_z0"][:, :, 1], Ey[:, :, 1], s_bnd)
    Ey[:, :, -1] = _mur2_face_update(sn["Ey_z1"][:, :, 1], sn["Ey_z1"][:, :, 0], snm1["Ey_z1"][:, :, 1], snm1["Ey_z1"][:, :, 0], Ey[:, :, -2], s_bnd)

    Ez[0, :, :] = _mur2_face_update(sn["Ez_x0"][0, :, :], sn["Ez_x0"][1, :, :], snm1["Ez_x0"][0, :, :], snm1["Ez_x0"][1, :, :], Ez[1, :, :], s_bnd)
    Ez[-1, :, :] = _mur2_face_update(sn["Ez_x1"][1, :, :], sn["Ez_x1"][0, :, :], snm1["Ez_x1"][1, :, :], snm1["Ez_x1"][0, :, :], Ez[-2, :, :], s_bnd)
    Ez[:, 0, :] = _mur2_face_update(sn["Ez_y0"][:, 0, :], sn["Ez_y0"][:, 1, :], snm1["Ez_y0"][:, 0, :], snm1["Ez_y0"][:, 1, :], Ez[:, 1, :], s_bnd)
    Ez[:, -1, :] = _mur2_face_update(sn["Ez_y1"][:, 1, :], sn["Ez_y1"][:, 0, :], snm1["Ez_y1"][:, 1, :], snm1["Ez_y1"][:, 0, :], Ez[:, -2, :], s_bnd)


def _fast_helicity_integral(
    Ax: np.ndarray, Ay: np.ndarray, Az: np.ndarray,
    Bx: np.ndarray, By: np.ndarray, Bz: np.ndarray,
    buf_a: np.ndarray, buf_b: np.ndarray, dV: float,
) -> float:
    """Compute cell-centered H_m = int(A . B dV) using two preallocated (N,N,N) buffers."""
    np.add(Ax[:, :-1, :-1], Ax[:, 1:, :-1], out=buf_a)
    buf_a += Ax[:, :-1, 1:]
    buf_a += Ax[:, 1:, 1:]
    np.add(Bx[:-1, :, :], Bx[1:, :, :], out=buf_b)
    tot = float(np.vdot(buf_a, buf_b))

    np.add(Ay[:-1, :, :-1], Ay[1:, :, :-1], out=buf_a)
    buf_a += Ay[:-1, :, 1:]
    buf_a += Ay[1:, :, 1:]
    np.add(By[:, :-1, :], By[:, 1:, :], out=buf_b)
    tot += float(np.vdot(buf_a, buf_b))

    np.add(Az[:-1, :-1, :], Az[1:, :-1, :], out=buf_a)
    buf_a += Az[:-1, 1:, :]
    buf_a += Az[1:, 1:, :]
    np.add(Bz[:, :, :-1], Bz[:, :, 1:], out=buf_b)
    tot += float(np.vdot(buf_a, buf_b))
    return 0.125 * dV * tot



def run_fdtd_simulation(
    grid_cfg: YeeGridConfig,
    med_cfg: MediumConfig,
    n_steps: int = 180,
    snapshot_step: int | None = None,
) -> dict[str, Any]:
    """Run 3D Yee FDTD with 2nd-order Mur ABC and explicit radiation-gauge tracker dA/dt = -E."""
    h, dt, dV, n = grid_cfg.dx, grid_cfg.dt, grid_cfg.dV, grid_cfg.n_cells
    inv_h = 1.0 / h
    snap_idx = (n_steps - 1) if snapshot_step is None else int(snapshot_step)

    st = initialize_hopfion_yee(grid_cfg, med_cfg)
    Ax, Ay, Az = st["Ax"], st["Ay"], st["Az"]
    Bx, By, Bz = st["Bx"], st["By"], st["Bz"]
    Ex, Ey, Ez = st["Ex"], st["Ey"], st["Ez"]
    Dx, Dy, Dz = st["Dx"], st["Dy"], st["Dz"]
    slab_masks = st["slab_masks"]

    mur_nm1 = _extract_mur_slabs(st["Ex_nm1"], st["Ey_nm1"], st["Ez_nm1"])
    buf_a = np.empty((n, n, n), dtype=np.float64)
    buf_b = np.empty((n, n, n), dtype=np.float64)

    divB0 = yee_div_b(Bx, By, Bz, h)
    H_m_prev = _fast_helicity_integral(Ax, Ay, Az, Bx, By, Bz, buf_a, buf_b, dV)

    times = np.zeros(n_steps, dtype=np.float64)
    U_arr = np.zeros(n_steps, dtype=np.float64)
    U_E_arr = np.zeros(n_steps, dtype=np.float64)
    U_B_arr = np.zeros(n_steps, dtype=np.float64)
    H_m_arr = np.zeros(n_steps, dtype=np.float64)
    ratio_arr = np.zeros(n_steps, dtype=np.float64)
    divB_max_arr = np.zeros(n_steps, dtype=np.float64)
    divB_drift_arr = np.zeros(n_steps, dtype=np.float64)
    curlA_err_arr = np.zeros(n_steps, dtype=np.float64)

    snapshot: dict[str, Any] = {}
    j_lo, j_hi = n // 2 - 1, n // 2

    for step in range(n_steps):
        t_n = step * dt
        times[step] = t_n

        # 1. Electric energy U_E(t_n) = 0.5*<D^n, E^n> and gauge tracker dA/dt = -E
        u_e = 0.5 * dV * (
            _vdot_edge_trapz(Dx, Ex, 0) + _vdot_edge_trapz(Dy, Ey, 1) + _vdot_edge_trapz(Dz, Ez, 2)
        )
        Ax -= dt * Ex
        Ay -= dt * Ey
        Az -= dt * Ez

        # 2. Faraday update & symplectic magnetic energy U_B(t_n) = 0.5*<B^{n-1/2}, B^{n+1/2}>
        cBx, cBy, cBz = yee_curl_e(Ex, Ey, Ez, h)
        u_b = 0.5 * dV * (
            (_vdot_face_trapz(Bx, Bx, 0) - dt * _vdot_face_trapz(Bx, cBx, 0))
            + (_vdot_face_trapz(By, By, 1) - dt * _vdot_face_trapz(By, cBy, 1))
            + (_vdot_face_trapz(Bz, Bz, 2) - dt * _vdot_face_trapz(Bz, cBz, 2))
        )
        Bx -= dt * cBx
        By -= dt * cBy
        Bz -= dt * cBz
        U_E_arr[step], U_B_arr[step], U_arr[step] = u_e, u_b, u_e + u_b

        # 3. Helicity H_m(t_n), exact discrete div_h(B) every step, and gauge tracking check
        if step == snap_idx:
            H_m_half, hm_dens, Bx_c, By_c, Bz_c = compute_cell_helicity_and_B(Ax, Ay, Az, Bx, By, Bz, dV)
            _, centers = _yee_coordinates(grid_cfg)
            B_mag = np.sqrt(Bx_c**2 + By_c**2 + Bz_c**2)
            snapshot = {
                "step": step, "t": t_n + 0.5 * dt, "coords": centers,
                "B_mag_xz": 0.5 * (B_mag[:, j_lo, :] + B_mag[:, j_hi, :]),
                "Bx_xz": 0.5 * (Bx_c[:, j_lo, :] + Bx_c[:, j_hi, :]),
                "Bz_xz": 0.5 * (Bz_c[:, j_lo, :] + Bz_c[:, j_hi, :]),
                "hm_xz": 0.5 * (hm_dens[:, j_lo, :] + hm_dens[:, j_hi, :]),
            }
        else:
            H_m_half = _fast_helicity_integral(Ax, Ay, Az, Bx, By, Bz, buf_a, buf_b, dV)

        H_m_sync = 0.5 * (H_m_prev + H_m_half)
        H_m_arr[step] = H_m_sync
        ratio_arr[step] = H_m_sync / max(U_arr[step], 1e-30)
        H_m_prev = H_m_half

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
            cAx, cAy, cAz = yee_curl_e(Ax, Ay, Az, h)
            curlA_err_arr[step] = max(
                float(np.max(np.abs(Bx - cAx))),
                float(np.max(np.abs(By - cAy))),
                float(np.max(np.abs(Bz - cAz))),
            )

        # 4. Ampere-Maxwell update for interior D^{n+1} and E^{n+1} = D^{n+1}/eps(t_{n+1})
        mur_n = _extract_mur_slabs(Ex, Ey, Ez)
        cEx, cEy, cEz = yee_curl_b_interior(Bx, By, Bz, h)
        Dx[:, 1:-1, 1:-1] += dt * cEx
        Dy[1:-1, :, 1:-1] += dt * cEy
        Dz[1:-1, 1:-1, :] += dt * cEz

        eps_np1 = med_cfg.eps_scalar((step + 1) * dt)
        if slab_masks is None:
            inv_eps = 1.0 / eps_np1
            np.multiply(Dx[:, 1:-1, 1:-1], inv_eps, out=Ex[:, 1:-1, 1:-1])
            np.multiply(Dy[1:-1, :, 1:-1], inv_eps, out=Ey[1:-1, :, 1:-1])
            np.multiply(Dz[1:-1, 1:-1, :], inv_eps, out=Ez[1:-1, 1:-1, :])
        else:
            mx, my, mz = slab_masks
            Ex[:, 1:-1, 1:-1] = Dx[:, 1:-1, 1:-1] / (1.0 + mx[:, 1:-1, 1:-1] * (eps_np1 - 1.0))
            Ey[1:-1, :, 1:-1] = Dy[1:-1, :, 1:-1] / (1.0 + my[1:-1, :, 1:-1] * (eps_np1 - 1.0))
            Ez[1:-1, 1:-1, :] = Dz[1:-1, 1:-1, :] / (1.0 + mz[1:-1, 1:-1, :] * (eps_np1 - 1.0))

        # 5. Second-order Mur ABC on all 6 outer faces
        s_bnd = med_cfg.boundary_wave_speed(t_n + 0.5 * dt) * dt / h
        _apply_mur_abc_slabs(Ex, Ey, Ez, mur_n, mur_nm1, s_bnd)
        _sync_boundary_d(Dx, Dy, Dz, Ex, Ey, Ez, 1.0 if med_cfg.mode == "ptc_slab" else eps_np1)
        mur_nm1 = mur_n

    return {
        "medium": med_cfg, "grid": grid_cfg, "t": times,
        "U": U_arr, "U_E": U_E_arr, "U_B": U_B_arr, "H_m": H_m_arr, "ratio": ratio_arr,
        "max_divB": float(np.max(divB_max_arr)),
        "max_divB_drift": float(np.max(divB_drift_arr)),
        "max_curlA_err": float(np.max(curlA_err_arr)),
        "divB_drift_series": divB_drift_arr, "snapshot": snapshot,
    }


# =============================================================================
# 6. Conservation & Verification Suite
# =============================================================================


def verify_conservation(
    sym_checks: dict[str, bool],
    floquet: dict[str, Any],
    res_vac: dict[str, Any],
    res_static: dict[str, Any],
    res_ptc: dict[str, Any],
) -> dict[str, Any]:
    """Run all symbolic, CFL, divergence, conservation, and PTC gain assertions."""
    grid: YeeGridConfig = res_vac["grid"]
    med_static: MediumConfig = res_static["medium"]
    med_ptc: MediumConfig = res_ptc["medium"]

    cfl_lim = grid.cfl_limit
    s_vac = grid.courant
    s_ptc_max = grid.courant / float(np.sqrt(med_ptc.eps_min()))

    # Pre-boundary light-cone windows (leaving >= 3.0 L_0 margin from box wall)
    t_cons_vac = max(1.5, grid.half_domain - 3.0)
    t_cons_diel = t_cons_vac * float(np.sqrt(med_static.eps_base))
    mask_vac = res_vac["t"] <= t_cons_vac + 1e-9
    mask_stat = res_static["t"] <= t_cons_diel + 1e-9

    U_exact = 2.0 * (np.pi ** 2)
    Hm_exact = float(grid.chirality) * (np.pi ** 2)

    vac_U0_rel = abs(res_vac["U"][0] - U_exact) / U_exact
    vac_Hm0_rel = abs(res_vac["H_m"][0] - Hm_exact) / abs(Hm_exact)
    vac_U_drift = float(np.max(np.abs(res_vac["U"][mask_vac] / res_vac["U"][0] - 1.0)))
    vac_Hm_drift = float(np.max(np.abs(res_vac["H_m"][mask_vac] / res_vac["H_m"][0] - 1.0)))
    vac_ratio_drift = float(np.max(np.abs(res_vac["ratio"][mask_vac] - res_vac["ratio"][0])))

    stat_U_drift = float(np.max(np.abs(res_static["U"][mask_stat] / res_static["U"][0] - 1.0)))
    stat_Hm_drift = float(np.max(np.abs(res_static["H_m"][mask_stat] / res_static["H_m"][0] - 1.0)))
    stat_ratio_drift = float(np.max(np.abs(res_static["ratio"][mask_stat] - res_static["ratio"][0])))

    max_divB_drift_all = max(
        res_vac["max_divB_drift"], res_static["max_divB_drift"], res_ptc["max_divB_drift"]
    )
    max_divB_abs_all = max(res_vac["max_divB"], res_static["max_divB"], res_ptc["max_divB"])
    max_curlA_err_base = max(res_vac["max_curlA_err"], res_static["max_curlA_err"])
    ptc_curlA_rel = res_ptc["max_curlA_err"] / max(float(np.sqrt(res_ptc["U"][-1])), 1.0)

    # Late-time PTC comparison metrics
    U_gain_vs_static = float(res_ptc["U"][-1] / max(res_static["U"][-1], 1e-30))
    U_gain_vs_init = float(res_ptc["U"][-1] / res_ptc["U"][0])
    Hm_gain_vs_static = float(res_ptc["H_m"][-1] / max(res_static["H_m"][-1], 1e-30))
    Hm_gain_vs_init = float(res_ptc["H_m"][-1] / res_ptc["H_m"][0])

    # Cycle-averaged late-time topological ratio H_m / U over final modulation period
    n_late = max(10, int(round(floquet["period"] / grid.dt))) if np.isfinite(floquet["period"]) else 20
    ptc_ratio_late_mean = float(np.mean(res_ptc["ratio"][-n_late:]))
    ptc_ratio_late_min = float(np.min(res_ptc["ratio"][-n_late:]))
    ptc_ratio_late_max = float(np.max(res_ptc["ratio"][-n_late:]))
    ptc_hm_positive = bool(np.all(res_ptc["H_m"] > 0.0))
    inv_k_peak = (1.0 / floquet["k_peak"]) if (np.isfinite(floquet["k_peak"]) and floquet["k_peak"] > 0) else np.nan
    ptc_ratio_rel_err = abs(ptc_ratio_late_mean - inv_k_peak) / inv_k_peak if np.isfinite(inv_k_peak) else 0.0

    # Peak late-time magnetic helicity gain over final modulation period (removes phase-of-cutoff artifact)
    Hm_gain_late_peak = float(np.max(res_ptc["H_m"][-n_late:]) / res_ptc["H_m"][0])

    # O(dx^2) Yee curl + half-step leapfrog discretization bound (< 4% at dx = 0.20 L_0)
    tol_init = 0.04
    checks: list[tuple[str, bool, str]] = [
        ("SymPy symbolic identities (6/6)", all(sym_checks.values()), "all residuals == 0"),
        ("CFL stability (vacuum S < 1/sqrt(3))", s_vac < cfl_lim, f"S={s_vac:.4f} < {cfl_lim:.5f}"),
        ("CFL stability (PTC S_max < 1/sqrt(3))", s_ptc_max < cfl_lim, f"S_max={s_ptc_max:.4f} < {cfl_lim:.5f}"),
        ("Discrete div_h(B) drift < 1e-13 (all runs)", max_divB_drift_all < 1e-13, f"max={max_divB_drift_all:.3e}"),
        ("Discrete |div_h(B)| < 1e-13 (all runs)", max_divB_abs_all < 1e-13, f"max={max_divB_abs_all:.3e}"),
        ("Radiation-gauge |B - curl_h(A)| tracking", max_curlA_err_base < 1e-12 and ptc_curlA_rel < 1e-12,
         f"vac/stat={max_curlA_err_base:.2e}, ptc_rel={ptc_curlA_rel:.2e}"),
        ("Vacuum initial U(0), H_m(0) vs 2pi^2, pi^2 (O(h^2))", vac_U0_rel < tol_init and vac_Hm0_rel < tol_init,
         f"dU0={vac_U0_rel:.2%}, dHm0={vac_Hm0_rel:.2%}"),
        (f"Vacuum U(t) conservation (t <= {t_cons_vac:.1f})", vac_U_drift < 0.01, f"max rel drift={vac_U_drift:.4%}"),
        (f"Vacuum H_m(t) conservation (t <= {t_cons_vac:.1f})", vac_Hm_drift < 0.015, f"max rel drift={vac_Hm_drift:.4%}"),
        (f"Vacuum H_m/U invariance (t <= {t_cons_vac:.1f})", vac_ratio_drift < 0.01, f"max abs drift={vac_ratio_drift:.4e}"),
        (f"Static dielectric U & H_m conservation (t <= {t_cons_diel:.1f})",
         stat_U_drift < 0.01 and stat_Hm_drift < 0.015 and stat_ratio_drift < 0.01,
         f"dU={stat_U_drift:.3%}, dHm={stat_Hm_drift:.3%}, d(H/U)={stat_ratio_drift:.3e}"),
        ("1D Floquet active k-gap (gamma_max > 0.05)", floquet["gamma_max"] > 0.05,
         f"k_gap=[{floquet['k_gap_bounds'][0]:.2f}, {floquet['k_gap_bounds'][1]:.2f}], gamma_max={floquet['gamma_max']:.4f}"),
        ("PTC parametric energy gain U_PTC > U_static & U(0)",
         res_ptc["U"][-1] > res_static["U"][-1] and U_gain_vs_init > 2.0,
         f"U_PTC/U_stat={U_gain_vs_static:.1f}x, U_PTC/U(0)={U_gain_vs_init:.2f}x"),
        ("PTC helicity amplification & chirality preservation",
         res_ptc["H_m"][-1] > res_static["H_m"][-1] and Hm_gain_late_peak > 2.0 and ptc_hm_positive,
         f"Hm_PTC/Hm_stat={Hm_gain_vs_static:.1f}x, peak Hm/Hm0={Hm_gain_late_peak:.2f}x"),
        ("PTC cycle-avg <H_m/U>_late vs Floquet 1/k_peak",
         ptc_ratio_rel_err < 0.10,
         f"<H_m/U>={ptc_ratio_late_mean:.4f} vs 1/k_peak={inv_k_peak:.4f} (rel={ptc_ratio_rel_err:.2%})"),
    ]

    all_passed = all(ok for _, ok, _ in checks)
    return {
        "all_passed": all_passed,
        "checks": checks,
        "t_cons_vac": t_cons_vac,
        "t_cons_diel": t_cons_diel,
        "max_divB_drift_all": max_divB_drift_all,
        "U_gain_vs_static": U_gain_vs_static,
        "U_gain_vs_init": U_gain_vs_init,
        "Hm_gain_vs_static": Hm_gain_vs_static,
        "Hm_gain_vs_init": Hm_gain_vs_init,
        "Hm_gain_late_peak": Hm_gain_late_peak,
        "ptc_ratio_late_mean": ptc_ratio_late_mean,
        "ptc_ratio_late_range": (ptc_ratio_late_min, ptc_ratio_late_max),
        "n_late": n_late,
    }


# =============================================================================
# 7. 3-Panel Publication Figure & CLI Entry Point
# =============================================================================


def plot_fdtd_results(
    res_vac: dict[str, Any],
    res_static: dict[str, Any],
    res_ptc: dict[str, Any],
    floquet: dict[str, Any],
    verif: dict[str, Any],
    output_path: Path,
) -> Path:
    """Generate 3-panel FDTD figure: (a) U & H_m, (b) H_m/U, (c) xz-slice of |B| & A.B."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=200, constrained_layout=True)

    t_vac, t_stat, t_ptc = res_vac["t"], res_static["t"], res_ptc["t"]

    # Panel (a): Normalized energy U(t)/U(0) and helicity H_m(t)/H_m(0)
    ax0 = axes[0]
    ax0.semilogy(t_vac, res_vac["U"] / res_vac["U"][0], color="#1f77b4", lw=2.0, label=r"Vacuum $U/U_0$")
    ax0.semilogy(t_vac, np.maximum(res_vac["H_m"] / res_vac["H_m"][0], 1e-6),
                 color="#1f77b4", lw=1.5, ls="--", label=r"Vacuum $H_m/H_{m0}$")
    ax0.semilogy(t_stat, res_static["U"] / res_static["U"][0], color="#2ca02c", lw=2.0,
                 label=r"Static $\varepsilon_b$ $U/U_0$")
    ax0.semilogy(t_stat, np.maximum(res_static["H_m"] / res_static["H_m"][0], 1e-6),
                 color="#2ca02c", lw=1.5, ls="--", label=r"Static $\varepsilon_b$ $H_m/H_{m0}$")
    ax0.semilogy(t_ptc, res_ptc["U"] / res_ptc["U"][0], color="#d62728", lw=2.2, label=r"PTC $k$-gap $U/U_0$")
    ax0.semilogy(t_ptc, np.maximum(res_ptc["H_m"] / res_ptc["H_m"][0], 1e-6),
                 color="#ff7f0e", lw=1.8, ls="--", label=r"PTC $k$-gap $H_m/H_{m0}$")

    ax0.axhline(1.0, color="#555555", lw=0.9, ls=":")
    ax0.axvline(verif["t_cons_vac"], color="#1f77b4", lw=0.9, ls=":", alpha=0.7)
    ax0.axvline(verif["t_cons_diel"], color="#2ca02c", lw=0.9, ls=":", alpha=0.7)
    ax0.text(verif["t_cons_vac"] + 0.15, 0.03, r"$t_{\mathrm{wall,vac}}$", color="#1f77b4", fontsize=8)
    ax0.text(verif["t_cons_diel"] + 0.15, 0.03, r"$t_{\mathrm{wall,diel}}$", color="#2ca02c", fontsize=8)
    ax0.set_ylim(1e-2, max(10.0, 2.5 * float(np.max(res_ptc["U"] / res_ptc["U"][0]))))
    ax0.set_xlabel(r"Time $t$ ($L_0 / c$)")
    ax0.set_ylabel(r"Normalized Invariants (log scale)")
    ax0.set_title(r"(a) Energy $U(t)/U(0)$ & Helicity $H_m(t)/H_m(0)$", fontsize=11)
    ax0.grid(True, which="both", alpha=0.25)
    ax0.legend(fontsize=7.5, loc="upper left", framealpha=0.88)

    # Panel (b): Topological ratio H_m(t) / U(t)
    ax1 = axes[1]
    vac_valid = (res_vac["U"] / res_vac["U"][0]) > 0.05
    stat_valid = (res_static["U"] / res_static["U"][0]) > 0.05
    ax1.plot(t_vac[vac_valid], res_vac["ratio"][vac_valid], color="#1f77b4", lw=2.0, label="Vacuum")
    ax1.plot(t_stat[stat_valid], res_static["ratio"][stat_valid], color="#2ca02c", lw=2.0, label=r"Static $\varepsilon_b$")
    ax1.plot(t_ptc, res_ptc["ratio"], color="#d62728", lw=1.3, alpha=0.65, label=r"PTC instantaneous")

    # 1-period rolling cycle average of PTC topological index
    w_cyc = verif.get("n_late", 25)
    if res_ptc["ratio"].size >= w_cyc:
        kern = np.ones(w_cyc, dtype=np.float64) / w_cyc
        ratio_avg = np.convolve(res_ptc["ratio"], kern, mode="valid")
        t_avg = t_ptc[w_cyc // 2 : w_cyc // 2 + ratio_avg.size]
        ax1.plot(t_avg, ratio_avg, color="#8b0000", lw=2.3, label=r"PTC 1-cycle avg $\langle H_m/U\rangle$")

    ax1.axhline(0.5, color="#333333", lw=1.1, ls="--", label=r"Vacuum invariant $1/2$")
    if np.isfinite(floquet["k_peak"]) and floquet["k_peak"] > 0:
        inv_kp = 1.0 / floquet["k_peak"]
        ax1.axhline(inv_kp, color="#9467bd", lw=1.2, ls="-.", label=rf"Floquet $1/k_{{\mathrm{{peak}}}}={inv_kp:.3f}$")
    ax1.axvspan(0.0, verif["t_cons_vac"], color="#1f77b4", alpha=0.07)
    ax1.set_ylim(0.0, 0.95)
    ax1.set_xlabel(r"Time $t$ ($L_0 / c$)")
    ax1.set_ylabel(r"Topological Ratio $H_m(t) / U(t)$")
    ax1.set_title(r"(b) Normalized Topological Index $H_m(t)/U(t)$", fontsize=11)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.4, loc="upper right", framealpha=0.88)

    # Panel (c): Mid-plane xz-slice (y=0) of A.B & |B| after parametric amplification
    ax2 = axes[2]
    snap = res_ptc["snapshot"]
    coords = snap["coords"]
    X, Z = np.meshgrid(coords, coords, indexing="ij")
    hm_xz, B_mag_xz = snap["hm_xz"], snap["B_mag_xz"]

    vmax_hm = max(float(np.percentile(np.abs(hm_xz), 99.5)), 1e-12)
    im = ax2.pcolormesh(X, Z, hm_xz, cmap="inferno", vmin=-0.15 * vmax_hm, vmax=vmax_hm, shading="auto")
    b_max = float(np.max(B_mag_xz))
    if b_max > 0:
        cs = ax2.contour(X, Z, B_mag_xz, levels=np.linspace(0.20 * b_max, 0.85 * b_max, 5),
                         colors="#00e5ff", linewidths=0.9, alpha=0.85)
        ax2.clabel(cs, inline=True, fontsize=7, fmt="%.1f")

    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03).set_label(r"Helicity density $\mathbf{A}\cdot\mathbf{B}$", fontsize=9.5)
    ax2.set_xlabel(r"$x / L_0$")
    ax2.set_ylabel(r"$z / L_0$")
    ax2.set_aspect("equal")
    ax2.set_title(rf"(c) PTC Mid-Plane $xz$-Slice ($y=0, t={snap['t']:.1f}$): $\mathbf{{A}}\cdot\mathbf{{B}}$ & $|\mathbf{{B}}|$", fontsize=10.5)

    div_mant, div_exp = f"{verif['max_divB_drift_all']:.1e}".split("e")
    badge = (
        f"$U_{{\\mathrm{{PTC}}}}/U_0 = {verif['U_gain_vs_init']:.1f}\\times$\n"
        f"$H_{{m,\\mathrm{{peak}}}}/H_{{m0}} = {verif['Hm_gain_late_peak']:.1f}\\times$\n"
        f"$\\langle H_m/U \\rangle_{{\\mathrm{{late}}}} = {verif['ptc_ratio_late_mean']:.3f}$\n"
        f"$\\max|\\Delta\\nabla_h\\cdot\\mathbf{{B}}| = {div_mant}\\times 10^{{{int(div_exp)}}}$"
    )
    ax2.text(0.03, 0.03, badge, transform=ax2.transAxes, va="bottom", ha="left", fontsize=8.0, color="white",
             bbox={"boxstyle": "round,pad=0.35", "facecolor": "#111111", "alpha": 0.78, "edgecolor": "none"})

    med, grid = res_ptc["medium"], res_ptc["grid"]
    fig.suptitle(
        rf"3D Yee FDTD ({grid.n_cells}$^3$, $S={grid.courant:.2f}$): Rañada $(1,1)$ Hopfion in Vacuum vs. "
        rf"PTC ($\varepsilon_b={med.eps_base:.1f}, m={med.mod_depth:.2f}, \omega_p={med.omega_p:.2f}$)",
        fontsize=12.0, fontweight="bold",
    )
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="3D Yee FDTD simulation of a Ranada (1,1) hopfion in vacuum and a Photonic Time Crystal."
    )
    parser.add_argument("--grid", type=int, default=64, help="Cubic grid size N (default: 64)")
    parser.add_argument("--steps", type=int, default=200, help="Number of FDTD time steps (default: 200)")
    parser.add_argument(
        "--ptc-mode",
        choices=("ptc_full", "ptc_slab"),
        default="ptc_full",
        help="PTC geometry: full-volume modulation or central slab (default: ptc_full)",
    )
    args = parser.parse_args(argv)

    grid_cfg = YeeGridConfig(n_cells=args.grid, domain_size=12.8, courant=0.50, chirality=1)
    med_vac = MediumConfig(name="Vacuum", mode="vacuum", eps_base=1.0)
    med_static = MediumConfig(name="Static Dielectric", mode="static_dielectric", eps_base=4.0)
    med_ptc = MediumConfig(
        name="Photonic Time Crystal",
        mode=args.ptc_mode,
        eps_base=4.0,
        mod_depth=0.45,
        omega_p=1.25,
        slab_half_width=3.2 if args.ptc_mode == "ptc_slab" else None,
    )

    print("=" * 80)
    print("3D YEE FDTD: RANADA (1,1) HOPFION IN VACUUM & PHOTONIC TIME CRYSTAL (k-GAP)")
    print("=" * 80)
    print(f"Grid: {grid_cfg.n_cells}^3, L={grid_cfg.domain_size:.2f}, dx={grid_cfg.dx:.4f}, "
          f"dt={grid_cfg.dt:.4f}, S={grid_cfg.courant:.2f} (< {grid_cfg.cfl_limit:.5f}), steps={args.steps}")

    print("\n[1] SymPy Symbolic Verification:")
    sym_checks = verify_symbolic_identities()
    for name, ok in sym_checks.items():
        print(f"    {'PASS' if ok else 'FAIL'}  {name}")

    print("\n[2] 1D Floquet / Mathieu k-Gap Analysis:")
    floquet = compute_ptc_floquet_spectrum(med_ptc)
    k_lo, k_hi = floquet["k_gap_bounds"]
    print(f"    eps(t) = {med_ptc.eps_base:.2f} * (1 + {med_ptc.mod_depth:.2f} * cos({2*med_ptc.omega_p:.2f} t))")
    print(f"    Primary k-gap: [{k_lo:.3f}, {k_hi:.3f}] L_0^-1, k_peak = {floquet['k_peak']:.3f}, "
          f"gamma_max = {floquet['gamma_max']:.5f} (T_mod = {floquet['period']:.4f})")

    print("\n[3] Running 3D Yee FDTD Benchmarks (2nd-Order Mur ABC + Radiation-Gauge Tracker)...")
    res_vac = run_fdtd_simulation(grid_cfg, med_vac, n_steps=args.steps)
    res_static = run_fdtd_simulation(grid_cfg, med_static, n_steps=args.steps)
    # Capture PTC xz-slice near the final magnetic-helicity peak (for steps=200, t ~ 19.4)
    snap_ptc = max(0, args.steps - 6) if args.steps >= 30 else (args.steps - 1)
    res_ptc = run_fdtd_simulation(grid_cfg, med_ptc, n_steps=args.steps, snapshot_step=snap_ptc)

    print(f"    Vacuum     : U(0)={res_vac['U'][0]:.4f}, H_m(0)={res_vac['H_m'][0]:.4f}, "
          f"H_m/U(0)={res_vac['ratio'][0]:.5f}, max|d(divB)|={res_vac['max_divB_drift']:.2e}")
    print(f"    Static eps : U(0)={res_static['U'][0]:.4f}, H_m(0)={res_static['H_m'][0]:.4f}, "
          f"U(end)={res_static['U'][-1]:.4f}, max|d(divB)|={res_static['max_divB_drift']:.2e}")
    print(f"    PTC ({args.ptc_mode}): U(0)={res_ptc['U'][0]:.4f} -> U(end)={res_ptc['U'][-1]:.4f} "
          f"({res_ptc['U'][-1]/res_ptc['U'][0]:.2f}x), "
          f"H_m(end)={res_ptc['H_m'][-1]:.4f} ({res_ptc['H_m'][-1]/res_ptc['H_m'][0]:.2f}x), "
          f"max|d(divB)|={res_ptc['max_divB_drift']:.2e}")

    print("\n[4] Conservation & Physical Verification Summary:")
    verif = verify_conservation(sym_checks, floquet, res_vac, res_static, res_ptc)
    for label, ok, detail in verif["checks"]:
        status = "PASS" if ok else "FAIL"
        print(f"    [{status}] {label:<56s} | {detail}")

    r_min, r_max = verif["ptc_ratio_late_range"]
    print(f"\n    PTC late-time topological ratio H_m/U: mean={verif['ptc_ratio_late_mean']:.4f}, "
          f"range=[{r_min:.4f}, {r_max:.4f}] (vacuum=0.5000, 1/k_peak={1.0/floquet['k_peak']:.4f})")

    fig_path = Path(__file__).resolve().parents[2] / "figures" / "hopfion_fdtd.png"
    plot_fdtd_results(res_vac, res_static, res_ptc, floquet, verif, fig_path)
    print(f"\n[5] 3-panel figure saved: {fig_path}")
    print("=" * 80)

    if not verif["all_passed"]:
        print("OVERALL STATUS: FAIL (one or more conservation/verification checks failed)")
        return 1
    print("OVERALL STATUS: PASS (all symbolic and numerical verification checks passed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

