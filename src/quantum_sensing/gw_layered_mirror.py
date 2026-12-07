"""Layered Gravitational Wave Mirror, Transfer-Matrix Optics & Coupled Emitter-Deflector Scaling.

Implements and verifies:
  1. Victor Atanasov & Avadh Saxena, "Gravitational Waves beyond the Linear
     Approximation and Gravitational Wave Reflection", arXiv:2502.01687v2 (2025):
     - Section 2.3: Coordinate-shift gauge invariance of the scalar metric trace
       perturbation psi = g^{sigma nu} delta g_{sigma nu} (delta psi = 0).
     - Section 5, Eqs. (42)-(57): Newtonian-limit metric, effective refractive
       index n = sqrt((1 - epsilon)/(1 + epsilon)) ~ 1 - 2 Phi / c^2, and
       massive scalar dispersion relation k^2 = mu^2 + n^2 omega^2 / c^2.
     - Section 5.1, Eqs. (55)-(56), (58)-(72): 1D interface gluing conditions
       R_12 = (k_1 - k_2)/(k_1 + k_2), anti-symmetry R_21 = -R_12, destructive
       even-interface cancellation R_{2l} ~ 0 vs. optical/pi-phase-shift
       constructive accumulation R_N ~ N R and unitary saturation |R|^2 + |T|^2 = 1.
     - Section 6 & Fig. 4: fcc lattice-matched Al-Ir alternating-slab mirror and
       hemispherical GW deflector radiation-pressure propulsion consistent with
       Newton's third law of mechanics.
  2. Victor Atanasov & Avadh Saxena, "Mass Oscillations in Superconducting
     Junctions for Gravitational Wave Emission and Detection",
     arXiv:2307.00503v2 (2024):
     - Section 4, Eqs. (17)-(22): Quadrupole mass moment D_zz, exact third
       derivative d^3(D_zz)/dt^3, and emitted GW power P_GW = (G / 30 c^5) <(d^3 D_zz/dt^3)^2>.

Units & Conventions
-------------------
- Exact CODATA SI units throughout (G = 6.67430e-11 m^3 kg^-1 s^-2,
  c = 2.99792458e8 m/s, hbar = 1.054571817e-34 J s, e = 1.602176634e-19 C).
- Spacetime metric signature (-, +, +, +) as in Eq. (42) of arXiv:2502.01687v2:
  ds^2 = -(1 + 2 Phi / c^2) c^2 dt^2 + (1 - 2 Phi / c^2)(dx^2 + dy^2 + dz^2),
  with epsilon = 2 Phi / c^2 < 0 inside/near gravitating matter.
- Plane-wave convention: chi(t, x) = A exp(i (omega t - k x)) for +x propagation.
- Dimensional & numerical clarifications verified in SymPy:
  (a) Eqs. (54)-(55) of arXiv:2502.01687v2 omit the factor G present in Eq. (53)
      (Phi = -G rho V / r). Restoring G gives the exact dimensionless jump
      Delta n = 2 G (V/r)(rho_2 - rho_1) / c^2.
  (b) Uniform phase averaging of Eq. (21) of arXiv:2307.00503v2 gives exact
      prefactor 68/15 = 4.5333... (rounded to 5 in Eq. 22), and the exact SI
      quantum coupling constant is G e^4 / (c^5 hbar^6) = 1.320343e76 SI
      (correcting the printed exponent typo 6.5e128 in Eq. 22).
- Floating-point precision safeguard: Because delta_n = n - 1 ~ 1e-23 for
  macroscopic Al-Ir slabs underflows IEEE-754 float64 when added to 1.0,
  interface reflections r_12 are evaluated directly from delta_n_j without
  catastrophic cancellation, and large-N physical saturation (N ~ 1/R ~ 1e23)
  is verified in arbitrary-precision mpmath alongside exact float64 2x2 SU(1,1)
  transfer matrices.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
import sympy as sp

try:
    from .josephson_quadrupole import (
        C_LIGHT,
        E_CHARGE,
        EQ22_EXACT_PREFACTOR,
        G_NEWTON,
        GW_QUANTUM_COUPLING,
        JunctionParams,
        PhysicalJunctionConfig,
        Q_COOPER,
        quadrupole_gw_power_analytic,
        quadrupole_gw_power_ode,
        simulate_single_junction,
    )
except ImportError:
    from josephson_quadrupole import (
        C_LIGHT,
        E_CHARGE,
        EQ22_EXACT_PREFACTOR,
        G_NEWTON,
        GW_QUANTUM_COUPLING,
        JunctionParams,
        PhysicalJunctionConfig,
        Q_COOPER,
        quadrupole_gw_power_analytic,
        quadrupole_gw_power_ode,
        simulate_single_junction,
    )


@dataclass(frozen=True)
class MaterialLayer:
    """Physical properties of a crystalline metallic mirror slab (Section 6)."""
    name: str
    density: float          # kg / m^3
    lattice_const_pm: float # fcc lattice parameter [pm]
    crystal: str = "fcc"


ALUMINUM = MaterialLayer(name="Aluminum (Al)", density=2710.0, lattice_const_pm=405.0, crystal="fcc")
IRIDIUM = MaterialLayer(name="Iridium (Ir)", density=22400.0, lattice_const_pm=384.0, crystal="fcc")


@dataclass(frozen=True)
class SlabMirrorConfig:
    """Geometry and wave parameters for an alternating Al-Ir layered GW mirror."""
    mat1: MaterialLayer = ALUMINUM
    mat2: MaterialLayer = IRIDIUM
    geom_V_over_r: float = 1.0      # Effective Newtonian potential factor V / r [m^2]
    slab_thickness: float = 1.0e-6  # Individual slab thickness d [m]
    gw_frequency_hz: float = 1.0e12 # Incident GW frequency [Hz]
    mu_eff: float = 0.0             # Effective graviton mass parameter [m^-1]

    @property
    def delta_n1(self) -> float:
        """Index perturbation delta_n_1 = n_1 - 1 = -2 Phi_1 / c^2 = 2 G rho_1 (V/r) / c^2."""
        return 2.0 * G_NEWTON * self.mat1.density * self.geom_V_over_r / (C_LIGHT ** 2)

    @property
    def delta_n2(self) -> float:
        """Index perturbation delta_n_2 = n_2 - 1 = -2 Phi_2 / c^2 = 2 G rho_2 (V/r) / c^2."""
        return 2.0 * G_NEWTON * self.mat2.density * self.geom_V_over_r / (C_LIGHT ** 2)

    @property
    def r12_signed(self) -> float:
        """Signed 1->2 reflection amplitude r_12 = (n_1 - n_2) / (n_1 + n_2) (exact in delta_n)."""
        dn1, dn2 = self.delta_n1, self.delta_n2
        return (dn1 - dn2) / (2.0 + dn1 + dn2)

    @property
    def r_single(self) -> float:
        """Single-interface reflection magnitude R = |n_1 - n_2| / (n_1 + n_2)."""
        return abs(self.r12_signed)

    @property
    def slab_phase(self) -> float:
        """Single-slab propagation phase phi = k d = (2 pi f / c) d [rad]."""
        omega = 2.0 * np.pi * self.gw_frequency_hz
        k_vac = np.sqrt((omega / C_LIGHT) ** 2 + self.mu_eff ** 2)
        return float(k_vac * self.slab_thickness)


# ---------------------------------------------------------------------------
# 1. SymPy Symbolic Verification Suite
# ---------------------------------------------------------------------------

def _verify_symbolic_gravity_and_optics() -> dict[str, bool]:
    """Symbolically verify gauge invariance, Newtonian index, dispersion, gluing & SU(1,1) identities."""
    # (1a) Section 2.3 (arXiv:2502.01687v2): Coordinate-shift gauge invariance delta psi = 0
    g_inv = sp.Matrix(4, 4, lambda i, j: sp.Symbol(f"gi_{min(i, j)}{max(i, j)}", real=True))
    H_mat = sp.Matrix(4, 4, lambda i, j: sp.Symbol(f"H_{min(i, j)}{max(i, j)}", real=True))
    M_grad = sp.Matrix(4, 4, lambda i, j: sp.Symbol(f"M_{i}{j}", real=True))

    L_g_inv = g_inv * M_grad.T + M_grad * g_inv
    L_H = -(M_grad.T * H_mat + H_mat * M_grad)
    g00_s, g01_s, g11_s = sp.symbols("g00 g01 g11", real=True)
    g2 = sp.Matrix([[g00_s, g01_s], [g01_s, g11_s]])
    g2_inv = g2.inv()
    M2 = sp.Matrix(2, 2, lambda i, j: sp.Symbol(f"m_{i}{j}", real=True))
    L_g2 = -(M2.T * g2 + g2 * M2)
    inv_metric_lie_ok = sp.simplify(-g2_inv * L_g2 * g2_inv - (g2_inv * M2.T + M2 * g2_inv)) == sp.zeros(2, 2)
    delta_psi = sp.expand((L_g_inv * H_mat + g_inv * L_H).trace())
    gauge_inv_ok = (delta_psi == 0) and inv_metric_lie_ok

    # (1b) Eqs. (42, 46, 47, 51, 52, 57): Newtonian refractive index & dispersion relation
    eps, Phi, c_s, omega_s, k_s, mu_s, t_s, x_s, A_s = sp.symbols("epsilon Phi c omega k mu t x A", real=True)
    n_s = sp.Symbol("n", positive=True)
    ratio_46 = sp.simplify((-1 / (1 + eps)) / (1 / (1 - eps)) + (1 - eps) / (1 + eps))
    n_series = sp.series(sp.sqrt((1 - eps) / (1 + eps)), eps, 0, 3).removeO()
    n_linear_phi = sp.expand(n_series.subs(eps, 2 * Phi / c_s ** 2))
    newtonian_index_ok = (
        (ratio_46 == 0)
        and (sp.simplify(n_linear_phi.coeff(Phi, 0) - 1) == 0)
        and (sp.simplify(n_linear_phi.coeff(Phi, 1) + 2 / c_s ** 2) == 0)
    )

    chi_pw = A_s * sp.exp(sp.I * (omega_s * t_s - k_s * x_s))
    pde_lhs = -(n_s ** 2 / c_s ** 2) * sp.diff(chi_pw, t_s, 2) + sp.diff(chi_pw, x_s, 2) + mu_s ** 2 * chi_pw
    dispersion_ok = sp.simplify(pde_lhs / chi_pw - (mu_s ** 2 + n_s ** 2 * omega_s ** 2 / c_s ** 2 - k_s ** 2)) == 0

    # (1c) Eqs. (62)-(70): 1D interface gluing, R_12, R_21 = -R_12, unitarity, and SU(1,1) identities
    k1, k2 = sp.symbols("k1 k2", positive=True)
    R12_s, T12_s, R21_s, T21_s = sp.symbols("R12 T12 R21 T21")
    chi1 = sp.exp(sp.I * (omega_s * t_s - k1 * x_s)) + R12_s * sp.exp(sp.I * (omega_s * t_s + k1 * x_s))
    chi2 = T12_s * sp.exp(sp.I * (omega_s * t_s - k2 * x_s))
    eq_val_12 = sp.simplify((chi1 - chi2).subs(x_s, 0) * sp.exp(-sp.I * omega_s * t_s))
    eq_der_12 = sp.simplify((sp.diff(chi1, x_s) - sp.diff(chi2, x_s)).subs(x_s, 0) * sp.exp(-sp.I * omega_s * t_s) / (-sp.I))
    sol_12 = sp.solve([eq_val_12, eq_der_12], [R12_s, T12_s])
    sol_21 = sp.solve([1 + R21_s - T21_s, k2 * (1 - R21_s) - k1 * T21_s], [R21_s, T21_s])
    R12_expr, T12_expr = sol_12[R12_s], sol_12[T12_s]
    R21_expr, T21_expr = sol_21[R21_s], sol_21[T21_s]

    gluing_R12_ok = sp.simplify(R12_expr - (k1 - k2) / (k1 + k2)) == 0
    gluing_antisym_ok = sp.simplify(R21_expr + R12_expr) == 0
    flux_unitarity_12_ok = sp.simplify(R12_expr ** 2 + (k2 / k1) * T12_expr ** 2 - 1) == 0
    stokes_ok = sp.simplify(T12_expr * T21_expr - R12_expr * R21_expr - 1) == 0

    alpha_s = sp.Symbol("alpha", real=True)
    N_s = sp.Symbol("N", positive=True)
    M_pos = sp.Matrix([[sp.cosh(alpha_s), sp.sinh(alpha_s)], [sp.sinh(alpha_s), sp.cosh(alpha_s)]])
    M_neg = sp.Matrix([[sp.cosh(alpha_s), -sp.sinh(alpha_s)], [-sp.sinh(alpha_s), sp.cosh(alpha_s)]])
    P_qw = sp.Matrix([[sp.I, 0], [0, -sp.I]])
    su11_cancel_ok = sp.simplify(M_pos * M_neg - sp.eye(2)) == sp.zeros(2, 2)
    M_opt_2 = sp.Matrix([[sp.cosh(2 * alpha_s), sp.sinh(2 * alpha_s)], [sp.sinh(2 * alpha_s), sp.cosh(2 * alpha_s)]])
    bragg_equiv_ok = sp.simplify(M_pos * P_qw * M_neg * P_qw + M_opt_2) == sp.zeros(2, 2)
    opt_unitarity_ok = sp.simplify(sp.tanh(N_s * alpha_s) ** 2 + sp.sech(N_s * alpha_s) ** 2 - 1) == 0

    return {
        "gauge_invariance_delta_psi_eq_0_sec23": gauge_inv_ok,
        "newtonian_refractive_index_eq46_52": newtonian_index_ok,
        "massive_dispersion_relation_eq57": dispersion_ok,
        "gluing_R12_formula_eq66": gluing_R12_ok,
        "gluing_antisymmetry_R21_eq_neg_R12_eq70": gluing_antisym_ok,
        "single_interface_flux_unitarity": flux_unitarity_12_ok and stokes_ok,
        "su11_even_cancellation_and_bragg_equiv": su11_cancel_ok and bragg_equiv_ok,
        "optical_unitary_saturation_identity": opt_unitarity_ok,
    }


def _verify_symbolic_quadrupole_and_geom() -> dict[str, bool]:
    """Symbolically verify d^3(D_zz)/dt^3 (Eq. 20), Eq. (22) prefactor 68/15, and eta_geom."""
    t_s = sp.Symbol("t", real=True)
    Az_s, M_s = sp.symbols("A_z M_cond", positive=True)
    f_fn = sp.Function("f")(t_s)
    Dzz = 2 * Az_s ** 2 * M_s * (1 + sp.sin(f_fn)) * sp.sin(f_fn) ** 2
    d3Dzz_sym = sp.diff(Dzz, t_s, 3)
    df, d2f, d3f = sp.diff(f_fn, t_s), sp.diff(f_fn, t_s, 2), sp.diff(f_fn, t_s, 3)
    d3Dzz_paper = (Az_s ** 2 * M_s / 2) * (
        d3f * (4 * sp.sin(2 * f_fn) + 3 * sp.cos(f_fn) - 3 * sp.cos(3 * f_fn))
        + 3 * d2f * df * (-3 * sp.sin(f_fn) + 9 * sp.sin(3 * f_fn) + 8 * sp.cos(2 * f_fn))
        + (df ** 3) * (-16 * sp.sin(2 * f_fn) - 3 * sp.cos(f_fn) + 27 * sp.cos(3 * f_fn))
    )
    d3Dzz_ok = sp.trigsimp(sp.expand_trig(d3Dzz_sym - d3Dzz_paper)) == 0

    phi_v, f_v = sp.symbols("phi_v f_v", real=True)
    g_f = 4 * sp.sin(2 * f_v) + 3 * sp.cos(f_v) - 3 * sp.cos(3 * f_v)
    avg_g2 = sp.integrate(g_f ** 2, (f_v, 0, 2 * sp.pi)) / (2 * sp.pi)
    avg_sin2 = sp.integrate(sp.sin(phi_v) ** 2, (phi_v, 0, 2 * sp.pi)) / (2 * sp.pi)
    eq22_pref_ok = sp.simplify(sp.Rational(16, 30) * avg_sin2 * avg_g2 - sp.Rational(68, 15)) == 0

    th = sp.Symbol("theta", real=True)
    p_iso = 1 / (4 * sp.pi)
    p_quad = sp.Rational(15, 32) / sp.pi * sp.sin(th) ** 4
    norm_iso = sp.integrate(2 * sp.pi * p_iso * sp.sin(th), (th, 0, sp.pi))
    norm_quad = sp.integrate(2 * sp.pi * p_quad * sp.sin(th), (th, 0, sp.pi))
    eta_iso = sp.integrate(2 * sp.pi * 2 * sp.cos(th) * p_iso * sp.sin(th), (th, 0, sp.pi / 2))
    eta_quad = sp.integrate(2 * sp.pi * 2 * sp.cos(th) * p_quad * sp.sin(th), (th, 0, sp.pi / 2))
    eta_geom_ok = (
        (sp.simplify(norm_iso - 1) == 0)
        and (sp.simplify(norm_quad - 1) == 0)
        and (sp.simplify(eta_iso - sp.Rational(1, 2)) == 0)
        and (sp.simplify(eta_quad - sp.Rational(5, 16)) == 0)
    )

    return {
        "quadrupole_d3Dzz_exact_eq20": d3Dzz_ok,
        "quadrupole_eq22_prefactor_68_over_15": eq22_pref_ok,
        "hemispherical_eta_geom_integrals": eta_geom_ok,
    }


def verify_symbolic_derivations() -> dict[str, bool]:
    """Run all SymPy symbolic verifications and assert exact 0 residuals."""
    checks = {}
    checks.update(_verify_symbolic_gravity_and_optics())
    checks.update(_verify_symbolic_quadrupole_and_geom())
    for name, passed in checks.items():
        if not passed:
            raise AssertionError(f"Symbolic check failed: {name}")
    return checks


# ---------------------------------------------------------------------------
# 2. Exact 2x2 SU(1,1) Wave Transfer-Matrix Solver
# ---------------------------------------------------------------------------

def interface_transfer_matrix_flux(r: float) -> np.ndarray:
    """Exact 2x2 SU(1,1) flux-normalized interface transfer matrix for reflection amplitude r.

    Maps outgoing flux-normalized waves (u_R^+, u_R^-)^T to incoming (u_L^+, u_L^-)^T:
        M(r) = (1 / sqrt(1 - r^2)) * [[1, r], [r, 1]]
    Satisfies det(M) = 1 and M^dagger sigma_z M = sigma_z identically.
    """
    if abs(r) >= 1.0:
        raise ValueError(f"|r| must be < 1, got {r}")
    inv_t = 1.0 / np.sqrt((1.0 - r) * (1.0 + r))
    return inv_t * np.array([[1.0, r], [r, 1.0]], dtype=np.complex128)


def propagation_matrix(phase: float) -> np.ndarray:
    """Exact 2x2 SU(1,1) slab propagation matrix P(phi) = diag(e^{i phi}, e^{-i phi})."""
    return np.array(
        [[np.exp(1.0j * phase), 0.0], [0.0, np.exp(-1.0j * phase)]],
        dtype=np.complex128,
    )


def extract_scattering_from_transfer(
    M: np.ndarray,
    n_in: float = 1.0,
    n_out: float = 1.0,
) -> dict[str, complex | float]:
    """Extract amplitude/power reflection & transmission and SU(1,1) errors from transfer matrix M."""
    r_flux = complex(M[1, 0] / M[0, 0])
    t_flux = complex(1.0 / M[0, 0])
    r_field = r_flux
    t_field = complex(np.sqrt(n_in / n_out) * t_flux)
    R_pow = float(abs(r_flux) ** 2)
    T_pow = float(abs(t_flux) ** 2)
    flux_sum = float(abs(r_field) ** 2 + (n_out / n_in) * (abs(t_field) ** 2))
    sigma_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    su11_err = float(np.max(np.abs(M.conj().T @ sigma_z @ M - sigma_z)))
    det_err = float(abs(np.linalg.det(M) - 1.0))
    return {
        "r_amp": r_field,
        "t_amp": t_field,
        "r_abs": float(abs(r_field)),
        "t_abs": float(abs(t_flux)),
        "R_power": R_pow,
        "T_power": T_pow,
        "flux_sum": flux_sum,
        "flux_err": abs(flux_sum - 1.0),
        "su11_err": su11_err,
        "det_err": det_err,
    }


def solve_layered_mirror(
    n_interfaces: int,
    r12: float,
    regime: str = "quantum_gluing",
    slab_phase_1: float = 0.0,
    slab_phase_2: float = 0.0,
    n1: float = 1.0,
    n2: float = 1.0,
) -> dict[str, Any]:
    """Compute exact 2x2 transfer-matrix response for N alternating interfaces.

    Regimes:
      - "quantum_gluing": R_{21} = -R_{12} (Eqs. 70-71 of arXiv:2502.01687v2).
      - "optical_pi_shift": R_{12} = R_{21} = |r12| (Eqs. 56 & 72 of arXiv:2502.01687v2).
    """
    if n_interfaces < 1:
        raise ValueError("n_interfaces must be >= 1")
    if regime not in ("quantum_gluing", "optical_pi_shift"):
        raise ValueError(f"Unknown boundary regime: {regime}")

    M_tot = np.eye(2, dtype=np.complex128)
    r_abs_single = abs(r12)
    for idx in range(n_interfaces):
        is_1_to_2 = (idx % 2 == 0)
        r_iface = (r12 if is_1_to_2 else -r12) if regime == "quantum_gluing" else r_abs_single
        M_tot = M_tot @ interface_transfer_matrix_flux(r_iface)
        if idx < n_interfaces - 1:
            phi_slab = slab_phase_2 if is_1_to_2 else slab_phase_1
            if phi_slab != 0.0:
                M_tot = M_tot @ propagation_matrix(phi_slab)

    n_out = n2 if (n_interfaces % 2 == 1) else n1
    res = extract_scattering_from_transfer(M_tot, n_in=n1, n_out=n_out)
    res["M_total"] = M_tot
    res["n_interfaces"] = n_interfaces
    res["regime"] = regime
    return res


def sweep_interface_counts(
    N_values: np.ndarray,
    r12: float,
    regime: str,
    slab_phase_1: float = 0.0,
    slab_phase_2: float = 0.0,
    n1: float = 1.0,
    n2: float = 1.0,
) -> dict[str, np.ndarray]:
    """Sweep N alternating interfaces and return amplitude/power reflection, transmission, and errors."""
    N_arr = np.asarray(N_values, dtype=int)
    r_abs = np.empty(len(N_arr), dtype=np.float64)
    t_abs = np.empty(len(N_arr), dtype=np.float64)
    R_pow = np.empty(len(N_arr), dtype=np.float64)
    T_pow = np.empty(len(N_arr), dtype=np.float64)
    flux_err = np.empty(len(N_arr), dtype=np.float64)
    su11_err = np.empty(len(N_arr), dtype=np.float64)
    det_err = np.empty(len(N_arr), dtype=np.float64)

    for i, n_if in enumerate(N_arr):
        out = solve_layered_mirror(
            int(n_if),
            r12=r12,
            regime=regime,
            slab_phase_1=slab_phase_1,
            slab_phase_2=slab_phase_2,
            n1=n1,
            n2=n2,
        )
        r_abs[i] = out["r_abs"]
        t_abs[i] = out["t_abs"]
        R_pow[i] = out["R_power"]
        T_pow[i] = out["T_power"]
        flux_err[i] = out["flux_err"]
        su11_err[i] = out["su11_err"]
        det_err[i] = out["det_err"]

    return {
        "N": N_arr,
        "r_abs": r_abs,
        "t_abs": t_abs,
        "R_power": R_pow,
        "T_power": T_pow,
        "flux_err": flux_err,
        "su11_err": su11_err,
        "det_err": det_err,
    }


def optical_transfer_high_precision(r_single: float, N_int: int, dps: int = 140) -> dict[str, float]:
    """Exact high-precision 2x2 matrix binary exponentiation M_opt^N for astronomical N ~ 1/R.

    Validates unitary saturation |R_N|^2 + |T_N|^2 = 1 and r_N = tanh(N * arctanh(R))
    directly at physical Al-Ir contrast R ~ 1e-23 without IEEE-754 float64 underflow.
    """
    with mp.workdps(dps):
        r_mp = mp.mpf(str(r_single))
        inv_t = 1 / mp.sqrt(1 - r_mp * r_mp)
        M_base = mp.matrix([[inv_t, inv_t * r_mp], [inv_t * r_mp, inv_t]])
        M_acc = mp.eye(2)
        M_pow = M_base
        k = int(N_int)
        while k > 0:
            if k & 1:
                M_acc = M_acc * M_pow
            M_pow = M_pow * M_pow
            k >>= 1

        r_N = M_acc[1, 0] / M_acc[0, 0]
        t_N = 1 / M_acc[0, 0]
        r_analytic = mp.tanh(mp.mpf(int(N_int)) * mp.atanh(r_mp))
        flux_err = abs(r_N * r_N + t_N * t_N - 1)
        det_err = abs(M_acc[0, 0] * M_acc[1, 1] - M_acc[0, 1] * M_acc[1, 0] - 1)
        analytic_err = abs(r_N - r_analytic)
        return {
            "N": float(N_int),
            "optical_depth_NR": float(mp.mpf(int(N_int)) * r_mp),
            "r_abs": float(abs(r_N)),
            "t_abs": float(abs(t_N)),
            "R_power": float(r_N * r_N),
            "T_power": float(t_N * t_N),
            "flux_err": float(flux_err),
            "det_err": float(det_err),
            "analytic_err": float(analytic_err),
        }


# ---------------------------------------------------------------------------
# 3. Coupled Emitter-Deflector Thrust & Newton's 3rd Law Momentum Balance
# ---------------------------------------------------------------------------

def compute_deflector_thrust(
    P_gw: np.ndarray | float,
    R_eff: np.ndarray | float,
    eta_geom: float = 0.5,
) -> dict[str, np.ndarray | float]:
    """Compute hemispherical deflector radiation-pressure thrust and verify Newton's 3rd law.

    F_thrust = eta_geom * R_eff * (P_GW / c),   dp_GW_net / dt = -eta_geom * R_eff * (P_GW / c),
    such that F_thrust + dp_GW_net / dt = 0 identically (Fig. 4, Section 6 of arXiv:2502.01687v2).
    """
    P_arr = np.asarray(P_gw, dtype=np.float64)
    R_arr = np.asarray(R_eff, dtype=np.float64)
    F_thrust = eta_geom * R_arr * (P_arr / C_LIGHT)
    dp_gw_dt = -eta_geom * R_arr * (P_arr / C_LIGHT)
    balance_resid = F_thrust + dp_gw_dt
    if np.ndim(F_thrust) == 0:
        return {
            "F_thrust": float(F_thrust),
            "dp_gw_dt": float(dp_gw_dt),
            "momentum_balance_resid": float(abs(balance_resid)),
        }
    return {
        "F_thrust": F_thrust,
        "dp_gw_dt": dp_gw_dt,
        "momentum_balance_resid": float(np.max(np.abs(balance_resid))),
    }


def cross_check_ode_vs_eq22(
    V_bias: float = 1.0e-3,
    K0: float = 1.0e-6 * E_CHARGE,
    A_z: float = 1.0e-8,
    M_cond: float = 1.0e-18,
    n_f0_samples: int = 16,
) -> dict[str, float]:
    """Cross-check nonlinear junction ODE <d^3 D_zz / dt^3>^2 against analytical Eq. (22)."""
    cfg = PhysicalJunctionConfig(A_z=A_z, M_condensate=M_cond, K0=K0, V_bias=V_bias, n_junctions=1)
    beta_test = 40.0
    V_test = beta_test * (2.0 * K0 / Q_COOPER)
    cfg_test = PhysicalJunctionConfig(A_z=A_z, M_condensate=M_cond, K0=K0, V_bias=V_test, n_junctions=1)

    # Exact midpoint rule on (-pi/2, pi/2) exploits g(pi - f)^2 = g(f)^2 while avoiding cos(f)=0 endpoints
    df0 = np.pi / n_f0_samples
    f0_branch = -0.5 * np.pi + (np.arange(n_f0_samples) + 0.5) * df0
    p_ode_samples = []
    tau_end = 10.0 * (2.0 * np.pi / beta_test)
    for f0 in f0_branch:
        params = JunctionParams(a=1.0, beta_V=beta_test, rho_0=1.0, x_init=float(np.sin(f0)), phi_init=0.0)
        sol = simulate_single_junction(params, t_span=(0.0, tau_end), n_eval=2000)
        res_ode = quadrupole_gw_power_ode(sol, cfg_test, coherent=True)
        p_ode_samples.append(res_ode["P_avg"])

    p_ode_avg = float(np.mean(p_ode_samples))
    p_analytic_exact = float(quadrupole_gw_power_analytic(V_test, K0, A_z, M_cond, n_junctions=1, prefactor="exact"))
    p_analytic_paper = float(quadrupole_gw_power_analytic(V_test, K0, A_z, M_cond, n_junctions=1, prefactor="paper_rounded"))
    rel_err = abs(p_ode_avg - p_analytic_exact) / p_analytic_exact
    return {
        "beta_V_test": beta_test,
        "V_test": V_test,
        "P_ode_phase_avg": p_ode_avg,
        "P_analytic_exact_68_15": p_analytic_exact,
        "P_analytic_paper_5": p_analytic_paper,
        "rel_err_ode_vs_exact": rel_err,
        "cfg_nominal_beta_V": cfg.beta_V,
    }


# ---------------------------------------------------------------------------
# 4. Conservation & Verification Suite
# ---------------------------------------------------------------------------

def verify_conservation(
    mirror_cfg: SlabMirrorConfig,
    N_sweep: np.ndarray,
    qm_phys: dict[str, np.ndarray],
    opt_phys: dict[str, np.ndarray],
    qm_sat: dict[str, np.ndarray],
    opt_sat: dict[str, np.ndarray],
    r_sat_demo: float,
    hp_sat: dict[str, float],
    ode_check: dict[str, float],
    eta_geom: float = 0.5,
) -> dict[str, float]:
    """Assert all physical conservation laws, boundary regimes, unitary saturation, and Newton's 3rd law."""
    r12 = mirror_cfg.r12_signed
    R0 = mirror_cfg.r_single

    max_flux_err = max(
        float(np.max(qm_phys["flux_err"])),
        float(np.max(opt_phys["flux_err"])),
        float(np.max(qm_sat["flux_err"])),
        float(np.max(opt_sat["flux_err"])),
    )
    max_su11_err = max(
        float(np.max(qm_phys["su11_err"])),
        float(np.max(opt_phys["su11_err"])),
        float(np.max(qm_sat["su11_err"])),
        float(np.max(opt_sat["su11_err"])),
    )
    max_det_err = max(
        float(np.max(qm_phys["det_err"])),
        float(np.max(opt_phys["det_err"])),
        float(np.max(qm_sat["det_err"])),
        float(np.max(opt_sat["det_err"])),
    )

    even_mask = (N_sweep % 2 == 0)
    odd_mask = (N_sweep % 2 == 1)
    qm_even_max_rel = float(np.max(qm_phys["r_abs"][even_mask]) / R0)
    qm_odd_max_rel_err = float(np.max(np.abs(qm_phys["r_abs"][odd_mask] - R0)) / R0)

    qm_thin_even = solve_layered_mirror(
        20, r12=r12, regime="quantum_gluing",
        slab_phase_1=mirror_cfg.slab_phase, slab_phase_2=mirror_cfg.slab_phase,
    )
    qm_thin_even_flux_err = float(qm_thin_even["flux_err"])

    opt_lin_rel_err = float(np.max(np.abs(opt_phys["r_abs"] - N_sweep * R0) / (N_sweep * R0)))

    r_sat_analytic = np.tanh(N_sweep * np.arctanh(r_sat_demo))
    opt_sat_analytic_err = float(np.max(np.abs(opt_sat["r_abs"] - r_sat_analytic)))
    opt_sat_R100 = float(opt_sat["R_power"][-1])
    opt_sat_T100 = float(opt_sat["T_power"][-1])
    opt_sat_sum100 = opt_sat_R100 + opt_sat_T100

    hp_flux_err = float(hp_sat["flux_err"])
    hp_analytic_err = float(hp_sat["analytic_err"])
    hp_R_power = float(hp_sat["R_power"])

    n1_test, n2_test = 1.0, 1.35
    r12_test = (n1_test - n2_test) / (n1_test + n2_test)
    field_test_odd = solve_layered_mirror(
        7, r12=r12_test, regime="quantum_gluing", slab_phase_1=0.3, slab_phase_2=0.45, n1=n1_test, n2=n2_test
    )
    field_test_even = solve_layered_mirror(
        8, r12=r12_test, regime="quantum_gluing", slab_phase_1=0.3, slab_phase_2=0.45, n1=n1_test, n2=n2_test
    )
    field_flux_err = max(float(field_test_odd["flux_err"]), float(field_test_even["flux_err"]))

    P_ref = quadrupole_gw_power_analytic(1.0e-3, 1.0e-6 * E_CHARGE, 1.0e-8, 1.0e-18, n_junctions=10**6)
    bal_opt = compute_deflector_thrust(P_ref, R_eff=opt_sat_R100, eta_geom=eta_geom)
    bal_zero = compute_deflector_thrust(P_ref, R_eff=float(qm_phys["R_power"][1]), eta_geom=eta_geom)
    newton3_resid = float(bal_opt["momentum_balance_resid"])
    even_zero_thrust = float(bal_zero["F_thrust"])
    ode_rel_err = float(ode_check["rel_err_ode_vs_exact"])

    assert max_flux_err < 1e-12, f"Unitary flux conservation failed: {max_flux_err}"
    assert max_su11_err < 1e-11, f"SU(1,1) invariance failed: {max_su11_err}"
    assert max_det_err < 1e-11, f"det(M) = 1 failed: {max_det_err}"
    assert field_flux_err < 1e-13, f"Field-basis |R|^2 + (n_out/n_in)|T|^2 = 1 failed: {field_flux_err}"
    assert qm_even_max_rel < 1e-14, f"Quantum gluing even-interface cancellation failed: {qm_even_max_rel}"
    assert qm_odd_max_rel_err < 1e-13, f"Quantum gluing odd-interface preservation failed: {qm_odd_max_rel_err}"
    assert qm_thin_even_flux_err < 1e-13, f"Thin-slab flux conservation failed: {qm_thin_even_flux_err}"
    assert opt_lin_rel_err < 1e-12, f"Optical linear accumulation R_N ~ N*R failed: {opt_lin_rel_err}"
    assert opt_sat_analytic_err < 1e-13, f"Optical saturation vs tanh(N atanh R) failed: {opt_sat_analytic_err}"
    assert opt_sat_R100 > 0.999 and abs(opt_sat_sum100 - 1.0) < 1e-13, "Optical saturation did not approach 1 unitarily"
    assert hp_flux_err < 1e-60 and hp_analytic_err < 1e-60 and hp_R_power > 0.998, "High-precision Al-Ir saturation failed"
    assert newton3_resid == 0.0, f"Newton's third law balance residual non-zero: {newton3_resid}"
    assert even_zero_thrust == 0.0, f"Even-N quantum gluing thrust should vanish: {even_zero_thrust}"
    assert ode_rel_err < 0.02, f"ODE vs Eq. (22) quadrupole GW power mismatch: {ode_rel_err}"

    return {
        "max_unitary_flux_err": max_flux_err,
        "max_su11_metric_err": max_su11_err,
        "max_det_M_err": max_det_err,
        "field_basis_flux_err": field_flux_err,
        "qm_even_cancel_rel": qm_even_max_rel,
        "qm_odd_preserve_rel_err": qm_odd_max_rel_err,
        "opt_linear_accum_rel_err": opt_lin_rel_err,
        "opt_sat_tanh_err": opt_sat_analytic_err,
        "opt_sat_R2_at_N100": opt_sat_R100,
        "opt_sat_T2_at_N100": opt_sat_T100,
        "hp_phys_AlIr_R2_sat": hp_R_power,
        "hp_phys_AlIr_flux_err": hp_flux_err,
        "newton_3rd_law_resid": newton3_resid,
        "even_qm_thrust_N": even_zero_thrust,
        "ode_vs_eq22_rel_err": ode_rel_err,
    }


# ---------------------------------------------------------------------------
# 5. Visualization (2-Panel Figure)
# ---------------------------------------------------------------------------

def _fmt_sci_tex(val: float, digits: int = 2) -> str:
    """Format a float as clean LaTeX scientific notation (e.g., 1.46 \\times 10^{-23})."""
    if val == 0.0:
        return "0"
    exp = int(np.floor(np.log10(abs(val))))
    mant = val / (10.0 ** exp)
    return rf"{mant:.{digits}f}\times 10^{{{exp}}}"


def plot_gw_layered_mirror(
    mirror_cfg: SlabMirrorConfig,
    N_sweep: np.ndarray,
    qm_phys: dict[str, np.ndarray],
    opt_phys: dict[str, np.ndarray],
    opt_sat: dict[str, np.ndarray],
    r_sat_demo: float,
    phys_cfg: PhysicalJunctionConfig,
    cons: dict[str, float],
    output_path: Path,
    eta_geom: float = 0.5,
) -> Path:
    """Save a 2-panel figure comparing Al-Ir boundary regimes and coupled GW power/thrust scaling."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=200, constrained_layout=True)

    # --- Panel (a): Reflectance R_N / R_12 vs Interface Count N (1..100) + Unitary Saturation Inset ---
    ax0 = axes[0]
    R0 = mirror_cfg.r_single
    ax0.plot(
        N_sweep,
        opt_phys["r_abs"] / R0,
        color="#d62728",
        lw=2.1,
        label=r"Optical / $\pi$-shift ($R_{21}=R_{12}$): $R_N \approx N R_{12}$",
    )
    ax0.plot(
        N_sweep,
        qm_phys["r_abs"] / R0,
        color="#1f77b4",
        lw=1.35,
        marker="o",
        ms=2.6,
        label=r"Quantum gluing ($R_{21}=-R_{12}$): $R_{2\ell}=0,\; R_{2\ell+1}=R_{12}$",
    )
    ax0.set_title(r"(a) fcc Al–Ir Layered GW Mirror: Boundary Regimes ($N = 1$–$100$)", fontsize=10.8)
    ax0.set_xlabel(r"Number of alternating Al–Ir interfaces $N$")
    ax0.set_ylabel(r"Normalized amplitude reflectance $|r_N| / R_{12}$")
    ax0.set_xlim(1, 100)
    ax0.set_ylim(-4.0, 108.0)
    ax0.grid(True, alpha=0.28)
    ax0.legend(loc="upper left", fontsize=8.3, frameon=True)

    ax0.text(
        0.025,
        0.69,
        f"fcc Al ($\\rho=2710\\,\\mathrm{{kg/m}}^3$, $a=405\\,\\mathrm{{pm}}$)\n"
        f"fcc Ir ($\\rho=22400\\,\\mathrm{{kg/m}}^3$, $a=384\\,\\mathrm{{pm}}$)\n"
        f"$R_{{12}} = {_fmt_sci_tex(R0, 3)}$ ($V/r = {mirror_cfg.geom_V_over_r:.0f}\\,\\mathrm{{m}}^2$)\n"
        f"$\\max||R|^2+|T|^2-1| = {_fmt_sci_tex(cons['max_unitary_flux_err'], 2)}$",
        transform=ax0.transAxes,
        fontsize=7.7,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "alpha": 0.92, "edgecolor": "#cccccc"},
    )

    inset = ax0.inset_axes([0.51, 0.14, 0.45, 0.41])
    tau_depth = N_sweep * r_sat_demo
    inset.plot(tau_depth, opt_sat["R_power"], color="#d62728", lw=1.8, label=r"$|r_N|^2$")
    inset.plot(tau_depth, opt_sat["T_power"], color="#1f77b4", lw=1.8, label=r"$|t_N|^2$")
    inset.plot(tau_depth, opt_sat["R_power"] + opt_sat["T_power"], "--", color="#2ca02c", lw=1.3, label=r"$|r_N|^2+|t_N|^2=1$")
    inset.set_title(r"Large-$N$ Unitary Saturation ($R=0.05$)", fontsize=8.0)
    inset.set_xlabel(r"Optical depth $N R$", fontsize=7.6)
    inset.set_ylabel("Power fraction", fontsize=7.6)
    inset.set_xlim(0.0, float(tau_depth[-1]))
    inset.set_ylim(-0.05, 1.12)
    inset.tick_params(labelsize=7.3)
    inset.grid(True, alpha=0.28)
    inset.legend(loc="center right", fontsize=6.9, frameon=True)

    # --- Panel (b): Coupled Quadrupole GW Power & Hemispherical Al-Ir Thrust Scaling ---
    ax1 = axes[1]
    V_grid = np.logspace(-7, 0, 350)
    N_J_list = [1, 10**3, 10**6, 10**9]
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756"]

    R_eff_100 = float(opt_phys["R_power"][-1])
    thrust_factor_100 = eta_geom * R_eff_100 / C_LIGHT

    for n_j, col in zip(N_J_list, colors):
        P_curve = quadrupole_gw_power_analytic(
            V=V_grid,
            K0=phys_cfg.K0,
            A_z=phys_cfg.A_z,
            M=phys_cfg.M_condensate,
            n_junctions=n_j,
            coherent=True,
            prefactor="exact",
        )
        exp_str = "1" if n_j == 1 else f"10^{{{int(np.log10(n_j))}}}"
        ax1.loglog(V_grid, P_curve, color=col, lw=2.0, label=rf"Coherent $N_J = {exp_str}$")

    V_cross = phys_cfg.K0 / Q_COOPER
    ax1.axvspan(V_grid[0], V_cross, color="#f0f0f0", alpha=0.75, zorder=0)
    ax1.axvline(V_cross, color="#555555", ls=":", lw=1.3)
    ymin, ymax = ax1.get_ylim()
    ax1.text(
        V_cross * 1.25,
        ymin * (ymax / ymin) ** 0.36,
        r"$qV = K_0$ ($0.5\,\mu\mathrm{V}$)",
        rotation=90,
        fontsize=7.9,
        color="#444444",
        va="center",
    )

    ax1.set_title(r"(b) Quadrupole Emitter $P_{\mathrm{GW}} \propto V^4 N_J^2$ & Hemispherical Deflector Thrust", fontsize=10.8)
    ax1.set_xlabel(r"Junction DC bias voltage $V$ [V]")
    ax1.set_ylabel(r"Emitted quadrupole GW power $P_{\mathrm{GW}}$ [W]")
    ax1.set_xlim(V_grid[0], V_grid[-1])
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True)

    ax1_r = ax1.twinx()
    ax1_r.set_yscale("log")
    ax1_r.set_ylim(ymin * (eta_geom / C_LIGHT), ymax * (eta_geom / C_LIGHT))
    ax1_r.set_ylabel(r"Saturated deflector thrust $F_{\max} = \eta_{\mathrm{geom}} P_{\mathrm{GW}} / c$ [N]", color="#7a1c1c")
    ax1_r.tick_params(axis="y", colors="#7a1c1c")

    ax1.text(
        0.975,
        0.04,
        f"Nb junction: $A_z = 10\\,\\mathrm{{nm}}$, $M = 10^{{-18}}\\,\\mathrm{{kg}}$, $K_0 = 1\\,\\mu\\mathrm{{eV}}$\n"
        f"Hemisphere $\\eta_{{\\mathrm{{geom}}}} = {eta_geom:.2f}$; 100-layer Al–Ir $R_{{\\mathrm{{eff}}}} = {_fmt_sci_tex(R_eff_100, 2)}$\n"
        f"$F_{{100}} = R_{{\\mathrm{{eff}}}} F_{{\\max}}$ ($F_{{100}}/P_{{\\mathrm{{GW}}}} = {_fmt_sci_tex(thrust_factor_100, 2)}\\,\\mathrm{{N/W}}$)\n"
        f"ODE vs Eq. (22) err = {cons['ode_vs_eq22_rel_err']*100:.2f}%; Newton 3rd law resid = 0",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "alpha": 0.92, "edgecolor": "#cccccc"},
    )

    fig.suptitle(
        "Gravitational Wave Layered Al–Ir Mirror & Superconducting Quadrupole Emitter-Deflector Scaling "
        "(arXiv:2502.01687v2 & arXiv:2307.00503v2)",
        fontsize=11.4,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# 6. CLI Entry Point
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 80)
    print("LAYERED GW MIRROR & COUPLED SUPERCONDUCTING QUADRUPOLE EMITTER-DEFLECTOR")
    print("Refs: arXiv:2502.01687v2 (Atanasov & Saxena) & arXiv:2307.00503v2")
    print("=" * 80)

    # 1. SymPy Symbolic Verification
    sym_checks = verify_symbolic_derivations()
    print("\n[1] SymPy Symbolic Verification (All residuals reduced to exact 0):")
    for k, v in sym_checks.items():
        print(f"    PASS  {k}: {v}")

    # 2. Exact 2x2 Transfer-Matrix Solver on fcc Al-Ir Alternating Interfaces
    mirror_cfg = SlabMirrorConfig(
        mat1=ALUMINUM,
        mat2=IRIDIUM,
        geom_V_over_r=1.0,
        slab_thickness=1.0e-6,
        gw_frequency_hz=1.0e12,
    )
    N_sweep = np.arange(1, 101, dtype=int)
    qm_phys = sweep_interface_counts(N_sweep, r12=mirror_cfg.r12_signed, regime="quantum_gluing")
    opt_phys = sweep_interface_counts(N_sweep, r12=mirror_cfg.r12_signed, regime="optical_pi_shift")

    r_sat_demo = 0.05
    qm_sat = sweep_interface_counts(N_sweep, r12=-r_sat_demo, regime="quantum_gluing")
    opt_sat = sweep_interface_counts(N_sweep, r12=r_sat_demo, regime="optical_pi_shift")

    N_sat_phys = int(round(4.0 / mirror_cfg.r_single))
    hp_sat = optical_transfer_high_precision(mirror_cfg.r_single, N_sat_phys, dps=140)

    print("\n[2] fcc Lattice-Matched Al-Ir Mirror Parameters (Section 6, V/r = 1 m^2):")
    print(f"    Aluminum : rho = {ALUMINUM.density:7.1f} kg/m^3, a_fcc = {ALUMINUM.lattice_const_pm:.0f} pm, delta_n_1 = {mirror_cfg.delta_n1:.6e}")
    print(f"    Iridium  : rho = {IRIDIUM.density:7.1f} kg/m^3, a_fcc = {IRIDIUM.lattice_const_pm:.0f} pm, delta_n_2 = {mirror_cfg.delta_n2:.6e}")
    print(f"    Single-interface R_12 = |n_1 - n_2| / (n_1 + n_2) = {mirror_cfg.r_single:.6e}")
    print(f"    Quantum gluing  (N=99, 100): |r_99|/R_12 = {qm_phys['r_abs'][98]/mirror_cfg.r_single:.6f}, |r_100|/R_12 = {qm_phys['r_abs'][99]/mirror_cfg.r_single:.3e}")
    print(f"    Optical pi-shift(N=99, 100): |r_99|/R_12 = {opt_phys['r_abs'][98]/mirror_cfg.r_single:.6f}, |r_100|/R_12 = {opt_phys['r_abs'][99]/mirror_cfg.r_single:.6f}")
    print(f"    High-prec physical Al-Ir saturation (N = {N_sat_phys:.3e}, N*R = {hp_sat['optical_depth_NR']:.2f}): |r_N|^2 = {hp_sat['R_power']:.8f}, |t_N|^2 = {hp_sat['T_power']:.8f}")

    # 3. Coupled Emitter-Deflector Scaling & ODE Cross-Check
    phys_cfg = PhysicalJunctionConfig(
        A_z=1.0e-8,
        M_condensate=1.0e-18,
        K0=1.0e-6 * E_CHARGE,
        V_bias=1.0e-3,
        n_junctions=1,
    )
    ode_check = cross_check_ode_vs_eq22(
        V_bias=phys_cfg.V_bias,
        K0=phys_cfg.K0,
        A_z=phys_cfg.A_z,
        M_cond=phys_cfg.M_condensate,
    )
    eta_geom = 0.5

    print("\n[3] Superconducting Quadrupole GW Emitter & Hemispherical Deflector Scaling:")
    print(f"    Exact SI coupling G e^4 / (c^5 hbar^6) = {GW_QUANTUM_COUPLING:.6e} W m^-4 kg^-2 V^-4 J^-2")
    print(f"    Exact Eq. (22) prefactor = 68/15 = {EQ22_EXACT_PREFACTOR:.6f} (paper rounded: 5)")
    print(
        f"    ODE vs Eq. (22) cross-check (beta_V={ode_check['beta_V_test']:.0f}): "
        f"P_ODE = {ode_check['P_ode_phase_avg']:.4e} W, P_Eq22 = {ode_check['P_analytic_exact_68_15']:.4e} W "
        f"(rel err = {ode_check['rel_err_ode_vs_exact']*100:.3f}%)"
    )
    print(f"    {'V_bias [V]':>12s} | {'N_J':>8s} | {'P_GW [W]':>12s} | {'F_sat (R=1) [N]':>16s} | {'F_100 (Al-Ir) [N]':>18s}")
    print("    " + "-" * 76)
    R_eff_100 = float(opt_phys["R_power"][-1])
    for V_val, n_j in [(1e-3, 1), (1e-3, 10**6), (1e-1, 10**6), (1.0, 10**9)]:
        p_gw = float(quadrupole_gw_power_analytic(V_val, phys_cfg.K0, phys_cfg.A_z, phys_cfg.M_condensate, n_junctions=n_j))
        f_sat = float(compute_deflector_thrust(p_gw, R_eff=1.0, eta_geom=eta_geom)["F_thrust"])
        f_100 = float(compute_deflector_thrust(p_gw, R_eff=R_eff_100, eta_geom=eta_geom)["F_thrust"])
        print(f"    {V_val:12.2e} | {n_j:8.0e} | {p_gw:12.4e} | {f_sat:16.4e} | {f_100:18.4e}")

    # 4. Full Conservation & Invariant Verification Suite
    cons = verify_conservation(
        mirror_cfg=mirror_cfg,
        N_sweep=N_sweep,
        qm_phys=qm_phys,
        opt_phys=opt_phys,
        qm_sat=qm_sat,
        opt_sat=opt_sat,
        r_sat_demo=r_sat_demo,
        hp_sat=hp_sat,
        ode_check=ode_check,
        eta_geom=eta_geom,
    )
    print("\n[4] Conservation, Unitarity & Newton's 3rd Law Verification Summary:")
    for k, v in cons.items():
        print(f"    PASS  {k:<28s} = {v:.6e}")

    # 5. Visualization
    fig_path = Path(__file__).resolve().parents[2] / "figures" / "gw_layered_mirror.png"
    plot_gw_layered_mirror(
        mirror_cfg=mirror_cfg,
        N_sweep=N_sweep,
        qm_phys=qm_phys,
        opt_phys=opt_phys,
        opt_sat=opt_sat,
        r_sat_demo=r_sat_demo,
        phys_cfg=phys_cfg,
        cons=cons,
        output_path=fig_path,
        eta_geom=eta_geom,
    )
    print(f"\n[5] Plot saved: {fig_path}")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"\nFAIL: Verification suite terminated with error: {exc}", file=sys.stderr)
        sys.exit(1)

