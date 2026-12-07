"""Nonlinear Two-Level Superconducting Tunnel Junction & Quadrupole A-Modulation.

Implements Eqs. (2a-2b, 3, 4a-4d, 5-10, 14, 20, 23-24) from:
    Victor Atanasov & Avadh Saxena, "Mass Oscillations in Superconducting
    Junctions for Gravitational Wave Emission and Detection",
    arXiv:2307.00503v2 (2024).

Units & Conventions
-------------------
- Cooper pair charge q = 2 e, Josephson constant K_J = 2 e / h = 483.598 THz/V.
- Dimensionless time tau = a * t with a = 2 K_0 / hbar, beta_V = q V / (2 K_0).
- Polar wavefunction psi_j = sqrt(rho_j) * exp(i * nu_j) (verified in SymPy to
  produce Eqs. 4a-4d identically from Eqs. 2a-2b).
- Gauge-invariant phase phi = (nu_2 - nu_1) + kappa, kappa = (2e/hbar) int A . dr.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid, quad, solve_ivp
from scipy.signal import hilbert
import sympy as sp

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
from topology_ptc.hopfion_potentials import evaluate_fields as evaluate_hopfion_fields

E_CHARGE = 1.602176634e-19
HBAR = 1.054571817e-34
G_NEWTON = 6.67430e-11
C_LIGHT = 2.99792458e8
M_ELECTRON = 9.1093837015e-31
M_COOPER = 2.0 * M_ELECTRON
Q_COOPER = 2.0 * E_CHARGE
K_JOSEPHSON = Q_COOPER / (2.0 * np.pi * HBAR)
GW_QUANTUM_COUPLING = G_NEWTON * (E_CHARGE ** 4) / ((C_LIGHT ** 5) * (HBAR ** 6))
EQ22_EXACT_PREFACTOR = 68.0 / 15.0


@dataclass(frozen=True)
class JunctionParams:
    """Dimensionless parameters for Eqs. (4a-4d) in time tau = a * t."""
    a: float = 1.0
    beta_V: float = 2.0
    rho_0: float = 1.0
    x_init: float = 0.0
    phi_init: float = 0.0


@dataclass(frozen=True)
class PhysicalJunctionConfig:
    """SI physical parameters for a microfabricated superconducting tunnel junction (Fig. 1).

    Defaults correspond to a Nb junction with barrier-scale oscillation amplitude
    A_z = 10 nm, condensate sloshing mass M = 1e-18 kg (~5.5e11 Cooper pairs),
    Josephson coupling K0 = 1 ueV, and DC bias V_bias = 1 mV.
    """
    A_z: float = 1.0e-8
    M_condensate: float = 1.0e-18
    K0: float = 1.0e-6 * E_CHARGE
    V_bias: float = 1.0e-3
    n_junctions: int = 1

    @property
    def a_rate(self) -> float:
        """Coupling rate a = 2 K0 / hbar [rad/s]."""
        return 2.0 * self.K0 / HBAR

    @property
    def b_rate(self) -> float:
        """Josephson bias angular frequency b = q V / hbar = 2 e V / hbar [rad/s]."""
        return Q_COOPER * self.V_bias / HBAR

    @property
    def beta_V(self) -> float:
        """Dimensionless bias ratio beta_V = q V / (2 K0)."""
        return self.b_rate / self.a_rate


def verify_symbolic_derivations() -> dict[str, bool]:
    """Symbolically verify Eqs. (4a-4d), (5), (8a-8b), Hamiltonian invariant, (14), and (24)."""
    t = sp.Symbol("t", real=True)
    hbar, K0, q, V, rho0, kappa = sp.symbols("hbar K0 q V rho0 kappa", positive=True)
    rho1, rho2 = sp.Function("rho1")(t), sp.Function("rho2")(t)
    nu1, nu2 = sp.Function("nu1")(t), sp.Function("nu2")(t)

    psi1 = sp.sqrt(rho1) * sp.exp(sp.I * nu1)
    psi2 = sp.sqrt(rho2) * sp.exp(sp.I * nu2)
    eq2a_rot = sp.expand((sp.I * hbar * sp.diff(psi1, t) - (q * V / 2) * psi1 - K0 * sp.exp(sp.I * kappa) * psi2) * sp.exp(-sp.I * nu1))
    eq2b_rot = sp.expand((sp.I * hbar * sp.diff(psi2, t) - K0 * sp.exp(-sp.I * kappa) * psi1 + (q * V / 2) * psi2) * sp.exp(-sp.I * nu2))

    phi_sym = sp.Symbol("phi", real=True)

    def _to_phi(expr: sp.Expr) -> sp.Expr:
        e = sp.powsimp(expr, combine="exp")
        # Substitute nu2 -> nu1 - kappa + phi_sym AFTER derivatives are already replaced
        return sp.expand(e.subs(nu2, nu1 - kappa + phi_sym).rewrite(sp.cos))

    rhs_4a = (2 * K0 / hbar) * sp.sqrt(rho1 * rho2) * sp.sin(phi_sym)
    rhs_4b = -(2 * K0 / hbar) * sp.sqrt(rho1 * rho2) * sp.sin(phi_sym)
    rhs_4c = -(K0 / hbar) * sp.sqrt(rho2 / rho1) * sp.cos(phi_sym) - q * V / (2 * hbar)
    rhs_4d = -(K0 / hbar) * sp.sqrt(rho1 / rho2) * sp.cos(phi_sym) + q * V / (2 * hbar)
    subs_4 = {sp.diff(rho1, t): rhs_4a, sp.diff(rho2, t): rhs_4b, sp.diff(nu1, t): rhs_4c, sp.diff(nu2, t): rhs_4d}

    r1_p, r2_p = sp.symbols("r1_p r2_p", positive=True)
    subs_pos = {rho1: r1_p, rho2: r2_p}
    res_2a = sp.simplify(_to_phi(eq2a_rot.subs(subs_4)).subs(subs_pos))
    res_2b = sp.simplify(_to_phi(eq2b_rot.subs(subs_4)).subs(subs_pos))
    eq4_ok = (res_2a == 0) and (res_2b == 0)
    charge_cons_ok = (sp.simplify(rhs_4a + rhs_4b) == 0)

    f_fn, phi_fn = sp.Function("f")(t), sp.Function("phi_t")(t)
    rho1_ex = rho0 * (1 - sp.sin(f_fn))
    rho2_ex = rho0 * (1 + sp.sin(f_fn))
    lhs_sq = sp.simplify((sp.diff(rho1_ex, t).subs(sp.diff(f_fn, t), -(2 * K0 / hbar) * sp.sin(phi_fn))) ** 2)
    rhs_sq = sp.simplify(((2 * K0 / hbar) ** 2) * rho1_ex * rho2_ex * sp.sin(phi_fn) ** 2)
    exact_sol_ok = (sp.simplify(lhs_sq - rhs_sq) == 0) and (sp.simplify(rho1_ex + rho2_ex - 2 * rho0) == 0)

    phi_expr = nu2 - nu1 + kappa
    E_2LS = (q * V / 2) * (rho1 - rho2) + 2 * K0 * sp.sqrt(rho1 * rho2) * sp.cos(phi_expr)
    energy_inv_ok = (sp.simplify(sp.diff(E_2LS, t).subs(subs_4).subs(phi_expr, phi_sym).subs(subs_pos)) == 0)

    a_s, b_s = sp.symbols("a b", real=True)
    x_fn = sp.Function("x")(t)
    d2x = sp.diff(-a_s * sp.sin(phi_fn), t).subs(sp.diff(phi_fn, t), a_s * x_fn * sp.cos(phi_fn) + b_s)
    osc_ok = (sp.simplify(d2x + (a_s * sp.cos(phi_fn)) ** 2 * x_fn + a_s * b_s * sp.cos(phi_fn)) == 0)

    j0, dR, dL, Phi_V, Phi_A = sp.symbols("j0 dR dL Phi_V Phi_A", real=True)
    j_R = j0 * sp.sin(dR + Phi_V + Phi_A)
    j_L = j0 * sp.sin(dL + Phi_V - Phi_A)
    j_24 = 2 * j0 * sp.sin((dR + dL) / 2 + Phi_V) * sp.cos((dR - dL) / 2 + Phi_A)
    quad_ok = (sp.trigsimp(sp.expand_trig(j_R + j_L - j_24)) == 0)

    checks = {
        "eqs_4a_4d_from_2a_2b": eq4_ok,
        "charge_mass_conservation_eq5": charge_cons_ok,
        "exact_oscillation_solution_eq8": exact_sol_ok,
        "hamiltonian_energy_invariant": energy_inv_ok,
        "small_parameter_oscillator_eq14": osc_ok,
        "quadrupole_envelope_eq24": quad_ok,
    }
    for name, passed in checks.items():
        if not passed:
            raise AssertionError(f"Symbolic Josephson check failed: {name}")
    return checks


def simulate_single_junction(
    params: JunctionParams,
    t_span: tuple[float, float] = (0.0, 20.0),
    n_eval: int = 4000,
    V_scale_func: Callable[[float], float] | None = None,
    kappa_func: Callable[[float], float] | None = None,
) -> dict[str, np.ndarray]:
    """Integrate the exact nonlinear two-level system Eqs. (4a-4d) via DOP853."""
    a, K0, b0 = params.a, 0.5 * params.a, params.a * params.beta_V
    V_fn = V_scale_func if V_scale_func is not None else (lambda _t: 1.0)
    k_fn = kappa_func if kappa_func is not None else (lambda _t: 0.0)
    y0 = np.array([params.rho_0 * (1.0 - params.x_init), params.rho_0 * (1.0 + params.x_init), 0.0, params.phi_init])

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        r1, r2, n1, n2 = y
        phi = (n2 - n1) + k_fn(t)
        s_prod = np.sqrt(max(r1 * r2, 0.0))
        qV = b0 * V_fn(t)
        return np.array([
            2.0 * K0 * s_prod * np.sin(phi),
            -2.0 * K0 * s_prod * np.sin(phi),
            -K0 * np.sqrt(max(r2 / r1, 0.0)) * np.cos(phi) - 0.5 * qV,
            -K0 * np.sqrt(max(r1 / r2, 0.0)) * np.cos(phi) + 0.5 * qV,
        ])

    t_eval = np.linspace(t_span[0], t_span[1], n_eval)
    sol = solve_ivp(rhs, t_span, y0, method="DOP853", t_eval=t_eval, rtol=1e-12, atol=1e-14)
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")

    rho1, rho2, nu1, nu2 = sol.y
    kappa_arr = np.array([k_fn(ti) for ti in t_eval])
    V_arr = np.array([V_fn(ti) for ti in t_eval])
    phi = (nu2 - nu1) + kappa_arr
    theta0 = float(np.arcsin(np.clip(params.x_init, -1.0, 1.0)))
    f_t = theta0 - a * cumulative_trapezoid(np.sin(phi), t_eval, initial=0.0)
    drho1 = a * np.sqrt(np.maximum(rho1 * rho2, 0.0)) * np.sin(phi)
    E_2LS = 0.5 * b0 * V_arr * (rho1 - rho2) + a * np.sqrt(np.maximum(rho1 * rho2, 0.0)) * np.cos(phi)
    return {
        "t": t_eval, "rho1": rho1, "rho2": rho2, "nu1": nu1, "nu2": nu2, "phi": phi,
        "f_t": f_t, "rho1_eq8": params.rho_0 * (1.0 - np.sin(f_t)),
        "rho2_eq8": params.rho_0 * (1.0 + np.sin(f_t)), "drho1": drho1, "drho2": -drho1,
        "E_2LS": E_2LS, "Dzz_norm": (1.0 + np.sin(f_t)) * (np.sin(f_t) ** 2),
    }


def hopfion_arm_line_integral(t_arr: np.ndarray, arm_length: float = 1.5, scale: float = 3.2) -> np.ndarray:
    """Compute open line integral int_0^L A_x(x, 0, z0, t) dx through the 3D Ranada hopfion."""
    z0 = 0.35
    out = np.empty_like(t_arr, dtype=np.float64)
    for idx, t_val in enumerate(t_arr):
        val, _ = quad(
            lambda xv: float(evaluate_hopfion_fields(xv, 0.0, z0, t=float(t_val), chirality=1)["A"][0]),
            0.0, arm_length, epsabs=1e-9, epsrel=1e-9,
        )
        out[idx] = scale * val
    return out


def simulate_quadrupole_envelope(
    beta_V: float = 12.0,
    t_span: tuple[float, float] = (0.0, 20.0),
    n_eval: int = 6000,
    delta_R: float = 0.0,
    delta_L: float = 0.0,
    A_drive_mode: str = "sinusoidal",
) -> dict[str, np.ndarray]:
    """Simulate opposing R & L superconducting tunnel junctions and verify Eq. (24)."""
    t_eval = np.linspace(t_span[0], t_span[1], n_eval)
    if A_drive_mode == "sinusoidal":
        Phi_A_fn = lambda t: 2.4 * np.sin(0.28 * t)
    elif A_drive_mode == "hopfion":
        t_c = np.linspace(-3.0, 3.0, 200)
        I_c = hopfion_arm_line_integral(t_c, arm_length=1.5, scale=3.2)
        Phi_A_fn = lambda t: float(np.interp(-3.0 + 6.0 * (t - t_span[0]) / (t_span[1] - t_span[0]), t_c, I_c))
    else:
        raise ValueError(f"Unknown A_drive_mode: {A_drive_mode}")

    Phi_A = np.array([Phi_A_fn(ti) for ti in t_eval])
    Phi_V = beta_V * t_eval
    j_sum_23 = np.sin(delta_R + Phi_V + Phi_A) + np.sin(delta_L + Phi_V - Phi_A)
    envelope_24 = np.cos(0.5 * (delta_R - delta_L) + Phi_A)
    j_eq24 = 2.0 * np.sin(0.5 * (delta_R + delta_L) + Phi_V) * envelope_24

    pR = JunctionParams(a=1.0, beta_V=beta_V, rho_0=1.0, x_init=0.0, phi_init=delta_R)
    pL = JunctionParams(a=1.0, beta_V=beta_V, rho_0=1.0, x_init=0.0, phi_init=delta_L)
    sol_R = simulate_single_junction(pR, t_span=t_span, n_eval=n_eval, kappa_func=Phi_A_fn)
    sol_L = simulate_single_junction(pL, t_span=t_span, n_eval=n_eval, kappa_func=lambda t: -Phi_A_fn(t))
    j_quad_ode = sol_R["drho1"] / (pR.a * pR.rho_0) + sol_L["drho1"] / (pL.a * pL.rho_0)
    hilb_env = np.abs(hilbert(j_quad_ode)) / 2.0
    return {
        "t": t_eval, "Phi_V": Phi_V, "Phi_A": Phi_A, "j_sum_23": j_sum_23, "j_eq24": j_eq24,
        "envelope_24": envelope_24, "j_quad_ode": j_quad_ode, "hilb_env": hilb_env,
        "sol_R": sol_R, "sol_L": sol_L,
    }


def quadrupole_d3Dzz_exact(
    f: np.ndarray | float,
    df: np.ndarray | float,
    d2f: np.ndarray | float,
    d3f: np.ndarray | float,
    A_z: float,
    M: float,
) -> np.ndarray | float:
    """Evaluate exact third time derivative d^3(D_zz)/dt^3 of Eq. (20).

    From D_zz = 2 * A_z^2 * M * (1 + sin f) * sin^2 f (arXiv:2307.00503v2, Eq. 20),
    verified identically in SymPy against the expanded trigonometric form on p. 10.
    """
    term_d3f = d3f * (4.0 * np.sin(2.0 * f) + 3.0 * np.cos(f) - 3.0 * np.cos(3.0 * f))
    term_d2f = 3.0 * d2f * df * (-3.0 * np.sin(f) + 9.0 * np.sin(3.0 * f) + 8.0 * np.cos(2.0 * f))
    term_df3 = (df ** 3) * (-16.0 * np.sin(2.0 * f) - 3.0 * np.cos(f) + 27.0 * np.cos(3.0 * f))
    return 0.5 * (A_z ** 2) * M * (term_d3f + term_d2f + term_df3)


def quadrupole_gw_power_analytic(
    V: np.ndarray | float,
    K0: float,
    A_z: float,
    M: float,
    n_junctions: np.ndarray | int = 1,
    coherent: bool = True,
    prefactor: str = "exact",
) -> np.ndarray | float:
    """Compute time-averaged quadrupole GW power P_GW [W] from Eqs. (18, 21, 22).

    Parameters
    ----------
    V : float or ndarray
        Applied DC bias voltage across each superconducting tunnel junction [V].
    K0 : float
        Josephson tunneling coupling energy [J].
    A_z : float
        Cooper-pair oscillation amplitude along z-axis [m].
    M : float
        Oscillating superconducting condensate mass per junction [kg].
    n_junctions : int or ndarray
        Number of tunnel junctions N_J in the emitter array.
    coherent : bool
        If True, coherent quadrupole addition scales P_GW by N_J^2;
        otherwise incoherent addition scales P_GW by N_J.
    prefactor : {"exact", "paper_rounded"}
        "exact" uses the SymPy-verified phase-average coefficient 68/15 (~4.5333);
        "paper_rounded" uses the rounded value 5 printed in Eq. (22).
    """
    if prefactor == "exact":
        c_pref = EQ22_EXACT_PREFACTOR
    elif prefactor == "paper_rounded":
        c_pref = 5.0
    else:
        raise ValueError(f"Unknown prefactor mode: {prefactor}")

    array_factor = (np.asarray(n_junctions, dtype=np.float64) ** 2) if coherent else np.asarray(n_junctions, dtype=np.float64)
    p_single = c_pref * GW_QUANTUM_COUPLING * (A_z ** 4) * (M ** 2) * (np.asarray(V, dtype=np.float64) ** 4) * (K0 ** 2)
    result = p_single * array_factor
    return float(result) if np.ndim(result) == 0 else result


def quadrupole_gw_power_ode(
    sol: dict[str, np.ndarray],
    phys_cfg: PhysicalJunctionConfig,
    coherent: bool = True,
) -> dict[str, np.ndarray | float]:
    """Compute exact quadrupole GW power P_GW = (G / 30 c^5) <(d^3 D_zz / dt^3)^2> from ODE state.

    Uses exact analytical time derivatives of f(t) and phi(t) from Eqs. (4a-4d) in SI time
    t = tau / a_rate (avoiding numerical finite-difference noise on 3rd derivatives).
    """
    a = phys_cfg.a_rate
    b = phys_cfg.b_rate
    rho1 = sol["rho1"]
    rho2 = sol["rho2"]
    phi = sol["phi"]
    f = sol["f_t"]

    # From Eqs. (4a-4d) with constant bias and zero A-field:
    # df/dt = -a sin(phi), dphi/dt = a * [(rho2 - rho1) / (2 sqrt(rho1 rho2))] cos(phi) + b
    # Using x_ratio = (rho2 - rho1) / (2 sqrt(rho1 rho2)) = tan(f) (away from cos f = 0)
    s_prod = np.sqrt(np.maximum(rho1 * rho2, 1e-30))
    x_ratio = (rho2 - rho1) / (2.0 * s_prod)
    # drho1/dt = a * s_prod * sin(phi), drho2/dt = -drho1/dt
    # d(x_ratio)/dt = -a * (rho1 + rho2)^2 / (4 (rho1 rho2)) * ... = -(rho0 / s_prod)^2 * a sin(phi) = -a sin(phi) / cos^2(f)
    rho0 = 0.5 * (rho1[0] + rho2[0])
    dx_ratio = -a * np.sin(phi) * ((rho0 / s_prod) ** 2)

    df = -a * np.sin(phi)
    dphi = a * x_ratio * np.cos(phi) + b
    d2f = -a * np.cos(phi) * dphi
    d2phi = a * (dx_ratio * np.cos(phi) - x_ratio * np.sin(phi) * dphi)
    d3f = a * np.sin(phi) * (dphi ** 2) - a * np.cos(phi) * d2phi

    d3Dzz = quadrupole_d3Dzz_exact(f, df, d2f, d3f, phys_cfg.A_z, phys_cfg.M_condensate)
    p_inst_single = (G_NEWTON / (30.0 * (C_LIGHT ** 5))) * (d3Dzz ** 2)
    array_factor = float(phys_cfg.n_junctions ** 2 if coherent else phys_cfg.n_junctions)
    p_inst = p_inst_single * array_factor
    t_si = sol["t"] / a
    p_avg = float(np.trapezoid(p_inst, t_si) / (t_si[-1] - t_si[0]))
    return {
        "t_si": t_si,
        "d3Dzz": d3Dzz,
        "P_inst": p_inst,
        "P_avg": p_avg,
    }


def verify_conservation(
    sol_single: dict[str, np.ndarray],
    quad_res: dict[str, np.ndarray],
    params: JunctionParams,
) -> dict[str, float]:
    """Assert charge/mass conservation, Hamiltonian invariance, Eq. (8) & Eq. (24) agreement."""
    charge_err = float(np.max(np.abs((sol_single["rho1"] + sol_single["rho2"]) - 2.0 * params.rho_0)))
    continuity_err = float(np.max(np.abs(sol_single["drho1"] + sol_single["drho2"])))
    energy_drift = float(np.max(np.abs(sol_single["E_2LS"] - sol_single["E_2LS"][0])))
    eq8_rho1_err = float(np.max(np.abs(sol_single["rho1"] - sol_single["rho1_eq8"])))
    eq8_rho2_err = float(np.max(np.abs(sol_single["rho2"] - sol_single["rho2_eq8"])))
    eq24_ident_err = float(np.max(np.abs(quad_res["j_sum_23"] - quad_res["j_eq24"])))
    armR_err = float(np.max(np.abs(quad_res["sol_R"]["rho1"] + quad_res["sol_R"]["rho2"] - 2.0)))
    armL_err = float(np.max(np.abs(quad_res["sol_L"]["rho1"] + quad_res["sol_L"]["rho2"] - 2.0)))

    n = len(quad_res["t"])
    sl = slice(int(0.1 * n), int(0.9 * n))
    env_corr = float(np.corrcoef(quad_res["hilb_env"][sl], np.abs(quad_res["envelope_24"][sl]))[0, 1])
    node_idx = int(np.argmin(np.abs(np.abs(quad_res["Phi_A"]) - 0.5 * np.pi)))
    node_amp = float(abs(quad_res["j_eq24"][node_idx]))

    assert charge_err < 1e-11 and continuity_err < 1e-12
    assert energy_drift < 1e-10
    assert eq8_rho1_err < 1e-4 and eq8_rho2_err < 1e-4
    assert eq24_ident_err < 1e-13
    assert armR_err < 1e-11 and armL_err < 1e-11
    assert env_corr > 0.995 and node_amp < 1e-2

    return {
        "charge_conservation_err": charge_err,
        "continuity_err": continuity_err,
        "energy_invariant_drift": energy_drift,
        "eq8_rho1_err": eq8_rho1_err,
        "eq8_rho2_err": eq8_rho2_err,
        "eq24_identity_err": eq24_ident_err,
        "quad_arm_charge_err": max(armR_err, armL_err),
        "ode_envelope_correlation": env_corr,
        "node_residual_amp": node_amp,
    }


def plot_josephson_quadrupole(
    sol_single: dict[str, np.ndarray],
    quad_res: dict[str, np.ndarray],
    cons: dict[str, float],
    output_path: Path,
) -> Path:
    """Generate 2-panel plot: (a) coupled rho_1, rho_2 oscillations, (b) A-modulated Eq. (24) envelope."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 7.6), dpi=200, constrained_layout=True)

    ax0 = axes[0]
    ts = sol_single["t"]
    ax0.plot(ts, sol_single["rho1"], color="#1f77b4", lw=1.8, label=r"$\rho_1(\tau)/\rho_0$ (ODE Eqs. 4a–4d)")
    ax0.plot(ts, sol_single["rho2"], color="#d62728", lw=1.8, label=r"$\rho_2(\tau)/\rho_0$ (ODE Eqs. 4a–4d)")
    ax0.plot(ts[::40], sol_single["rho1_eq8"][::40], "o", ms=3.2, color="#0b3c5d", alpha=0.75, label=r"Eq. (8a) $\rho_0[1-\sin f(\tau)]$")
    ax0.plot(ts, sol_single["rho1"] + sol_single["rho2"], "--", color="#2ca02c", lw=1.4, label=r"Conserved $\rho_1+\rho_2=2\rho_0$")
    ax0.set_title(r"(a) Nonlinear Superconducting Tunnel Junction Charge/Mass Oscillations ($\beta_V = qV/2K_0 = 2.0$)", fontsize=11.0)
    ax0.set_xlabel(r"Dimensionless time $\tau = (2K_0/\hbar)t$")
    ax0.set_ylabel(r"Normalized density $\rho_j / \rho_0$")
    ax0.set_xlim(ts[0], ts[-1])
    ax0.set_ylim(0.0, 2.28)
    ax0.grid(True, alpha=0.28)
    ax0.legend(loc="upper right", ncol=2, fontsize=8.8, frameon=True)
    ax0.text(0.015, 0.06, f"$\\max |\\rho_1+\\rho_2-2\\rho_0| = {cons['charge_conservation_err']:.2e}$\n$\\max |\\Delta E_{{\\mathrm{{2LS}}}}| = {cons['energy_invariant_drift']:.2e}$",
             transform=ax0.transAxes, fontsize=8.5, bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cccccc"})

    ax1 = axes[1]
    tq = quad_res["t"]
    ax1.plot(tq, quad_res["j_quad_ode"] / 2.0, color="#4c78a8", lw=0.9, alpha=0.85, label=r"Nonlinear 2-arm ODE $j_x(\tau)/(2j_0)$")
    ax1.plot(tq, quad_res["envelope_24"], color="#e45756", lw=2.0, label=r"Eq. (24) envelope $\pm\cos\!\left(\frac{2q}{\hbar}\int_R A_x\,dx\right)$")
    ax1.plot(tq, -quad_res["envelope_24"], color="#e45756", lw=2.0)
    ax1.plot(tq, quad_res["hilb_env"], "--", color="#111111", lw=1.2, alpha=0.8, label=r"Hilbert envelope $|j_x^{\mathrm{ODE}}|/(2j_0)$")
    ax1.set_title(r"(b) Quadrupole Current Envelope Modulated by External Vector Potential $\int_R A_x\,dx$ (Eq. 24, $\beta_V = 12$)", fontsize=11.0)
    ax1.set_xlabel(r"Dimensionless time $\tau = (2K_0/\hbar)t$")
    ax1.set_ylabel(r"Normalized current $j_x / (2j_0)$")
    ax1.set_xlim(tq[0], tq[-1])
    ax1.set_ylim(-1.18, 1.18)
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper right", ncol=3, fontsize=8.4, frameon=True)

    ax1_r = ax1.twinx()
    ax1_r.plot(tq, quad_res["Phi_A"] / np.pi, ":", color="#f58518", lw=1.4)
    ax1_r.set_ylabel(r"Vector potential phase $\Phi_A / \pi$", color="#b85d00")
    ax1_r.tick_params(axis="y", colors="#b85d00")
    ax1_r.set_ylim(-1.1, 1.1)

    ax1.text(0.015, 0.06, f"Eq. (24) identity err = {cons['eq24_identity_err']:.2e}\nODE vs cosine envelope corr $r = {cons['ode_envelope_correlation']:.6f}$",
             transform=ax1.transAxes, fontsize=8.5, bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cccccc"})

    fig.suptitle("Superconducting Tunnel Junction Mass/Charge Oscillations & Quadrupole A-Field Modulation (arXiv:2307.00503)", fontsize=11.6, fontweight="bold")
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def main() -> None:
    print("=" * 76)
    print("SUPERCONDUCTING TUNNEL JUNCTION & QUADRUPOLE A-MODULATION (arXiv:2307.00503)")
    print("=" * 76)
    sym_checks = verify_symbolic_derivations()
    print("\n[1] SymPy Symbolic Verification (Eqs. 2a-2b, 4a-4d, 5, 8a-8b, 14, 24):")
    for k, v in sym_checks.items():
        print(f"    PASS  {k}: {v}")

    params = JunctionParams(a=1.0, beta_V=2.0, rho_0=1.0, x_init=0.0, phi_init=0.0)
    sol_single = simulate_single_junction(params, t_span=(0.0, 20.0), n_eval=4000)
    quad_sin = simulate_quadrupole_envelope(beta_V=12.0, t_span=(0.0, 20.0), n_eval=6000, A_drive_mode="sinusoidal")
    quad_hopf = simulate_quadrupole_envelope(beta_V=12.0, t_span=(0.0, 12.0), n_eval=3000, A_drive_mode="hopfion")

    cons = verify_conservation(sol_single, quad_sin, params)
    print("\n[2] Conservation & Analytical-Numerical Verification:")
    for k, v in cons.items():
        print(f"    PASS  {k} = {v:.8f}" if "corr" in k else f"    PASS  {k} = {v:.6e}")

    hopf_err = float(np.max(np.abs(quad_hopf["j_sum_23"] - quad_hopf["j_eq24"])))
    hopf_depth = float(np.max(quad_hopf["envelope_24"]) - np.min(quad_hopf["envelope_24"]))
    assert hopf_err < 1e-13 and hopf_depth > 0.2
    print("\n[3] 3D Hopfion Vector Potential Line-Integral Coupling Check:")
    print(f"    PASS  hopfion Eq. (24) residual      = {hopf_err:.3e}")
    print(f"    PASS  hopfion envelope modulation    = {hopf_depth:.4f} (peak-to-trough)")
    print(f"    INFO  Josephson constant K_J = 2e/h  = {K_JOSEPHSON * 1e-12:.6f} THz/V")

    fig_path = Path(__file__).resolve().parents[2] / "figures" / "josephson_quadrupole.png"
    plot_josephson_quadrupole(sol_single, quad_sin, cons, fig_path)
    print(f"\n[4] Plot saved: {fig_path}")
    print("=" * 76)


if __name__ == "__main__":
    main()
