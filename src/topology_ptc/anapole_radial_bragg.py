"""Stage 1B Tier-2 Study: Symmetry-Preserving Concentric Radial Bragg Cavity for N12_R200 Anapole.

Tests whether a concentric radial Distributed Bragg Reflector (DBR) etched into the open causal
Drude-Lorentz PTC slab around the super-light-line N12_R200 toroidal anapole (N = 12, M = 6,
R_0 = 2.00 L_0, k_phi = 3.000 = 1.200 k_vac) suppresses lateral radiative leakage Phi_lat/U_0
while strictly preserving exact rotational invariance (d/dphi eps = 0 -> zero azimuthal
cross-coupling between M = 6 and any m_phi != 6), driving the parametric gain threshold m_crit
toward the bulk 4x4 Floquet floor (m_bulk = 0.0583 at gamma/omega_0 = 0.02).

Reuses unmodified 3D staggered Yee-ADE Drude-Lorentz slab stepping kernels, radiation-gauge
magnetic helicity tracking (H_m = int A . B dV), 2nd-order Mur ABCs, and N12_R200 anapole
initializations from:
  - src/topology_ptc/hopfion_fdtd.py
  - src/topology_ptc/torus_knot_ptc.py
  - src/topology_ptc/torus_knot_causal_ptc.py
  - src/topology_ptc/anapole_vortex_ring_ptc.py

Units & Conventions
-------------------
- Natural Heaviside-Lorentz units: c = eps_0 = mu_0 = 1, characteristic length L_0 = 1,
  so H = B in all numerical FDTD kernels.
- Temporal / radiation gauge: Phi = 0, dA/dt = -E, B = curl(A).
- Open causal Drude-Lorentz PTC slab geometry & material baseline (64^3 Yee grid, L = 12.8 L_0,
  dx = 0.20 L_0, Courant S = 0.40 -> dt = 0.08 L_0/c, 250 steps -> T = 20.0 L_0/c):
    * Smooth C^1 raised-cosine slab s(x, y, z) in [0, 1]: z_slab = 2.6 L_0, delta_z = 0.6 L_0;
      lateral Mur taper h_xy = 5.4 L_0, delta_xy = 0.8 L_0.
    * Drude-Lorentz dispersion: eps_inf_0 = 1.5, omega_0 = 3.5, omega_p0^2 = 15.0,
      Omega_mod = 5.0 (omega_knot = 2.5 => eps_DL(2.5) = 4.000, k_eff = 5.000 L_0^-1),
      damping gamma / omega_0 = 0.02 (and 0.00 for static lossless leakage audits).
- Concentric radial Bragg cavity (d/dphi eps = 0) outside the anapole core:
    * C^infty logistic turn-on leaving the core's k_eff = 5.000 L_0^-1 calibration untouched:
          w_DBR(r) = 0.5 * [1 + tanh((r - (R_0 + 1.2 * a_core)) / 0.25)],
          g_DBR(r) = w_DBR(r) * cos(G_r * (r - R_0)),
    * Both background permittivity and static Drude-Lorentz plasma weight are modulated radially
      on staggered Yee (Ex, Ey, Ez) edges and clamped so eps_inf >= 1.0 and wp0^2 >= 0:
          f_DBR(r)        = max(0.0, 1.0 + delta_DBR * g_DBR(r)),
          eps_inf(r, z)   = max(1.0, 1.0 + (eps_inf_0 - 1.0) * s(x, y, z) * f_DBR(r)),
          omega_p0^2(r,z) = omega_p0^2 * w_p(x, y, z),   w_p(x, y, z) = s(x, y, z) * f_DBR(r).
    * Factoring P = w_p * P_tilde and J_P = w_p * J_tilde reuses tkc._step_causal_ade_interior
      directly with exact symplectic energy conservation and 0.00e+00 parity at delta_DBR = 0.0.
- Locked vacuum Poynting monitor box: |x|, |y| = 6.0 L_0, |z| = 3.6 L_0.

Paper Provenance
----------------
- K. S. Yee, IEEE Trans. Antennas Propag. 14(3), 302-307 (1966);
  G. Mur, IEEE Trans. Electromagn. Compat. EMC-23(4), 377-382 (1981).
- A. Taflove & S. C. Hagness, Computational Electrodynamics: FDTD (3rd ed., 2005), Ch. 9.
- J. Scheuer & A. Yariv, IEEE J. Quantum Electron. 39, 1555-1562 (2003) [Annular Bragg
  resonators with exact cylindrical azimuthal conservation].
- A. E. Miroshnichenko et al., Nat. Commun. 6, 8069 (2015);
  N. Papasimakis et al., Nat. Mater. 15, 263 (2016).
- E. Lustig et al., Optica 5, 1390 (2018); M. Lyubarov et al., Science 377, 425 (2022);
  D. M. Solis, R. Kastner & N. Engheta, Photonics Res. 9, 1842 (2021).
- Repository baselines: src/topology_ptc/torus_knot_causal_ptc.py and
  src/topology_ptc/anapole_vortex_ring_ptc.py (Entry #9 & Stage 1A N12_R200 baseline).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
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
    from . import anapole_vortex_ring_ptc as avr
    from . import hopfion_fdtd as hf
    from . import torus_knot_causal_ptc as tkc
    from . import torus_knot_ptc as tkp
except ImportError:
    import anapole_vortex_ring_ptc as avr
    import hopfion_fdtd as hf
    import torus_knot_causal_ptc as tkc
    import torus_knot_ptc as tkp

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIG_PATH = REPO_ROOT / "figures" / "anapole_radial_bragg.png"

DOMAIN_SIZE = 12.8
COURANT = 0.40
DEFAULT_N_CELLS = 64
DEFAULT_N_STEPS = 250
GAMMA_RATIO = 0.02
K_TARGET = 5.0
OMEGA_KNOT_REF = 2.5
EPS_EFF_REF = 4.0
M_BULK_REF = 0.0583
TREFOIL_M_CRIT_REF = avr.TREFOIL_M_CRIT_REF
POYNTING_XY_TARGET = 6.0
POYNTING_Z_TARGET = 3.6
DBR_TURNON_CORE_MULT = 1.2
DBR_TURNON_WIDTH = 0.25

ANAPOLE_CFG = avr.AnapoleRingConfig(n_vortices=12, r0=2.00, sigma=1.0, k_target=K_TARGET)
DEFAULT_GR_VALUES: tuple[float, ...] = (6.5, 7.5, 8.5, 10.0)
DEFAULT_DELTA_SWEEP = 0.35
DEFAULT_DELTA_HIGH = 0.55
DEFAULT_M_VALUES: tuple[float, ...] = (0.00, 0.07, 0.09, 0.11, 0.13, 0.16, 0.22)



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


def make_stage1_specs(
    gr_values: tuple[float, ...] = DEFAULT_GR_VALUES,
    delta_sweep: float = DEFAULT_DELTA_SWEEP,
) -> tuple[RadialBraggSpec, ...]:
    """Build Stage 1 specs: delta_DBR = 0.0 baseline plus G_r sweep at delta_DBR = 0.35."""
    specs: list[RadialBraggSpec] = [
        RadialBraggSpec(
            key="d00_base",
            label="Unpatterned (d=0.00)",
            short_label="d=0.00 (base)",
            delta_dbr=0.0,
            g_r=gr_values[0],
        )
    ]
    d_tag = int(round(100.0 * delta_sweep))
    for gr in gr_values:
        gr_tag = int(round(10.0 * gr))
        specs.append(
            RadialBraggSpec(
                key=f"d{d_tag:02d}_G{gr_tag:03d}",
                label=f"Radial DBR (d={delta_sweep:.2f}, Gr={gr:.1f})",
                short_label=f"d={delta_sweep:.2f} Gr={gr:.1f}",
                delta_dbr=float(delta_sweep),
                g_r=float(gr),
            )
        )
    return tuple(specs)


# =============================================================================
# 1. Mandatory SymPy Symbolic Verification Suite
# =============================================================================


def _cyl_curl_sym(
    Fr: sp.Expr,
    Fp: sp.Expr,
    Fz: sp.Expr,
    r: sp.Symbol,
    phi: sp.Symbol,
    z: sp.Symbol,
) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """Exact cylindrical curl (nabla x F) in coordinates (r, phi, z)."""
    return (
        (1 / r) * sp.diff(Fz, phi) - sp.diff(Fp, z),
        sp.diff(Fr, z) - sp.diff(Fz, r),
        (1 / r) * (sp.diff(r * Fp, r) - sp.diff(Fr, phi)),
    )


def _verify_symbolic_azimuthal_selection_rule() -> bool:
    """Prove d_phi eps(r, z) = 0, [d_phi, L_Maxwell] = 0, and exact M=6 harmonic decoupling."""
    r, phi, z, R0, a_c, G_r, delta, einf0, wp0_sq, omega = sp.symbols(
        "r phi z R0 a_c G_r delta einf0 wp0_sq omega", real=True, positive=True
    )
    s_z = sp.Function("s")(z)
    eps_rz = sp.Function("eps")(r, z)
    f_field = sp.Function("f")(r, phi, z)

    # Explicit radial Bragg profile: zero azimuthal derivative identically
    w_dbr = sp.Rational(1, 2) * (1 + sp.tanh((r - (R0 + sp.Rational(6, 5) * a_c)) / sp.Rational(1, 4)))
    g_dbr = w_dbr * sp.cos(G_r * (r - R0))
    eps_inf_rz = 1 + (einf0 - 1) * s_z + delta * (einf0 - 1) * s_z * g_dbr
    wp2_rz = wp0_sq * s_z * (1 + delta * g_dbr)

    dphi_zero_ok = (
        sp.diff(w_dbr, phi) == 0
        and sp.diff(g_dbr, phi) == 0
        and sp.diff(eps_inf_rz, phi) == 0
        and sp.diff(wp2_rz, phi) == 0
    )

    # Scalar commutator [d_phi, eps(r, z)] f(r, phi, z) == 0
    comm_scalar_ok = sp.simplify(sp.diff(eps_rz * f_field, phi) - eps_rz * sp.diff(f_field, phi)) == 0

    # Full 3D cylindrical Maxwell operator L[E] = curl(curl(E)) - omega^2 * eps(r, z) * E
    # commutes componentwise with d_phi: d_phi(L[E]) - L[d_phi(E)] == 0.
    Er = sp.Function("Er")(r, phi, z)
    Ep = sp.Function("Ep")(r, phi, z)
    Ez = sp.Function("Ez")(r, phi, z)

    def maxwell_op(er: sp.Expr, ep: sp.Expr, ez: sp.Expr) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
        c1r, c1p, c1z = _cyl_curl_sym(er, ep, ez, r, phi, z)
        c2r, c2p, c2z = _cyl_curl_sym(c1r, c1p, c1z, r, phi, z)
        return (
            c2r - omega**2 * eps_rz * er,
            c2p - omega**2 * eps_rz * ep,
            c2z - omega**2 * eps_rz * ez,
        )

    L_E = maxwell_op(Er, Ep, Ez)
    L_dphi_E = maxwell_op(sp.diff(Er, phi), sp.diff(Ep, phi), sp.diff(Ez, phi))
    comm_maxwell_ok = all(
        sp.simplify(sp.diff(L_E[i], phi) - L_dphi_E[i]) == 0 for i in range(3)
    )

    # Exact zero cross-coupling between M = 6 and every m_phi != 6 (including m_phi = 0, 12!)
    M_target = 6
    decouple_ok = True
    for m_phi in range(0, 13):
        c_exp = sp.simplify(
            sp.integrate(
                sp.exp(-sp.I * m_phi * phi) * eps_rz * sp.exp(sp.I * M_target * phi),
                (phi, 0, 2 * sp.pi),
            )
        )
        expected_exp = (2 * sp.pi * eps_rz) if m_phi == M_target else sp.Integer(0)
        if sp.simplify(c_exp - expected_exp) != 0:
            decouple_ok = False

        c_cos = sp.simplify(
            sp.integrate(sp.cos(m_phi * phi) * eps_rz * sp.cos(M_target * phi), (phi, 0, 2 * sp.pi))
        )
        c_sin = sp.simplify(
            sp.integrate(sp.sin(m_phi * phi) * eps_rz * sp.cos(M_target * phi), (phi, 0, 2 * sp.pi))
        )
        expected_cos = (sp.pi * eps_rz) if m_phi == M_target else sp.Integer(0)
        if sp.simplify(c_cos - expected_cos) != 0 or c_sin != 0:
            decouple_ok = False

    factor_equiv_ok = (
        sp.simplify(eps_inf_rz - (1 + (einf0 - 1) * s_z * (1 + delta * g_dbr))) == 0
    )
    return dphi_zero_ok and comm_scalar_ok and comm_maxwell_ok and decouple_ok and factor_equiv_ok


def _verify_symbolic_yee_divb_divd_inhomogeneous() -> bool:
    """Prove exact discrete div_h(B)=0, B=curl_h(A), and div_h^*(D)=0 for arbitrary eps_inf & w_p."""
    h_s, dt_s = sp.symbols("h_s dt_s", positive=True)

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

    # Inhomogeneous constitutive law E_e = (D_e - w_{p,e} * P_tilde_e) / eps_{inf,e}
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

    # Dual Yee Ampere-Maxwell step: D^{n+1} = D^n + dt * curl_h^*(B^{n+1/2}) => Delta(div_h^* D) == 0
    Bx00, Bx10, Bx01, Bx11 = sp.symbols("Bx00 Bx10 Bx01 Bx11", real=True)
    By00, By10, By01, By11 = sp.symbols("By00 By10 By01 By11", real=True)
    Bz00, Bz10, Bz01, Bz11 = sp.symbols("Bz00 Bz10 Bz01 Bz11", real=True)
    dDx_p = ((Bz11 - Bz10) - (By11 - By10)) / h_s
    dDx_m = ((Bz01 - Bz00) - (By01 - By00)) / h_s
    dDy_p = ((Bx11 - Bx10) - (Bz11 - Bz01)) / h_s
    dDy_m = ((Bx01 - Bx00) - (Bz10 - Bz00)) / h_s
    dDz_p = ((By11 - By01) - (Bx11 - Bx01)) / h_s
    dDz_m = ((By10 - By00) - (Bx10 - Bx00)) / h_s
    delta_divD = sp.simplify(dt_s * ((dDx_p - dDx_m) + (dDy_p - dDy_m) + (dDz_p - dDz_m)) / h_s)

    return (delta_divB == 0) and (gauge_res == 0) and (delta_divD == 0)


def _verify_symbolic_symplectic_energy_wp() -> bool:
    """Prove exact discrete Yee-ADE symplectic energy conservation for arbitrary w_p > 0."""
    dt, k_d, w_p, einf_loc, w0_d, wp2_d = sp.symbols(
        "dt k_d w_p einf_loc w0_d wp2_d", positive=True
    )
    En, B_m, Pn, J_m = sp.symbols("En B_m Pn J_m", real=True)
    B_p = B_m - dt * k_d * En
    J_p = J_m + dt * (wp2_d * En - w0_d**2 * Pn)
    P_np1 = Pn + dt * J_p
    E_np1 = En + (dt / einf_loc) * (k_d * B_p - w_p * J_p)
    B_p2 = B_p - dt * k_d * E_np1
    J_p2 = J_p + dt * (wp2_d * E_np1 - w0_d**2 * P_np1)

    U_n = (
        sp.Rational(1, 2) * (einf_loc * En**2 + B_m * B_p)
        + w_p * (J_m * J_p + w0_d**2 * Pn**2) / (2 * wp2_d)
    )
    U_np1 = (
        sp.Rational(1, 2) * (einf_loc * E_np1**2 + B_p * B_p2)
        + w_p * (J_p * J_p2 + w0_d**2 * P_np1**2) / (2 * wp2_d)
    )
    return sp.simplify(U_np1 - U_n) == 0


def verify_symbolic_radial_bragg() -> dict[str, bool]:
    """Run all mandatory SymPy proofs for the concentric radial Bragg anapole cavity."""
    checks = {
        "radial_modulation_commutes_with_dphi_and_decouples_m6": _verify_symbolic_azimuthal_selection_rule(),
        "discrete_yee_divB_gauge_divD_inhomogeneous_eps_and_wp": _verify_symbolic_yee_divb_divd_inhomogeneous(),
        "discrete_yee_ade_symplectic_energy_arbitrary_wp": _verify_symbolic_symplectic_energy_wp(),
    }
    for name, ok in checks.items():
        if not ok:
            raise AssertionError(f"Symbolic radial Bragg proof failed: {name}")
    return checks


# =============================================================================
# 2. Radial Bragg Edge Profiles, CFL Bound & Divergence-Free Initialization
# =============================================================================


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
    """Sample clamped plasma weight w_p(x,y,z) and eps_inf(x,y,z) on staggered Yee edges.

    Guarantees bit-for-bit identical arrays to tkc._init_slab_fdtd_state when delta_dbr == 0.0.
    Clamps factor f_DBR(r) = max(0.0, 1 + delta_DBR * g_DBR(r)) so eps_inf >= 1.0 and wp0^2 >= 0.
    """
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
    vac_ratio = 3.0 * ((dt / h) ** 2)
    wp2_peak = cfg.omega_p0_sq * (1.0 + abs(cfg.mod_depth))
    w0_sq = cfg.omega_0**2

    worst = vac_ratio
    for einf_a, wp_a in zip(einf_edges, wp_edges):
        e_safe = np.maximum(einf_a, 1e-6)
        wp2_loc = wp_a * wp2_peak
        b = e_safe * w0_sq + wp2_loc + k2_max
        disc = np.maximum(b * b - 4.0 * e_safe * w0_sq * k2_max, 0.0)
        lam_plus = (b + np.sqrt(disc)) / (2.0 * e_safe)
        loc_max = float(np.max(lam_plus)) * (dt**2) / 4.0
        if loc_max > worst:
            worst = loc_max
    return float(worst)


def build_locked_poynting_box_spec(
    grid_cfg: hf.YeeGridConfig,
    cfg: tkc.CausalSlabConfig,
    xy_target: float = POYNTING_XY_TARGET,
    z_target: float = POYNTING_Z_TARGET,
) -> avr.PoyntingBoxSpec:
    """Lock the vacuum Poynting monitor box strictly at |x|,|y| = 6.0 L_0 and |z| = 3.6 L_0."""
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
            f"Locked Poynting box (xy={xy_actual:.3f}, z={z_actual:.3f}) intersects slab support."
        )
    if not (2 <= ix_lo < ix_hi <= n - 2 and 2 <= iz_lo < iz_hi <= n - 2):
        raise ValueError(
            f"Locked Poynting box too close to Mur boundary: ix=({ix_lo},{ix_hi}), iz=({iz_lo},{iz_hi})."
        )

    return avr.PoyntingBoxSpec(
        ix_lo=ix_lo, ix_hi=ix_hi, iy_lo=ix_lo, iy_hi=ix_hi,
        iz_lo=iz_lo, iz_hi=iz_hi, xy_coord=xy_actual, z_coord=z_actual,
    )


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
    """Build divergence-free, polariton-equilibrated staggered Yee init for radial DBR cavity.

    - Keeps core a_core (calibrated to k_eff = 5.000 L_0^-1) fixed across all Bragg configs.
    - At delta_DBR == 0.0, delegates directly to avr.build_anapole_yee_init for exact 0.00e+00 parity.
    - At delta_DBR > 0.0, uses E_0 = (1 / (omega_knot * tilde_eps_eff)) * curl_h^*(B_0) where
      tilde_eps_eff = eps_inf + w_p * chi_eff >= 1.0, ensuring div_h^*(D_0) == 0 to machine
      precision on all interior nodes while preserving exact div_h(B_0) == 0.
    """
    if dbr.delta_dbr == 0.0:
        init_d = avr.build_anapole_yee_init(
            grid_cfg, ring_cfg, a_core=a_core, omega_knot=omega_knot, eps_eff=eps_eff0, theta0=theta0
        )
        init_d["divD0_max"] = float(eps_eff0 * init_d["divE0_max"])
        init_d["k_eff_core"] = float(k_eff_core)
        init_d["k_eff_cavity"] = float(init_d["k_eff"])
        return init_d

    h, dt, n = grid_cfg.dx, grid_cfg.dt, grid_cfg.n_cells
    wp_x, wp_y, wp_z, einf_x, einf_y, einf_z = build_radial_bragg_profiles_on_edges(
        grid_cfg, cfg, dbr, a_core=a_core, lateral_taper=lateral_taper
    )
    chi0 = cfg.chi_eff
    te_x = einf_x[:, 1:-1, 1:-1] + chi0 * wp_x[:, 1:-1, 1:-1]
    te_y = einf_y[1:-1, :, 1:-1] + chi0 * wp_y[1:-1, :, 1:-1]
    te_z = einf_z[1:-1, 1:-1, :] + chi0 * wp_z[1:-1, 1:-1, :]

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
    cb_w = float(
        np.vdot(cBx / te_x, cBx)
        + np.vdot(cBy / te_y, cBy)
        + np.vdot(cBz / te_z, cBz)
    )
    k_eff_cavity = float(np.sqrt(eps_eff0 * cb_w / max(b_sq, 1e-30)))

    u_b0 = 0.5 * dV * b_sq
    scale = 1.0 / float(np.sqrt(max(u_b0, 1e-30)))
    A0x *= scale; A0y *= scale; A0z *= scale
    B0x *= scale; B0y *= scale; B0z *= scale
    E0x *= scale; E0y *= scale; E0z *= scale

    D0x = np.zeros_like(E0x); D0y = np.zeros_like(E0y); D0z = np.zeros_like(E0z)
    D0x[:, 1:-1, 1:-1] = te_x * E0x[:, 1:-1, 1:-1]
    D0y[1:-1, :, 1:-1] = te_y * E0y[1:-1, :, 1:-1]
    D0z[1:-1, 1:-1, :] = te_z * E0z[1:-1, 1:-1, :]

    divB0_max = float(np.max(np.abs(hf.yee_div_b(B0x, B0y, B0z, h))))
    divD0_max = float(np.max(np.abs(avr.yee_div_e_interior(D0x, D0y, D0z, h))))

    c_half = float(np.cos(theta0 - 0.5 * omega_knot * dt))
    s_0 = float(np.sin(theta0))
    s_m1 = float(np.sin(theta0 - omega_knot * dt))

    Ax, Ay, Az = c_half * A0x, c_half * A0y, c_half * A0z
    Bx, By, Bz = hf.yee_curl_e(Ax, Ay, Az, h)
    Ex, Ey, Ez = s_0 * E0x, s_0 * E0y, s_0 * E0z
    Ex_nm1, Ey_nm1, Ez_nm1 = s_m1 * E0x, s_m1 * E0y, s_m1 * E0z

    return {
        "Ax": Ax, "Ay": Ay, "Az": Az,
        "Bx": Bx, "By": By, "Bz": Bz,
        "Ex": Ex, "Ey": Ey, "Ez": Ez,
        "Ex_nm1": Ex_nm1, "Ey_nm1": Ey_nm1, "Ez_nm1": Ez_nm1,
        "ring_cfg": ring_cfg,
        "a_core": float(a_core),
        "k_eff": float(k_eff_core),
        "k_eff_core": float(k_eff_core),
        "k_eff_cavity": k_eff_cavity,
        "k_pol_est": float(np.sqrt(max(k_eff_core**2 - ring_cfg.k_phi**2, 0.0))),
        "divB0_max": divB0_max,
        "divD0_max": divD0_max,
    }


# =============================================================================
# 3. Radial Bragg Causal Drude-Lorentz Slab FDTD Runner & Parity / PEC Audits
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
    _, centers = hf._yee_coordinates(grid_cfg)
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

    return {
        "centers": centers, "wp_x": wp_x, "wp_y": wp_y, "wp_z": wp_z,
        "einf_x": einf_x, "einf_y": einf_y, "einf_z": einf_z,
        "inv_einf_x": 1.0 / einf_x, "inv_einf_y": 1.0 / einf_y, "inv_einf_z": 1.0 / einf_z,
        "eps_inf_min": eps_inf_min, "eps_inf_max": eps_inf_max,
        "wp_min": wp_min, "wp_max": wp_max,
        "Ax": Ax, "Ay": Ay, "Az": Az, "Bx": Bx, "By": By, "Bz": Bz,
        "Ex": Ex, "Ey": Ey, "Ez": Ez,
        "Px": Px, "Py": Py, "Pz": Pz, "Jx": Jx, "Jy": Jy, "Jz": Jz,
        "Dx": einf_x * Ex + wp_x * Px, "Dy": einf_y * Ey + wp_y * Py, "Dz": einf_z * Ez + wp_z * Pz,
        "mur_nm1": hf._extract_mur_slabs(Ex_nm1, Ey_nm1, Ez_nm1) if bc_mode == "mur" else None,
    }


def _pack_radial_bragg_result(
    cfg: tkc.CausalSlabConfig,
    grid_cfg: hf.YeeGridConfig,
    dbr: RadialBraggSpec,
    st: dict[str, Any],
    box: avr.PoyntingBoxSpec,
    times: np.ndarray,
    arrays: tuple[np.ndarray, ...],
    diag_t_l: list[float],
    wm_l: list[float],
    max_divD_delta: float,
    max_divD_abs: float,
    elapsed_s: float,
) -> dict[str, Any]:
    """Pack Yee-ADE time series, Poynting flux split, spatially resolved CFL, and summary."""
    U_em, U_mat, U_tot, H_m, ratio, Phi_z, Phi_lat, Phi_rad, divB, curlA = arrays
    res = avr._pack_anapole_result(
        cfg, grid_cfg, box, times, U_em, U_mat, U_tot,
        H_m, ratio, Phi_z, Phi_lat, Phi_rad, diag_t_l, wm_l, divB, curlA,
    )
    cfl_dbr = compute_radial_dbr_cfl_ratio(
        cfg,
        grid_cfg,
        (st["einf_x"], st["einf_y"], st["einf_z"]),
        (st["wp_x"], st["wp_y"], st["wp_z"]),
    )
    res["cfl_ratio"] = cfl_dbr
    res["dbr"] = dbr
    res["eps_inf_min"] = st["eps_inf_min"]
    res["eps_inf_max"] = st["eps_inf_max"]
    res["wp_min"] = st["wp_min"]
    res["wp_max"] = st["wp_max"]
    res["max_divD_delta"] = max_divD_delta
    res["max_divD_abs"] = max_divD_abs
    res["elapsed_s"] = elapsed_s
    res["summary"].update({
        "cfl_ratio": cfl_dbr,
        "eps_inf_min": st["eps_inf_min"],
        "eps_inf_max": st["eps_inf_max"],
        "wp_min": st["wp_min"],
        "wp_max": st["wp_max"],
        "max_divD_delta": max_divD_delta,
        "max_divD_abs": max_divD_abs,
        "elapsed_s": elapsed_s,
    })
    return res


def run_radial_bragg_causal_slab_fdtd(
    grid_cfg: hf.YeeGridConfig,
    cfg: tkc.CausalSlabConfig,
    base_init: dict[str, Any],
    dbr: RadialBraggSpec,
    m_harm: int | None = 6,
    r0: float = ANAPOLE_CFG.r0,
    n_steps: int = DEFAULT_N_STEPS,
    bc_mode: Literal["mur", "pec"] = "mur",
    diag_stride: int = 10,
    box: avr.PoyntingBoxSpec | None = None,
) -> dict[str, Any]:
    """Evolve N12_R200 through the concentric radial Bragg causal DL PTC slab."""
    t_wall0 = time.perf_counter()
    h, dt, dV, n = grid_cfg.dx, grid_cfg.dt, grid_cfg.dV, grid_cfg.n_cells
    inv_h, c_dt_h = 1.0 / h, dt / h
    st = _init_radial_bragg_fdtd_state(grid_cfg, cfg, base_init, dbr, bc_mode)
    centers, wp_x, wp_y, wp_z = st["centers"], st["wp_x"], st["wp_y"], st["wp_z"]
    Ax, Ay, Az = st["Ax"], st["Ay"], st["Az"]
    Bx, By, Bz = st["Bx"], st["By"], st["Bz"]
    Ex, Ey, Ez = st["Ex"], st["Ey"], st["Ez"]
    Dx, Dy, Dz = st["Dx"], st["Dy"], st["Dz"]
    mur_nm1 = st["mur_nm1"]

    g_half = 0.5 * cfg.gamma * dt
    c1_j, c2_j, w0_sq = (1.0 - g_half) / (1.0 + g_half), dt / (1.0 + g_half), cfg.omega_0**2
    if box is None:
        box = build_locked_poynting_box_spec(grid_cfg, cfg)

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
    Phi_z_arr, Phi_lat_arr, Phi_rad_arr = np.zeros(n_steps), np.zeros(n_steps), np.zeros(n_steps)
    divB_max_arr, curlA_err_arr = np.zeros(n_steps), np.zeros(n_steps)
    diag_t_l: list[float] = []
    wm_l: list[float] = []

    divD0 = avr.yee_div_e_interior(Dx, Dy, Dz, h)
    max_divD_abs, max_divD_delta = float(np.max(np.abs(divD0))), 0.0
    H_m_prev = hf._fast_helicity_integral(Ax, Ay, Az, Bx, By, Bz, buf_a, buf_b, dV)
    cum_z, cum_lat = 0.0, 0.0

    for step in range(n_steps):
        t_n = step * dt
        times[step] = t_n
        do_diag = (step == 0) or (step == n_steps - 1) or (step % diag_stride == 0)

        u_e = 0.5 * dV * (
            tkc._vdot_edge_weighted(Ex, Ex, st["einf_x"], tmp_x, 0)
            + tkc._vdot_edge_weighted(Ey, Ey, st["einf_y"], tmp_y, 1)
            + tkc._vdot_edge_weighted(Ez, Ez, st["einf_z"], tmp_z, 2)
        )
        np.multiply(Ex, dt, out=tmp_x); Ax -= tmp_x
        np.multiply(Ey, dt, out=tmp_y); Ay -= tmp_y
        np.multiply(Ez, dt, out=tmp_z); Az -= tmp_z

        b_box_prev = avr._sample_b_box_slabs(Bx, By, Bz, box)
        Bx_p, By_p, Bz_p = (Bx.copy(), By.copy(), Bz.copy()) if (do_diag and m_harm is not None) else (None, None, None)

        u_b = tkp._step_faraday_and_ub_inplace(Bx, By, Bz, Ex, Ey, Ez, fx1, fx2, fy1, fy2, fz1, fz2, c_dt_h, dV)
        u_em = u_e + u_b

        p_z, p_lat = avr._compute_poynting_box_flux(Ex, Ey, Ez, Bx, By, Bz, b_box_prev, box, h)
        cum_z += p_z * dt; cum_lat += p_lat * dt
        Phi_z_arr[step], Phi_lat_arr[step], Phi_rad_arr[step] = cum_z, cum_lat, cum_z + cum_lat

        if do_diag and m_harm is not None and Bx_p is not None and By_p is not None and Bz_p is not None:
            wm = avr.compute_azimuthal_mode_purity(
                Ex, Ey, Ez, Bx_p, By_p, Bz_p, Bx, By, Bz, centers, m_harm=m_harm, r0=r0, eps_eff=cfg.eps_eff
            )
            diag_t_l.append(t_n); wm_l.append(wm)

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
        u_mat = tkc._step_causal_ade_interior(
            Ex, Ey, Ez, Dx, Dy, Dz, st["Px"], st["Py"], st["Pz"], st["Jx"], st["Jy"], st["Jz"],
            Bx, By, Bz, wp_x, wp_y, wp_z, st["inv_einf_x"], st["inv_einf_y"], st["inv_einf_z"],
            ex1, ex2, ey1, ey2, ez1, ez2, cfg.wp_sq_t(t_n), w0_sq, c1_j, c2_j, dt, c_dt_h, dV,
        )
        U_em_arr[step], U_mat_arr[step], U_tot_arr[step] = u_em, u_mat, u_em + u_mat

        if bc_mode == "mur" and mur_n is not None and mur_nm1 is not None:
            hf._apply_mur_abc_slabs(Ex, Ey, Ez, mur_n, mur_nm1, c_dt_h)
            hf._sync_boundary_d(Dx, Dy, Dz, Ex, Ey, Ez, 1.0)
            mur_nm1 = mur_n

        if step == n_steps - 1 or (step % 25 == 0):
            divD_c = avr.yee_div_e_interior(Dx, Dy, Dz, h)
            max_divD_abs = max(max_divD_abs, float(np.max(np.abs(divD_c))))
            max_divD_delta = max(max_divD_delta, float(np.max(np.abs(divD_c - divD0))))

    arrs = (U_em_arr, U_mat_arr, U_tot_arr, H_m_arr, ratio_arr, Phi_z_arr, Phi_lat_arr, Phi_rad_arr, divB_max_arr, curlA_err_arr)
    return _pack_radial_bragg_result(
        cfg, grid_cfg, dbr, st, box, times, arrs, diag_t_l, wm_l, max_divD_delta, max_divD_abs, time.perf_counter() - t_wall0
    )


def run_solver_equivalence_audit(n_cells: int = 24, n_steps: int = 40) -> dict[str, float]:
    """Verify bit-for-bit (0.00e+00) equivalence at delta_DBR=0.0 vs anapole_vortex_ring_ptc.py."""
    grid_a = hf.YeeGridConfig(n_cells=n_cells, domain_size=9.6, courant=COURANT, chirality=1)
    cfg_a = tkc.CausalSlabConfig(
        name="delta_DBR=0 Equiv Audit", model="causal_dl", mod_depth=0.16, gamma_ratio=GAMMA_RATIO,
        slab_half_width=2.2, taper_width=0.6,
    )
    dbr_zero = RadialBraggSpec("d00_audit", "Zero contrast", "d=0", delta_dbr=0.0, g_r=8.5)
    init_a = avr.build_anapole_yee_init(
        grid_a, ANAPOLE_CFG, omega_knot=OMEGA_KNOT_REF, eps_eff=EPS_EFF_REF
    )
    box_ref = avr.build_poynting_box_spec(grid_a, cfg_a)
    ref = avr.run_anapole_causal_slab_fdtd(
        grid_a, cfg_a, base_init=init_a, m_harm=6, r0=ANAPOLE_CFG.r0,
        n_steps=n_steps, bc_mode="mur", diag_stride=10,
    )
    dbr_res = run_radial_bragg_causal_slab_fdtd(
        grid_a, cfg_a, base_init=init_a, dbr=dbr_zero, m_harm=6, r0=ANAPOLE_CFG.r0,
        n_steps=n_steps, bc_mode="mur", diag_stride=10, box=box_ref,
    )
    return {
        "max_rel_U_diff": float(np.max(np.abs(ref["U_em"] - dbr_res["U_em"])) / max(float(np.max(ref["U_em"])), 1e-30)),
        "max_rel_Hm_diff": float(np.max(np.abs(ref["H_m"] - dbr_res["H_m"])) / max(float(np.max(np.abs(ref["H_m"]))), 1e-30)),
        "max_abs_Phi_z_diff": float(np.max(np.abs(ref["Phi_z"] - dbr_res["Phi_z"]))),
        "max_abs_Phi_lat_diff": float(np.max(np.abs(ref["Phi_lat"] - dbr_res["Phi_lat"]))),
        "max_abs_WM_diff": float(np.max(np.abs(ref["W_M"] - dbr_res["W_M"]))),
    }


def run_patterned_pec_energy_audit(n_cells: int = 24, n_steps: int = 60) -> dict[str, float]:
    """Verify exact discrete symplectic energy conservation for delta_DBR=0.55 PEC cavity."""
    grid_p = hf.YeeGridConfig(n_cells=n_cells, domain_size=9.6, courant=COURANT, chirality=1)
    cfg_p = tkc.CausalSlabConfig(
        name="Radial DBR PEC Audit", model="causal_dl", mod_depth=0.0, gamma_ratio=0.0,
        slab_half_width=2.2, taper_width=0.6,
    )
    dbr_p = RadialBraggSpec("d55_pec", "PEC d=0.55", "PEC", delta_dbr=DEFAULT_DELTA_HIGH, g_r=8.5)
    init_p = build_radial_bragg_anapole_init(
        grid_p, ANAPOLE_CFG, cfg_p, dbr_p, a_core=0.45, k_eff_core=K_TARGET, lateral_taper=False
    )
    box_p = avr.build_poynting_box_spec(grid_p, cfg_p)
    res = run_radial_bragg_causal_slab_fdtd(
        grid_p, cfg_p, base_init=init_p, dbr=dbr_p, m_harm=None, n_steps=n_steps,
        bc_mode="pec", diag_stride=20, box=box_p,
    )
    u_tot = res["U_tot"]
    rel_drift = float(np.max(np.abs(u_tot - u_tot[0])) / max(abs(u_tot[0]), 1e-30))
    return {
        "max_rel_energy_err": rel_drift,
        "max_divB": res["max_divB"],
        "max_divD_delta": res["max_divD_delta"],
        "max_divD_abs": res["max_divD_abs"],
        "max_curlA_rel": res["max_curlA_rel"],
        "cfl_ratio": res["cfl_ratio"],
        "eps_inf_min": res["eps_inf_min"],
        "wp_min": res["wp_min"],
    }


# =============================================================================
# 4. Two-Stage Radial Bragg Pitch & Contrast Sweep Orchestration
# =============================================================================


def _m_tag(m_val: float) -> str:
    return f"m{int(round(100.0 * m_val)):02d}"


def _dispatch_spec_jobs(
    specs: tuple[RadialBraggSpec, ...],
    inits: dict[str, dict[str, Any]],
    grid_cfg: hf.YeeGridConfig,
    box: avr.PoyntingBoxSpec,
    m_values: tuple[float, ...],
    gamma_ratio: float,
    n_steps: int,
    workers: int,
    verbose: bool,
    stage_label: str,
) -> dict[str, dict[str, Any]]:
    """Dispatch lossless + damped FDTD jobs for a list of RadialBraggSpec configs."""
    jobs: list[tuple[str, RadialBraggSpec, tkc.CausalSlabConfig, dict[str, Any]]] = []
    for dbr in specs:
        jobs.append((
            f"lossless_{dbr.key}",
            dbr,
            tkc.CausalSlabConfig(
                name=f"Lossless {dbr.short_label} m=0.00 g=0.00",
                model="causal_dl", mod_depth=0.0, gamma_ratio=0.0,
            ),
            inits[dbr.key],
        ))
        for mv in m_values:
            jobs.append((
                f"{dbr.key}_{_m_tag(mv)}",
                dbr,
                tkc.CausalSlabConfig(
                    name=f"{dbr.short_label} m={mv:.2f} g={gamma_ratio:.2f}",
                    model="causal_dl", mod_depth=float(mv), gamma_ratio=gamma_ratio,
                ),
                inits[dbr.key],
            ))

    def _exec(item: tuple[str, RadialBraggSpec, tkc.CausalSlabConfig, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        tag, dbr_s, cfg_s, init_d = item
        res = run_radial_bragg_causal_slab_fdtd(
            grid_cfg, cfg_s, base_init=init_d, dbr=dbr_s, m_harm=ANAPOLE_CFG.m_harm,
            r0=ANAPOLE_CFG.r0, n_steps=n_steps, bc_mode="mur", diag_stride=10, box=box,
        )
        return tag, res

    if verbose:
        print(
            f"    [{stage_label}] Dispatching {len(jobs)} FDTD runs "
            f"({grid_cfg.n_cells}^3 x {n_steps} steps) with max_workers={workers} ...",
            flush=True,
        )
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            pairs = list(ex.map(_exec, jobs))
    else:
        pairs = [_exec(item) for item in jobs]
    return dict(pairs)


def run_radial_bragg_sweep(
    n_cells: int = DEFAULT_N_CELLS,
    n_steps: int = DEFAULT_N_STEPS,
    courant: float = COURANT,
    gr_values: tuple[float, ...] = DEFAULT_GR_VALUES,
    delta_sweep: float = DEFAULT_DELTA_SWEEP,
    delta_high: float = DEFAULT_DELTA_HIGH,
    m_values: tuple[float, ...] = DEFAULT_M_VALUES,
    gamma_ratio: float = GAMMA_RATIO,
    parallel: bool = True,
    max_workers: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run two-stage concentric radial Bragg pitch & high-contrast sweep for N12_R200."""
    t_all0 = time.perf_counter()
    grid_cfg = hf.YeeGridConfig(n_cells=n_cells, domain_size=DOMAIN_SIZE, courant=courant, chirality=1)
    cfg_ref = tkc.CausalSlabConfig(name="ref", model="causal_dl", gamma_ratio=gamma_ratio)
    box = build_locked_poynting_box_spec(grid_cfg, cfg_ref)

    equiv_audit = run_solver_equivalence_audit(n_cells=24, n_steps=40)
    pec_audit = run_patterned_pec_energy_audit(n_cells=24, n_steps=60)
    m_bulk_verified = avr.verify_bulk_floquet_floor(gamma_ratio=gamma_ratio)

    # Calibrate core width a_core once on unpatterned slab so core k_eff = 5.000 stays untouched
    a_core_ref, k_eff_ref = avr.calibrate_anapole_core_width(grid_cfg, ANAPOLE_CFG)
    if verbose:
        print(
            f"    Core calibration locked: a_core={a_core_ref:.5f} L_0, k_eff={k_eff_ref:.5f} L_0^-1, "
            f"r_turnon={ANAPOLE_CFG.r0 + DBR_TURNON_CORE_MULT * a_core_ref:.4f} L_0",
            flush=True,
        )

    stage1_specs = make_stage1_specs(gr_values=gr_values, delta_sweep=delta_sweep)
    inits: dict[str, dict[str, Any]] = {}
    for dbr in stage1_specs:
        ini = build_radial_bragg_anapole_init(
            grid_cfg, ANAPOLE_CFG, cfg_ref, dbr, a_core=a_core_ref, k_eff_core=k_eff_ref
        )
        inits[dbr.key] = ini

    default_workers = min(6, os.cpu_count() or 4)
    workers = 1 if not parallel else max(1, default_workers if max_workers is None else max_workers)

    results = _dispatch_spec_jobs(
        stage1_specs, inits, grid_cfg, box, m_values, gamma_ratio, n_steps,
        min(workers, len(stage1_specs) * (1 + len(m_values))), verbose, "Stage 1: G_r sweep",
    )

    m_arr = np.asarray(m_values, dtype=np.float64)
    m_crit_by_key: dict[str, float] = {}
    for dbr in stage1_specs:
        gains = np.array([results[f"{dbr.key}_{_m_tag(mv)}"]["summary"]["U_gain"] for mv in m_values])
        m_crit_by_key[dbr.key] = avr.extract_m_crit(m_arr, gains)

    # Select optimal G_r at delta_DBR = 0.35 minimizing m_crit (lossless Phi_lat tie-breaker)
    sweep_candidates = [d for d in stage1_specs if d.delta_dbr > 0.0]
    best_stage1 = min(
        sweep_candidates,
        key=lambda d: (
            m_crit_by_key[d.key] if np.isfinite(m_crit_by_key[d.key]) else 1e9,
            results[f"lossless_{d.key}"]["summary"]["Phi_lat_norm"],
        ),
    )
    gr_opt = best_stage1.g_r
    if verbose:
        print(
            f"    Optimal Stage 1 pitch: G_r*={gr_opt:.1f} L_0^-1 "
            f"(m_crit={m_crit_by_key[best_stage1.key]:.4f}, "
            f"Phi_lat/U0={results[f'lossless_{best_stage1.key}']['summary']['Phi_lat_norm']:.4f}) "
            f"-> dispatching delta_DBR={delta_high:.2f}",
            flush=True,
        )

    d_hi_tag = int(round(100.0 * delta_high))
    gr_opt_tag = int(round(10.0 * gr_opt))
    high_spec = RadialBraggSpec(
        key=f"d{d_hi_tag:02d}_G{gr_opt_tag:03d}",
        label=f"High-Contrast DBR (d={delta_high:.2f}, Gr={gr_opt:.1f})",
        short_label=f"d={delta_high:.2f} Gr={gr_opt:.1f}*",
        delta_dbr=float(delta_high),
        g_r=float(gr_opt),
    )
    inits[high_spec.key] = build_radial_bragg_anapole_init(
        grid_cfg, ANAPOLE_CFG, cfg_ref, high_spec, a_core=a_core_ref, k_eff_core=k_eff_ref
    )
    stage2_results = _dispatch_spec_jobs(
        (high_spec,), inits, grid_cfg, box, m_values, gamma_ratio, n_steps,
        min(workers, 1 + len(m_values)), verbose, f"Stage 2: d={delta_high:.2f} @ Gr*={gr_opt:.1f}",
    )
    results.update(stage2_results)

    gains_hi = np.array([results[f"{high_spec.key}_{_m_tag(mv)}"]["summary"]["U_gain"] for mv in m_values])
    m_crit_by_key[high_spec.key] = avr.extract_m_crit(m_arr, gains_hi)

    all_specs = stage1_specs + (high_spec,)
    return {
        "grid": grid_cfg,
        "box": box,
        "a_core": a_core_ref,
        "k_eff_core": k_eff_ref,
        "dbr_specs": all_specs,
        "stage1_specs": stage1_specs,
        "high_spec": high_spec,
        "gr_opt": gr_opt,
        "m_values": m_arr,
        "gamma_ratio": gamma_ratio,
        "workers_used": workers,
        "inits": inits,
        "results": results,
        "m_crit_by_key": m_crit_by_key,
        "equiv_audit": equiv_audit,
        "pec_audit": pec_audit,
        "m_bulk_verified": m_bulk_verified,
        "elapsed_s": time.perf_counter() - t_all0,
    }


# =============================================================================
# 5. Mandatory Conservation Audits & Structured Summary Tables
# =============================================================================


def verify_conservation(
    sym_checks: dict[str, bool],
    exp: dict[str, Any],
) -> dict[str, Any]:
    """Compute and assert all symbolic, parity, divergence, gauge, CFL, and purity invariants."""
    inits = exp["inits"]
    results = exp["results"]
    dbr_specs: tuple[RadialBraggSpec, ...] = exp["dbr_specs"]
    equiv = exp["equiv_audit"]
    pec = exp["pec_audit"]
    box: avr.PoyntingBoxSpec = exp["box"]

    keys = [d.key for d in dbr_specs]
    max_divB0 = max(inits[k]["divB0_max"] for k in keys)
    max_divD0 = max(inits[k]["divD0_max"] for k in keys)
    max_keff_err = abs(exp["k_eff_core"] - K_TARGET)

    all_runs = list(results.values())
    dbr_runs = [r for r in all_runs if r["dbr"].delta_dbr > 0.0]
    max_divB = max([pec["max_divB"]] + [r["max_divB"] for r in all_runs])
    max_divD_delta = max([pec["max_divD_delta"]] + [r["max_divD_delta"] for r in all_runs])
    max_divD_dbr = max([pec["max_divD_abs"]] + [r["max_divD_abs"] for r in dbr_runs]) if dbr_runs else pec["max_divD_abs"]
    max_curlA = max([pec["max_curlA_rel"]] + [r["max_curlA_rel"] for r in all_runs])
    max_cfl = max([pec["cfl_ratio"]] + [r["cfl_ratio"] for r in all_runs])
    min_eps_inf = min([pec["eps_inf_min"]] + [r["eps_inf_min"] for r in all_runs])
    min_wp = min([pec["wp_min"]] + [r["wp_min"] for r in all_runs])
    min_W6_0 = min(r["summary"]["W_M_0"] for r in all_runs)
    min_Hm0 = min(results[f"lossless_{k}"]["summary"]["H_m0"] for k in keys)

    equiv_exact_zero = (
        equiv["max_rel_U_diff"] == 0.0
        and equiv["max_rel_Hm_diff"] == 0.0
        and equiv["max_abs_Phi_z_diff"] == 0.0
        and equiv["max_abs_Phi_lat_diff"] == 0.0
        and equiv["max_abs_WM_diff"] == 0.0
    )
    box_locked_ok = (
        abs(box.xy_coord - POYNTING_XY_TARGET) < 1e-12
        and abs(box.z_coord - POYNTING_Z_TARGET) < 1e-12
    )

    checks: dict[str, bool] = {
        "sympy_all_symbolic_proofs": all(sym_checks.values()),
        "exact_bit_for_bit_parity_delta_dbr_0": equiv_exact_zero,
        "patterned_pec_symplectic_energy_lt_1e-12": pec["max_rel_energy_err"] < 1e-12,
        "patterned_eps_inf_ge_1_everywhere": min_eps_inf >= 1.0 - 1e-12,
        "patterned_wp0_sq_ge_0_everywhere": min_wp >= -1e-12,
        "locked_poynting_box_xy6p0_z3p6": box_locked_ok,
        "init_discrete_divB0_lt_1e-13": max_divB0 < 1e-13,
        "init_discrete_divD0_lt_1e-13": max_divD0 < 1e-13,
        "core_keff_calibration_locked_to_5p000": max_keff_err < 1e-3,
        "init_positive_helicity_Hm0": min_Hm0 > 0.0,
        "all_runs_discrete_divB_lt_1e-12": max_divB < 1e-12,
        "all_runs_discrete_delta_divD_lt_1e-12": max_divD_delta < 1e-12,
        "dbr_runs_discrete_divD_abs_lt_1e-12": max_divD_dbr < 1e-12,
        "all_runs_radiation_gauge_lt_1e-12": max_curlA < 1e-12,
        "all_runs_yee_ade_cfl_lt_1": max_cfl < 1.0,
        "all_runs_W6_init_gt_0p95": min_W6_0 > 0.95,
        "bulk_floquet_floor_verified_0p0583": abs(exp["m_bulk_verified"] - M_BULK_REF) < 0.002,
    }
    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "metrics": {
            "n_runs": len(all_runs),
            "max_divB0": max_divB0,
            "max_divD0": max_divD0,
            "max_keff_err": max_keff_err,
            "max_divB": max_divB,
            "max_divD_delta": max_divD_delta,
            "max_divD_dbr": max_divD_dbr,
            "max_curlA_rel": max_curlA,
            "max_cfl": max_cfl,
            "min_eps_inf": min_eps_inf,
            "min_wp": min_wp,
            "min_W6_0": min_W6_0,
            "min_Hm0": min_Hm0,
            "equiv_U_diff": equiv["max_rel_U_diff"],
            "equiv_Hm_diff": equiv["max_rel_Hm_diff"],
            "pec_energy_err": pec["max_rel_energy_err"],
            "m_bulk_verified": exp["m_bulk_verified"],
        },
    }


def _nearest_m_key(m_vals: np.ndarray, target_m: float) -> tuple[str, float]:
    idx = int(np.argmin(np.abs(m_vals - target_m)))
    val = float(m_vals[idx])
    return _m_tag(val), val


def print_summary_tables(exp: dict[str, Any], ver: dict[str, Any]) -> None:
    """Print cavity material diagnostics, headline radial-DBR summary, full sweep, and audit."""
    inits = exp["inits"]
    results = exp["results"]
    dbr_specs: tuple[RadialBraggSpec, ...] = exp["dbr_specs"]
    m_vals = exp["m_values"]
    g_rat = exp["gamma_ratio"]
    box: avr.PoyntingBoxSpec = exp["box"]
    grid: hf.YeeGridConfig = exp["grid"]
    first_key = dbr_specs[0].key
    t_end = results[f"lossless_{first_key}"]["t"][-1] + grid.dt

    mc_base = exp["m_crit_by_key"].get("d00_base", exp["m_crit_by_key"][first_key])
    m_bulk = M_BULK_REF
    base_gap = max(mc_base - m_bulk, 1e-12)
    r_turnon = ANAPOLE_CFG.r0 + DBR_TURNON_CORE_MULT * exp["a_core"]

    print("\n" + "=" * 120)
    print("STAGE 1B TIER-2: SYMMETRY-PRESERVING CONCENTRIC RADIAL BRAGG CAVITY AROUND N12_R200 ANAPOLE")
    print(
        f"Grid: {grid.n_cells}^3, L={grid.domain_size:.1f} L_0, dx={grid.dx:.2f}, dt={grid.dt:.3f}, "
        f"T={t_end:.1f} L_0/c, N=12 (M=6), R0={ANAPOLE_CFG.r0:.2f} L_0, a_core={exp['a_core']:.5f} L_0, "
        f"r_turnon={r_turnon:.4f} L_0"
    )
    print(
        f"Locked Poynting box: |x|,|y|={box.xy_coord:.1f} L_0, |z|={box.z_coord:.1f} L_0 | "
        f"Optimal Stage-1 pitch: G_r*={exp['gr_opt']:.1f} L_0^-1"
    )
    print("=" * 120)

    print("\n[1] Concentric Radial Bragg Cavity Profiles & Core Calibration Preservation (d/dphi eps = 0)")
    print(
        f"{'Config':<11} {'d_DBR':>6} {'G_r':>5} {'Pitch':>7} {'eps_min':>8} {'eps_max':>8} "
        f"{'wp_max':>7} {'k_core':>7} {'k_cav':>7} {'|divB0|':>9} {'|div*D0|':>9}"
    )
    print("-" * 102)
    for dbr in dbr_specs:
        ini = inits[dbr.key]
        s0 = results[f"lossless_{dbr.key}"]["summary"]
        pitch_str = f"{dbr.radial_pitch:7.4f}" if dbr.delta_dbr > 0.0 else "    ---"
        gr_str = f"{dbr.g_r:5.1f}" if dbr.delta_dbr > 0.0 else "  ---"
        print(
            f"{dbr.key:<11} {dbr.delta_dbr:6.2f} {gr_str} {pitch_str} "
            f"{s0['eps_inf_min']:8.4f} {s0['eps_inf_max']:8.4f} {s0['wp_max']:7.4f} "
            f"{ini['k_eff_core']:7.4f} {ini['k_eff_cavity']:7.4f} "
            f"{ini['divB0_max']:9.2e} {ini['divD0_max']:9.2e}"
        )

    m_ref_tag, m_ref_val = _nearest_m_key(m_vals, 0.13)
    print("\n[2] Headline Concentric Radial Bragg Summary (Lossless Leakage vs. Damped m_crit & Integrity)")
    print(
        f"{'Config':<11} {'d_DBR':>5} {'G_r':>5} | {'Phi_z/U0':>8} {'Phi_lat/U0':>10} {'dPhi_lat':>9} "
        f"| {'m_crit':>7} {'GapClsd':>8} | {'W6(T)*':>7} {'H(T)/H0*':>9}"
    )
    print("-" * 102)
    lat_base = results[f"lossless_{first_key}"]["summary"]["Phi_lat_norm"]
    for dbr in dbr_specs:
        sl = results[f"lossless_{dbr.key}"]["summary"]
        sd = results[f"{dbr.key}_{m_ref_tag}"]["summary"]
        mc = exp["m_crit_by_key"][dbr.key]
        dlat_pct = 100.0 * (sl["Phi_lat_norm"] - lat_base) / max(abs(lat_base), 1e-30)
        gr_str = f"{dbr.g_r:5.1f}" if dbr.delta_dbr > 0.0 else "  ---"
        if np.isfinite(mc):
            mc_str = f"{mc:7.4f}"
            gap_str = f"{100.0 * (mc_base - mc) / base_gap:+7.1f}%"
        else:
            mc_str = f"  >{m_vals[-1]:.2f}"
            gap_str = "     n/a"
        print(
            f"{dbr.key:<11} {dbr.delta_dbr:5.2f} {gr_str} | "
            f"{sl['Phi_z_norm']:8.4f} {sl['Phi_lat_norm']:10.4f} {dlat_pct:+8.1f}% | "
            f"{mc_str} {gap_str} | {sd['W_M_T']:7.4f} {sd['H_ret']:9.4f}"
        )
    print(
        f"    (* Damped integrity columns reported at m={m_ref_val:.2f}, gamma/omega_0={g_rat:.2f}; "
        f"GapClsd = (m_c(0) - m_c) / (m_c(0) - {m_bulk:.4f}), "
        f"m_bulk verified = {exp['m_bulk_verified']:.4f})"
    )

    print(f"\n[3] Full Damped Parametric Sweep (gamma/omega_0 = {g_rat:.2f})")
    print(
        f"{'Config':<11} {'m':>5} {'U(T)/U0':>10} {'Phi_rad':>9} {'Phi_z':>9} "
        f"{'Phi_lat':>9} {'H(T)/H0':>9} {'W6(0)':>7} {'W6(T)':>7} {'CFL':>6}"
    )
    print("-" * 92)
    for dbr in dbr_specs:
        for mv in m_vals:
            s = results[f"{dbr.key}_{_m_tag(mv)}"]["summary"]
            print(
                f"{dbr.key:<11} {mv:5.2f} {s['U_gain']:10.4f} {s['Phi_rad_norm']:9.4f} "
                f"{s['Phi_z_norm']:9.4f} {s['Phi_lat_norm']:9.4f} {s['H_ret']:9.4f} "
                f"{s['W_M_0']:7.4f} {s['W_M_T']:7.4f} {s['cfl_ratio']:6.4f}"
            )
        print("-" * 92)

    print("\n[4] Verification & Conservation Audit Summary")
    for k, ok in ver["checks"].items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {k}")
    m = ver["metrics"]
    print(
        f"    Runs={m['n_runs']}, max|div_h B|={m['max_divB']:.2e}, "
        f"max|d(div*D)|={m['max_divD_delta']:.2e}, max|div*D|_DBR={m['max_divD_dbr']:.2e}, "
        f"max|B-curl A|_rel={m['max_curlA_rel']:.2e}, max CFL={m['max_cfl']:.4f}"
    )
    print(
        f"    delta_DBR=0 parity: U_diff={m['equiv_U_diff']:.2e}, Hm_diff={m['equiv_Hm_diff']:.2e} | "
        f"Patterned PEC energy err={m['pec_energy_err']:.2e} | Wall time={exp['elapsed_s']:.1f}s"
    )
    print(f"    OVERALL STATUS: {'ALL CHECKS PASSED' if ver['all_passed'] else 'VERIFICATION FAILED'}")
    print("=" * 120)


# =============================================================================
# 6. 4-Panel Diagnostic Figure & CLI Entry Point
# =============================================================================


def _dbr_plot_styles(dbr_specs: tuple[RadialBraggSpec, ...]) -> tuple[dict[str, str], dict[str, str]]:
    """Assign distinct colors and markers to baseline, G_r sweep, and high-contrast configs."""
    palette = ["#2563eb", "#0891b2", "#059669", "#d97706", "#7c3aed"]
    mk_list = ["s", "^", "D", "v", "P"]
    colors, markers = {}, {}
    idx_s = 0
    for dbr in dbr_specs:
        if dbr.delta_dbr == 0.0:
            colors[dbr.key] = "#334155"
            markers[dbr.key] = "o"
        elif dbr.delta_dbr >= DEFAULT_DELTA_HIGH - 1e-6:
            colors[dbr.key] = "#dc2626"
            markers[dbr.key] = "*"
        else:
            colors[dbr.key] = palette[idx_s % len(palette)]
            markers[dbr.key] = mk_list[idx_s % len(mk_list)]
            idx_s += 1
    return colors, markers


def _plot_panel_a_cavity(ax: plt.Axes, exp: dict[str, Any]) -> None:
    """Panel (a): z=0 eps_eff(x, y, 0) map of optimal high-contrast radial DBR with N12_R200 ring."""
    hi: RadialBraggSpec = exp["high_spec"]
    a_core: float = exp["a_core"]
    cfg_ref = tkc.CausalSlabConfig(name="plot", model="causal_dl")
    r_lim = 5.6
    xy = np.linspace(-r_lim, r_lim, 281)
    XX, YY = np.meshgrid(xy, xy, indexing="ij")
    g_map = eval_radial_bragg_g_2d(XX, YY, hi.r0, a_core, hi.g_r, hi.turnon_core_mult, hi.turnon_width)
    f_map = np.maximum(0.0, 1.0 + hi.delta_dbr * g_map)
    s_lat = tkc.smooth_slab_profile(xy, exp["grid"].half_domain - 1.0, 0.8)
    s_2d = s_lat[:, None] * s_lat[None, :]
    wp_map = np.maximum(0.0, s_2d * f_map)
    eps_eff_map = np.maximum(1.0, 1.0 + (cfg_ref.eps_inf - 1.0) * wp_map) + cfg_ref.chi_eff * wp_map

    im = ax.imshow(
        eps_eff_map.T, origin="lower", extent=[-r_lim, r_lim, -r_lim, r_lim],
        cmap="viridis", vmin=1.0, vmax=float(np.max(eps_eff_map)), aspect="equal",
    )
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="$\\tilde{\\varepsilon}_{\\mathrm{eff}}(x, y, 0)$")

    phi_ring = np.linspace(0.0, 2.0 * np.pi, 240)
    r0 = ANAPOLE_CFG.r0
    r_on = r0 + hi.turnon_core_mult * a_core
    ax.plot(r0 * np.cos(phi_ring), r0 * np.sin(phi_ring), color="white", lw=1.5, ls="--", label="$R_0 = 2.00\\,L_0$")
    ax.plot(r_on * np.cos(phi_ring), r_on * np.sin(phi_ring), color="#38bdf8", lw=1.2, ls=":", label=f"$r_{{\\mathrm{{on}}}} = {r_on:.2f}\\,L_0$")
    phi_v = np.linspace(0.0, 2.0 * np.pi, ANAPOLE_CFG.n_vortices, endpoint=False)
    for idx, ph in enumerate(phi_v):
        col = "#fef08a" if (idx % 2 == 0) else "#f87171"
        lbl = "N=12 alt. vortices" if idx == 0 else None
        ax.scatter([r0 * np.cos(ph)], [r0 * np.sin(ph)], s=36, color=col, edgecolor="black", lw=0.6, zorder=5, label=lbl)

    ax.set_title(
        f"(a) Concentric Radial DBR ($\\partial_\\phi\\varepsilon=0$, $\\delta={hi.delta_dbr:.2f}$, "
        f"$G_r^*={hi.g_r:.1f}\\,L_0^{{-1}}$)",
        fontsize=10.1,
    )
    ax.set_xlabel("$x$ [$L_0$]")
    ax.set_ylabel("$y$ [$L_0$]")
    ax.legend(loc="upper right", fontsize=7.3, framealpha=0.88)


def _plot_panel_b_leakage(ax: plt.Axes, exp: dict[str, Any]) -> None:
    """Panel (b): Lossless (m=0, gamma=0) stacked axial Phi_z vs. lateral Phi_lat Poynting split."""
    dbr_specs: tuple[RadialBraggSpec, ...] = exp["dbr_specs"]
    results = exp["results"]
    x_pos = np.arange(len(dbr_specs))
    phi_z = np.array([results[f"lossless_{d.key}"]["summary"]["Phi_z_norm"] for d in dbr_specs])
    phi_lat = np.array([results[f"lossless_{d.key}"]["summary"]["Phi_lat_norm"] for d in dbr_specs])
    phi_tot = phi_z + phi_lat

    ax.bar(x_pos, phi_z, width=0.56, color="#2b6cb0", edgecolor="#1a365d", label="Axial $\\Phi_z / U_0$")
    ax.bar(
        x_pos, phi_lat, width=0.56, bottom=phi_z, color="#ed8936", edgecolor="#7b341e",
        label="Lateral $\\Phi_{\\mathrm{lat}} / U_0$",
    )
    lat0 = max(abs(phi_lat[0]), 1e-30)
    for i in range(len(dbr_specs)):
        dlat = 100.0 * (phi_lat[i] - phi_lat[0]) / lat0
        tag_s = "ref" if i == 0 else f"$\\Delta\\Phi_{{\\mathrm{{lat}}}}:{dlat:+.1f}\\%$"
        ax.text(
            x_pos[i], phi_tot[i] + 0.014, f"$\\Phi={phi_tot[i]:.3f}$\n{tag_s}",
            ha="center", va="bottom", fontsize=7.2,
        )
    if len(dbr_specs) >= 6:
        ax.axvline(4.5, color="#dc2626", ls="--", lw=1.1, alpha=0.75)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        [
            "Base\n$\\delta=0$" if d.delta_dbr == 0.0
            else f"$\\delta={d.delta_dbr:.2f}$\n$G_r={d.g_r:.1f}$"
            for d in dbr_specs
        ],
        fontsize=8.0,
    )
    ax.set_ylim(0.0, max(phi_tot) * 1.30)
    ax.set_ylabel("Lossless Cumulative Leakage $\\Phi / U_0$ ($m=0, \\gamma=0$)")
    ax.set_title("(b) Lossless Axial ($\\Phi_z$) vs. Lateral ($\\Phi_{\\mathrm{lat}}$) Poynting Leakage", fontsize=10.1)
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)


def _plot_panel_c_gain(
    ax: plt.Axes,
    exp: dict[str, Any],
    colors: dict[str, str],
    markers: dict[str, str],
) -> None:
    """Panel (c): Semilogy final energy gain U_EM(T)/U_EM(0) vs. modulation depth m."""
    dbr_specs: tuple[RadialBraggSpec, ...] = exp["dbr_specs"]
    results = exp["results"]
    m_vals = exp["m_values"]
    g_rat = exp["gamma_ratio"]

    for dbr in dbr_specs:
        gains = [results[f"{dbr.key}_{_m_tag(mv)}"]["summary"]["U_gain"] for mv in m_vals]
        mc = exp["m_crit_by_key"][dbr.key]
        mc_lbl = f"$m_c={mc:.4f}$" if np.isfinite(mc) else f"$m_c>{m_vals[-1]:.2f}$"
        ms = 8.0 if dbr.delta_dbr >= DEFAULT_DELTA_HIGH - 1e-6 else 5.2
        lw = 2.3 if dbr.delta_dbr >= DEFAULT_DELTA_HIGH - 1e-6 else 1.7
        ax.semilogy(
            m_vals, gains, color=colors[dbr.key], marker=markers[dbr.key],
            lw=lw, ms=ms, label=f"{dbr.short_label} ({mc_lbl})",
        )
        if np.isfinite(mc):
            ax.plot([mc], [1.0], marker="D", ms=5.8, color=colors[dbr.key], markeredgecolor="black", zorder=6)

    ax.axhline(1.0, color="black", lw=1.1, alpha=0.7, label="Break-even $U(T)=U(0)$")
    ax.axvline(M_BULK_REF, color="#111111", ls="-.", lw=1.4, label=f"Bulk floor $m_{{\\mathrm{{bulk}}}}={M_BULK_REF:.4f}$")
    ax.set_title(
        f"(c) Parametric Gain $U_{{\\mathrm{{EM}}}}(T)/U_{{\\mathrm{{EM}}}}(0)$ vs. $m$ ($\\gamma/\\omega_0={g_rat:.2f}$)",
        fontsize=10.1,
    )
    ax.set_xlabel("Modulation Depth $m$")
    ax.set_ylabel("Final Energy Gain $U_{\\mathrm{EM}}(T) / U_{\\mathrm{EM}}(0)$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.92)


def _plot_panel_d_threshold_integrity(
    ax: plt.Axes,
    exp: dict[str, Any],
) -> None:
    """Panel (d): m_crit vs. radial Bragg pitch G_r with W6(T) & H(T)/H(0) on twin axis."""
    stage1_specs: tuple[RadialBraggSpec, ...] = exp["stage1_specs"]
    hi_spec: RadialBraggSpec = exp["high_spec"]
    results = exp["results"]
    m_ref_tag, m_ref_val = _nearest_m_key(exp["m_values"], 0.13)

    base_spec = stage1_specs[0]
    mc_base = exp["m_crit_by_key"][base_spec.key]
    sweep_specs = [d for d in stage1_specs if d.delta_dbr > 0.0]

    gr_arr = np.array([d.g_r for d in sweep_specs])
    mc_arr = np.array([exp["m_crit_by_key"][d.key] for d in sweep_specs])
    w6_arr = np.array([results[f"{d.key}_{m_ref_tag}"]["summary"]["W_M_T"] for d in sweep_specs])
    hr_arr = np.array([results[f"{d.key}_{m_ref_tag}"]["summary"]["H_ret"] for d in sweep_specs])

    l1, = ax.plot(gr_arr, mc_arr, color="#0f766e", marker="o", lw=2.1, ms=6.5, label=f"$\\delta={DEFAULT_DELTA_SWEEP:.2f}$: $m_{{\\mathrm{{crit}}}}(G_r)$")
    for x_v, y_v in zip(gr_arr, mc_arr):
        if np.isfinite(y_v):
            ax.annotate(f"{y_v:.4f}", (x_v, y_v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.6)

    handles: list[Any] = [l1]
    mc_hi = exp["m_crit_by_key"][hi_spec.key]
    if np.isfinite(mc_hi):
        sc = ax.scatter(
            [hi_spec.g_r], [mc_hi], color="#dc2626", marker="*", s=165, edgecolor="black", lw=0.8, zorder=7,
            label=f"$\\delta={hi_spec.delta_dbr:.2f}$ @ $G_r^*={hi_spec.g_r:.1f}$: $m_c={mc_hi:.4f}$",
        )
        ax.annotate(f"{mc_hi:.4f}", (hi_spec.g_r, mc_hi), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=7.8, color="#dc2626", fontweight="bold")
        handles.append(sc)

    if np.isfinite(mc_base):
        l_base = ax.axhline(mc_base, color="#334155", ls="--", lw=1.3, label=f"Unpatterned $\\delta=0$: $m_c={mc_base:.4f}$")
        handles.append(l_base)
    l_bulk = ax.axhline(M_BULK_REF, color="#111111", ls="-.", lw=1.4, label=f"Bulk floor $m_{{\\mathrm{{bulk}}}}={M_BULK_REF:.4f}$")
    handles.append(l_bulk)

    ax.set_xlabel("Radial Bragg Wavevector $G_r$ [$L_0^{-1}$]")
    ax.set_ylabel("Break-Even Threshold $m_{\\mathrm{crit}}$", color="#0f766e")
    ax.tick_params(axis="y", labelcolor="#0f766e")
    finite_mc = [v for v in list(mc_arr) + [mc_base, mc_hi] if np.isfinite(v)]
    ax.set_ylim(0.0, max(0.20, (max(finite_mc) if finite_mc else 0.16) * 1.32))
    ax.grid(True, alpha=0.28)

    ax_r = ax.twinx()
    l2, = ax_r.plot(gr_arr, w6_arr, color="#2563eb", marker="s", ls="--", lw=1.6, ms=5.0, label=f"$W_6(T)$ at $m={m_ref_val:.2f}$")
    l3, = ax_r.plot(gr_arr, hr_arr, color="#9333ea", marker="^", ls=":", lw=1.6, ms=5.2, label=f"$\\mathcal{{H}}(T)/\\mathcal{{H}}(0)$ at $m={m_ref_val:.2f}$")
    w6_hi = results[f"{hi_spec.key}_{m_ref_tag}"]["summary"]["W_M_T"]
    hr_hi = results[f"{hi_spec.key}_{m_ref_tag}"]["summary"]["H_ret"]
    ax_r.scatter([hi_spec.g_r], [w6_hi], color="#2563eb", marker="*", s=95, edgecolor="black", lw=0.6, zorder=6)
    ax_r.scatter([hi_spec.g_r], [hr_hi], color="#9333ea", marker="*", s=95, edgecolor="black", lw=0.6, zorder=6)
    handles.extend([l2, l3])
    ax_r.set_ylabel("Topological Integrity $W_6(T)$ & $\\mathcal{H}(T)/\\mathcal{H}(0)$", color="#1e3a8a")
    ax_r.tick_params(axis="y", labelcolor="#1e3a8a")
    ax_r.set_ylim(0.0, 1.18)

    ax.set_title("(d) Threshold $m_{\\mathrm{crit}}(G_r, \\delta_{\\mathrm{DBR}})$ vs. Bulk Floor & Integrity", fontsize=10.1)
    ax.legend(handles=handles, loc="lower left", fontsize=6.9, framealpha=0.92)


def plot_radial_bragg_diagnostics(
    exp: dict[str, Any],
    ver: dict[str, Any],
    out_path: Path = DEFAULT_FIG_PATH,
) -> Path:
    """Render the 4-panel diagnostic figure to figures/anapole_radial_bragg.png."""
    colors, markers = _dbr_plot_styles(exp["dbr_specs"])
    fig = plt.figure(figsize=(15.4, 10.4), dpi=160)
    gs = GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.30)

    _plot_panel_a_cavity(fig.add_subplot(gs[0, 0]), exp)
    _plot_panel_b_leakage(fig.add_subplot(gs[0, 1]), exp)
    _plot_panel_c_gain(fig.add_subplot(gs[1, 0]), exp, colors, markers)
    _plot_panel_d_threshold_integrity(fig.add_subplot(gs[1, 1]), exp)

    status = "ALL CHECKS PASSED" if ver["all_passed"] else "CHECK FAILED"
    fig.suptitle(
        f"Stage 1B Tier-2: Symmetry-Preserving Concentric Radial Bragg Cavity for N12_R200 Anapole "
        f"({exp['grid'].n_cells}$^3$, $\\partial_\\phi\\varepsilon=0$, $\\gamma/\\omega_0={exp['gamma_ratio']:.2f}$)  |  "
        f"{status} ($\\max|\\nabla_h\\cdot\\mathbf{{B}}|={ver['metrics']['max_divB']:.1e}$)",
        fontsize=10.8, fontweight="bold", y=0.982,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> int:
    """CLI entry point: run SymPy proofs, 64^3 radial Bragg sweep, audits, summary & 4-panel plot."""
    default_workers = min(6, os.cpu_count() or 4)
    parser = argparse.ArgumentParser(
        description="Stage 1B Tier-2 concentric radial Bragg cavity sweep for N12_R200 anapole."
    )
    parser.add_argument("--n-cells", type=int, default=DEFAULT_N_CELLS, help="Cubic Yee grid size (default: 64).")
    parser.add_argument("--n-steps", type=int, default=DEFAULT_N_STEPS, help="FDTD steps (default: 250 -> T=20.0 L_0/c).")
    parser.add_argument("--gamma-ratio", type=float, default=GAMMA_RATIO, help="Drude-Lorentz damping gamma/omega_0.")
    parser.add_argument("--max-workers", type=int, default=default_workers, help=f"Worker cap (default: {default_workers}).")
    parser.add_argument("--no-parallel", action="store_true", help="Run FDTD sweep sequentially.")
    parser.add_argument("--fig-path", type=str, default="figures/anapole_radial_bragg.png", help="Output PNG path.")
    args = parser.parse_args()

    print("[1/4] Running SymPy symbolic proofs (d_phi eps=0 commutativity, M=6 decoupling, discrete div B=0 & div*D=0)...")
    sym_checks = verify_symbolic_radial_bragg()
    for name, ok in sym_checks.items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}")

    print(
        f"[2/4] Running {args.n_cells}^3 x {args.n_steps} two-stage concentric radial Bragg sweep "
        f"(baseline + 4 G_r pitches @ d=0.35 + high-contrast d=0.55 @ G_r*, "
        f"each x [1 lossless + {len(DEFAULT_M_VALUES)} damped])..."
    )
    exp = run_radial_bragg_sweep(
        n_cells=args.n_cells,
        n_steps=args.n_steps,
        gamma_ratio=args.gamma_ratio,
        parallel=not args.no_parallel,
        max_workers=args.max_workers,
    )

    print("[3/4] Running conservation, parity, divergence, gauge, CFL, and mode-purity audits...")
    ver = verify_conservation(sym_checks, exp)
    print_summary_tables(exp, ver)

    fig_target = Path(args.fig_path)
    if not fig_target.is_absolute():
        fig_target = REPO_ROOT / fig_target
    print(f"[4/4] Saving 4-panel diagnostic figure to {args.fig_path} ...")
    plot_radial_bragg_diagnostics(exp, ver, out_path=fig_target)
    print(f"Saved figure: {args.fig_path}")
    return 0 if ver["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

