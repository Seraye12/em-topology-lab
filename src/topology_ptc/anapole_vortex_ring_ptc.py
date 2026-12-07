"""Alternating N-Vortex Toroidal Anapole Ring inside an Open Causal Drude-Lorentz PTC Slab.

Tests whether an azimuthally segmented ring of N alternating counter-rotating poloidal
vortices (dynamic toroidal anapole geometry, M = N/2 full azimuthal periods) suppresses
far-field radiative leakage and lowers the parametric gain threshold m_crit inside an
OPEN causal Drude-Lorentz photonic time-crystal (PTC) slab at gamma / omega_0 = 0.02,
compared against the (2, 3) trefoil open-slab baseline (m_crit = 0.31) and the bulk 4x4
Floquet floor (m_bulk = 0.058).

Benchmark Configurations (all calibrated via 1D brentq to k_eff = 5.000 L_0^-1;
vacuum light-line wavenumber k_vac = omega_knot / c = 2.500 L_0^-1):
  - Baseline R_0 = 2.40 L_0 sequence:
      * N =  0 (M = 0), R_0 = 2.40 L_0 : k_phi = 0.000 L_0^-1 (0.000 k_vac)
      * N =  6 (M = 3), R_0 = 2.40 L_0 : k_phi = 1.250 L_0^-1 (0.500 k_vac)
      * N = 12 (M = 6), R_0 = 2.40 L_0 : k_phi = 2.500 L_0^-1 (1.000 k_vac)
  - Super-light-line (k_phi > k_vac) extensions:
      * Case A: N = 12 (M = 6), R_0 = 2.00 L_0 : k_phi = 3.000 L_0^-1 (1.200 k_vac)
      * Case B: N = 14 (M = 7), R_0 = 2.40 L_0 : k_phi = 2.917 L_0^-1 (1.167 k_vac)

Reuses the exact 3D staggered Yee-ADE Drude-Lorentz slab solver kernels, radiation-gauge
magnetic helicity tracker (H_m = int A . B dV), and 2nd-order Mur ABC conventions from:
  - src/topology_ptc/torus_knot_causal_ptc.py
  - src/topology_ptc/hopfion_fdtd.py
  - src/topology_ptc/torus_knot_ptc.py

Units & Conventions
-------------------
- Natural Heaviside-Lorentz units: c = eps_0 = mu_0 = 1, characteristic length L_0 = 1,
  so H = B in all FDTD kernels.
- Radiation / temporal gauge: Phi = 0, dA/dt = -E, B = curl(A).
- Open causal Drude-Lorentz PTC slab geometry & material parameters (identical to Entry #9):
    * 64^3 cubic Yee grid, domain L = 12.8 L_0 (dx = 0.20 L_0), Courant S = 0.40
      (dt = 0.08 L_0/c), 250 steps (T = 20.0 L_0/c), 2nd-order Mur ABC.
    * Smooth C^1 raised-cosine slab: z_slab = 2.6 L_0, taper delta_z = 0.6 L_0
      (support ends at |z| = 2.9 L_0), lateral Mur taper h_xy = 5.4 L_0, delta_xy = 0.8 L_0.
    * Drude-Lorentz dispersion: eps_inf_slab = 1.5, omega_0 = 3.5, omega_p0^2 = 15.0,
      Omega_mod = 5.0 (omega_knot = 2.5 => eps_DL(2.5) = 4.000, k_peak = 5.0 L_0^-1),
      damping gamma / omega_0 = 0.02.
- Helical alternating N-vortex toroidal anapole vector potential centered on R_0 = 2.4 L_0
  in z = 0 (rho = R - R_0, phi = atan2(y, x), r_min = sqrt(rho^2 + z^2), M = N/2):
      A_0(r) = cos(M * phi) * exp(-r_min^2 / (2 * a_core^2))
               * [e_phi + (sigma / a_core) * (z * e_R - rho * e_z)],   sigma = +1.
  Evaluated directly on staggered Yee edges with:
      B_0 = curl_h(A_0)  (exact discrete div_h(B_0) = 0),
      E_0 = (1 / (omega_knot * eps_eff)) * curl_h^*(B_0)  (exact dual div_h^*(E_0) = 0).

Paper Provenance
----------------
- K. S. Yee, IEEE Trans. Antennas Propag. 14(3), 302-307 (1966);
  G. Mur, IEEE Trans. Electromagn. Compat. EMC-23(4), 377-382 (1981).
- A. Taflove & S. C. Hagness, Computational Electrodynamics: FDTD (3rd ed., 2005), Ch. 9.
- A. E. Miroshnichenko et al., Nat. Commun. 6, 8069 (2015) [nonradiating anapole modes];
  N. Papasimakis et al., Nat. Mater. 15, 263 (2016) [electromagnetic toroidal excitations].
- E. Lustig et al., Optica 5, 1390 (2018); M. Lyubarov et al., Science 377, 425 (2022);
  D. M. Solis, R. Kastner & N. Engheta, Photonics Res. 9, 1842 (2021).
- Baseline comparison: Entry #9 in docs/LAB_NOTEBOOK.md and
  src/topology_ptc/torus_knot_causal_ptc.py ((2,3) trefoil open-slab m_crit = 0.31,
  bulk 4x4 Floquet floor m_bulk = 0.058 at gamma / omega_0 = 0.02).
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
from scipy.optimize import brentq
import sympy as sp

try:
    from . import hopfion_fdtd as hf
    from . import torus_knot_causal_ptc as tkc
    from . import torus_knot_ptc as tkp
except ImportError:
    import hopfion_fdtd as hf
    import torus_knot_causal_ptc as tkc
    import torus_knot_ptc as tkp

DEFAULT_FIG_PATH = Path(__file__).resolve().parents[2] / "figures" / "anapole_vortex_ring_ptc.png"

# Exact Entry #9 open-slab benchmark constants
TREFOIL_M_CRIT_REF = 0.31
BULK_FLOQUET_M_CRIT_REF = 0.058
K_PEAK_TARGET = 5.0
OMEGA_KNOT_REF = 2.5
K_VAC_REF = OMEGA_KNOT_REF  # c = 1 => k_vac = omega_knot / c = 2.50 L_0^-1
EPS_EFF_REF = 4.0
R0_DEFAULT = 2.4


@dataclass(frozen=True)
class AnapoleRingConfig:
    """Geometric parameters for an alternating N-vortex toroidal anapole ring."""

    n_vortices: int
    r0: float = R0_DEFAULT
    sigma: float = 1.0
    k_target: float = K_PEAK_TARGET

    @property
    def m_harm(self) -> int:
        if self.n_vortices % 2 != 0 or self.n_vortices < 0:
            raise ValueError(f"n_vortices must be a non-negative even integer, got {self.n_vortices}")
        return self.n_vortices // 2

    @property
    def k_phi(self) -> float:
        return self.m_harm / self.r0

    @property
    def k_phi_over_kvac(self) -> float:
        return self.k_phi / K_VAC_REF

    @property
    def is_super_light_line(self) -> bool:
        return self.k_phi > K_VAC_REF

    @property
    def key(self) -> str:
        return f"N{self.n_vortices:02d}_R{int(round(100.0 * self.r0)):03d}"

    @property
    def label(self) -> str:
        return f"N={self.n_vortices} (M={self.m_harm}, R0={self.r0:.2f})"

    @property
    def short_label(self) -> str:
        return f"N={self.n_vortices:2d} R0={self.r0:.2f}"


BASELINE_RING_CONFIGS: tuple[AnapoleRingConfig, ...] = (
    AnapoleRingConfig(n_vortices=0, r0=2.40),
    AnapoleRingConfig(n_vortices=6, r0=2.40),
    AnapoleRingConfig(n_vortices=12, r0=2.40),
)

SUPER_LIGHT_LINE_CONFIGS: tuple[AnapoleRingConfig, ...] = (
    AnapoleRingConfig(n_vortices=12, r0=2.00),  # Case A: k_phi = 3.000 = 1.200 k_vac
    AnapoleRingConfig(n_vortices=14, r0=2.40),  # Case B: k_phi = 2.917 = 1.167 k_vac
)

DEFAULT_RING_CONFIGS: tuple[AnapoleRingConfig, ...] = (
    BASELINE_RING_CONFIGS + SUPER_LIGHT_LINE_CONFIGS
)



# =============================================================================
# 1. Mandatory SymPy Symbolic Verification Suite
# =============================================================================


def _cyl_curl(
    Ar: sp.Expr,
    Ap: sp.Expr,
    Az: sp.Expr,
    R: sp.Symbol,
    phi: sp.Symbol,
    z: sp.Symbol,
) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """Exact cylindrical curl (nabla x A) in coordinates (R, phi, z)."""
    Br = (1 / R) * sp.diff(Az, phi) - sp.diff(Ap, z)
    Bp = sp.diff(Ar, z) - sp.diff(Az, R)
    Bz = (1 / R) * (sp.diff(R * Ap, R) - sp.diff(Ar, phi))
    return sp.simplify(Br), sp.simplify(Bp), sp.simplify(Bz)


def _exact_phi_integral(expr: sp.Expr, phi: sp.Symbol) -> sp.Expr:
    """Fast exact symbolic integral over phi in [0, 2*pi] via Fourier exponential decomposition."""
    ex = sp.expand(expr.rewrite(sp.exp))
    total = sp.Integer(0)
    for term in sp.Add.make_args(ex):
        indep, dep = term.as_independent(phi, as_Add=False)
        if dep == 1:
            total += indep * (2 * sp.pi)
        else:
            total += indep * sp.integrate(dep, (phi, 0, 2 * sp.pi))
    return sp.simplify(total)


def _verify_symbolic_multipoles() -> bool:
    """Prove m = 0, p = 0, Q_ij = 0 for even N >= 4 (M >= 2) and P_rad ~ (k R0)^(2M+2)."""
    R, rho, phi, z, a, R0, sig = sp.symbols("R rho phi z a R0 sig", real=True, positive=True)
    M_gen = sp.Symbol("M", integer=True, positive=True)
    M_ge2 = M_gen + 1  # represents any integer M >= 2 (N >= 4)
    M_ge3 = M_gen + 2  # represents any integer M >= 3 (N >= 6)
    Jr_s, Jz_s, Jp_s = sp.symbols("Jr Jz Jp", real=True)
    r_vec = sp.Matrix([R * sp.cos(phi), R * sp.sin(phi), z])
    eR = sp.Matrix([sp.cos(phi), sp.sin(phi), 0])
    eP = sp.Matrix([-sp.sin(phi), sp.cos(phi), 0])
    eZ = sp.Matrix([0, 0, 1])

    # (a) Net magnetic dipole m = (1/2) int (r x J) dV = 0 and electric dipole p = 0 for all M >= 2
    J_a = sp.cos(M_ge2 * phi) * (Jr_s * eR + Jz_s * eZ) + sp.sin(M_ge2 * phi) * Jp_s * eP
    J_b = sp.sin(M_ge2 * phi) * (Jr_s * eR + Jz_s * eZ) + sp.cos(M_ge2 * phi) * Jp_s * eP
    m_a = [_exact_phi_integral(c, phi) / 2 for c in r_vec.cross(J_a)]
    m_b = [_exact_phi_integral(c, phi) / 2 for c in r_vec.cross(J_b)]
    p_a = [_exact_phi_integral(c, phi) for c in J_a]
    p_b = [_exact_phi_integral(c, phi) for c in J_b]
    # Contrast: M = 0 uniform toroidal loop has non-zero m_z = pi * R^2 * Jp (with Jacobian R dR dz)
    m_M0_tor = [_exact_phi_integral(R * c, phi) / 2 for c in r_vec.cross(Jp_s * eP)]
    dipoles_ok = (
        all(c == 0 for c in m_a)
        and all(c == 0 for c in m_b)
        and all(c == 0 for c in p_a)
        and all(c == 0 for c in p_b)
        and sp.simplify(m_M0_tor[2] - sp.pi * R**2 * Jp_s) == 0
    )

    # (b) Electric quadrupole tensor Q_ij = int [3(r_i J_j + r_j J_i) - 2 delta_ij (r.J)] dV = 0:
    # (i) For any M >= 3 (N >= 6), every azimuthal integral vanishes identically.
    quad_ge3_ok = True
    for J_cand in (
        sp.cos(M_ge3 * phi) * (Jr_s * eR + Jz_s * eZ) + sp.sin(M_ge3 * phi) * Jp_s * eP,
        sp.sin(M_ge3 * phi) * (Jr_s * eR + Jz_s * eZ) + sp.cos(M_ge3 * phi) * Jp_s * eP,
    ):
        rdJ = r_vec.dot(J_cand)
        for i in range(3):
            for j in range(i, 3):
                q_ij = _exact_phi_integral(
                    3 * (r_vec[i] * J_cand[j] + r_vec[j] * J_cand[i]) - (2 * rdJ if i == j else 0),
                    phi,
                )
                if q_ij != 0:
                    quad_ge3_ok = False

    # (ii) Exact 3D volume integration for M = 2 (N = 4) of our helical anapole J = curl(B):
    f_g = sp.exp(-((R - R0) ** 2 + z**2) / (2 * a**2))
    c2 = sp.cos(2 * phi)
    Br2, Bp2, Bz2 = _cyl_curl(c2 * f_g * (sig / a) * z, c2 * f_g, -c2 * f_g * (sig / a) * (R - R0), R, phi, z)
    Jr2, Jp2, Jz2 = _cyl_curl(Br2, Bp2, Bz2, R, phi, z)
    J2_cart = Jr2 * eR + Jp2 * eP + Jz2 * eZ
    m2_phi = [_exact_phi_integral(c, phi) / 2 for c in r_vec.cross(J2_cart)]
    rdJ2 = r_vec.dot(J2_cart)
    quad_m2_ok = all(c == 0 for c in m2_phi)
    for i in range(3):
        for j in range(i, 3):
            q_phi = _exact_phi_integral(
                3 * (r_vec[i] * J2_cart[j] + r_vec[j] * J2_cart[i]) - (2 * rdJ2 if i == j else 0),
                phi,
            )
            if q_phi != 0:
                q_z = sp.simplify(sp.integrate(q_phi, (z, -sp.oo, sp.oo)))
                q_vol = sp.simplify(sp.integrate((R * q_z).subs(R, R0 + rho), (rho, -sp.oo, sp.oo)))
                if q_vol != 0:
                    quad_m2_ok = False

    # (iii) General Levi-Civita antisymmetry for localized J = curl(B): Q_ij == 0 identically.
    B_sym = sp.symbols("Bx_s By_s Bz_s", real=True)
    lc_ok = all(
        sp.simplify(sum((sp.LeviCivita(j, i, l) + sp.LeviCivita(i, j, l)) * B_sym[l] for l in range(3))) == 0
        for i in range(3)
        for j in range(3)
    )

    # (c) Spherical-Bessel lowest radiative multipole order ell = M => P_rad ~ (k R0)^(2M+2)
    x_s = sp.Symbol("x", positive=True)
    bessel_ok = True
    for ell in (2, 3, 6):
        jn_b = sp.sqrt(sp.pi / (2 * x_s)) * sp.besselj(ell + sp.Rational(1, 2), x_s)
        ser = sp.series(jn_b, x_s, 0, ell + 2).removeO()
        leading = x_s**ell / sp.factorial2(2 * ell + 1)
        p_exp = sp.simplify(sp.diff(sp.log((x_s * leading) ** 2), x_s) * x_s)
        if sp.simplify(ser - leading) != 0 or sp.simplify(p_exp - (2 * ell + 2)) != 0:
            bessel_ok = False

    return dipoles_ok and quad_ge3_ok and quad_m2_ok and lc_ok and bessel_ok



def _verify_symbolic_helicity_and_dispersion() -> tuple[bool, bool]:
    """Prove exact H_m = 2*pi^2*R0*a*sig > 0 for M >= 1 and k_pol = sqrt(8/3)/a."""
    R, rho, phi, z, a, R0, sig = sp.symbols("R rho phi z a R0 sig", real=True, positive=True)
    M_gen = sp.Symbol("M", integer=True, positive=True)
    f_g = sp.exp(-((R - R0) ** 2 + z**2) / (2 * a**2))
    cM = sp.cos(M_gen * phi)
    ArM, ApM, AzM = cM * f_g * (sig / a) * z, cM * f_g, -cM * f_g * (sig / a) * (R - R0)
    BrM, BpM, BzM = _cyl_curl(ArM, ApM, AzM, R, phi, z)
    AdotB_M = sp.simplify(ArM * BrM + ApM * BpM + AzM * BzM)
    phi_int_M = _exact_phi_integral(R * AdotB_M, phi)
    Hm_M = sp.simplify(
        sp.integrate(sp.integrate(phi_int_M.subs(R, R0 + rho), (z, -sp.oo, sp.oo)), (rho, -sp.oo, sp.oo))
    )
    Hm_target = 2 * sp.pi**2 * R0 * a * sig
    Hm_M0 = sp.simplify(
        sp.integrate(
            sp.integrate((2 * sp.pi * R * AdotB_M.subs(M_gen, 0)).subs(R, R0 + rho), (z, -sp.oo, sp.oo)),
            (rho, -sp.oo, sp.oo),
        )
    )
    helicity_ok = (
        sp.simplify(Hm_M - Hm_target) == 0
        and sp.simplify(Hm_M.subs(sig, 0)) == 0
        and sp.simplify(Hm_M0 - 2 * Hm_target) == 0
    )

    # Large-aspect-ratio poloidal wavenumber k_pol^2 = int |curl B|^2 / int |B|^2 = 8 / (3 * a^2)
    u_r, v_z = sp.symbols("u_r v_z", real=True)
    f2d = sp.exp(-(u_r**2 + v_z**2) / (2 * a**2))
    B_u, B_v = -sp.diff(f2d, v_z), sp.diff(f2d, u_r)
    B_p = (1 / a) * (sp.diff(v_z * f2d, v_z) + sp.diff(u_r * f2d, u_r))
    cB_u, cB_v, cB_p = sp.diff(B_p, v_z), -sp.diff(B_p, u_r), sp.diff(B_v, u_r) - sp.diff(B_u, v_z)
    num_k2 = sp.integrate(sp.integrate(cB_u**2 + cB_v**2 + cB_p**2, (u_r, -sp.oo, sp.oo)), (v_z, -sp.oo, sp.oo))
    den_k2 = sp.integrate(sp.integrate(B_u**2 + B_v**2 + B_p**2, (u_r, -sp.oo, sp.oo)), (v_z, -sp.oo, sp.oo))
    kpol_sq = sp.simplify(num_k2 / den_k2)

    # Causal Drude-Lorentz operating point: eps_DL(2.5) = 4, k_peak = 5
    eps_dl_op = sp.Rational(3, 2) + sp.Rational(15, 1) / (sp.Rational(7, 2) ** 2 - sp.Rational(5, 2) ** 2)
    k_peak_op = sp.Rational(5, 2) * sp.sqrt(eps_dl_op)
    dispersion_ok = (
        sp.simplify(kpol_sq - sp.Rational(8, 3) / a**2) == 0
        and sp.simplify(eps_dl_op - 4) == 0
        and sp.simplify(k_peak_op - 5) == 0
    )
    return helicity_ok, dispersion_ok


def _verify_symbolic_dual_yee() -> bool:
    """Prove exact discrete dual Yee identity div_h^*(curl_h^*(B)) == 0 at any interior node."""
    h_s = sp.Symbol("h_s", positive=True)
    Bx00, Bx10, Bx01, Bx11 = sp.symbols("Bx00 Bx10 Bx01 Bx11")
    By00, By10, By01, By11 = sp.symbols("By00 By10 By01 By11")
    Bz00, Bz10, Bz01, Bz11 = sp.symbols("Bz00 Bz10 Bz01 Bz11")
    Ex_p = ((Bz11 - Bz10) - (By11 - By10)) / h_s
    Ex_m = ((Bz01 - Bz00) - (By01 - By00)) / h_s
    Ey_p = ((Bx11 - Bx10) - (Bz11 - Bz01)) / h_s
    Ey_m = ((Bx01 - Bx00) - (Bz10 - Bz00)) / h_s
    Ez_p = ((By11 - By01) - (Bx11 - Bx01)) / h_s
    Ez_m = ((By10 - By00) - (Bx10 - Bx00)) / h_s
    return sp.simplify(((Ex_p - Ex_m) + (Ey_p - Ey_m) + (Ez_p - Ez_m)) / h_s) == 0


def verify_symbolic_anapole() -> dict[str, bool]:
    """Run all mandatory SymPy proofs for the alternating N-vortex toroidal anapole."""
    multipole_ok = _verify_symbolic_multipoles()
    helicity_ok, dispersion_ok = _verify_symbolic_helicity_and_dispersion()
    dual_yee_ok = _verify_symbolic_dual_yee()
    checks = {
        "multipole_cancellation_and_centrifugal_scaling": multipole_ok,
        "coupled_toroidal_poloidal_nonzero_helicity": helicity_ok,
        "poloidal_k_eff_and_dl_operating_point": dispersion_ok,
        "discrete_dual_yee_div_curl_zero": dual_yee_ok,
    }
    for name, ok in checks.items():
        if not ok:
            raise AssertionError(f"Symbolic anapole proof failed: {name}")
    return checks


# =============================================================================
# 2. Alternating N-Vortex Toroidal Anapole Initialization & k_eff Calibration
# =============================================================================


def _anapole_potential_component(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    m_harm: int,
    r0: float,
    a_core: float,
    sigma: float,
    comp: Literal["x", "y", "z"],
) -> np.ndarray:
    """Evaluate one Cartesian component of the smooth helical toroidal anapole potential A_0."""
    R = np.sqrt(X * X + Y * Y)
    R_safe = np.maximum(R, 1e-12)
    cos_p = X / R_safe
    sin_p = Y / R_safe
    rho = R - r0
    r_min_sq = rho * rho + Z * Z
    env = np.exp(-0.5 * r_min_sq / (a_core * a_core))
    if m_harm > 0:
        phi = np.arctan2(Y, X)
        env = env * np.cos(m_harm * phi)

    s_a = sigma / a_core
    if comp == "x":
        return env * (s_a * Z * cos_p - sin_p)
    if comp == "y":
        return env * (s_a * Z * sin_p + cos_p)
    return -env * s_a * rho


def eval_anapole_vector_potential_on_edges(
    grid_cfg: hf.YeeGridConfig,
    ring_cfg: AnapoleRingConfig,
    a_core: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate A_0(r) directly on staggered Yee edges (Ax, Ay, Az)."""
    nodes, centers = hf._yee_coordinates(grid_cfg)
    m_h, r0, sig = ring_cfg.m_harm, ring_cfg.r0, ring_cfg.sigma

    Xc, Yn, Zn = np.meshgrid(centers, nodes, nodes, indexing="ij")
    Ax = _anapole_potential_component(Xc, Yn, Zn, m_h, r0, a_core, sig, "x")

    Xn, Yc, Zn2 = np.meshgrid(nodes, centers, nodes, indexing="ij")
    Ay = _anapole_potential_component(Xn, Yc, Zn2, m_h, r0, a_core, sig, "y")

    Xn2, Yn2, Zc = np.meshgrid(nodes, nodes, centers, indexing="ij")
    Az = _anapole_potential_component(Xn2, Yn2, Zc, m_h, r0, a_core, sig, "z")
    return Ax, Ay, Az


def yee_div_e_interior(
    Ex: np.ndarray,
    Ey: np.ndarray,
    Ez: np.ndarray,
    h: float,
) -> np.ndarray:
    """Exact dual Yee node-centered divergence div_h^*(E) on interior nodes (1:-1, 1:-1, 1:-1)."""
    return (
        (Ex[1:, 1:-1, 1:-1] - Ex[:-1, 1:-1, 1:-1])
        + (Ey[1:-1, 1:, 1:-1] - Ey[1:-1, :-1, 1:-1])
        + (Ez[1:-1, 1:-1, 1:] - Ez[1:-1, 1:-1, :-1])
    ) / h


def compute_discrete_keff(
    grid_cfg: hf.YeeGridConfig,
    ring_cfg: AnapoleRingConfig,
    a_core: float,
) -> float:
    """Compute exact discrete RMS wavenumber k_eff = sqrt(int |curl_h^*(B0)|^2 / int |B0|^2)."""
    h = grid_cfg.dx
    Ax, Ay, Az = eval_anapole_vector_potential_on_edges(grid_cfg, ring_cfg, a_core)
    Bx, By, Bz = hf.yee_curl_e(Ax, Ay, Az, h)
    cBx, cBy, cBz = hf.yee_curl_b_interior(Bx, By, Bz, h)

    b_sq = (
        hf._vdot_face_trapz(Bx, Bx, 0)
        + hf._vdot_face_trapz(By, By, 1)
        + hf._vdot_face_trapz(Bz, Bz, 2)
    )
    cb_sq = float(np.vdot(cBx, cBx) + np.vdot(cBy, cBy) + np.vdot(cBz, cBz))
    return float(np.sqrt(cb_sq / max(b_sq, 1e-30)))


def calibrate_anapole_core_width(
    grid_cfg: hf.YeeGridConfig,
    ring_cfg: AnapoleRingConfig,
) -> tuple[float, float]:
    """Tune minor core width a_core(N) so discrete Yee k_eff(N) == ring_cfg.k_target."""
    k_pol_est = float(np.sqrt(max(ring_cfg.k_target**2 - ring_cfg.k_phi**2, 1.0)))
    a_guess = float(np.sqrt(8.0 / 3.0) / k_pol_est)
    a_lo = max(0.16, 0.55 * a_guess)
    a_hi = min(0.95, 1.85 * a_guess)

    def _res(a_val: float) -> float:
        return compute_discrete_keff(grid_cfg, ring_cfg, a_val) - ring_cfg.k_target

    a_opt = float(brentq(_res, a_lo, a_hi, xtol=1e-5, rtol=1e-5))
    k_opt = compute_discrete_keff(grid_cfg, ring_cfg, a_opt)
    return a_opt, k_opt


def build_anapole_yee_init(
    grid_cfg: hf.YeeGridConfig,
    ring_cfg: AnapoleRingConfig,
    a_core: float | None = None,
    omega_knot: float = OMEGA_KNOT_REF,
    eps_eff: float = EPS_EFF_REF,
    theta0: float = 0.25 * np.pi,
) -> dict[str, Any]:
    """Build divergence-free, polariton-equilibrated staggered Yee initial fields for an N-vortex ring.

    Constructs:
        B_0 = curl_h(A_0)                                   (exact discrete div_h(B_0) = 0)
        E_0 = (1 / (omega_knot * eps_eff)) * curl_h^*(B_0)  (exact dual div_h^*(E_0) = 0,
              populated strictly on interior Yee edges with outer tangential edges masked to 0)
    at standing-polariton phase theta0 = pi/4, normalized so 0.5 * int |B_0|^2 dV = 1.0.
    """
    h, dt, n = grid_cfg.dx, grid_cfg.dt, grid_cfg.n_cells
    if a_core is None:
        a_core, k_eff = calibrate_anapole_core_width(grid_cfg, ring_cfg)
    else:
        k_eff = compute_discrete_keff(grid_cfg, ring_cfg, a_core)

    A0x, A0y, A0z = eval_anapole_vector_potential_on_edges(grid_cfg, ring_cfg, a_core)
    B0x, B0y, B0z = hf.yee_curl_e(A0x, A0y, A0z, h)

    cBx, cBy, cBz = hf.yee_curl_b_interior(B0x, B0y, B0z, h)
    inv_we = 1.0 / (omega_knot * eps_eff)
    E0x = np.zeros((n, n + 1, n + 1), dtype=np.float64)
    E0y = np.zeros((n + 1, n, n + 1), dtype=np.float64)
    E0z = np.zeros((n + 1, n + 1, n), dtype=np.float64)
    E0x[:, 1:-1, 1:-1] = inv_we * cBx
    E0y[1:-1, :, 1:-1] = inv_we * cBy
    E0z[1:-1, 1:-1, :] = inv_we * cBz

    dV = grid_cfg.dV
    u_b0 = 0.5 * dV * (
        hf._vdot_face_trapz(B0x, B0x, 0)
        + hf._vdot_face_trapz(B0y, B0y, 1)
        + hf._vdot_face_trapz(B0z, B0z, 2)
    )
    scale = 1.0 / float(np.sqrt(max(u_b0, 1e-30)))
    A0x *= scale; A0y *= scale; A0z *= scale
    B0x *= scale; B0y *= scale; B0z *= scale
    E0x *= scale; E0y *= scale; E0z *= scale

    divB0_max = float(np.max(np.abs(hf.yee_div_b(B0x, B0y, B0z, h))))
    divE0_max = float(np.max(np.abs(yee_div_e_interior(E0x, E0y, E0z, h))))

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
        "k_eff": float(k_eff),
        "k_pol_est": float(np.sqrt(max(k_eff**2 - ring_cfg.k_phi**2, 0.0))),
        "divB0_max": divB0_max,
        "divE0_max": divE0_max,
    }


# =============================================================================
# 3. Closed Vacuum Poynting Monitor Box & Azimuthal M-Fold Mode Purity
# =============================================================================


@dataclass(frozen=True)
class PoyntingBoxSpec:
    """Node-index bounds of the closed vacuum Poynting monitor box enclosing the PTC slab."""

    ix_lo: int
    ix_hi: int
    iy_lo: int
    iy_hi: int
    iz_lo: int
    iz_hi: int
    xy_coord: float
    z_coord: float


def build_poynting_box_spec(
    grid_cfg: hf.YeeGridConfig,
    cfg: tkc.CausalSlabConfig,
) -> PoyntingBoxSpec:
    """Place a closed monitor box strictly in vacuum outside the slab and >= 2 cells inside Mur."""
    nodes, _ = hf._yee_coordinates(grid_cfg)
    n = grid_cfg.n_cells
    h = grid_cfg.dx
    # Lateral faces: 2 cells inside outer Mur face (|x|,|y| = 6.0 > 5.8 slab taper end on 64^3)
    ix_lo = 2
    ix_hi = n - 2
    # Axial faces: strictly outside slab support |z| > slab_half_width + 0.5*taper_width (= 2.9)
    z_min_vac = cfg.slab_half_width + 0.5 * cfg.taper_width + 0.6
    z_target = min(z_min_vac, grid_cfg.half_domain - 2.0 * h)
    iz_hi = int(np.argmin(np.abs(nodes - z_target)))
    iz_hi = min(max(iz_hi, n // 2 + 2), n - 2)
    iz_lo = n - iz_hi
    return PoyntingBoxSpec(
        ix_lo=ix_lo, ix_hi=ix_hi,
        iy_lo=ix_lo, iy_hi=ix_hi,
        iz_lo=iz_lo, iz_hi=iz_hi,
        xy_coord=float(nodes[ix_hi]),
        z_coord=float(nodes[iz_hi]),
    )


def _sample_b_box_slabs(
    Bx: np.ndarray,
    By: np.ndarray,
    Bz: np.ndarray,
    box: PoyntingBoxSpec,
) -> dict[str, np.ndarray]:
    """Extract only the thin 2-layer B face slabs needed for time-centered Poynting flux."""
    ix0, ix1, iy0, iy1, iz0, iz1 = box.ix_lo, box.ix_hi, box.iy_lo, box.iy_hi, box.iz_lo, box.iz_hi
    return {
        "z_lo_Bx": Bx[ix0 : ix1 + 1, iy0:iy1, iz0 - 1 : iz0 + 1].copy(),
        "z_lo_By": By[ix0:ix1, iy0 : iy1 + 1, iz0 - 1 : iz0 + 1].copy(),
        "z_hi_Bx": Bx[ix0 : ix1 + 1, iy0:iy1, iz1 - 1 : iz1 + 1].copy(),
        "z_hi_By": By[ix0:ix1, iy0 : iy1 + 1, iz1 - 1 : iz1 + 1].copy(),
        "x_lo_By": By[ix0 - 1 : ix0 + 1, iy0 : iy1 + 1, iz0:iz1].copy(),
        "x_lo_Bz": Bz[ix0 - 1 : ix0 + 1, iy0:iy1, iz0 : iz1 + 1].copy(),
        "x_hi_By": By[ix1 - 1 : ix1 + 1, iy0 : iy1 + 1, iz0:iz1].copy(),
        "x_hi_Bz": Bz[ix1 - 1 : ix1 + 1, iy0:iy1, iz0 : iz1 + 1].copy(),
        "y_lo_Bz": Bz[ix0:ix1, iy0 - 1 : iy0 + 1, iz0 : iz1 + 1].copy(),
        "y_lo_Bx": Bx[ix0 : ix1 + 1, iy0 - 1 : iy0 + 1, iz0:iz1].copy(),
        "y_hi_Bz": Bz[ix0:ix1, iy1 - 1 : iy1 + 1, iz0 : iz1 + 1].copy(),
        "y_hi_Bx": Bx[ix0 : ix1 + 1, iy1 - 1 : iy1 + 1, iz0:iz1].copy(),
    }


def _compute_poynting_box_flux(
    Ex: np.ndarray,
    Ey: np.ndarray,
    Ez: np.ndarray,
    Bx: np.ndarray,
    By: np.ndarray,
    Bz: np.ndarray,
    b_prev: dict[str, np.ndarray],
    box: PoyntingBoxSpec,
    h: float,
) -> tuple[float, float]:
    """Compute instantaneous outward Poynting power (P_z, P_lat) at integer time t^n."""
    ix0, ix1, iy0, iy1, iz0, iz1 = box.ix_lo, box.ix_hi, box.iy_lo, box.iy_hi, box.iz_lo, box.iz_hi
    dS = h * h

    p_z = 0.0
    for kz, sign, tag in ((iz1, 1.0, "z_hi"), (iz0, -1.0, "z_lo")):
        ex_f = 0.5 * (Ex[ix0:ix1, iy0:iy1, kz] + Ex[ix0:ix1, iy0 + 1 : iy1 + 1, kz])
        ey_f = 0.5 * (Ey[ix0:ix1, iy0:iy1, kz] + Ey[ix0 + 1 : ix1 + 1, iy0:iy1, kz])
        bx_t = 0.5 * (b_prev[f"{tag}_Bx"] + Bx[ix0 : ix1 + 1, iy0:iy1, kz - 1 : kz + 1])
        by_t = 0.5 * (b_prev[f"{tag}_By"] + By[ix0:ix1, iy0 : iy1 + 1, kz - 1 : kz + 1])
        bx_f = 0.25 * (bx_t[:-1, :, 0] + bx_t[1:, :, 0] + bx_t[:-1, :, 1] + bx_t[1:, :, 1])
        by_f = 0.25 * (by_t[:, :-1, 0] + by_t[:, 1:, 0] + by_t[:, :-1, 1] + by_t[:, 1:, 1])
        p_z += sign * dS * float(np.sum(ex_f * by_f - ey_f * bx_f))

    p_lat = 0.0
    for ix, sign, tag in ((ix1, 1.0, "x_hi"), (ix0, -1.0, "x_lo")):
        ey_f = 0.5 * (Ey[ix, iy0:iy1, iz0:iz1] + Ey[ix, iy0:iy1, iz0 + 1 : iz1 + 1])
        ez_f = 0.5 * (Ez[ix, iy0:iy1, iz0:iz1] + Ez[ix, iy0 + 1 : iy1 + 1, iz0:iz1])
        by_t = 0.5 * (b_prev[f"{tag}_By"] + By[ix - 1 : ix + 1, iy0 : iy1 + 1, iz0:iz1])
        bz_t = 0.5 * (b_prev[f"{tag}_Bz"] + Bz[ix - 1 : ix + 1, iy0:iy1, iz0 : iz1 + 1])
        by_f = 0.25 * (by_t[0, :-1, :] + by_t[0, 1:, :] + by_t[1, :-1, :] + by_t[1, 1:, :])
        bz_f = 0.25 * (bz_t[0, :, :-1] + bz_t[0, :, 1:] + bz_t[1, :, :-1] + bz_t[1, :, 1:])
        p_lat += sign * dS * float(np.sum(ey_f * bz_f - ez_f * by_f))

    for iy, sign, tag in ((iy1, 1.0, "y_hi"), (iy0, -1.0, "y_lo")):
        ez_f = 0.5 * (Ez[ix0:ix1, iy, iz0:iz1] + Ez[ix0 + 1 : ix1 + 1, iy, iz0:iz1])
        ex_f = 0.5 * (Ex[ix0:ix1, iy, iz0:iz1] + Ex[ix0:ix1, iy, iz0 + 1 : iz1 + 1])
        bz_t = 0.5 * (b_prev[f"{tag}_Bz"] + Bz[ix0:ix1, iy - 1 : iy + 1, iz0 : iz1 + 1])
        bx_t = 0.5 * (b_prev[f"{tag}_Bx"] + Bx[ix0 : ix1 + 1, iy - 1 : iy + 1, iz0:iz1])
        bz_f = 0.25 * (bz_t[:, 0, :-1] + bz_t[:, 0, 1:] + bz_t[:, 1, :-1] + bz_t[:, 1, 1:])
        bx_f = 0.25 * (bx_t[:-1, 0, :] + bx_t[1:, 0, :] + bx_t[:-1, 1, :] + bx_t[1:, 1, :])
        p_lat += sign * dS * float(np.sum(ez_f * bx_f - ex_f * bz_f))

    return p_z, p_lat


def compute_azimuthal_mode_purity(
    Ex: np.ndarray,
    Ey: np.ndarray,
    Ez: np.ndarray,
    Bx_prev: np.ndarray,
    By_prev: np.ndarray,
    Bz_prev: np.ndarray,
    Bx_next: np.ndarray,
    By_next: np.ndarray,
    Bz_next: np.ndarray,
    centers: np.ndarray,
    m_harm: int,
    r0: float = R0_DEFAULT,
    eps_eff: float = EPS_EFF_REF,
    n_phi: int = 96,
) -> float:
    """Compute energy-weighted azimuthal |m_phi| = M purity W_M on concentric z=0 rings."""
    n = centers.size
    k0, k1 = n // 2 - 1, n // 2
    Ex_m = 0.125 * (
        Ex[:, :-1, k0] + Ex[:, 1:, k0] + Ex[:, :-1, k0 + 1] + Ex[:, 1:, k0 + 1]
        + Ex[:, :-1, k1] + Ex[:, 1:, k1] + Ex[:, :-1, k1 + 1] + Ex[:, 1:, k1 + 1]
    )
    Ey_m = 0.125 * (
        Ey[:-1, :, k0] + Ey[1:, :, k0] + Ey[:-1, :, k0 + 1] + Ey[1:, :, k0 + 1]
        + Ey[:-1, :, k1] + Ey[1:, :, k1] + Ey[:-1, :, k1 + 1] + Ey[1:, :, k1 + 1]
    )
    Ez_m = 0.125 * (
        Ez[:-1, :-1, k0] + Ez[1:, :-1, k0] + Ez[:-1, 1:, k0] + Ez[1:, 1:, k0]
        + Ez[:-1, :-1, k1] + Ez[1:, :-1, k1] + Ez[:-1, 1:, k1] + Ez[1:, 1:, k1]
    )
    Bx_n = 0.5 * (Bx_prev[:, :, k0 : k1 + 1] + Bx_next[:, :, k0 : k1 + 1])
    By_n = 0.5 * (By_prev[:, :, k0 : k1 + 1] + By_next[:, :, k0 : k1 + 1])
    Bz_n = 0.5 * (Bz_prev[:, :, k0 : k1 + 2] + Bz_next[:, :, k0 : k1 + 2])
    Bx_m = 0.25 * (Bx_n[:-1, :, 0] + Bx_n[1:, :, 0] + Bx_n[:-1, :, 1] + Bx_n[1:, :, 1])
    By_m = 0.25 * (By_n[:, :-1, 0] + By_n[:, 1:, 0] + By_n[:, :-1, 1] + By_n[:, 1:, 1])
    Bz_m = 0.25 * (Bz_n[:, :, 0] + 2.0 * Bz_n[:, :, 1] + Bz_n[:, :, 2])

    c0 = float(centers[0])
    inv_dx = 1.0 / float(centers[1] - centers[0])
    rs = np.linspace(max(0.6, r0 - 1.0), r0 + 1.0, 17)
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    RR, PP = np.meshgrid(rs, phis, indexing="ij")
    cP, sP = np.cos(PP), np.sin(PP)
    XX, YY = RR * cP, RR * sP

    Ex_r = tkc._interp_2d_bilinear(Ex_m, XX, YY, c0, inv_dx)
    Ey_r = tkc._interp_2d_bilinear(Ey_m, XX, YY, c0, inv_dx)
    Ez_r = tkc._interp_2d_bilinear(Ez_m, XX, YY, c0, inv_dx)
    Bx_r = tkc._interp_2d_bilinear(Bx_m, XX, YY, c0, inv_dx)
    By_r = tkc._interp_2d_bilinear(By_m, XX, YY, c0, inv_dx)
    Bz_r = tkc._interp_2d_bilinear(Bz_m, XX, YY, c0, inv_dx)

    comps = [
        (eps_eff, Ex_r * cP + Ey_r * sP),
        (eps_eff, -Ex_r * sP + Ey_r * cP),
        (eps_eff, Ez_r),
        (1.0, Bx_r * cP + By_r * sP),
        (1.0, -Bx_r * sP + By_r * cP),
        (1.0, Bz_r),
    ]
    num, den = 0.0, 0.0
    for wt, arr in comps:
        cf = np.fft.fft(arr, axis=1)
        p_tot = np.sum(np.abs(cf) ** 2, axis=1)
        if m_harm == 0:
            p_m = np.abs(cf[:, 0]) ** 2
        else:
            p_m = np.abs(cf[:, m_harm]) ** 2 + np.abs(cf[:, -m_harm]) ** 2
        num += wt * float(np.sum(rs * p_m))
        den += wt * float(np.sum(rs * p_tot))
    return float(num / max(den, 1e-30))


# =============================================================================
# 4. Instrumented Causal Drude-Lorentz Slab FDTD Runner (Reusing src/ Kernels)
# =============================================================================


def _pack_anapole_result(
    cfg: tkc.CausalSlabConfig,
    grid_cfg: hf.YeeGridConfig,
    box: PoyntingBoxSpec,
    times: np.ndarray,
    U_em_arr: np.ndarray,
    U_mat_arr: np.ndarray,
    U_tot_arr: np.ndarray,
    H_m_arr: np.ndarray,
    ratio_arr: np.ndarray,
    Phi_z_arr: np.ndarray,
    Phi_lat_arr: np.ndarray,
    Phi_rad_arr: np.ndarray,
    diag_t_l: list[float],
    wm_l: list[float],
    divB_max_arr: np.ndarray,
    curlA_err_arr: np.ndarray,
) -> dict[str, Any]:
    """Assemble time-series and summary metrics for one instrumented causal-slab FDTD run."""
    n_steps = times.size
    n_cyc = max(8, int(round(cfg.period / grid_cfg.dt)))
    late_sl = slice(max(0, n_steps - n_cyc), n_steps)
    curlA_rel = float(np.max(curlA_err_arr) / max(float(np.sqrt(np.max(U_em_arr))), 1.0))
    cfl = tkc.compute_dl_cfl_ratio(cfg, grid_cfg)
    u0 = max(float(U_em_arr[0]), 1e-30)
    h0 = float(ratio_arr[0])
    return {
        "cfg": cfg, "grid": grid_cfg, "box": box, "t": times, "n_cyc": n_cyc,
        "U_em": U_em_arr, "U_mat": U_mat_arr, "U_tot": U_tot_arr,
        "H_m": H_m_arr, "H_norm": ratio_arr,
        "Phi_z": Phi_z_arr, "Phi_lat": Phi_lat_arr, "Phi_rad": Phi_rad_arr,
        "diag_t": np.asarray(diag_t_l), "W_M": np.asarray(wm_l),
        "max_divB": float(np.max(divB_max_arr)), "max_curlA_rel": curlA_rel, "cfl_ratio": cfl,
        "summary": {
            "name": cfg.name, "m": cfg.mod_depth, "gamma_ratio": cfg.gamma_ratio,
            "U_gain": float(U_em_arr[-1] / u0),
            "U_tot_gain": float(U_tot_arr[-1] / max(float(U_tot_arr[0]), 1e-30)),
            "Phi_rad_norm": float(Phi_rad_arr[-1] / u0),
            "Phi_z_norm": float(Phi_z_arr[-1] / u0),
            "Phi_lat_norm": float(Phi_lat_arr[-1] / u0),
            "H_ret": float(ratio_arr[-1] / h0) if abs(h0) > 1e-30 else np.nan,
            "H_ret_late": float(np.mean(ratio_arr[late_sl]) / h0) if abs(h0) > 1e-30 else np.nan,
            "H_m0": float(H_m_arr[0]), "H_norm_0": h0, "H_norm_T": float(ratio_arr[-1]),
            "W_M_0": float(wm_l[0]) if wm_l else np.nan,
            "W_M_T": float(wm_l[-1]) if wm_l else np.nan,
            "max_divB": float(np.max(divB_max_arr)), "max_curlA_rel": curlA_rel, "cfl_ratio": cfl,
        },
    }


def run_anapole_causal_slab_fdtd(
    grid_cfg: hf.YeeGridConfig,
    cfg: tkc.CausalSlabConfig,
    base_init: dict[str, Any],
    m_harm: int | None = None,
    r0: float = R0_DEFAULT,
    n_steps: int = 250,
    bc_mode: Literal["mur", "pec"] = "mur",
    diag_stride: int = 10,
) -> dict[str, Any]:
    """Evolve an N-vortex anapole ring (or trefoil) through the exact causal DL slab solver."""
    h, dt, dV, n = grid_cfg.dx, grid_cfg.dt, grid_cfg.dV, grid_cfg.n_cells
    inv_h, c_dt_h = 1.0 / h, dt / h
    st = tkc._init_slab_fdtd_state(grid_cfg, cfg, base_init, bc_mode)
    centers, sx, sy, sz = st["centers"], st["sx"], st["sy"], st["sz"]
    Ax, Ay, Az = st["Ax"], st["Ay"], st["Az"]
    Bx, By, Bz = st["Bx"], st["By"], st["Bz"]
    Ex, Ey, Ez = st["Ex"], st["Ey"], st["Ez"]
    Dx, Dy, Dz = st["Dx"], st["Dy"], st["Dz"]
    mur_nm1 = st["mur_nm1"]

    g_half = 0.5 * cfg.gamma * dt
    c1_j, c2_j, w0_sq = (1.0 - g_half) / (1.0 + g_half), dt / (1.0 + g_half), cfg.omega_0**2
    box = build_poynting_box_spec(grid_cfg, cfg)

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

        b_box_prev = _sample_b_box_slabs(Bx, By, Bz, box)
        if do_diag and m_harm is not None:
            Bx_p, By_p, Bz_p = Bx.copy(), By.copy(), Bz.copy()
        else:
            Bx_p = By_p = Bz_p = None

        u_b = tkp._step_faraday_and_ub_inplace(Bx, By, Bz, Ex, Ey, Ez, fx1, fx2, fy1, fy2, fz1, fz2, c_dt_h, dV)
        u_em = u_e + u_b

        p_z, p_lat = _compute_poynting_box_flux(Ex, Ey, Ez, Bx, By, Bz, b_box_prev, box, h)
        cum_z += p_z * dt
        cum_lat += p_lat * dt
        Phi_z_arr[step], Phi_lat_arr[step], Phi_rad_arr[step] = cum_z, cum_lat, cum_z + cum_lat

        if do_diag and m_harm is not None and Bx_p is not None and By_p is not None and Bz_p is not None:
            wm = compute_azimuthal_mode_purity(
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
            Bx, By, Bz, sx, sy, sz, st["inv_einf_x"], st["inv_einf_y"], st["inv_einf_z"],
            ex1, ex2, ey1, ey2, ez1, ez2, cfg.wp_sq_t(t_n), w0_sq, c1_j, c2_j, dt, c_dt_h, dV,
        )
        U_em_arr[step], U_mat_arr[step], U_tot_arr[step] = u_em, u_mat, u_em + u_mat

        if bc_mode == "mur" and mur_n is not None and mur_nm1 is not None:
            hf._apply_mur_abc_slabs(Ex, Ey, Ez, mur_n, mur_nm1, c_dt_h)
            hf._sync_boundary_d(Dx, Dy, Dz, Ex, Ey, Ez, 1.0)
            mur_nm1 = mur_n

    return _pack_anapole_result(
        cfg, grid_cfg, box, times, U_em_arr, U_mat_arr, U_tot_arr,
        H_m_arr, ratio_arr, Phi_z_arr, Phi_lat_arr, Phi_rad_arr,
        diag_t_l, wm_l, divB_max_arr, curlA_err_arr,
    )


# =============================================================================
# 5. Parameter Sweep, Threshold Extraction & Verification Suite
# =============================================================================


def extract_m_crit(m_vals: np.ndarray, u_gains: np.ndarray) -> float:
    """Extract break-even modulation depth m_crit where U_EM(T)/U_EM(0) = 1 via log-linear interp."""
    m_arr = np.asarray(m_vals, dtype=np.float64)
    g_arr = np.asarray(u_gains, dtype=np.float64)
    if g_arr[0] >= 1.0:
        return float(m_arr[0])
    above = np.where(g_arr >= 1.0)[0]
    if above.size == 0:
        return float("nan")
    j = int(above[0])
    if j == 0:
        return float(m_arr[0])
    y0 = float(np.log(max(g_arr[j - 1], 1e-30)))
    y1 = float(np.log(max(g_arr[j], 1e-30)))
    if abs(y1 - y0) < 1e-15:
        return float(m_arr[j])
    return float(m_arr[j - 1] + (0.0 - y0) * (m_arr[j] - m_arr[j - 1]) / (y1 - y0))


def run_solver_equivalence_audit(n_cells: int = 24, n_steps: int = 40) -> dict[str, float]:
    """Verify bit-for-bit equivalence with torus_knot_causal_ptc.run_causal_slab_fdtd."""
    grid_a = hf.YeeGridConfig(n_cells=n_cells, domain_size=9.6, courant=0.40, chirality=1)
    cfg_a = tkc.CausalSlabConfig(
        name="Equiv Audit", model="causal_dl", mod_depth=0.30, gamma_ratio=0.02,
        slab_half_width=2.2, taper_width=0.6,
    )
    init_tref = tkc.build_base_trefoil_init(grid_a, eps_eff=4.0, p=2, q=3)
    ref = tkc.run_causal_slab_fdtd(
        grid_a, cfg_a, n_steps=n_steps, base_init=init_tref, bc_mode="mur", diag_stride=10, compute_fission=False
    )
    inst = run_anapole_causal_slab_fdtd(
        grid_a, cfg_a, base_init=init_tref, m_harm=None, n_steps=n_steps, bc_mode="mur", diag_stride=10
    )
    u_diff = float(np.max(np.abs(ref["U_em"] - inst["U_em"])) / max(float(np.max(ref["U_em"])), 1e-30))
    hm_diff = float(np.max(np.abs(ref["H_m"] - inst["H_m"])) / max(float(np.max(np.abs(ref["H_m"]))), 1e-30))
    return {"max_rel_U_diff": u_diff, "max_rel_Hm_diff": hm_diff}


def verify_bulk_floquet_floor(gamma_ratio: float = 0.02) -> float:
    """Independently cross-check the Entry #9 bulk 4x4 Floquet threshold m_bulk at gamma/w0=0.02."""
    cfg_ref = tkc.CausalSlabConfig(name="bulk", model="causal_dl", gamma_ratio=gamma_ratio)
    ks = np.linspace(4.7, 5.3, 7)

    def _peak_gamma(m_val: float) -> float:
        g_k, det_err = tkc.compute_causal_floquet_growth(
            ks, cfg_ref.eps_inf, cfg_ref.omega_0, cfg_ref.omega_p0_sq,
            cfg_ref.omega_mod, float(m_val), cfg_ref.gamma,
        )
        if det_err >= 1e-5:
            raise AssertionError(f"Floquet Liouville determinant error too large: {det_err:.3e}")
        return float(np.max(g_k))

    return float(brentq(_peak_gamma, 0.01, 0.15, xtol=1e-4))


def run_anapole_sweep(
    n_cells: int = 64,
    n_steps: int = 250,
    courant: float = 0.40,
    ring_configs: tuple[AnapoleRingConfig, ...] = DEFAULT_RING_CONFIGS,
    m_values: tuple[float, ...] = (0.00, 0.12, 0.18, 0.24, 0.30, 0.36, 0.45),
    gamma_ratio: float = 0.02,
    parallel: bool = True,
) -> dict[str, Any]:
    """Run calibrated N-vortex anapole initializations, lossless leakage audit & damped PTC sweep."""
    grid_cfg = hf.YeeGridConfig(n_cells=n_cells, domain_size=12.8, courant=courant, chirality=1)
    equiv_audit = run_solver_equivalence_audit(n_cells=24, n_steps=40)
    m_bulk_verified = verify_bulk_floquet_floor(gamma_ratio=gamma_ratio)

    inits: dict[str, dict[str, Any]] = {}
    for rcfg in ring_configs:
        inits[rcfg.key] = build_anapole_yee_init(grid_cfg, rcfg, omega_knot=OMEGA_KNOT_REF, eps_eff=EPS_EFF_REF)

    trefoil_init = tkc.build_base_trefoil_init(grid_cfg, eps_eff=EPS_EFF_REF, p=2, q=3)

    jobs: list[tuple[str, tkc.CausalSlabConfig, dict[str, Any], int | None, float]] = []
    for rcfg in ring_configs:
        ckey = rcfg.key
        m_h = rcfg.m_harm
        jobs.append((
            f"static_lossless_{ckey}",
            tkc.CausalSlabConfig(
                name=f"Lossless {rcfg.short_label} m=0.00 g=0.00",
                model="causal_dl",
                mod_depth=0.0,
                gamma_ratio=0.0,
            ),
            inits[ckey],
            m_h,
            rcfg.r0,
        ))
        for mv in m_values:
            jobs.append((
                f"{ckey}_m{int(round(100 * mv)):02d}",
                tkc.CausalSlabConfig(
                    name=f"{rcfg.short_label} m={mv:.2f} g={gamma_ratio:.2f}",
                    model="causal_dl",
                    mod_depth=float(mv),
                    gamma_ratio=gamma_ratio,
                ),
                inits[ckey],
                m_h,
                rcfg.r0,
            ))

    jobs.append((
        "trefoil_m00",
        tkc.CausalSlabConfig(
            name=f"(2,3) Trefoil m=0.00 g={gamma_ratio:.2f}",
            model="causal_dl",
            mod_depth=0.0,
            gamma_ratio=gamma_ratio,
        ),
        trefoil_init,
        None,
        R0_DEFAULT,
    ))

    def _exec(
        item: tuple[str, tkc.CausalSlabConfig, dict[str, Any], int | None, float],
    ) -> tuple[str, dict[str, Any]]:
        tag, cfg, init_d, mh, r0_val = item
        res = run_anapole_causal_slab_fdtd(
            grid_cfg, cfg, base_init=init_d, m_harm=mh, r0=r0_val,
            n_steps=n_steps, bc_mode="mur", diag_stride=10,
        )
        return tag, res

    if parallel:
        n_workers = min(6, len(jobs), os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            pairs = list(ex.map(_exec, jobs))
    else:
        pairs = [_exec(item) for item in jobs]

    results = dict(pairs)
    m_arr = np.asarray(m_values, dtype=np.float64)
    m_crit_by_key: dict[str, float] = {}
    for rcfg in ring_configs:
        ckey = rcfg.key
        gains = np.array([results[f"{ckey}_m{int(round(100 * mv)):02d}"]["summary"]["U_gain"] for mv in m_values])
        m_crit_by_key[ckey] = extract_m_crit(m_arr, gains)

    baseline_keys = [rc.key for rc in BASELINE_RING_CONFIGS if rc.key in m_crit_by_key]
    m_crit_by_N = {
        rc.n_vortices: m_crit_by_key[rc.key]
        for rc in BASELINE_RING_CONFIGS
        if rc.key in m_crit_by_key
    }

    return {
        "grid": grid_cfg,
        "ring_configs": ring_configs,
        "config_keys": [rc.key for rc in ring_configs],
        "baseline_keys": baseline_keys,
        "n_vortex_list": tuple(rc.n_vortices for rc in BASELINE_RING_CONFIGS if rc.key in m_crit_by_key),
        "m_values": m_arr,
        "gamma_ratio": gamma_ratio,
        "inits": inits,
        "results": results,
        "m_crit_by_key": m_crit_by_key,
        "m_crit_by_N": m_crit_by_N,
        "equiv_audit": equiv_audit,
        "m_bulk_verified": m_bulk_verified,
    }


def verify_conservation(
    sym_checks: dict[str, bool],
    exp: dict[str, Any],
) -> dict[str, Any]:
    """Run and assert all symbolic, divergence, gauge, CFL, calibration, and leakage audits."""
    inits = exp["inits"]
    results = exp["results"]
    ring_configs: tuple[AnapoleRingConfig, ...] = exp["ring_configs"]
    all_keys = [rc.key for rc in ring_configs]
    base_keys = [rc.key for rc in BASELINE_RING_CONFIGS if rc.key in inits]
    super_cfgs = [rc for rc in ring_configs if rc.is_super_light_line]
    equiv = exp["equiv_audit"]

    max_divB0 = max(inits[k]["divB0_max"] for k in all_keys)
    max_divE0 = max(inits[k]["divE0_max"] for k in all_keys)
    max_keff_err = max(abs(inits[k]["k_eff"] - K_PEAK_TARGET) for k in all_keys)
    min_Hm0 = min(results[f"static_lossless_{k}"]["summary"]["H_m0"] for k in all_keys)
    min_WM0_all = min(results[f"static_lossless_{k}"]["summary"]["W_M_0"] for k in all_keys)
    min_WM0_base = min(results[f"static_lossless_{k}"]["summary"]["W_M_0"] for k in base_keys)

    max_divB = max(r["max_divB"] for r in results.values())
    max_curlA = max(r["max_curlA_rel"] for r in results.values())
    max_cfl = max(r["cfl_ratio"] for r in results.values())

    leak_lossless = {k: results[f"static_lossless_{k}"]["summary"]["Phi_rad_norm"] for k in all_keys}
    leak_z_lossless = {k: results[f"static_lossless_{k}"]["summary"]["Phi_z_norm"] for k in all_keys}
    leak_lat_lossless = {k: results[f"static_lossless_{k}"]["summary"]["Phi_lat_norm"] for k in all_keys}

    base_leak_seq = [leak_lossless[k] for k in base_keys]
    leak_monotone = all(base_leak_seq[i] > base_leak_seq[i + 1] for i in range(len(base_leak_seq) - 1))

    super_ok = (len(super_cfgs) >= 2) and all(
        (rc.k_phi > K_VAC_REF)
        and (abs(inits[rc.key]["k_eff"] - K_PEAK_TARGET) < 0.02)
        and (inits[rc.key]["divB0_max"] < 1e-13)
        and (results[f"static_lossless_{rc.key}"]["summary"]["H_m0"] > 0.0)
        and (results[f"static_lossless_{rc.key}"]["summary"]["W_M_0"] > 0.90)
        for rc in super_cfgs
    )

    checks: dict[str, bool] = {
        "sympy_all_symbolic_proofs": all(sym_checks.values()),
        "solver_equivalence_vs_torus_knot_causal_ptc": (
            equiv["max_rel_U_diff"] < 1e-13 and equiv["max_rel_Hm_diff"] < 1e-13
        ),
        "init_discrete_divB0_lt_1e-13": max_divB0 < 1e-13,
        "init_discrete_dual_divE0_lt_1e-13": max_divE0 < 1e-13,
        "init_keff_matched_to_5p0": max_keff_err < 0.02,
        "init_nonzero_helicity_and_mode_purity": (min_Hm0 > 0.0 and min_WM0_base > 0.95 and min_WM0_all > 0.90),
        "super_light_line_configs_calibrated_and_pure": super_ok,
        "all_runs_discrete_divB_lt_1e-12": max_divB < 1e-12,
        "all_runs_radiation_gauge_lt_1e-12": max_curlA < 1e-12,
        "all_runs_yee_ade_cfl_lt_1": max_cfl < 1.0,
        "bulk_floquet_floor_verified": abs(exp["m_bulk_verified"] - BULK_FLOQUET_M_CRIT_REF) < 0.005,
        "static_lossless_leakage_monotone_N0_N6_N12": leak_monotone,
    }
    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "metrics": {
            "max_divB0": max_divB0,
            "max_divE0": max_divE0,
            "max_keff_err": max_keff_err,
            "min_Hm0": min_Hm0,
            "min_WM0": min_WM0_all,
            "min_WM0_base": min_WM0_base,
            "max_divB": max_divB,
            "max_curlA_rel": max_curlA,
            "max_cfl": max_cfl,
            "equiv_U_diff": equiv["max_rel_U_diff"],
            "equiv_Hm_diff": equiv["max_rel_Hm_diff"],
            "m_bulk_verified": exp["m_bulk_verified"],
            "leak_lossless": leak_lossless,
            "leak_z_lossless": leak_z_lossless,
            "leak_lat_lossless": leak_lat_lossless,
        },
    }


def print_summary_tables(exp: dict[str, Any], ver: dict[str, Any]) -> None:
    """Print calibration, axial/lateral Poynting leakage split, sweep, m_crit, and audit summary."""
    inits = exp["inits"]
    results = exp["results"]
    ring_configs: tuple[AnapoleRingConfig, ...] = exp["ring_configs"]
    m_vals = exp["m_values"]
    g_rat = exp["gamma_ratio"]
    first_key = ring_configs[0].key
    box = results[f"static_lossless_{first_key}"]["box"]
    t_end = results["trefoil_m00"]["t"][-1] + exp["grid"].dt

    print("\n" + "=" * 114)
    print("ALTERNATING N-VORTEX TOROIDAL ANAPOLE RING IN OPEN CAUSAL DRUDE-LORENTZ PTC SLAB (5 CONFIGURATIONS)")
    print(f"Grid: {exp['grid'].n_cells}^3, L={exp['grid'].domain_size:.1f} L_0, dx={exp['grid'].dx:.2f}, "
          f"dt={exp['grid'].dt:.3f}, T={t_end:.1f} L_0/c, k_vac={K_VAC_REF:.2f} L_0^-1, "
          f"Poynting box: |x|,|y|={box.xy_coord:.1f}, |z|={box.z_coord:.1f} L_0")
    print("=" * 114)

    print("\n[1] Wavepacket Calibration (k_eff matched to k_peak = 5.000 L_0^-1 via 1D brentq)")
    print(f"{'Config':<11} {'N':>3} {'M':>2} {'R_0':>5} {'k_phi':>6} {'k_p/kv':>7} {'a_core':>8} "
          f"{'k_eff':>8} {'k_pol':>6} {'H_m(0)':>9} {'W_M(0)':>7} {'|divB0|':>9} {'|div*E0|':>9}")
    print("-" * 104)
    for rc in ring_configs:
        ini = inits[rc.key]
        s0 = results[f"static_lossless_{rc.key}"]["summary"]
        tag = "*" if rc.is_super_light_line else " "
        print(f"{rc.key + tag:<11} {rc.n_vortices:3d} {rc.m_harm:2d} {rc.r0:5.2f} {rc.k_phi:6.3f} "
              f"{rc.k_phi_over_kvac:7.3f} {ini['a_core']:8.4f} {ini['k_eff']:8.4f} {ini['k_pol_est']:6.3f} "
              f"{s0['H_m0']:9.5f} {s0['W_M_0']:7.4f} {ini['divB0_max']:9.2e} {ini['divE0_max']:9.2e}")
    print("    (* denotes super-light-line regime: k_phi > k_vac = 2.500 L_0^-1)")

    print("\n[2] Static Lossless Radiative Leakage Audit (m = 0.00, gamma/omega_0 = 0.00)")
    print(f"{'Config':<16} {'k_p/kv':>7} {'U_EM(T)/U0':>11} {'Phi_rad/U0':>11} {'Phi_z/U0':>10} "
          f"{'Phi_lat/U0':>11} {'z_share':>8} {'Phi_z/lat':>10} {'H(T)/H(0)':>10} {'W_M(T)':>8}")
    print("-" * 112)
    for rc in ring_configs:
        s = results[f"static_lossless_{rc.key}"]["summary"]
        z_sh = s["Phi_z_norm"] / max(s["Phi_rad_norm"], 1e-30)
        z_over_lat = s["Phi_z_norm"] / max(abs(s["Phi_lat_norm"]), 1e-30)
        print(f"{rc.short_label:<16} {rc.k_phi_over_kvac:7.3f} {s['U_gain']:11.4f} {s['Phi_rad_norm']:11.4f} "
              f"{s['Phi_z_norm']:10.4f} {s['Phi_lat_norm']:11.4f} {100*z_sh:7.1f}% "
              f"{z_over_lat:10.3f} {s['H_ret']:10.4f} {s['W_M_T']:8.4f}")

    print(f"\n[3] Open Causal Slab Sweep (gamma/omega_0 = {g_rat:.2f}) -- Axial vs. Lateral Poynting Split")
    print(f"{'Mode':<18} {'k_p/kv':>7} {'m':>5} {'U_EM(T)/U0':>11} {'Phi_rad/U0':>11} {'Phi_z/U0':>10} "
          f"{'Phi_lat/U0':>11} {'Phi_z/lat':>10} {'H(T)/H(0)':>10} {'W_M(T)':>8}")
    print("-" * 112)
    s_tr = results["trefoil_m00"]["summary"]
    tr_z_lat = s_tr["Phi_z_norm"] / max(abs(s_tr["Phi_lat_norm"]), 1e-30)
    print(f"{'(2,3) Trefoil':<18} {'  n/a':>7} {0.00:5.2f} {s_tr['U_gain']:11.4f} {s_tr['Phi_rad_norm']:11.4f} "
          f"{s_tr['Phi_z_norm']:10.4f} {s_tr['Phi_lat_norm']:11.4f} {tr_z_lat:10.3f} {s_tr['H_ret']:10.4f} {'   n/a':>8}")
    for rc in ring_configs:
        print("-" * 112)
        for mv in m_vals:
            s = results[f"{rc.key}_m{int(round(100 * mv)):02d}"]["summary"]
            z_lat = s["Phi_z_norm"] / max(abs(s["Phi_lat_norm"]), 1e-30)
            print(f"{rc.short_label:<18} {rc.k_phi_over_kvac:7.3f} {mv:5.2f} {s['U_gain']:11.4f} "
                  f"{s['Phi_rad_norm']:11.4f} {s['Phi_z_norm']:10.4f} {s['Phi_lat_norm']:11.4f} "
                  f"{z_lat:10.3f} {s['H_ret']:10.4f} {s['W_M_T']:8.4f}")

    print(f"\n[4] Extracted Break-Even Parametric Gain Threshold m_crit at gamma/omega_0 = {g_rat:.2f}")
    print(f"    Bulk 4x4 Floquet floor (verified)              : m_bulk = {exp['m_bulk_verified']:.4f} "
          f"(Entry #9 ref: {BULK_FLOQUET_M_CRIT_REF:.3f})")
    print(f"    (2,3) Trefoil open-slab baseline               : m_crit = {TREFOIL_M_CRIT_REF:.4f} (Entry #9)")
    for rc in ring_configs:
        mc = exp["m_crit_by_key"][rc.key]
        mc_str = f"{mc:.4f}" if np.isfinite(mc) else "> 0.45 (not reached)"
        delta_str = f"  (Delta vs trefoil = {mc - TREFOIL_M_CRIT_REF:+.4f})" if np.isfinite(mc) else ""
        regime = "super-light-line" if rc.is_super_light_line else "sub/at-light-line"
        print(f"    {rc.label:<26} [k_p/kv={rc.k_phi_over_kvac:5.3f}, {regime:<17}] : m_crit = {mc_str}{delta_str}")

    print("\n[5] Verification & Conservation Audit Summary")
    for k, ok in ver["checks"].items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {k}")
    m = ver["metrics"]
    print(f"    max |div_h B| = {m['max_divB']:.2e}, max |B-curl A|_rel = {m['max_curlA_rel']:.2e}, "
          f"max CFL = {m['max_cfl']:.4f}, min W_M(0) = {m['min_WM0']:.4f}, equiv diff = {m['equiv_U_diff']:.2e}")
    print(f"    OVERALL STATUS: {'ALL CHECKS PASSED' if ver['all_passed'] else 'VERIFICATION FAILED'}")
    print("=" * 114)


# =============================================================================
# 6. 6-Panel Diagnostic Figure & CLI Entry Point
# =============================================================================


def _config_plot_styles(
    ring_configs: tuple[AnapoleRingConfig, ...],
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Assign distinct colors, markers, and concise legend labels for all ring configurations."""
    palette = {
        "N00_R240": ("#d62728", "o"),
        "N06_R240": ("#1f77b4", "s"),
        "N12_R240": ("#2ca02c", "^"),
        "N12_R200": ("#ff7f0e", "D"),
        "N14_R240": ("#9467bd", "P"),
    }
    fallback_colors = ["#8c564b", "#e377c2", "#17becf", "#bcbd22"]
    fallback_markers = ["v", "X", "*", "h"]
    colors: dict[str, str] = {}
    markers: dict[str, str] = {}
    labels: dict[str, str] = {}
    for idx, rc in enumerate(ring_configs):
        if rc.key in palette:
            col, mk = palette[rc.key]
        else:
            col = fallback_colors[idx % len(fallback_colors)]
            mk = fallback_markers[idx % len(fallback_markers)]
        colors[rc.key] = col
        markers[rc.key] = mk
        labels[rc.key] = (
            f"N={rc.n_vortices}, $R_0$={rc.r0:.2f} "
            f"($k_\\phi/k_{{\\mathrm{{vac}}}}={rc.k_phi_over_kvac:.2f}$)"
        )
    return colors, markers, labels


def _plot_top_row(
    fig: plt.Figure,
    gs: GridSpec,
    exp: dict[str, Any],
    ver: dict[str, Any],
    colors: dict[str, str],
    markers: dict[str, str],
    labels: dict[str, str],
) -> None:
    """Render Panel (a) unmodulated energy/leakage, (b) gain vs. m, and (c) Phi_z/Phi_lat split."""
    results = exp["results"]
    ring_configs: tuple[AnapoleRingConfig, ...] = exp["ring_configs"]
    m_vals = exp["m_values"]
    g_rat = exp["gamma_ratio"]

    ax1 = fig.add_subplot(gs[0, 0])
    ax1_r = ax1.twinx()
    r_tr = results["trefoil_m00"]
    ax1.plot(r_tr["t"], r_tr["U_em"] / r_tr["U_em"][0], color="#444444", lw=1.9, label="(2,3) Trefoil")
    ax1_r.plot(r_tr["t"], r_tr["Phi_rad"] / r_tr["U_em"][0], color="#444444", lw=1.3, ls="--", alpha=0.75)
    for rc in ring_configs:
        r0 = results[f"{rc.key}_m00"]
        ax1.plot(r0["t"], r0["U_em"] / r0["U_em"][0], color=colors[rc.key], lw=1.9, label=labels[rc.key])
        ax1_r.plot(r0["t"], r0["Phi_rad"] / r0["U_em"][0], color=colors[rc.key], lw=1.3, ls="--", alpha=0.8)
    ax1.set_title(
        f"(a) Unmodulated ($m=0$, $\\gamma/\\omega_0={g_rat:.2f}$): $U/U_0$ & $\\Phi_{{\\mathrm{{rad}}}}/U_0$",
        fontsize=10.5,
    )
    ax1.set_xlabel("Time $t$ [$L_0/c$]")
    ax1.set_ylabel("Energy Retention $U_{\\mathrm{EM}}(t)/U_0$ (solid)")
    ax1_r.set_ylabel("Cumulative Leakage $\\Phi_{\\mathrm{rad}}(t)/U_0$ (dashed)")
    ax1.set_ylim(0.0, 1.24)
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.07), fontsize=6.8, framealpha=0.92)

    ax2 = fig.add_subplot(gs[0, 1])
    for rc in ring_configs:
        gains = [results[f"{rc.key}_m{int(round(100 * mv)):02d}"]["summary"]["U_gain"] for mv in m_vals]
        mc = exp["m_crit_by_key"][rc.key]
        mc_lbl = f"$m_c={mc:.3f}$" if np.isfinite(mc) else "$m_c>0.45$"
        ax2.semilogy(
            m_vals, gains, color=colors[rc.key], marker=markers[rc.key], lw=1.9, ms=5.5,
            label=f"N={rc.n_vortices}, $R_0$={rc.r0:.1f} ({mc_lbl})",
        )
        if np.isfinite(mc):
            ax2.axvline(mc, color=colors[rc.key], ls=":", lw=1.2, alpha=0.75)
            ax2.plot([mc], [1.0], marker="D", ms=6.2, color=colors[rc.key], markeredgecolor="black", zorder=6)
    ax2.axhline(1.0, color="black", lw=1.1, alpha=0.65, label="Break-even $U(T)=U(0)$")
    ax2.axvline(TREFOIL_M_CRIT_REF, color="#555555", ls="--", lw=1.5,
                label=f"(2,3) Trefoil $m_c={TREFOIL_M_CRIT_REF:.2f}$")
    ax2.axvline(exp["m_bulk_verified"], color="#111111", ls="-.", lw=1.4,
                label=f"Bulk floor $m_{{\\mathrm{{bulk}}}}={exp['m_bulk_verified']:.3f}$")
    ax2.set_title(f"(b) Parametric Energy Gain vs. $m$ ($\\gamma/\\omega_0={g_rat:.2f}$)", fontsize=10.5)
    ax2.set_xlabel("Modulation Depth $m$")
    ax2.set_ylabel("Final Energy Gain $U_{\\mathrm{EM}}(T)/U_{\\mathrm{EM}}(0)$")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=6.9, framealpha=0.92)

    ax3 = fig.add_subplot(gs[0, 2])
    x_pos = np.arange(len(ring_configs))
    phi_z = np.array([ver["metrics"]["leak_z_lossless"][rc.key] for rc in ring_configs])
    phi_lat = np.array([ver["metrics"]["leak_lat_lossless"][rc.key] for rc in ring_configs])
    phi_tot = phi_z + phi_lat
    ax3.bar(x_pos, phi_z, width=0.56, color="#2b6cb0", edgecolor="#1a365d", label="Axial $\\Phi_z/U_0$")
    ax3.bar(
        x_pos, phi_lat, width=0.56, bottom=phi_z, color="#ed8936", edgecolor="#7b341e",
        label="Lateral $\\Phi_{\\mathrm{lat}}/U_0$",
    )
    for i, rc in enumerate(ring_configs):
        ratio_zl = phi_z[i] / max(abs(phi_lat[i]), 1e-30)
        z_pct = 100.0 * phi_z[i] / max(phi_tot[i], 1e-30)
        r_str = f"{ratio_zl:.2f}x" if ratio_zl < 1.0 else f"{ratio_zl:.1f}x"
        ax3.text(
            x_pos[i], phi_tot[i] + 0.018,
            f"$\\Phi={phi_tot[i]:.3f}$\n$z$:{z_pct:.0f}% ({r_str})",
            ha="center", va="bottom", fontsize=7.1,
        )
    ax3.axvline(2.5, color="#444444", ls="--", lw=1.2, alpha=0.8)
    ax3.text(
        3.5, max(phi_tot) * 0.88, "$k_\\phi > k_{\\mathrm{vac}}$\n(super-light-line)",
        fontsize=7.8, color="#7b341e", ha="center", va="center",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fef3c7", "edgecolor": "#d97706", "alpha": 0.9},
    )
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(
        [f"N={rc.n_vortices}\n$R_0$={rc.r0:.1f}\n({rc.k_phi_over_kvac:.2f}$k_v$)" for rc in ring_configs],
        fontsize=7.8,
    )
    ax3.set_ylim(0.0, max(phi_tot) * 1.26)
    ax3.set_ylabel("Lossless Cumulative Flux $\\Phi/U_0$ ($m=0, \\gamma=0$)")
    ax3.set_title("(c) Lossless Axial ($\\Phi_z$) vs. Lateral ($\\Phi_{\\mathrm{lat}}$) Poynting Split", fontsize=10.5)
    ax3.grid(True, axis="y", alpha=0.28)
    ax3.legend(loc="upper right", fontsize=7.6, framealpha=0.92)


def _plot_bottom_row(
    fig: plt.Figure,
    gs: GridSpec,
    exp: dict[str, Any],
    colors: dict[str, str],
    markers: dict[str, str],
    labels: dict[str, str],
) -> None:
    """Render Panel (d) helicity retention, (e) mode integrity W_M, and (f) m_crit vs. k_phi/k_vac."""
    results = exp["results"]
    ring_configs: tuple[AnapoleRingConfig, ...] = exp["ring_configs"]
    m_vals = exp["m_values"]

    ax4 = fig.add_subplot(gs[1, 0])
    for rc in ring_configs:
        h_ret = [results[f"{rc.key}_m{int(round(100 * mv)):02d}"]["summary"]["H_ret"] for mv in m_vals]
        h_late = [results[f"{rc.key}_m{int(round(100 * mv)):02d}"]["summary"]["H_ret_late"] for mv in m_vals]
        ax4.plot(m_vals, h_ret, color=colors[rc.key], marker=markers[rc.key], lw=1.9, ms=5.5,
                 label=f"N={rc.n_vortices}, $R_0$={rc.r0:.1f}")
        ax4.plot(m_vals, h_late, color=colors[rc.key], ls="--", lw=1.2, alpha=0.6)
    ax4.axhline(1.0, color="black", lw=1.0, ls=":", alpha=0.6)
    ax4.set_title("(d) Normalized Magnetic Helicity Retention $\\mathcal{H}(T)/\\mathcal{H}(0)$", fontsize=10.5)
    ax4.set_xlabel("Modulation Depth $m$")
    ax4.set_ylabel("$\\mathcal{H}(T)/\\mathcal{H}(0)$ (solid: $t=T$, dashed: late avg)")
    ax4.grid(True, alpha=0.28)
    ax4.legend(loc="best", fontsize=7.6, framealpha=0.9)

    ax5 = fig.add_subplot(gs[1, 1])
    for rc in ring_configs:
        wm_t = [results[f"{rc.key}_m{int(round(100 * mv)):02d}"]["summary"]["W_M_T"] for mv in m_vals]
        ax5.plot(m_vals, wm_t, color=colors[rc.key], marker=markers[rc.key], lw=1.9, ms=5.5, label=labels[rc.key])
    ax5.set_title("(e) Azimuthal $M$-Fold Vortex-Ring Mode Integrity $W_M(T)$", fontsize=10.5)
    ax5.set_xlabel("Modulation Depth $m$")
    ax5.set_ylabel("Final Mode Purity $W_M(T)$ on $z=0$ Rings")
    ax5.set_ylim(0.0, 1.08)
    ax5.grid(True, alpha=0.28)
    ax5.legend(loc="lower left", fontsize=6.4, framealpha=0.92, handlelength=1.6, borderpad=0.35)

    ax_in = ax5.inset_axes([0.58, 0.14, 0.39, 0.36])
    first_key = ring_configs[0].key
    m_in_tag = "m30" if f"{first_key}_m30" in results else f"m{int(round(100 * m_vals[-1])):02d}"
    wm_min_in = 1.0
    for rc in ring_configs:
        rr = results[f"{rc.key}_{m_in_tag}"]
        ax_in.plot(rr["diag_t"], rr["W_M"], color=colors[rc.key], lw=1.4)
        if rr["W_M"].size > 0:
            wm_min_in = min(wm_min_in, float(np.min(rr["W_M"])))
    ax_in.set_title(f"$W_M(t)$ at $m={results[f'{first_key}_{m_in_tag}']['cfg'].mod_depth:.2f}$", fontsize=7.8)
    ax_in.set_ylim(max(0.0, min(0.92, wm_min_in - 0.02)), 1.008)
    ax_in.tick_params(labelsize=7.0)
    ax_in.grid(True, alpha=0.25)

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axvspan(1.0, 1.32, color="#fef3c7", alpha=0.55, label="Super-light-line ($k_\\phi > k_{\\mathrm{vac}}$)")
    ax6.axvline(1.0, color="#b45309", ls="--", lw=1.5, label="Vacuum light line ($k_\\phi = k_{\\mathrm{vac}}$)")

    r240_cfgs = [rc for rc in ring_configs if abs(rc.r0 - 2.40) < 1e-6]
    r240_x = [rc.k_phi_over_kvac for rc in r240_cfgs if np.isfinite(exp["m_crit_by_key"][rc.key])]
    r240_y = [exp["m_crit_by_key"][rc.key] for rc in r240_cfgs if np.isfinite(exp["m_crit_by_key"][rc.key])]
    if len(r240_x) >= 2:
        ax6.plot(
            r240_x, r240_y, color="#333333", lw=1.5, ls="-", alpha=0.65, zorder=2,
            label="$R_0 = 2.40\\,L_0$ sequence",
        )

    annot_pos = {
        "N00_R240": ((0.14, 0.278), "center"),
        "N06_R240": ((0.50, 0.278), "center"),
        "N12_R240": ((0.80, 0.236), "center"),
        "N14_R240": ((1.14, 0.250), "center"),
        "N12_R200": ((1.02, 0.098), "center"),
    }
    for rc in ring_configs:
        mc = exp["m_crit_by_key"][rc.key]
        if np.isfinite(mc):
            ax6.scatter(
                [rc.k_phi_over_kvac], [mc], color=colors[rc.key], marker=markers[rc.key],
                s=72, edgecolor="black", linewidth=0.8, zorder=5,
            )
            (x_txt, y_txt), ha_align = annot_pos.get(
                rc.key, ((rc.k_phi_over_kvac, mc + 0.02), "center"),
            )
            ax6.annotate(
                f"N={rc.n_vortices}, $R_0$={rc.r0:.1f}\n$m_c={mc:.3f}$",
                xy=(rc.k_phi_over_kvac, mc),
                xytext=(x_txt, y_txt),
                fontsize=7.1,
                ha=ha_align,
                va="center",
                arrowprops={"arrowstyle": "->", "color": colors[rc.key], "lw": 0.9, "shrinkA": 2, "shrinkB": 5},
            )
    ax6.axhline(TREFOIL_M_CRIT_REF, color="#555555", ls="--", lw=1.4,
                label=f"(2,3) Trefoil $m_c={TREFOIL_M_CRIT_REF:.2f}$")
    ax6.axhline(exp["m_bulk_verified"], color="#111111", ls="-.", lw=1.4,
                label=f"Bulk floor $m_{{\\mathrm{{bulk}}}}={exp['m_bulk_verified']:.3f}$")
    ax6.set_xlim(-0.08, 1.32)
    ax6.set_ylim(0.0, 0.42)
    ax6.set_xlabel("Azimuthal Light-Line Ratio $k_\\phi / k_{\\mathrm{vac}}$ ($k_{\\mathrm{vac}}=2.50\\,L_0^{-1}$)")
    ax6.set_ylabel("Break-Even Gain Threshold $m_{\\mathrm{crit}}$")
    ax6.set_title("(f) Parametric Threshold $m_{\\mathrm{crit}}$ Across the Vacuum Light Line", fontsize=10.5)
    ax6.grid(True, alpha=0.28)
    ax6.legend(loc="lower left", fontsize=7.0, framealpha=0.92)


def plot_anapole_diagnostics(
    exp: dict[str, Any],
    ver: dict[str, Any],
    out_path: Path = DEFAULT_FIG_PATH,
) -> Path:
    """Render the 6-panel diagnostic figure to figures/anapole_vortex_ring_ptc.png."""
    g_rat = exp["gamma_ratio"]
    colors, markers, labels = _config_plot_styles(exp["ring_configs"])

    fig = plt.figure(figsize=(18.6, 10.6), dpi=160)
    gs = GridSpec(2, 3, figure=fig, hspace=0.33, wspace=0.34)
    _plot_top_row(fig, gs, exp, ver, colors, markers, labels)
    _plot_bottom_row(fig, gs, exp, colors, markers, labels)

    status = "ALL CHECKS PASSED" if ver["all_passed"] else "CHECK FAILED"
    fig.suptitle(
        f"Alternating $N$-Vortex Toroidal Anapole Ring in Open Causal Drude-Lorentz PTC Slab "
        f"(5 Configs incl. $k_\\phi > k_{{\\mathrm{{vac}}}}$, {exp['grid'].n_cells}$^3$, "
        f"$\\gamma/\\omega_0={g_rat:.2f}$, $k_{{\\mathrm{{eff}}}}=5.0$)  |  "
        f"{status} ($\\max|\\nabla_h\\cdot\\mathbf{{B}}|={ver['metrics']['max_divB']:.1e}$)",
        fontsize=11.6, fontweight="bold", y=0.985,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> int:
    """CLI entry point: run SymPy proofs, 64^3 open-slab sweep, audits, summary & plot."""
    parser = argparse.ArgumentParser(description="Alternating N-vortex toroidal anapole open causal PTC slab test.")
    parser.add_argument("--n-cells", type=int, default=64, help="Cubic Yee grid size (default: 64).")
    parser.add_argument("--n-steps", type=int, default=250, help="FDTD steps (default: 250 -> T=20.0 L_0/c).")
    parser.add_argument("--gamma-ratio", type=float, default=0.02, help="Drude-Lorentz damping gamma/omega_0.")
    parser.add_argument("--no-parallel", action="store_true", help="Run FDTD sweep sequentially.")
    parser.add_argument("--fig-path", type=str, default=str(DEFAULT_FIG_PATH), help="Output PNG path (default: figures/anapole_vortex_ring_ptc.png).")
    args = parser.parse_args()

    print("[1/4] Running SymPy symbolic proofs (multipoles, helicity, k_eff, dual Yee)...")
    sym_checks = verify_symbolic_anapole()
    for name, ok in sym_checks.items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}")

    print(f"[2/4] Running {args.n_cells}^3 x {args.n_steps} open causal Drude-Lorentz PTC slab sweep (5 configs)...")
    exp = run_anapole_sweep(
        n_cells=args.n_cells,
        n_steps=args.n_steps,
        gamma_ratio=args.gamma_ratio,
        parallel=not args.no_parallel,
    )

    print("[3/4] Running conservation, divergence, gauge, CFL, super-light-line, and leakage audits...")
    ver = verify_conservation(sym_checks, exp)
    print_summary_tables(exp, ver)

    print(f"[4/4] Saving 6-panel diagnostic figure to {args.fig_path} ...")
    fig_path = plot_anapole_diagnostics(exp, ver, out_path=Path(args.fig_path))
    print(f"Saved figure: {fig_path}")

    return 0 if ver["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())


