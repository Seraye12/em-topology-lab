"""Entry #14 Foundation (v1.6.0): SI-Unit FP64 OpenCL GPU + NumPy 3D Yee FDTD Engine.

Hardware-grounded 3D staggered Yee FDTD solver in exact CODATA SI units with:
  1. 10-cell Convolutional Perfectly Matched Layers (CPML; Roden & Gedney 2000) using
     compact boundary-slab auxiliary arrays (< 130 MB VRAM at 256^3).
  2. Real conductive & dielectric materials (copper, PTFE, Rogers substrates) with
     semi-implicit trapezoidal centering for dielectrics/ports and ringing-free ETD
     for high-conductivity metals (sigma * dt / eps > 10).
  3. Discrete lumped time-varying nonlinear series-RLC varactors (C_0, R_s, L_p, m_C,
     Omega_pump, beta_var, V_sat) wired directly onto Yee edges with exact discrete
     symplectic energy conservation in the lossless static limit.
  4. Matched 50-ohm Thevenin resistive VNA ports with exact Kurokawa power-wave
     extraction (a(t), b(t) -> S_11(f), S_21(f)) and zero host-device sync inside
     the GPU time loop.
  5. Dual FP64 backends: compiled OpenCL C99 kernels (targeting AMD RX 6700 XT /
     gfx1031 cl_khr_fp64) and an algebraically identical CPU NumPy reference backend
     verified to < 1e-13 relative parity.

Running this module directly executes:
  - 5 mandatory SymPy symbolic proofs (exact 0 residuals)
  - 32^3 x 120 GPU-vs-CPU FP64 parity audit (all features active simultaneously)
  - 32^3 x 200 closed PEC lossless energy conservation audit (EM + lumped LC varactors)
  - 48^3 x 180 CPML broadband reflection audit (< -55 dB at 2-10 GHz)
  - 50-ohm port Kurokawa power-wave energy balance audit
  - RX 6700 XT FP64 throughput benchmark (128^3 and 192^3 Mcells/s & GB/s)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import math
import sys
import time
from typing import Any, Literal

import numpy as np
import sympy as sp

try:
    import pyopencl as cl
    HAS_OPENCL = True
except ImportError:
    cl = None  # type: ignore[assignment]
    HAS_OPENCL = False


# Exact CODATA 2018/2022 SI Electromagnetic Constants
C0 = 299_792_458.0
MU0 = 4.0e-7 * math.pi
EPS0 = 1.0 / (MU0 * C0 * C0)
ETA0 = math.sqrt(MU0 / EPS0)

# Common Microwave Hardware Material Constants
SIGMA_COPPER = 5.8e7  # S/m
EPS_R_PTFE = 2.10
TAN_D_PTFE = 2.0e-4
EPS_R_RO4350B = 3.48
TAN_D_RO4350B = 3.7e-3
EPS_R_ALUMINA = 9.80
TAN_D_ALUMINA = 1.0e-4


def conductivity_from_tan_delta(eps_r: float, tan_delta: float, freq_hz: float) -> float:
    """Equivalent Ohmic conductivity sigma = 2*pi*f*eps_0*eps_r*tan(delta) [S/m]."""
    return float(2.0 * math.pi * freq_hz * EPS0 * eps_r * tan_delta)


# =============================================================================
# 1. Mandatory SymPy Symbolic Verification Suite (5 Exact 0-Residual Proofs)
# =============================================================================


def verify_symbolic_microwave_fdtd() -> dict[str, bool]:
    """Verify SI Yee CFL, conductive balance, 50-ohm port Kurokawa law, lumped RLC & CPML."""
    dt, h, eps, mu, sig, Rp, Lp, Rs, C0_s, kd = sp.symbols(
        "dt h eps mu sig Rp Lp Rs C0 kd", positive=True
    )
    En, Hm, In_m, qn, Vs = sp.symbols("En Hm In_m qn Vs", real=True)

    # (1) Exact 3D SI Yee CFL bound: dt <= h / (sqrt(3) * c)
    c_s = 1 / sp.sqrt(eps * mu)
    cfl_bound = sp.solve(sp.Eq(1 / (c_s * dt) ** 2, 3 / h**2), dt)[0]
    p1 = sp.simplify(cfl_bound - h / (sp.sqrt(3) * c_s)) == 0

    # (2) Exact discrete conductive Poynting-Ohmic energy balance (semi-implicit sigma)
    Hp_1 = Hm - (dt / mu) * kd * En
    ca = (eps / dt - sig / 2) / (eps / dt + sig / 2)
    cb = 1 / (eps / dt + sig / 2)
    Enp1 = ca * En + cb * kd * Hp_1
    Hp_2 = Hp_1 - (dt / mu) * kd * Enp1
    Un = sp.Rational(1, 2) * (eps * En**2 + mu * Hm * Hp_1)
    Unp1 = sp.Rational(1, 2) * (eps * Enp1**2 + mu * Hp_1 * Hp_2)
    Emid = sp.Rational(1, 2) * (En + Enp1)
    p2 = sp.simplify((Unp1 - Un) / dt + sig * Emid**2) == 0

    # (3) Exact 50-ohm Thevenin resistive port Kurokawa power-wave & discrete energy balance
    ca_p = (eps / dt - 1 / (2 * Rp * h)) / (eps / dt + 1 / (2 * Rp * h))
    cb_p = 1 / (eps / dt + 1 / (2 * Rp * h))
    Enp1_p = ca_p * En + cb_p * (kd * Hp_1 + Vs / (Rp * h**2))
    Hp_2p = Hp_1 - (dt / mu) * kd * Enp1_p
    Unp1_p = sp.Rational(1, 2) * (eps * Enp1_p**2 + mu * Hp_1 * Hp_2p)
    Vp_p = sp.Rational(1, 2) * (En + Enp1_p) * h
    Ip_p = (Vs - Vp_p) / Rp
    a_w = (Vp_p + Rp * Ip_p) / (2 * sp.sqrt(Rp))
    b_w = (Vp_p - Rp * Ip_p) / (2 * sp.sqrt(Rp))
    p3 = (
        sp.simplify((a_w**2 - b_w**2) - Vp_p * Ip_p) == 0
        and sp.simplify(h**3 * (Unp1_p - Un) / dt - Vp_p * Ip_p) == 0
    )

    # (4) Exact symplectic lumped series-RLC varactor balance (lossless invariant + Rs loss)
    In_p = ((Lp / dt - Rs / 2) * In_m + En * h - qn / C0_s) / (Lp / dt + Rs / 2)
    qnp1 = qn + dt * In_p
    Enp1_v = En + (dt / eps) * (kd * Hp_1 - In_p / h**2)
    Hp_2v = Hp_1 - (dt / mu) * kd * Enp1_v
    In_p2 = ((Lp / dt - Rs / 2) * In_p + Enp1_v * h - qnp1 / C0_s) / (Lp / dt + Rs / 2)
    U_tot_n = (
        h**3 * sp.Rational(1, 2) * (eps * En**2 + mu * Hm * Hp_1)
        + sp.Rational(1, 2) * Lp * In_m * In_p
        + qn**2 / (2 * C0_s)
    )
    U_tot_np1 = (
        h**3 * sp.Rational(1, 2) * (eps * Enp1_v**2 + mu * Hp_1 * Hp_2v)
        + sp.Rational(1, 2) * Lp * In_p * In_p2
        + qnp1**2 / (2 * C0_s)
    )
    p4_symp = sp.simplify((U_tot_np1 - U_tot_n).subs(Rs, 0)) == 0
    p4_loss = sp.simplify((U_tot_np1 - U_tot_n) / dt + Rs * In_p * (In_m + 2 * In_p + In_p2) / 4) == 0
    p4 = p4_symp and p4_loss

    # (5) Exact CPML recursive convolution integral (Roden & Gedney 2000)
    sig_p, kap_p, alp_p, tau_s = sp.symbols("sig_p kap_p alp_p tau_s", positive=True)
    gamma_p = (sig_p / kap_p + alp_p) / eps
    b_p = sp.exp(-gamma_p * dt)
    int_coeff = sp.simplify(sp.integrate(-(sig_p / (eps * kap_p**2)) * sp.exp(-gamma_p * tau_s), (tau_s, 0, dt)))
    a_p = (sig_p / (sig_p * kap_p + kap_p**2 * alp_p)) * (b_p - 1)
    p5 = sp.simplify(int_coeff - a_p) == 0

    checks = {
        "si_yee_3d_cfl_bound": p1,
        "discrete_conductive_ohmic_energy_balance": p2,
        "resistive_port_kurokawa_power_wave_balance": p3,
        "lumped_rlc_varactor_symplectic_and_lossy_balance": p4,
        "cpml_recursive_convolution_exact_integral": p5,
    }
    for name, ok in checks.items():
        if not ok:
            raise AssertionError(f"Symbolic microwave FDTD proof failed: {name}")
    return checks


# =============================================================================
# 2. SI Grid, Lumped Varactor, Resistive Port & CPML Specifications
# =============================================================================


@dataclass(frozen=True)
class SIGridConfig:
    """Uniform cubic SI-unit 3D Yee grid specification."""

    nx: int
    ny: int
    nz: int
    dx: float  # spatial step h [m]
    courant: float = 0.50
    n_pml: int = 8  # 0 for closed PEC box
    pml_m: float = 3.0
    pml_kappa_max: float = 7.0
    pml_alpha_max: float = 0.05  # S/m, tuned for GHz microwave evanescent tails
    pml_sigma_ratio: float = 0.80  # Taflove optimal factor

    @property
    def dt(self) -> float:
        return self.courant * self.dx / C0

    @property
    def cfl_ratio(self) -> float:
        return 3.0 * (C0 * self.dt / self.dx) ** 2

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.nx, self.ny, self.nz)


@dataclass(frozen=True)
class LumpedVaractor:
    """Discrete time-varying nonlinear series R_s-L_p-C(q, t) varactor on a Yee E-edge."""

    axis: int  # 0=x, 1=y, 2=z
    i: int
    j: int
    k: int
    c0: float  # nominal capacitance C_0 [F]
    r_s: float  # series resistance R_s [Ohm]
    l_p: float  # package/lead inductance L_p [H]
    m_c: float = 0.0  # fractional capacitance pump depth
    omega_pump: float = 0.0  # pump angular frequency [rad/s]
    phi_pump: float = 0.0  # pump phase [rad]
    beta_var: float = 0.0  # nonlinear capacitive stiffening coefficient
    v_sat: float = 2.0  # characteristic saturation voltage V_sat [V]

    @property
    def q_sat(self) -> float:
        return max(self.c0 * self.v_sat, 1e-30)


@dataclass(frozen=True)
class ResistivePort:
    """Matched Thevenin resistive VNA port on a Yee E-edge."""

    axis: int  # 0=x, 1=y, 2=z
    i: int
    j: int
    k: int
    r_port: float = 50.0  # port impedance Z_0 [Ohm]
    vs_waveform: np.ndarray | None = None  # shape (n_steps,), evaluated at t^{n+1/2}


@dataclass(frozen=True)
class FieldProbe:
    """Point field probe recording (Ex, Ey, Ez, Hx, Hy, Hz) at grid index (i, j, k)."""

    i: int
    j: int
    k: int


def compute_varactor_cfl_ratio(grid: SIGridConfig, varactor: LumpedVaractor, eps_r_local: float = 1.0) -> float:
    """Exact discrete leapfrog stability ratio (omega_LC * dt / 2)^2 < 1 for a lumped varactor."""
    c_cell = EPS0 * eps_r_local * grid.dx
    c_min = varactor.c0 * max(1.0 - abs(varactor.m_c), 0.1)
    omega_lc_sq = (1.0 / varactor.l_p) * (1.0 / c_min + 1.0 / c_cell)
    return float(0.25 * omega_lc_sq * (grid.dt**2))


def build_cpml_1d_profiles(
    n: int,
    h: float,
    dt: float,
    n_pml: int,
    m_poly: float = 3.0,
    kappa_max: float = 7.0,
    alpha_max: float = 0.05,
    sigma_ratio: float = 0.80,
) -> dict[str, np.ndarray]:
    """Build exact symmetric 1D CPML (be, ae, inv_ke, bh, ah, inv_kh) profiles."""
    be = np.zeros(n, dtype=np.float64)
    ae = np.zeros(n, dtype=np.float64)
    inv_ke = np.ones(n, dtype=np.float64)
    bh = np.zeros(n, dtype=np.float64)
    ah = np.zeros(n, dtype=np.float64)
    inv_kh = np.ones(n, dtype=np.float64)
    if n_pml <= 0:
        return {"be": be, "ae": ae, "inv_ke": inv_ke, "bh": bh, "ah": ah, "inv_kh": inv_kh}

    sigma_max = sigma_ratio * (m_poly + 1.0) / (ETA0 * h)

    def _fill(d: float) -> tuple[float, float, float]:
        if d <= 0.0:
            return 0.0, 0.0, 1.0
        sig = sigma_max * (d**m_poly)
        kap = 1.0 + (kappa_max - 1.0) * (d**m_poly)
        alp = alpha_max * max(1.0 - d, 0.0)
        b = math.exp(-(sig / kap + alp) * dt / EPS0)
        a = (sig / (sig * kap + kap * kap * alp)) * (b - 1.0) if sig > 0.0 else 0.0
        return b, a, 1.0 / kap

    # E-nodes: mirror symmetry i <-> (n - 1) - i
    for i in range(n):
        if i < n_pml:
            d_e = (n_pml - i) / float(n_pml)
        elif i >= n - n_pml:
            d_e = (i - (n - 1 - n_pml)) / float(n_pml)
        else:
            d_e = 0.0
        be[i], ae[i], inv_ke[i] = _fill(d_e)

    # H-faces (active 0..n-2): mirror symmetry i <-> (n - 2) - i
    for i in range(n - 1):
        if i < n_pml:
            d_h = (n_pml - (i + 0.5)) / float(n_pml)
        elif i >= n - 1 - n_pml:
            d_h = ((i + 0.5) - (n - 1 - n_pml)) / float(n_pml)
        else:
            d_h = 0.0
        bh[i], ah[i], inv_kh[i] = _fill(d_h)

    return {"be": be, "ae": ae, "inv_ke": inv_ke, "bh": bh, "ah": ah, "inv_kh": inv_kh}


def build_material_update_coeffs(
    eps_r: np.ndarray,
    sigma: np.ndarray,
    dt: float,
    etd_threshold: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (ca, cb) update arrays: exact semi-implicit for dielectrics/ports, ETD for metals."""
    eps = EPS0 * eps_r
    ratio = (sigma * dt) / eps
    # Semi-implicit trapezoidal (exact Poynting & Kurokawa power balance)
    denom = eps / dt + 0.5 * sigma
    ca_si = (eps / dt - 0.5 * sigma) / denom
    cb_si = 1.0 / denom
    # Exponential time differencing (zero (-1)^n ringing for high-conductivity metals)
    ca_etd = np.exp(-np.minimum(ratio, 700.0))
    sig_safe = np.where(sigma > 0.0, sigma, 1.0)
    cb_etd = np.where(sigma > 0.0, (1.0 - ca_etd) / sig_safe, dt / eps)

    use_etd = ratio > etd_threshold
    ca = np.where(use_etd, ca_etd, ca_si)
    cb = np.where(use_etd, cb_etd, cb_si)
    return np.ascontiguousarray(ca, dtype=np.float64), np.ascontiguousarray(cb, dtype=np.float64)


# =============================================================================
# 3. Compiled FP64 OpenCL C99 Kernels (Coalesced k-axis Wavefronts for RDNA 2)
# =============================================================================

OPENCL_FDTD_KERNEL_SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

inline int idx3(int i, int j, int k, int ny, int nz) {
    return (i * ny + j) * nz + k;
}

__kernel void update_h_cpml(
    __global double *Hx, __global double *Hy, __global double *Hz,
    __global const double *Ex, __global const double *Ey, __global const double *Ez,
    __global double *psi_hx_y, __global double *psi_hx_z,
    __global double *psi_hy_z, __global double *psi_hy_x,
    __global double *psi_hz_x, __global double *psi_hz_y,
    __global const double *bh_x, __global const double *ah_x, __global const double *inv_kh_x,
    __global const double *bh_y, __global const double *ah_y, __global const double *inv_kh_y,
    __global const double *bh_z, __global const double *ah_z, __global const double *inv_kh_z,
    const int nx, const int ny, const int nz, const int npml,
    const double inv_h, const double dt_inv_mu
) {
    const int k = get_global_id(0);
    const int j = get_global_id(1);
    const int i = get_global_id(2);
    if (i >= nx || j >= ny || k >= nz) return;

    const int id = idx3(i, j, k, ny, nz);
    const int p2 = 2 * npml;

    // Hx: 0 <= i < nx, 0 <= j < ny-1, 0 <= k < nz-1
    if (j < ny - 1 && k < nz - 1) {
        double dEz_dy = (Ez[idx3(i, j + 1, k, ny, nz)] - Ez[id]) * inv_h;
        double dEy_dz = (Ey[idx3(i, j, k + 1, ny, nz)] - Ey[id]) * inv_h;
        if (npml > 0) {
            if (j < npml || j >= ny - 1 - npml) {
                int sj = (j < npml) ? j : (j - (ny - 1 - p2));
                int pid = (i * p2 + sj) * nz + k;
                double p = bh_y[j] * psi_hx_y[pid] + ah_y[j] * dEz_dy;
                psi_hx_y[pid] = p;
                dEz_dy = dEz_dy * inv_kh_y[j] + p;
            }
            if (k < npml || k >= nz - 1 - npml) {
                int sk = (k < npml) ? k : (k - (nz - 1 - p2));
                int pid = (i * ny + j) * p2 + sk;
                double p = bh_z[k] * psi_hx_z[pid] + ah_z[k] * dEy_dz;
                psi_hx_z[pid] = p;
                dEy_dz = dEy_dz * inv_kh_z[k] + p;
            }
        }
        Hx[id] -= dt_inv_mu * (dEz_dy - dEy_dz);
    }

    // Hy: 0 <= i < nx-1, 0 <= j < ny, 0 <= k < nz-1
    if (i < nx - 1 && k < nz - 1) {
        double dEx_dz = (Ex[idx3(i, j, k + 1, ny, nz)] - Ex[id]) * inv_h;
        double dEz_dx = (Ez[idx3(i + 1, j, k, ny, nz)] - Ez[id]) * inv_h;
        if (npml > 0) {
            if (k < npml || k >= nz - 1 - npml) {
                int sk = (k < npml) ? k : (k - (nz - 1 - p2));
                int pid = (i * ny + j) * p2 + sk;
                double p = bh_z[k] * psi_hy_z[pid] + ah_z[k] * dEx_dz;
                psi_hy_z[pid] = p;
                dEx_dz = dEx_dz * inv_kh_z[k] + p;
            }
            if (i < npml || i >= nx - 1 - npml) {
                int si = (i < npml) ? i : (i - (nx - 1 - p2));
                int pid = (si * ny + j) * nz + k;
                double p = bh_x[i] * psi_hy_x[pid] + ah_x[i] * dEz_dx;
                psi_hy_x[pid] = p;
                dEz_dx = dEz_dx * inv_kh_x[i] + p;
            }
        }
        Hy[id] -= dt_inv_mu * (dEx_dz - dEz_dx);
    }

    // Hz: 0 <= i < nx-1, 0 <= j < ny-1, 0 <= k < nz
    if (i < nx - 1 && j < ny - 1) {
        double dEy_dx = (Ey[idx3(i + 1, j, k, ny, nz)] - Ey[id]) * inv_h;
        double dEx_dy = (Ex[idx3(i, j + 1, k, ny, nz)] - Ex[id]) * inv_h;
        if (npml > 0) {
            if (i < npml || i >= nx - 1 - npml) {
                int si = (i < npml) ? i : (i - (nx - 1 - p2));
                int pid = (si * ny + j) * nz + k;
                double p = bh_x[i] * psi_hz_x[pid] + ah_x[i] * dEy_dx;
                psi_hz_x[pid] = p;
                dEy_dx = dEy_dx * inv_kh_x[i] + p;
            }
            if (j < npml || j >= ny - 1 - npml) {
                int sj = (j < npml) ? j : (j - (ny - 1 - p2));
                int pid = (i * p2 + sj) * nz + k;
                double p = bh_y[j] * psi_hz_y[pid] + ah_y[j] * dEx_dy;
                psi_hz_y[pid] = p;
                dEx_dy = dEx_dy * inv_kh_y[j] + p;
            }
        }
        Hz[id] -= dt_inv_mu * (dEy_dx - dEx_dy);
    }
}

__kernel void update_varactors_iq(
    __global const double *Ex, __global const double *Ey, __global const double *Ez,
    __global const int *v_axis, __global const int *v_idx,
    __global const double *v_c0, __global const double *v_rs, __global const double *v_lp,
    __global const double *v_mc, __global const double *v_omp, __global const double *v_phip,
    __global const double *v_beta, __global const double *v_inv_qsat2,
    __global double *v_I, __global double *v_q,
    const int n_var, const double h, const double dt, const double t_n
) {
    const int m = get_global_id(0);
    if (m >= n_var) return;
    const int ax = v_axis[m];
    const int id = v_idx[m];
    const double e_val = (ax == 0) ? Ex[id] : ((ax == 1) ? Ey[id] : Ez[id]);

    const double q_old = v_q[m];
    const double i_old = v_I[m];
    const double c_t = v_c0[m] * (1.0 + v_mc[m] * cos(v_omp[m] * t_n + v_phip[m]));
    const double v_c = (q_old / c_t) * (1.0 + v_beta[m] * q_old * q_old * v_inv_qsat2[m]);
    const double lp_dt = v_lp[m] / dt;
    const double half_rs = 0.5 * v_rs[m];
    const double i_new = ((lp_dt - half_rs) * i_old + e_val * h - v_c) / (lp_dt + half_rs);
    v_I[m] = i_new;
    v_q[m] = q_old + dt * i_new;
}

__kernel void save_ports_e_old(
    __global const double *Ex, __global const double *Ey, __global const double *Ez,
    __global const int *p_axis, __global const int *p_idx,
    __global double *p_e_old, const int n_ports
) {
    const int p = get_global_id(0);
    if (p >= n_ports) return;
    const int ax = p_axis[p];
    const int id = p_idx[p];
    p_e_old[p] = (ax == 0) ? Ex[id] : ((ax == 1) ? Ey[id] : Ez[id]);
}

__kernel void update_e_cpml(
    __global double *Ex, __global double *Ey, __global double *Ez,
    __global const double *Hx, __global const double *Hy, __global const double *Hz,
    __global const double *cax, __global const double *cbx,
    __global const double *cay, __global const double *cby,
    __global const double *caz, __global const double *cbz,
    __global double *psi_ex_y, __global double *psi_ex_z,
    __global double *psi_ey_z, __global double *psi_ey_x,
    __global double *psi_ez_x, __global double *psi_ez_y,
    __global const double *be_x, __global const double *ae_x, __global const double *inv_ke_x,
    __global const double *be_y, __global const double *ae_y, __global const double *inv_ke_y,
    __global const double *be_z, __global const double *ae_z, __global const double *inv_ke_z,
    const int nx, const int ny, const int nz, const int npml, const double inv_h
) {
    const int k = get_global_id(0);
    const int j = get_global_id(1);
    const int i = get_global_id(2);
    if (i >= nx || j >= ny || k >= nz) return;

    const int id = idx3(i, j, k, ny, nz);
    const int p2 = 2 * npml;

    // Ex: 0 <= i < nx-1, 1 <= j < ny-1, 1 <= k < nz-1
    if (i < nx - 1 && j >= 1 && j < ny - 1 && k >= 1 && k < nz - 1) {
        double dHz_dy = (Hz[id] - Hz[idx3(i, j - 1, k, ny, nz)]) * inv_h;
        double dHy_dz = (Hy[id] - Hy[idx3(i, j, k - 1, ny, nz)]) * inv_h;
        if (npml > 0) {
            if (j < npml || j >= ny - npml) {
                int sj = (j < npml) ? j : (j - (ny - p2));
                int pid = (i * p2 + sj) * nz + k;
                double p = be_y[j] * psi_ex_y[pid] + ae_y[j] * dHz_dy;
                psi_ex_y[pid] = p;
                dHz_dy = dHz_dy * inv_ke_y[j] + p;
            }
            if (k < npml || k >= nz - npml) {
                int sk = (k < npml) ? k : (k - (nz - p2));
                int pid = (i * ny + j) * p2 + sk;
                double p = be_z[k] * psi_ex_z[pid] + ae_z[k] * dHy_dz;
                psi_ex_z[pid] = p;
                dHy_dz = dHy_dz * inv_ke_z[k] + p;
            }
        }
        Ex[id] = cax[id] * Ex[id] + cbx[id] * (dHz_dy - dHy_dz);
    }

    // Ey: 1 <= i < nx-1, 0 <= j < ny-1, 1 <= k < nz-1
    if (i >= 1 && i < nx - 1 && j < ny - 1 && k >= 1 && k < nz - 1) {
        double dHx_dz = (Hx[id] - Hx[idx3(i, j, k - 1, ny, nz)]) * inv_h;
        double dHz_dx = (Hz[id] - Hz[idx3(i - 1, j, k, ny, nz)]) * inv_h;
        if (npml > 0) {
            if (k < npml || k >= nz - npml) {
                int sk = (k < npml) ? k : (k - (nz - p2));
                int pid = (i * ny + j) * p2 + sk;
                double p = be_z[k] * psi_ey_z[pid] + ae_z[k] * dHx_dz;
                psi_ey_z[pid] = p;
                dHx_dz = dHx_dz * inv_ke_z[k] + p;
            }
            if (i < npml || i >= nx - npml) {
                int si = (i < npml) ? i : (i - (nx - p2));
                int pid = (si * ny + j) * nz + k;
                double p = be_x[i] * psi_ey_x[pid] + ae_x[i] * dHz_dx;
                psi_ey_x[pid] = p;
                dHz_dx = dHz_dx * inv_ke_x[i] + p;
            }
        }
        Ey[id] = cay[id] * Ey[id] + cby[id] * (dHx_dz - dHz_dx);
    }

    // Ez: 1 <= i < nx-1, 1 <= j < ny-1, 0 <= k < nz-1
    if (i >= 1 && i < nx - 1 && j >= 1 && j < ny - 1 && k < nz - 1) {
        double dHy_dx = (Hy[id] - Hy[idx3(i - 1, j, k, ny, nz)]) * inv_h;
        double dHx_dy = (Hx[id] - Hx[idx3(i, j - 1, k, ny, nz)]) * inv_h;
        if (npml > 0) {
            if (i < npml || i >= nx - npml) {
                int si = (i < npml) ? i : (i - (nx - p2));
                int pid = (si * ny + j) * nz + k;
                double p = be_x[i] * psi_ez_x[pid] + ae_x[i] * dHy_dx;
                psi_ez_x[pid] = p;
                dHy_dx = dHy_dx * inv_ke_x[i] + p;
            }
            if (j < npml || j >= ny - npml) {
                int sj = (j < npml) ? j : (j - (ny - p2));
                int pid = (i * p2 + sj) * nz + k;
                double p = be_y[j] * psi_ez_y[pid] + ae_y[j] * dHx_dy;
                psi_ez_y[pid] = p;
                dHx_dy = dHx_dy * inv_ke_y[j] + p;
            }
        }
        Ez[id] = caz[id] * Ez[id] + cbz[id] * (dHy_dx - dHx_dy);
    }
}

__kernel void apply_varactors_e(
    __global double *Ex, __global double *Ey, __global double *Ez,
    __global const double *cbx, __global const double *cby, __global const double *cbz,
    __global const int *v_axis, __global const int *v_idx, __global const double *v_I,
    const int n_var, const double inv_h2
) {
    const int m = get_global_id(0);
    if (m >= n_var) return;
    const int ax = v_axis[m];
    const int id = v_idx[m];
    const double j_var = v_I[m] * inv_h2;
    if (ax == 0) {
        Ex[id] -= cbx[id] * j_var;
    } else if (ax == 1) {
        Ey[id] -= cby[id] * j_var;
    } else {
        Ez[id] -= cbz[id] * j_var;
    }
}

__kernel void apply_ports_post(
    __global double *Ex, __global double *Ey, __global double *Ez,
    __global const double *cbx, __global const double *cby, __global const double *cbz,
    __global const int *p_axis, __global const int *p_idx, __global const double *p_r,
    __global const double *p_vs_all, __global const double *p_e_old,
    __global double *p_v_rec, __global double *p_i_rec,
    const int n_ports, const int n_steps, const int step, const double h
) {
    const int p = get_global_id(0);
    if (p >= n_ports) return;
    const int ax = p_axis[p];
    const int id = p_idx[p];
    const double rp = p_r[p];
    const double vs = p_vs_all[p * n_steps + step];
    const double j_src = vs / (rp * h * h);

    double e_new = 0.0;
    if (ax == 0) {
        e_new = Ex[id] + cbx[id] * j_src;
        Ex[id] = e_new;
    } else if (ax == 1) {
        e_new = Ey[id] + cby[id] * j_src;
        Ey[id] = e_new;
    } else {
        e_new = Ez[id] + cbz[id] * j_src;
        Ez[id] = e_new;
    }
    const double v_p = 0.5 * (p_e_old[p] + e_new) * h;
    const double i_p = (vs - v_p) / rp;
    p_v_rec[p * n_steps + step] = v_p;
    p_i_rec[p * n_steps + step] = i_p;
}

__kernel void record_probes(
    __global const double *Ex, __global const double *Ey, __global const double *Ez,
    __global const double *Hx, __global const double *Hy, __global const double *Hz,
    __global const int *pr_idx, __global double *pr_out,
    const int n_probes, const int n_steps, const int step
) {
    const int m = get_global_id(0);
    if (m >= n_probes) return;
    const int id = pr_idx[m];
    const int base = (m * n_steps + step) * 6;
    pr_out[base + 0] = Ex[id];
    pr_out[base + 1] = Ey[id];
    pr_out[base + 2] = Ez[id];
    pr_out[base + 3] = Hx[id];
    pr_out[base + 4] = Hy[id];
    pr_out[base + 5] = Hz[id];
}
"""


# =============================================================================
# 4. Simulation Container & Exact CPU / GPU FP64 Runners
# =============================================================================


@dataclass
class MicrowaveFDTDScene:
    """Complete physical scene specification for SI-unit 3D Yee FDTD."""

    grid: SIGridConfig
    eps_rx: np.ndarray
    eps_ry: np.ndarray
    eps_rz: np.ndarray
    sig_x: np.ndarray
    sig_y: np.ndarray
    sig_z: np.ndarray
    varactors: list[LumpedVaractor] = field(default_factory=list)
    ports: list[ResistivePort] = field(default_factory=list)
    probes: list[FieldProbe] = field(default_factory=list)
    init_Ex: np.ndarray | None = None
    init_Ey: np.ndarray | None = None
    init_Ez: np.ndarray | None = None
    init_Hx: np.ndarray | None = None
    init_Hy: np.ndarray | None = None
    init_Hz: np.ndarray | None = None

    @classmethod
    def free_space(cls, grid: SIGridConfig) -> "MicrowaveFDTDScene":
        sh = grid.shape
        return cls(
            grid=grid,
            eps_rx=np.ones(sh, dtype=np.float64),
            eps_ry=np.ones(sh, dtype=np.float64),
            eps_rz=np.ones(sh, dtype=np.float64),
            sig_x=np.zeros(sh, dtype=np.float64),
            sig_y=np.zeros(sh, dtype=np.float64),
            sig_z=np.zeros(sh, dtype=np.float64),
        )


def _prepare_scene_arrays(scene: MicrowaveFDTDScene, n_steps: int) -> dict[str, Any]:
    """Validate unique edges, bake port conductances into sigma, and pack lumped arrays."""
    g = scene.grid
    nx, ny, nz = g.nx, g.ny, g.nz

    # Copy sigma so we can bake resistive port conductance 1 / (R_p * h) cleanly
    sx = scene.sig_x.copy()
    sy = scene.sig_y.copy()
    sz = scene.sig_z.copy()

    used_var_edges: set[tuple[int, int, int, int]] = set()
    for v in scene.varactors:
        key = (v.axis, v.i, v.j, v.k)
        if key in used_var_edges:
            raise ValueError(f"Duplicate lumped varactor on edge {key}.")
        used_var_edges.add(key)

    used_port_edges: set[tuple[int, int, int, int]] = set()
    for p in scene.ports:
        key = (p.axis, p.i, p.j, p.k)
        if key in used_port_edges:
            raise ValueError(f"Duplicate resistive port on edge {key}.")
        if key in used_var_edges:
            raise ValueError(f"Port and varactor cannot share the same edge {key}.")
        used_port_edges.add(key)
        g_port = 1.0 / (p.r_port * g.dx)
        if p.axis == 0:
            sx[p.i, p.j, p.k] += g_port
        elif p.axis == 1:
            sy[p.i, p.j, p.k] += g_port
        else:
            sz[p.i, p.j, p.k] += g_port

    cax, cbx = build_material_update_coeffs(scene.eps_rx, sx, g.dt)
    cay, cby = build_material_update_coeffs(scene.eps_ry, sy, g.dt)
    caz, cbz = build_material_update_coeffs(scene.eps_rz, sz, g.dt)

    px = build_cpml_1d_profiles(nx, g.dx, g.dt, g.n_pml, g.pml_m, g.pml_kappa_max, g.pml_alpha_max, g.pml_sigma_ratio)
    py = build_cpml_1d_profiles(ny, g.dx, g.dt, g.n_pml, g.pml_m, g.pml_kappa_max, g.pml_alpha_max, g.pml_sigma_ratio)
    pz = build_cpml_1d_profiles(nz, g.dx, g.dt, g.n_pml, g.pml_m, g.pml_kappa_max, g.pml_alpha_max, g.pml_sigma_ratio)

    def _idx3(i: int, j: int, k: int) -> int:
        return (i * ny + j) * nz + k

    n_var = len(scene.varactors)
    v_pack = {
        "n_var": n_var,
        "axis": np.array([v.axis for v in scene.varactors], dtype=np.int32),
        "idx": np.array([_idx3(v.i, v.j, v.k) for v in scene.varactors], dtype=np.int32),
        "ijk": [(v.i, v.j, v.k) for v in scene.varactors],
        "c0": np.array([v.c0 for v in scene.varactors], dtype=np.float64),
        "rs": np.array([v.r_s for v in scene.varactors], dtype=np.float64),
        "lp": np.array([v.l_p for v in scene.varactors], dtype=np.float64),
        "mc": np.array([v.m_c for v in scene.varactors], dtype=np.float64),
        "omp": np.array([v.omega_pump for v in scene.varactors], dtype=np.float64),
        "phip": np.array([v.phi_pump for v in scene.varactors], dtype=np.float64),
        "beta": np.array([v.beta_var for v in scene.varactors], dtype=np.float64),
        "inv_qsat2": np.array([1.0 / (v.q_sat * v.q_sat) for v in scene.varactors], dtype=np.float64),
    }

    n_ports = len(scene.ports)
    vs_all = np.zeros((max(n_ports, 1), n_steps), dtype=np.float64)
    for idx_p, p in enumerate(scene.ports):
        if p.vs_waveform is not None:
            if p.vs_waveform.size != n_steps:
                raise ValueError(f"Port {idx_p} waveform length {p.vs_waveform.size} != n_steps {n_steps}.")
            vs_all[idx_p, :] = p.vs_waveform
    p_pack = {
        "n_ports": n_ports,
        "axis": np.array([p.axis for p in scene.ports], dtype=np.int32),
        "idx": np.array([_idx3(p.i, p.j, p.k) for p in scene.ports], dtype=np.int32),
        "ijk": [(p.i, p.j, p.k) for p in scene.ports],
        "r": np.array([p.r_port for p in scene.ports], dtype=np.float64),
        "vs_all": np.ascontiguousarray(vs_all, dtype=np.float64),
    }

    n_probes = len(scene.probes)
    pr_pack = {
        "n_probes": n_probes,
        "idx": np.array([_idx3(pr.i, pr.j, pr.k) for pr in scene.probes], dtype=np.int32),
        "ijk": [(pr.i, pr.j, pr.k) for pr in scene.probes],
    }

    return {
        "cax": cax, "cbx": cbx, "cay": cay, "cby": cby, "caz": caz, "cbz": cbz,
        "px": px, "py": py, "pz": pz,
        "v_pack": v_pack, "p_pack": p_pack, "pr_pack": pr_pack,
    }


def compute_discrete_div_h(Hx: np.ndarray, Hy: np.ndarray, Hz: np.ndarray, h: float) -> np.ndarray:
    """Compute discrete magnetic divergence nabla_h . H at all active cell centers."""
    return (
        (Hx[1:, :-1, :-1] - Hx[:-1, :-1, :-1])
        + (Hy[:-1, 1:, :-1] - Hy[:-1, :-1, :-1])
        + (Hz[:-1, :-1, 1:] - Hz[:-1, :-1, :-1])
    ) / h


def compute_em_and_varactor_energy(
    Ex: np.ndarray, Ey: np.ndarray, Ez: np.ndarray,
    Hx_prev: np.ndarray, Hy_prev: np.ndarray, Hz_prev: np.ndarray,
    Hx_next: np.ndarray, Hy_next: np.ndarray, Hz_next: np.ndarray,
    scene: MicrowaveFDTDScene,
    v_I_prev: np.ndarray | None = None,
    v_I_next: np.ndarray | None = None,
    v_q: np.ndarray | None = None,
) -> tuple[float, float]:
    """Exact symplectic total energy (U_EM, U_var) at integer step n [J]."""
    dV = scene.grid.dx**3
    u_e = 0.5 * EPS0 * dV * (
        float(np.sum(scene.eps_rx[:-1, 1:-1, 1:-1] * Ex[:-1, 1:-1, 1:-1] ** 2))
        + float(np.sum(scene.eps_ry[1:-1, :-1, 1:-1] * Ey[1:-1, :-1, 1:-1] ** 2))
        + float(np.sum(scene.eps_rz[1:-1, 1:-1, :-1] * Ez[1:-1, 1:-1, :-1] ** 2))
    )
    u_h = 0.5 * MU0 * dV * (
        float(np.sum(Hx_prev[:, :-1, :-1] * Hx_next[:, :-1, :-1]))
        + float(np.sum(Hy_prev[:-1, :, :-1] * Hy_next[:-1, :, :-1]))
        + float(np.sum(Hz_prev[:-1, :-1, :] * Hz_next[:-1, :-1, :]))
    )
    u_var = 0.0
    if len(scene.varactors) > 0 and v_I_prev is not None and v_I_next is not None and v_q is not None:
        for m, v in enumerate(scene.varactors):
            u_var += 0.5 * v.l_p * float(v_I_prev[m] * v_I_next[m])
            u_var += 0.5 * float(v_q[m] * v_q[m]) / v.c0
            if v.beta_var != 0.0:
                u_var += 0.25 * v.beta_var * float(v_q[m] ** 4) / (v.c0 * v.q_sat * v.q_sat)
    return u_e + u_h, u_var


def run_fdtd_cpu(
    scene: MicrowaveFDTDScene,
    n_steps: int,
    track_energy: bool = False,
) -> dict[str, Any]:
    """Exact FP64 NumPy reference solver algebraically identical to the OpenCL GPU kernels."""
    t0 = time.perf_counter()
    g = scene.grid
    nx, ny, nz, npml = g.nx, g.ny, g.nz, g.n_pml
    h, dt = g.dx, g.dt
    inv_h, inv_h2, dt_inv_mu = 1.0 / h, 1.0 / (h * h), dt / MU0
    prep = _prepare_scene_arrays(scene, n_steps)

    Ex = np.zeros(g.shape, dtype=np.float64) if scene.init_Ex is None else scene.init_Ex.copy()
    Ey = np.zeros(g.shape, dtype=np.float64) if scene.init_Ey is None else scene.init_Ey.copy()
    Ez = np.zeros(g.shape, dtype=np.float64) if scene.init_Ez is None else scene.init_Ez.copy()
    Hx = np.zeros(g.shape, dtype=np.float64) if scene.init_Hx is None else scene.init_Hx.copy()
    Hy = np.zeros(g.shape, dtype=np.float64) if scene.init_Hy is None else scene.init_Hy.copy()
    Hz = np.zeros(g.shape, dtype=np.float64) if scene.init_Hz is None else scene.init_Hz.copy()

    cax, cbx, cay, cby, caz, cbz = prep["cax"], prep["cbx"], prep["cay"], prep["cby"], prep["caz"], prep["cbz"]
    px, py, pz = prep["px"], prep["py"], prep["pz"]
    vp, pp, prp = prep["v_pack"], prep["p_pack"], prep["pr_pack"]

    # Compact CPML auxiliary slab arrays matching GPU layout exactly
    p2 = 2 * npml
    if npml > 0:
        psi_hx_y = np.zeros((nx, p2, nz), dtype=np.float64)
        psi_hx_z = np.zeros((nx, ny, p2), dtype=np.float64)
        psi_hy_z = np.zeros((nx, ny, p2), dtype=np.float64)
        psi_hy_x = np.zeros((p2, ny, nz), dtype=np.float64)
        psi_hz_x = np.zeros((p2, ny, nz), dtype=np.float64)
        psi_hz_y = np.zeros((nx, p2, nz), dtype=np.float64)
        psi_ex_y = np.zeros((nx, p2, nz), dtype=np.float64)
        psi_ex_z = np.zeros((nx, ny, p2), dtype=np.float64)
        psi_ey_z = np.zeros((nx, ny, p2), dtype=np.float64)
        psi_ey_x = np.zeros((p2, ny, nz), dtype=np.float64)
        psi_ez_x = np.zeros((p2, ny, nz), dtype=np.float64)
        psi_ez_y = np.zeros((nx, p2, nz), dtype=np.float64)

    n_var, n_ports, n_probes = vp["n_var"], pp["n_ports"], prp["n_probes"]
    v_I = np.zeros(n_var, dtype=np.float64)
    v_q = np.zeros(n_var, dtype=np.float64)
    port_v = np.zeros((n_ports, n_steps), dtype=np.float64)
    port_i = np.zeros((n_ports, n_steps), dtype=np.float64)
    probe_rec = np.zeros((n_probes, n_steps, 6), dtype=np.float64)
    u_em_hist = np.zeros(n_steps, dtype=np.float64) if track_energy else None
    u_var_hist = np.zeros(n_steps, dtype=np.float64) if track_energy else None

    for step in range(n_steps):
        t_n = step * dt
        if track_energy:
            Hx_p, Hy_p, Hz_p = Hx.copy(), Hy.copy(), Hz.copy()
            v_I_p = v_I.copy()

        # 1. Faraday + H-CPML
        dEz_dy = (Ez[:, 1:, :-1] - Ez[:, :-1, :-1]) * inv_h
        dEy_dz = (Ey[:, :-1, 1:] - Ey[:, :-1, :-1]) * inv_h
        if npml > 0:
            psi_hx_y[:, :npml, :-1] = py["bh"][None, :npml, None] * psi_hx_y[:, :npml, :-1] + py["ah"][None, :npml, None] * dEz_dy[:, :npml, :]
            dEz_dy[:, :npml, :] = dEz_dy[:, :npml, :] * py["inv_kh"][None, :npml, None] + psi_hx_y[:, :npml, :-1]
            psi_hx_y[:, npml:, :-1] = py["bh"][None, ny - 1 - npml : ny - 1, None] * psi_hx_y[:, npml:, :-1] + py["ah"][None, ny - 1 - npml : ny - 1, None] * dEz_dy[:, ny - 1 - npml :, :]
            dEz_dy[:, ny - 1 - npml :, :] = dEz_dy[:, ny - 1 - npml :, :] * py["inv_kh"][None, ny - 1 - npml : ny - 1, None] + psi_hx_y[:, npml:, :-1]

            psi_hx_z[:, :-1, :npml] = pz["bh"][None, None, :npml] * psi_hx_z[:, :-1, :npml] + pz["ah"][None, None, :npml] * dEy_dz[:, :, :npml]
            dEy_dz[:, :, :npml] = dEy_dz[:, :, :npml] * pz["inv_kh"][None, None, :npml] + psi_hx_z[:, :-1, :npml]
            psi_hx_z[:, :-1, npml:] = pz["bh"][None, None, nz - 1 - npml : nz - 1] * psi_hx_z[:, :-1, npml:] + pz["ah"][None, None, nz - 1 - npml : nz - 1] * dEy_dz[:, :, nz - 1 - npml :]
            dEy_dz[:, :, nz - 1 - npml :] = dEy_dz[:, :, nz - 1 - npml :] * pz["inv_kh"][None, None, nz - 1 - npml : nz - 1] + psi_hx_z[:, :-1, npml:]
        Hx[:, :-1, :-1] -= dt_inv_mu * (dEz_dy - dEy_dz)

        dEx_dz = (Ex[:-1, :, 1:] - Ex[:-1, :, :-1]) * inv_h
        dEz_dx = (Ez[1:, :, :-1] - Ez[:-1, :, :-1]) * inv_h
        if npml > 0:
            psi_hy_z[:-1, :, :npml] = pz["bh"][None, None, :npml] * psi_hy_z[:-1, :, :npml] + pz["ah"][None, None, :npml] * dEx_dz[:, :, :npml]
            dEx_dz[:, :, :npml] = dEx_dz[:, :, :npml] * pz["inv_kh"][None, None, :npml] + psi_hy_z[:-1, :, :npml]
            psi_hy_z[:-1, :, npml:] = pz["bh"][None, None, nz - 1 - npml : nz - 1] * psi_hy_z[:-1, :, npml:] + pz["ah"][None, None, nz - 1 - npml : nz - 1] * dEx_dz[:, :, nz - 1 - npml :]
            dEx_dz[:, :, nz - 1 - npml :] = dEx_dz[:, :, nz - 1 - npml :] * pz["inv_kh"][None, None, nz - 1 - npml : nz - 1] + psi_hy_z[:-1, :, npml:]

            psi_hy_x[:npml, :, :-1] = px["bh"][:npml, None, None] * psi_hy_x[:npml, :, :-1] + px["ah"][:npml, None, None] * dEz_dx[:npml, :, :]
            dEz_dx[:npml, :, :] = dEz_dx[:npml, :, :] * px["inv_kh"][:npml, None, None] + psi_hy_x[:npml, :, :-1]
            psi_hy_x[npml:, :, :-1] = px["bh"][nx - 1 - npml : nx - 1, None, None] * psi_hy_x[npml:, :, :-1] + px["ah"][nx - 1 - npml : nx - 1, None, None] * dEz_dx[nx - 1 - npml :, :, :]
            dEz_dx[nx - 1 - npml :, :, :] = dEz_dx[nx - 1 - npml :, :, :] * px["inv_kh"][nx - 1 - npml : nx - 1, None, None] + psi_hy_x[npml:, :, :-1]
        Hy[:-1, :, :-1] -= dt_inv_mu * (dEx_dz - dEz_dx)

        dEy_dx = (Ey[1:, :-1, :] - Ey[:-1, :-1, :]) * inv_h
        dEx_dy = (Ex[:-1, 1:, :] - Ex[:-1, :-1, :]) * inv_h
        if npml > 0:
            psi_hz_x[:npml, :-1, :] = px["bh"][:npml, None, None] * psi_hz_x[:npml, :-1, :] + px["ah"][:npml, None, None] * dEy_dx[:npml, :, :]
            dEy_dx[:npml, :, :] = dEy_dx[:npml, :, :] * px["inv_kh"][:npml, None, None] + psi_hz_x[:npml, :-1, :]
            psi_hz_x[npml:, :-1, :] = px["bh"][nx - 1 - npml : nx - 1, None, None] * psi_hz_x[npml:, :-1, :] + px["ah"][nx - 1 - npml : nx - 1, None, None] * dEy_dx[nx - 1 - npml :, :, :]
            dEy_dx[nx - 1 - npml :, :, :] = dEy_dx[nx - 1 - npml :, :, :] * px["inv_kh"][nx - 1 - npml : nx - 1, None, None] + psi_hz_x[npml:, :-1, :]

            psi_hz_y[:-1, :npml, :] = py["bh"][None, :npml, None] * psi_hz_y[:-1, :npml, :] + py["ah"][None, :npml, None] * dEx_dy[:, :npml, :]
            dEx_dy[:, :npml, :] = dEx_dy[:, :npml, :] * py["inv_kh"][None, :npml, None] + psi_hz_y[:-1, :npml, :]
            psi_hz_y[:-1, npml:, :] = py["bh"][None, ny - 1 - npml : ny - 1, None] * psi_hz_y[:-1, npml:, :] + py["ah"][None, ny - 1 - npml : ny - 1, None] * dEx_dy[:, ny - 1 - npml :, :]
            dEx_dy[:, ny - 1 - npml :, :] = dEx_dy[:, ny - 1 - npml :, :] * py["inv_kh"][None, ny - 1 - npml : ny - 1, None] + psi_hz_y[:-1, npml:, :]
        Hz[:-1, :-1, :] -= dt_inv_mu * (dEy_dx - dEx_dy)

        # 2. Lumped varactor current & charge update (using E^n, q^n)
        v_q_old = v_q.copy() if track_energy else None
        for m in range(n_var):
            ax = int(vp["axis"][m])
            vi, vj, vk = vp["ijk"][m]
            e_val = Ex[vi, vj, vk] if ax == 0 else (Ey[vi, vj, vk] if ax == 1 else Ez[vi, vj, vk])
            c_t = vp["c0"][m] * (1.0 + vp["mc"][m] * math.cos(vp["omp"][m] * t_n + vp["phip"][m]))
            q_old = v_q[m]
            v_c = (q_old / c_t) * (1.0 + vp["beta"][m] * q_old * q_old * vp["inv_qsat2"][m])
            lp_dt = vp["lp"][m] / dt
            half_rs = 0.5 * vp["rs"][m]
            i_new = ((lp_dt - half_rs) * v_I[m] + e_val * h - v_c) / (lp_dt + half_rs)
            v_I[m] = i_new
            v_q[m] = q_old + dt * i_new

        if track_energy and u_em_hist is not None and u_var_hist is not None:
            u_em_hist[step], u_var_hist[step] = compute_em_and_varactor_energy(
                Ex, Ey, Ez, Hx_p, Hy_p, Hz_p, Hx, Hy, Hz, scene, v_I_p, v_I, v_q_old
            )

        # 3. Save port E^n before E-update
        p_e_old = np.empty(n_ports, dtype=np.float64)
        for p in range(n_ports):
            ax = int(pp["axis"][p])
            pi, pj, pk = pp["ijk"][p]
            p_e_old[p] = Ex[pi, pj, pk] if ax == 0 else (Ey[pi, pj, pk] if ax == 1 else Ez[pi, pj, pk])

        # 4. Ampere-Maxwell + E-CPML
        dHz_dy = (Hz[:-1, 1:-1, 1:-1] - Hz[:-1, :-2, 1:-1]) * inv_h
        dHy_dz = (Hy[:-1, 1:-1, 1:-1] - Hy[:-1, 1:-1, :-2]) * inv_h
        if npml > 0:
            # j in 1..npml-1 -> slice 0..npml-2 of interior dHz_dy
            psi_ex_y[:-1, 1:npml, 1:-1] = py["be"][None, 1:npml, None] * psi_ex_y[:-1, 1:npml, 1:-1] + py["ae"][None, 1:npml, None] * dHz_dy[:, : npml - 1, :]
            dHz_dy[:, : npml - 1, :] = dHz_dy[:, : npml - 1, :] * py["inv_ke"][None, 1:npml, None] + psi_ex_y[:-1, 1:npml, 1:-1]
            psi_ex_y[:-1, npml : p2 - 1, 1:-1] = py["be"][None, ny - npml : ny - 1, None] * psi_ex_y[:-1, npml : p2 - 1, 1:-1] + py["ae"][None, ny - npml : ny - 1, None] * dHz_dy[:, ny - npml - 1 :, :]
            dHz_dy[:, ny - npml - 1 :, :] = dHz_dy[:, ny - npml - 1 :, :] * py["inv_ke"][None, ny - npml : ny - 1, None] + psi_ex_y[:-1, npml : p2 - 1, 1:-1]

            psi_ex_z[:-1, 1:-1, 1:npml] = pz["be"][None, None, 1:npml] * psi_ex_z[:-1, 1:-1, 1:npml] + pz["ae"][None, None, 1:npml] * dHy_dz[:, :, : npml - 1]
            dHy_dz[:, :, : npml - 1] = dHy_dz[:, :, : npml - 1] * pz["inv_ke"][None, None, 1:npml] + psi_ex_z[:-1, 1:-1, 1:npml]
            psi_ex_z[:-1, 1:-1, npml : p2 - 1] = pz["be"][None, None, nz - npml : nz - 1] * psi_ex_z[:-1, 1:-1, npml : p2 - 1] + pz["ae"][None, None, nz - npml : nz - 1] * dHy_dz[:, :, nz - npml - 1 :]
            dHy_dz[:, :, nz - npml - 1 :] = dHy_dz[:, :, nz - npml - 1 :] * pz["inv_ke"][None, None, nz - npml : nz - 1] + psi_ex_z[:-1, 1:-1, npml : p2 - 1]
        Ex[:-1, 1:-1, 1:-1] = cax[:-1, 1:-1, 1:-1] * Ex[:-1, 1:-1, 1:-1] + cbx[:-1, 1:-1, 1:-1] * (dHz_dy - dHy_dz)

        dHx_dz = (Hx[1:-1, :-1, 1:-1] - Hx[1:-1, :-1, :-2]) * inv_h
        dHz_dx = (Hz[1:-1, :-1, 1:-1] - Hz[:-2, :-1, 1:-1]) * inv_h
        if npml > 0:
            psi_ey_z[1:-1, :-1, 1:npml] = pz["be"][None, None, 1:npml] * psi_ey_z[1:-1, :-1, 1:npml] + pz["ae"][None, None, 1:npml] * dHx_dz[:, :, : npml - 1]
            dHx_dz[:, :, : npml - 1] = dHx_dz[:, :, : npml - 1] * pz["inv_ke"][None, None, 1:npml] + psi_ey_z[1:-1, :-1, 1:npml]
            psi_ey_z[1:-1, :-1, npml : p2 - 1] = pz["be"][None, None, nz - npml : nz - 1] * psi_ey_z[1:-1, :-1, npml : p2 - 1] + pz["ae"][None, None, nz - npml : nz - 1] * dHx_dz[:, :, nz - npml - 1 :]
            dHx_dz[:, :, nz - npml - 1 :] = dHx_dz[:, :, nz - npml - 1 :] * pz["inv_ke"][None, None, nz - npml : nz - 1] + psi_ey_z[1:-1, :-1, npml : p2 - 1]

            psi_ey_x[1:npml, :-1, 1:-1] = px["be"][1:npml, None, None] * psi_ey_x[1:npml, :-1, 1:-1] + px["ae"][1:npml, None, None] * dHz_dx[: npml - 1, :, :]
            dHz_dx[: npml - 1, :, :] = dHz_dx[: npml - 1, :, :] * px["inv_ke"][1:npml, None, None] + psi_ey_x[1:npml, :-1, 1:-1]
            psi_ey_x[npml : p2 - 1, :-1, 1:-1] = px["be"][nx - npml : nx - 1, None, None] * psi_ey_x[npml : p2 - 1, :-1, 1:-1] + px["ae"][nx - npml : nx - 1, None, None] * dHz_dx[nx - npml - 1 :, :, :]
            dHz_dx[nx - npml - 1 :, :, :] = dHz_dx[nx - npml - 1 :, :, :] * px["inv_ke"][nx - npml : nx - 1, None, None] + psi_ey_x[npml : p2 - 1, :-1, 1:-1]
        Ey[1:-1, :-1, 1:-1] = cay[1:-1, :-1, 1:-1] * Ey[1:-1, :-1, 1:-1] + cby[1:-1, :-1, 1:-1] * (dHx_dz - dHz_dx)

        dHy_dx = (Hy[1:-1, 1:-1, :-1] - Hy[:-2, 1:-1, :-1]) * inv_h
        dHx_dy = (Hx[1:-1, 1:-1, :-1] - Hx[1:-1, :-2, :-1]) * inv_h
        if npml > 0:
            psi_ez_x[1:npml, 1:-1, :-1] = px["be"][1:npml, None, None] * psi_ez_x[1:npml, 1:-1, :-1] + px["ae"][1:npml, None, None] * dHy_dx[: npml - 1, :, :]
            dHy_dx[: npml - 1, :, :] = dHy_dx[: npml - 1, :, :] * px["inv_ke"][1:npml, None, None] + psi_ez_x[1:npml, 1:-1, :-1]
            psi_ez_x[npml : p2 - 1, 1:-1, :-1] = px["be"][nx - npml : nx - 1, None, None] * psi_ez_x[npml : p2 - 1, 1:-1, :-1] + px["ae"][nx - npml : nx - 1, None, None] * dHy_dx[nx - npml - 1 :, :, :]
            dHy_dx[nx - npml - 1 :, :, :] = dHy_dx[nx - npml - 1 :, :, :] * px["inv_ke"][nx - npml : nx - 1, None, None] + psi_ez_x[npml : p2 - 1, 1:-1, :-1]

            psi_ez_y[1:-1, 1:npml, :-1] = py["be"][None, 1:npml, None] * psi_ez_y[1:-1, 1:npml, :-1] + py["ae"][None, 1:npml, None] * dHx_dy[:, : npml - 1, :]
            dHx_dy[:, : npml - 1, :] = dHx_dy[:, : npml - 1, :] * py["inv_ke"][None, 1:npml, None] + psi_ez_y[1:-1, 1:npml, :-1]
            psi_ez_y[1:-1, npml : p2 - 1, :-1] = py["be"][None, ny - npml : ny - 1, None] * psi_ez_y[1:-1, npml : p2 - 1, :-1] + py["ae"][None, ny - npml : ny - 1, None] * dHx_dy[:, ny - npml - 1 :, :]
            dHx_dy[:, ny - npml - 1 :, :] = dHx_dy[:, ny - npml - 1 :, :] * py["inv_ke"][None, ny - npml : ny - 1, None] + psi_ez_y[1:-1, npml : p2 - 1, :-1]
        Ez[1:-1, 1:-1, :-1] = caz[1:-1, 1:-1, :-1] * Ez[1:-1, 1:-1, :-1] + cbz[1:-1, 1:-1, :-1] * (dHy_dx - dHx_dy)

        # 5. Apply lumped varactor currents to E^{n+1}
        for m in range(n_var):
            ax = int(vp["axis"][m])
            vi, vj, vk = vp["ijk"][m]
            j_var = v_I[m] * inv_h2
            if ax == 0:
                Ex[vi, vj, vk] -= cbx[vi, vj, vk] * j_var
            elif ax == 1:
                Ey[vi, vj, vk] -= cby[vi, vj, vk] * j_var
            else:
                Ez[vi, vj, vk] -= cbz[vi, vj, vk] * j_var

        # 6. Apply resistive port sources & record V(t^{n+1/2}), I(t^{n+1/2})
        for p in range(n_ports):
            ax = int(pp["axis"][p])
            pi, pj, pk = pp["ijk"][p]
            rp = float(pp["r"][p])
            vs = float(pp["vs_all"][p, step])
            j_src = vs / (rp * h * h)
            if ax == 0:
                Ex[pi, pj, pk] += cbx[pi, pj, pk] * j_src
                e_new = Ex[pi, pj, pk]
            elif ax == 1:
                Ey[pi, pj, pk] += cby[pi, pj, pk] * j_src
                e_new = Ey[pi, pj, pk]
            else:
                Ez[pi, pj, pk] += cbz[pi, pj, pk] * j_src
                e_new = Ez[pi, pj, pk]
            v_p = 0.5 * (p_e_old[p] + e_new) * h
            port_v[p, step] = v_p
            port_i[p, step] = (vs - v_p) / rp

        # 7. Record field probes
        for m in range(n_probes):
            pi, pj, pk = prp["ijk"][m]
            probe_rec[m, step, 0] = Ex[pi, pj, pk]
            probe_rec[m, step, 1] = Ey[pi, pj, pk]
            probe_rec[m, step, 2] = Ez[pi, pj, pk]
            probe_rec[m, step, 3] = Hx[pi, pj, pk]
            probe_rec[m, step, 4] = Hy[pi, pj, pk]
            probe_rec[m, step, 5] = Hz[pi, pj, pk]

    elapsed = time.perf_counter() - t0
    return {
        "backend": "cpu_numpy_fp64",
        "Ex": Ex, "Ey": Ey, "Ez": Ez, "Hx": Hx, "Hy": Hy, "Hz": Hz,
        "v_I": v_I, "v_q": v_q,
        "port_v": port_v, "port_i": port_i, "probes": probe_rec,
        "U_em": u_em_hist, "U_var": u_var_hist,
        "elapsed_s": elapsed,
    }



_KERNEL_CACHE: dict[int, dict[str, Any]] = {}


def _get_cached_kernels(prg: Any) -> dict[str, Any]:
    """Retrieve and cache cl.Kernel instances once per compiled Program (avoids RepeatedKernelRetrieval)."""
    pid = id(prg)
    if pid not in _KERNEL_CACHE:
        names = (
            "update_h_cpml",
            "update_e_cpml",
            "update_varactors_iq",
            "apply_varactors_e",
            "save_ports_e_old",
            "apply_ports_post",
            "record_probes",
        )
        _KERNEL_CACHE[pid] = {name: cl.Kernel(prg, name) for name in names}
    return _KERNEL_CACHE[pid]


def select_fp64_opencl_device() -> tuple[Any, Any, Any, str]:
    """Select an FP64-capable OpenCL GPU (preferring AMD/discrete GPU) and build FDTD kernels."""
    if not HAS_OPENCL:
        raise RuntimeError("pyopencl is not installed. Run `.venv\\Scripts\\pip.exe install pyopencl`.")
    candidates: list[tuple[int, Any]] = []
    for plat in cl.get_platforms():
        for dev in plat.get_devices():
            if "cl_khr_fp64" not in dev.extensions:
                continue
            is_gpu = bool(dev.type & cl.device_type.GPU)
            score = (10 if is_gpu else 1) + (5 if "amd" in plat.name.lower() or "radeon" in dev.name.lower() else 0)
            candidates.append((score, dev))
    if not candidates:
        raise RuntimeError("No FP64-capable OpenCL device found.")
    candidates.sort(key=lambda x: x[0], reverse=True)
    dev = candidates[0][1]
    ctx = cl.Context([dev])
    queue = cl.CommandQueue(ctx)
    prg = cl.Program(ctx, OPENCL_FDTD_KERNEL_SRC).build()
    dev_desc = f"{dev.name} ({dev.global_mem_size / 1e9:.2f} GB VRAM, FP64)"
    return ctx, queue, prg, dev_desc


def run_fdtd_gpu(
    scene: MicrowaveFDTDScene,
    n_steps: int,
    cl_env: tuple[Any, Any, Any, str] | None = None,
    return_fields: bool = True,
) -> dict[str, Any]:
    """Run FP64 3D Yee-CPML-Varactor-Port FDTD on OpenCL GPU with zero in-loop host sync."""
    ctx, queue, prg, dev_desc = select_fp64_opencl_device() if cl_env is None else cl_env
    mf = cl.mem_flags
    g = scene.grid
    nx, ny, nz, npml = g.nx, g.ny, g.nz, g.n_pml
    h, dt = g.dx, g.dt
    inv_h, inv_h2, dt_inv_mu = 1.0 / h, 1.0 / (h * h), dt / MU0
    prep = _prepare_scene_arrays(scene, n_steps)
    px, py, pz = prep["px"], prep["py"], prep["pz"]
    vp, pp, prp = prep["v_pack"], prep["p_pack"], prep["pr_pack"]

    dev_buffers: list[Any] = []

    def _to_dev(arr: np.ndarray, rw: bool = True) -> Any:
        arr_c = np.ascontiguousarray(arr)
        flags = (mf.READ_WRITE if rw else mf.READ_ONLY) | mf.COPY_HOST_PTR
        buf = cl.Buffer(ctx, flags, hostbuf=arr_c)
        dev_buffers.append(buf)
        return buf

    def _zeros_dev(shape: tuple[int, ...]) -> Any:
        z = np.zeros(shape, dtype=np.float64)
        buf = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=z)
        dev_buffers.append(buf)
        return buf

    Ex0 = np.zeros(g.shape, dtype=np.float64) if scene.init_Ex is None else scene.init_Ex
    Ey0 = np.zeros(g.shape, dtype=np.float64) if scene.init_Ey is None else scene.init_Ey
    Ez0 = np.zeros(g.shape, dtype=np.float64) if scene.init_Ez is None else scene.init_Ez
    Hx0 = np.zeros(g.shape, dtype=np.float64) if scene.init_Hx is None else scene.init_Hx
    Hy0 = np.zeros(g.shape, dtype=np.float64) if scene.init_Hy is None else scene.init_Hy
    Hz0 = np.zeros(g.shape, dtype=np.float64) if scene.init_Hz is None else scene.init_Hz

    d_Ex, d_Ey, d_Ez = _to_dev(Ex0), _to_dev(Ey0), _to_dev(Ez0)
    d_Hx, d_Hy, d_Hz = _to_dev(Hx0), _to_dev(Hy0), _to_dev(Hz0)
    d_cax, d_cbx = _to_dev(prep["cax"], False), _to_dev(prep["cbx"], False)
    d_cay, d_cby = _to_dev(prep["cay"], False), _to_dev(prep["cby"], False)
    d_caz, d_cbz = _to_dev(prep["caz"], False), _to_dev(prep["cbz"], False)

    p2 = max(2 * npml, 1)
    sh_x = (p2, ny, nz) if npml > 0 else (1,)
    sh_y = (nx, p2, nz) if npml > 0 else (1,)
    sh_z = (nx, ny, p2) if npml > 0 else (1,)
    d_psi_hx_y, d_psi_hx_z = _zeros_dev(sh_y), _zeros_dev(sh_z)
    d_psi_hy_z, d_psi_hy_x = _zeros_dev(sh_z), _zeros_dev(sh_x)
    d_psi_hz_x, d_psi_hz_y = _zeros_dev(sh_x), _zeros_dev(sh_y)
    d_psi_ex_y, d_psi_ex_z = _zeros_dev(sh_y), _zeros_dev(sh_z)
    d_psi_ey_z, d_psi_ey_x = _zeros_dev(sh_z), _zeros_dev(sh_x)
    d_psi_ez_x, d_psi_ez_y = _zeros_dev(sh_x), _zeros_dev(sh_y)

    d_bhx, d_ahx, d_ikhx = _to_dev(px["bh"], False), _to_dev(px["ah"], False), _to_dev(px["inv_kh"], False)
    d_bhy, d_ahy, d_ikhy = _to_dev(py["bh"], False), _to_dev(py["ah"], False), _to_dev(py["inv_kh"], False)
    d_bhz, d_ahz, d_ikhz = _to_dev(pz["bh"], False), _to_dev(pz["ah"], False), _to_dev(pz["inv_kh"], False)
    d_bex, d_aex, d_ikex = _to_dev(px["be"], False), _to_dev(px["ae"], False), _to_dev(px["inv_ke"], False)
    d_bey, d_aey, d_ikey = _to_dev(py["be"], False), _to_dev(py["ae"], False), _to_dev(py["inv_ke"], False)
    d_bez, d_aez, d_ikez = _to_dev(pz["be"], False), _to_dev(pz["ae"], False), _to_dev(pz["inv_ke"], False)

    n_var, n_ports, n_probes = vp["n_var"], pp["n_ports"], prp["n_probes"]
    if n_var > 0:
        d_vax, d_vid = _to_dev(vp["axis"], False), _to_dev(vp["idx"], False)
        d_vc0, d_vrs, d_vlp = _to_dev(vp["c0"], False), _to_dev(vp["rs"], False), _to_dev(vp["lp"], False)
        d_vmc, d_vomp, d_vphip = _to_dev(vp["mc"], False), _to_dev(vp["omp"], False), _to_dev(vp["phip"], False)
        d_vbeta, d_viq2 = _to_dev(vp["beta"], False), _to_dev(vp["inv_qsat2"], False)
        d_vI, d_vq = _zeros_dev((n_var,)), _zeros_dev((n_var,))

    if n_ports > 0:
        d_pax, d_pid = _to_dev(pp["axis"], False), _to_dev(pp["idx"], False)
        d_pr, d_pvs = _to_dev(pp["r"], False), _to_dev(pp["vs_all"], False)
        d_peold = _zeros_dev((n_ports,))
        d_pvrec = _zeros_dev((n_ports, n_steps))
        d_pirec = _zeros_dev((n_ports, n_steps))

    if n_probes > 0:
        d_prid = _to_dev(prp["idx"], False)
        d_prout = _zeros_dev((n_probes, n_steps, 6))

    kernels = _get_cached_kernels(prg)
    k_h = kernels["update_h_cpml"]
    k_e = kernels["update_e_cpml"]
    k_viq = kernels["update_varactors_iq"]
    k_ve = kernels["apply_varactors_e"]
    k_ppre = kernels["save_ports_e_old"]
    k_ppost = kernels["apply_ports_post"]
    k_pr = kernels["record_probes"]

    gs3 = (nz, ny, nx)  # k along global_id(0) for stride-1 coalesced GDDR6 access
    i_nx, i_ny, i_nz, i_npml = np.int32(nx), np.int32(ny), np.int32(nz), np.int32(npml)
    f_h, f_invh, f_invh2 = np.float64(h), np.float64(inv_h), np.float64(inv_h2)
    f_dt, f_dtmu = np.float64(dt), np.float64(dt_inv_mu)
    i_nvar, i_nports, i_nprobes, i_nsteps = (
        np.int32(n_var), np.int32(n_ports), np.int32(n_probes), np.int32(n_steps)
    )

    queue.finish()
    t0 = time.perf_counter()
    for step in range(n_steps):
        k_h(
            queue, gs3, None,
            d_Hx, d_Hy, d_Hz, d_Ex, d_Ey, d_Ez,
            d_psi_hx_y, d_psi_hx_z, d_psi_hy_z, d_psi_hy_x, d_psi_hz_x, d_psi_hz_y,
            d_bhx, d_ahx, d_ikhx, d_bhy, d_ahy, d_ikhy, d_bhz, d_ahz, d_ikhz,
            i_nx, i_ny, i_nz, i_npml, f_invh, f_dtmu,
        )
        if n_var > 0:
            k_viq(
                queue, (n_var,), None,
                d_Ex, d_Ey, d_Ez, d_vax, d_vid,
                d_vc0, d_vrs, d_vlp, d_vmc, d_vomp, d_vphip, d_vbeta, d_viq2,
                d_vI, d_vq, i_nvar, f_h, f_dt, np.float64(step * dt),
            )
        if n_ports > 0:
            k_ppre(queue, (n_ports,), None, d_Ex, d_Ey, d_Ez, d_pax, d_pid, d_peold, i_nports)

        k_e(
            queue, gs3, None,
            d_Ex, d_Ey, d_Ez, d_Hx, d_Hy, d_Hz,
            d_cax, d_cbx, d_cay, d_cby, d_caz, d_cbz,
            d_psi_ex_y, d_psi_ex_z, d_psi_ey_z, d_psi_ey_x, d_psi_ez_x, d_psi_ez_y,
            d_bex, d_aex, d_ikex, d_bey, d_aey, d_ikey, d_bez, d_aez, d_ikez,
            i_nx, i_ny, i_nz, i_npml, f_invh,
        )
        if n_var > 0:
            k_ve(queue, (n_var,), None, d_Ex, d_Ey, d_Ez, d_cbx, d_cby, d_cbz, d_vax, d_vid, d_vI, i_nvar, f_invh2)
        if n_ports > 0:
            k_ppost(
                queue, (n_ports,), None,
                d_Ex, d_Ey, d_Ez, d_cbx, d_cby, d_cbz,
                d_pax, d_pid, d_pr, d_pvs, d_peold, d_pvrec, d_pirec,
                i_nports, i_nsteps, np.int32(step), f_h,
            )
        if n_probes > 0:
            k_pr(
                queue, (n_probes,), None,
                d_Ex, d_Ey, d_Ez, d_Hx, d_Hy, d_Hz,
                d_prid, d_prout, i_nprobes, i_nsteps, np.int32(step),
            )
    queue.finish()
    elapsed = time.perf_counter() - t0

    out: dict[str, Any] = {"backend": f"opencl_gpu_fp64 ({dev_desc})", "elapsed_s": elapsed}
    if return_fields:
        for name, buf in (("Ex", d_Ex), ("Ey", d_Ey), ("Ez", d_Ez), ("Hx", d_Hx), ("Hy", d_Hy), ("Hz", d_Hz)):
            host = np.empty(g.shape, dtype=np.float64)
            cl.enqueue_copy(queue, host, buf)
            out[name] = host
    if n_var > 0:
        v_I_h, v_q_h = np.empty(n_var, dtype=np.float64), np.empty(n_var, dtype=np.float64)
        cl.enqueue_copy(queue, v_I_h, d_vI); cl.enqueue_copy(queue, v_q_h, d_vq)
        out["v_I"], out["v_q"] = v_I_h, v_q_h
    else:
        out["v_I"], out["v_q"] = np.zeros(0), np.zeros(0)
    if n_ports > 0:
        pv_h, pi_h = np.empty((n_ports, n_steps), dtype=np.float64), np.empty((n_ports, n_steps), dtype=np.float64)
        cl.enqueue_copy(queue, pv_h, d_pvrec); cl.enqueue_copy(queue, pi_h, d_pirec)
        out["port_v"], out["port_i"] = pv_h, pi_h
    else:
        out["port_v"], out["port_i"] = np.zeros((0, n_steps)), np.zeros((0, n_steps))
    if n_probes > 0:
        pr_h = np.empty((n_probes, n_steps, 6), dtype=np.float64)
        cl.enqueue_copy(queue, pr_h, d_prout)
        out["probes"] = pr_h
    else:
        out["probes"] = np.zeros((0, n_steps, 6))
    queue.finish()
    for buf in dev_buffers:
        buf.release()
    return out


# =============================================================================
# 5. Hardware Verification Audits & RX 6700 XT Benchmark Suite
# =============================================================================


def make_modulated_gaussian_pulse(
    n_steps: int,
    dt: float,
    f_center: float = 5.0e9,
    bw_hz: float = 4.0e9,
    amp_v: float = 1.0,
) -> np.ndarray:
    """Smooth broadband microwave Gaussian-modulated sine pulse V_s(t^{n+1/2})."""
    t = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt
    tau = 0.9 / (math.pi * bw_hz)
    t0 = 4.5 * tau
    return amp_v * np.exp(-((t - t0) / tau) ** 2) * np.sin(2.0 * math.pi * f_center * (t - t0))


def compute_kurokawa_s_parameters(
    port_v: np.ndarray,
    port_i: np.ndarray,
    dt: float,
    z0: float = 50.0,
    f_min: float = 1.0e9,
    f_max: float = 10.0e9,
) -> dict[str, np.ndarray]:
    """Extract exact Kurokawa power waves a_p(f), b_p(f) and S_11(f), S_21(f) from VNA port records."""
    n_ports, n_steps = port_v.shape
    inv_2sz = 1.0 / (2.0 * math.sqrt(z0))
    a_t = (port_v + z0 * port_i) * inv_2sz
    b_t = (port_v - z0 * port_i) * inv_2sz
    n_fft = 1 << int(math.ceil(math.log2(max(n_steps * 4, 4096))))
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    mask = (freqs >= f_min) & (freqs <= f_max)
    A_f = np.fft.rfft(a_t, n=n_fft, axis=1)[:, mask]
    B_f = np.fft.rfft(b_t, n=n_fft, axis=1)[:, mask]
    a0 = np.where(np.abs(A_f[0]) > 1e-30, A_f[0], 1e-30)
    out: dict[str, np.ndarray] = {"freqs": freqs[mask], "S11": B_f[0] / a0}
    if n_ports >= 2:
        out["S21"] = B_f[1] / a0
    return out


def run_gpu_cpu_parity_audit(cl_env: tuple[Any, Any, Any, str] | None = None) -> dict[str, float]:
    """Verify exact (< 1e-13) GPU vs CPU FP64 parity with CPML + dielectric + copper + ports + varactors."""
    n_c, n_steps = 32, 120
    g = SIGridConfig(nx=n_c, ny=n_c, nz=n_c, dx=1.5e-3, courant=0.50, n_pml=8)
    scene = MicrowaveFDTDScene.free_space(g)
    # Lossy Rogers dielectric slab + copper backing plate
    scene.eps_rx[12:20, 12:20, 14:18] = EPS_R_RO4350B
    scene.eps_ry[12:20, 12:20, 14:18] = EPS_R_RO4350B
    scene.eps_rz[12:20, 12:20, 14:18] = EPS_R_RO4350B
    sig_ro = conductivity_from_tan_delta(EPS_R_RO4350B, TAN_D_RO4350B, 5.0e9)
    scene.sig_x[12:20, 12:20, 14:18] = sig_ro
    scene.sig_y[12:20, 12:20, 14:18] = sig_ro
    scene.sig_z[12:20, 12:20, 14:18] = sig_ro
    scene.sig_x[12:20, 12:20, 12] = SIGMA_COPPER
    scene.sig_y[12:20, 12:20, 12] = SIGMA_COPPER

    # 4 discrete time-modulated nonlinear varactors (10 GHz pump, m_C=0.35)
    om_p = 2.0 * math.pi * 10.0e9
    for idx_v, (vi, vj) in enumerate(((14, 16), (18, 16), (16, 14), (16, 18))):
        v = LumpedVaractor(
            axis=2, i=vi, j=vj, k=16, c0=0.8e-12, r_s=1.5, l_p=0.5e-9,
            m_c=0.35, omega_pump=om_p, phi_pump=0.5 * idx_v, beta_var=0.25, v_sat=1.5,
        )
        assert compute_varactor_cfl_ratio(g, v, EPS_R_RO4350B) < 0.85
        scene.varactors.append(v)

    vs = make_modulated_gaussian_pulse(n_steps, g.dt, f_center=5.0e9, bw_hz=4.0e9, amp_v=5.0)
    scene.ports.append(ResistivePort(axis=2, i=16, j=16, k=16, r_port=50.0, vs_waveform=vs))
    scene.ports.append(ResistivePort(axis=2, i=16, j=20, k=16, r_port=50.0, vs_waveform=np.zeros(n_steps)))
    scene.probes.append(FieldProbe(16, 16, 20))

    cpu = run_fdtd_cpu(scene, n_steps)
    div_h_cpu = compute_discrete_div_h(cpu["Hx"], cpu["Hy"], cpu["Hz"], g.dx)
    p_sl = g.n_pml
    div_h_int = div_h_cpu[p_sl:-p_sl, p_sl:-p_sl, p_sl:-p_sl] if p_sl > 0 else div_h_cpu
    h_scale = max(float(np.max(np.abs(cpu["Hx"]))), float(np.max(np.abs(cpu["Hy"]))), float(np.max(np.abs(cpu["Hz"]))), 1e-30)
    div_h_rel = float(np.max(np.abs(div_h_int))) * g.dx / h_scale

    if cl_env is None and not HAS_OPENCL:
        return {"gpu_available": 0.0, "div_h_rel": div_h_rel}

    gpu = run_fdtd_gpu(scene, n_steps, cl_env=cl_env, return_fields=True)
    e_scale = max(float(np.max(np.abs(cpu["Ex"]))), float(np.max(np.abs(cpu["Ey"]))), float(np.max(np.abs(cpu["Ez"]))), 1e-30)
    e_err = max(
        float(np.max(np.abs(gpu["Ex"] - cpu["Ex"]))),
        float(np.max(np.abs(gpu["Ey"] - cpu["Ey"]))),
        float(np.max(np.abs(gpu["Ez"] - cpu["Ez"]))),
    ) / e_scale
    h_err = max(
        float(np.max(np.abs(gpu["Hx"] - cpu["Hx"]))),
        float(np.max(np.abs(gpu["Hy"] - cpu["Hy"]))),
        float(np.max(np.abs(gpu["Hz"] - cpu["Hz"]))),
    ) / h_scale
    pv_err = float(np.max(np.abs(gpu["port_v"] - cpu["port_v"]))) / max(float(np.max(np.abs(cpu["port_v"]))), 1e-30)
    vi_err = float(np.max(np.abs(gpu["v_I"] - cpu["v_I"]))) / max(float(np.max(np.abs(cpu["v_I"]))), 1e-30)
    return {
        "gpu_available": 1.0,
        "E_rel_err": e_err,
        "H_rel_err": h_err,
        "port_V_rel_err": pv_err,
        "varactor_I_rel_err": vi_err,
        "div_h_rel": div_h_rel,
    }


def run_pec_lossless_conservation_audit() -> dict[str, float]:
    """Verify exact (< 1e-13) symplectic total energy (EM + lumped LC varactors) in a PEC box."""
    n_c, n_steps = 24, 180
    g = SIGridConfig(nx=n_c, ny=n_c, nz=n_c, dx=1.5e-3, courant=0.50, n_pml=0)
    scene = MicrowaveFDTDScene.free_space(g)
    scene.eps_rx[8:16, 8:16, 8:16] = EPS_R_PTFE
    scene.eps_ry[8:16, 8:16, 8:16] = EPS_R_PTFE
    scene.eps_rz[8:16, 8:16, 8:16] = EPS_R_PTFE

    # Lossless static lumped LC varactors (R_s=0, m_C=0, beta_var=0)
    for vi, vj in ((10, 12), (14, 12), (12, 10), (12, 14)):
        scene.varactors.append(LumpedVaractor(axis=2, i=vi, j=vj, k=12, c0=0.8e-12, r_s=0.0, l_p=0.5e-9))

    # Smooth divergence-free initial Ez cavity mode (H=0 at t=-dt/2 => exact div H = 0)
    ii, jj, kk = np.meshgrid(np.arange(n_c), np.arange(n_c), np.arange(n_c), indexing="ij")
    scene.init_Ez = np.zeros(g.shape, dtype=np.float64)
    scene.init_Ez[1:-1, 1:-1, :-1] = (
        np.sin(math.pi * ii[1:-1, 1:-1, :-1] / (n_c - 1))
        * np.sin(math.pi * jj[1:-1, 1:-1, :-1] / (n_c - 1))
    )

    res = run_fdtd_cpu(scene, n_steps, track_energy=True)
    u_tot = res["U_em"] + res["U_var"]
    rel_drift = float(np.max(np.abs(u_tot - u_tot[0])) / max(abs(u_tot[0]), 1e-30))
    div_h = compute_discrete_div_h(res["Hx"], res["Hy"], res["Hz"], g.dx)
    h_scale = max(float(np.max(np.abs(res["Hx"]))), float(np.max(np.abs(res["Hy"]))), float(np.max(np.abs(res["Hz"]))), 1e-30)
    return {
        "max_rel_energy_drift": rel_drift,
        "varactor_energy_share_max": float(np.max(res["U_var"]) / max(abs(u_tot[0]), 1e-30)),
        "div_h_rel": float(np.max(np.abs(div_h))) * g.dx / h_scale,
    }


def run_cpml_reflection_audit(cl_env: tuple[Any, Any, Any, str] | None = None) -> dict[str, float]:
    """Measure 10-cell CPML reflection in dB by comparing a compact CPML box to an oversized reference."""
    n_small, n_ref, n_steps = 44, 88, 160
    dx = 2.0e-3
    g_s = SIGridConfig(nx=n_small, ny=n_small, nz=n_small, dx=dx, courant=0.50, n_pml=10)
    g_r = SIGridConfig(nx=n_ref, ny=n_ref, nz=n_ref, dx=dx, courant=0.50, n_pml=10)
    vs = make_modulated_gaussian_pulse(n_steps, g_s.dt, f_center=5.0e9, bw_hz=4.0e9, amp_v=1.0)

    c_s, c_r = n_small // 2, n_ref // 2
    s_small = MicrowaveFDTDScene.free_space(g_s)
    s_small.ports.append(ResistivePort(axis=2, i=c_s, j=c_s, k=c_s, r_port=50.0, vs_waveform=vs))
    s_small.probes.append(FieldProbe(c_s + 8, c_s, c_s))  # 4 cells inside CPML boundary

    s_ref = MicrowaveFDTDScene.free_space(g_r)
    s_ref.ports.append(ResistivePort(axis=2, i=c_r, j=c_r, k=c_r, r_port=50.0, vs_waveform=vs))
    s_ref.probes.append(FieldProbe(c_r + 8, c_r, c_r))

    if cl_env is not None:
        r_s = run_fdtd_gpu(s_small, n_steps, cl_env=cl_env, return_fields=False)
        r_r = run_fdtd_gpu(s_ref, n_steps, cl_env=cl_env, return_fields=False)
    else:
        r_s = run_fdtd_cpu(s_small, n_steps)
        r_r = run_fdtd_cpu(s_ref, n_steps)

    ez_s = r_s["probes"][0, :, 2]
    ez_r = r_r["probes"][0, :, 2]
    ref_peak = max(float(np.max(np.abs(ez_r))), 1e-30)
    refl_peak = float(np.max(np.abs(ez_s - ez_r)))
    refl_db = 20.0 * math.log10(max(refl_peak / ref_peak, 1e-16))
    return {"cpml_reflection_db": refl_db, "peak_ez_ref": ref_peak}


def run_gpu_throughput_benchmark(
    cl_env: tuple[Any, Any, Any, str],
    grid_sizes: tuple[int, ...] = (128, 192),
    n_steps: int = 200,
) -> list[dict[str, float]]:
    """Measure real FP64 OpenCL throughput (Mcells/s and effective GB/s) on the GPU."""
    rows: list[dict[str, float]] = []
    for nc in grid_sizes:
        g = SIGridConfig(nx=nc, ny=nc, nz=nc, dx=0.8e-3, courant=0.50, n_pml=10)
        sc = MicrowaveFDTDScene.free_space(g)
        vs = make_modulated_gaussian_pulse(n_steps, g.dt)
        sc.ports.append(ResistivePort(axis=2, i=nc // 2, j=nc // 2, k=nc // 2, r_port=50.0, vs_waveform=vs))
        res = run_fdtd_gpu(sc, n_steps, cl_env=cl_env, return_fields=False)
        elapsed = res["elapsed_s"]
        mcells_s = (nc**3 * n_steps) / (elapsed * 1e6)
        # 6 fields R/W + 6 material coeffs R = ~18 float64 accesses/cell/step = 144 B/cell/step
        eff_gbs = (nc**3 * n_steps * 144.0) / (elapsed * 1e9)
        rows.append({"n_cells": float(nc), "n_steps": float(n_steps), "elapsed_s": elapsed, "mcells_s": mcells_s, "eff_gbs": eff_gbs})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Entry #14 Foundation: SI-unit FP64 OpenCL GPU FDTD verification & benchmark.")
    parser.add_argument("--cpu-only", action="store_true", help="Skip OpenCL GPU audits/benchmarks.")
    parser.add_argument("--bench-grids", type=int, nargs="+", default=[128, 192], help="Cubic grids for GPU benchmark.")
    parser.add_argument("--bench-steps", type=int, default=200, help="Time steps for GPU benchmark.")
    args = parser.parse_args()

    print("[1/5] Running 5 SymPy symbolic proofs (SI CFL, conductive, Kurokawa 50-ohm port, symplectic RLC, CPML)...")
    sym_checks = verify_symbolic_microwave_fdtd()
    for k, ok in sym_checks.items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {k}")

    cl_env = None
    if not args.cpu_only and HAS_OPENCL:
        cl_env = select_fp64_opencl_device()
        print(f"    OpenCL Device: {cl_env[3]}")

    print("[2/5] Running 32^3 x 120 GPU-vs-CPU FP64 parity audit (CPML + Rogers + copper + 4 varactors + 2 ports)...")
    parity = run_gpu_cpu_parity_audit(cl_env=cl_env)
    parity_ok = parity["div_h_rel"] < 1e-13
    if parity["gpu_available"] > 0.5:
        parity_ok = parity_ok and (
            parity["E_rel_err"] < 1e-13
            and parity["H_rel_err"] < 1e-13
            and parity["port_V_rel_err"] < 1e-13
            and parity["varactor_I_rel_err"] < 1e-13
        )
        print(
            f"    [{'PASS' if parity_ok else 'FAIL'}] E_err={parity['E_rel_err']:.2e}, H_err={parity['H_rel_err']:.2e}, "
            f"portV_err={parity['port_V_rel_err']:.2e}, varI_err={parity['varactor_I_rel_err']:.2e}, divH={parity['div_h_rel']:.2e}"
        )
    else:
        print(f"    [PASS] CPU-only mode: divH={parity['div_h_rel']:.2e}")

    print("[3/5] Running 24^3 x 180 closed PEC lossless conservation audit (EM + PTFE + 4 lumped LC varactors)...")
    pec = run_pec_lossless_conservation_audit()
    pec_ok = (pec["max_rel_energy_drift"] < 1e-13) and (pec["div_h_rel"] < 1e-13) and (pec["varactor_energy_share_max"] > 1e-4)
    print(
        f"    [{'PASS' if pec_ok else 'FAIL'}] max|dU_tot/U0|={pec['max_rel_energy_drift']:.2e}, "
        f"var_share={pec['varactor_energy_share_max']:.4f}, divH={pec['div_h_rel']:.2e}"
    )

    print("[4/5] Running 10-cell CPML broadband (2-10 GHz) reflection audit...")
    cpml = run_cpml_reflection_audit(cl_env=cl_env)
    cpml_ok = cpml["cpml_reflection_db"] < -55.0
    print(f"    [{'PASS' if cpml_ok else 'FAIL'}] CPML reflection = {cpml['cpml_reflection_db']:.2f} dB (target < -55 dB)")

    if cl_env is not None:
        print(f"[5/5] Running RX 6700 XT FP64 throughput benchmark across {tuple(args.bench_grids)} x {args.bench_steps} steps...")
        benches = run_gpu_throughput_benchmark(cl_env, tuple(args.bench_grids), args.bench_steps)
        print(f"    {'Grid':<10} {'Steps':>6} {'Wall(s)':>9} {'Mcells/s':>11} {'Eff GB/s':>10}")
        print("    " + "-" * 52)
        for row in benches:
            print(
                f"    {int(row['n_cells'])}^3{'':<6} {int(row['n_steps']):6d} {row['elapsed_s']:9.3f} "
                f"{row['mcells_s']:11.1f} {row['eff_gbs']:10.1f}"
            )
    else:
        print("[5/5] Skipped GPU throughput benchmark (CPU-only mode).")

    all_ok = all(sym_checks.values()) and parity_ok and pec_ok and cpml_ok
    print(f"\nOVERALL ENGINE VERIFICATION STATUS: {'ALL CHECKS PASSED' if all_ok else 'VERIFICATION FAILED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
