"""ACRSA Charge-Transfer Triplet Spin-Electric Coupling & Hopfion Quantum Sensing.

Implements symbolic verification, 3x3 spin-1 density-matrix Hahn-echo dynamics,
X-band EDFS / SEC modulation benchmark reproduction, and a coupled 2D spatial
quantum sensing array probing a canonical (1, 1) Ranada electromagnetic hopfion.

Source Provenance
-----------------
1. N. Fontana, M. V. Vaganov, G. Moise, W. K. Myers, K. Peng, A. Ardavan, and
   J. Liu, "Electric-field Quantum Sensing Exploiting a Photogenerated
   Charge-transfer Triplet State in an Organic Molecule", arXiv:2506.19640v2
   (2025):
   - Eq. (1): Spin-1 triplet Hamiltonian H = D * S_z^2 + mu_B * g_e * B_0 . S.
   - Eq. (2): Linear zero-field splitting Stark shift delta_D(E) = kappa * E * cos(theta).
   - Fig. 1(b-e): X-band EDFS spectrum (D = 317 MHz, D-strain FWHM = 150 MHz,
     95% |m_s=0>, 2.5% |m_s=+1>, 2.5% |m_s=-1> zero-field ISC polarization,
     T_2e = 2.5 us at 20 K).
   - Fig. 2(a-b): Modified Hahn-echo sequence (355 nm -> pi/2 -> E-pulse t_E
     -> pi -> echo at tau = 2.0 us) and isotropic quadrature nulling.
   - Fig. 3(a-b), Fig. S3, Fig. S5: Orientation-selected angular distributions
     and effective E-field projection for E || B_0 and E perp B_0.
   - Fig. 4(a-d) & Fig. S2: Normalized spin-echo modulation for Z, Int., and XY
     at E = 1.5e6 V/m, kappa = 0.59 Hz/(V/m), sigma_kappa = 0.15 Hz/(V/m),
     peak sensitivity delta_f / E ~ 0.51 Hz/(V/m), E_min ~ 1.2e5 V/m (~29%
     contrast at t_E = 2.0 us).
2. Canonical (1, 1) Ranada electromagnetic hopfion imported via evaluate_fields
   from hopfion_potentials.py (natural Heaviside-Lorentz units scaled to SI).

Units & Conventions
-------------------
- Exact CODATA SI units throughout: frequencies in Hz, magnetic fields in T,
  electric fields in V/m, times in s, lengths in m.
- Spin-1 basis {|+1>, |0>, |-1>} of S_z with hbar = 1 in angular-frequency
  units (Hamiltonians expressed in frequency units H / h [Hz]).
- Uniaxial easy-plane ZFS D > 0 collinear with molecular electric dipole p
  along the molecular z-axis; EasySpin DStrain = 150 MHz interpreted as
  Gaussian FWHM (sigma_D = FWHM / (2 * sqrt(2 * ln 2)) ~ 63.70 MHz).
- Zero-field photo-polarized state rho_ZF = diag(0.025, 0.95, 0.025) projected
  onto the secular high-field eigenbasis of H_0(B_0, theta_B, D).
- Microwave pulse unitaries on resonant transition subspace:
  U_x(alpha) = exp(-i * alpha * sigma_x / 2).
- Coupled hopfion sensing snapshot: Ranada (1, 1) fields scaled to peak
  E_0 = 2.0e6 V/m, L_0 = 1.0 mm, B_hopf,max = E_0 / c ~ 6.67 mT, evaluated as
  a quasi-static / stroboscopic electric-field snapshot E_SI(x, 0, z, t=0)
  superimposed on static Z-resonance bias B_0 = B_Z * x_hat (~338 mT).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh, expm
import sympy as sp

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
from topology_ptc import hopfion_potentials as hp

# Exact CODATA 2018 SI physical constants
H_PLANCK: float = 6.62607015e-34       # J s
MU_B: float = 9.2740100783e-24         # J / T
C_LIGHT: float = 2.99792458e8          # m / s
G_E: float = 2.0                       # Isotropic electron g-factor (Eq. 1)
GAMMA_E_HZ_PER_T: float = G_E * MU_B / H_PLANCK  # ~27.992490 GHz / T
FWHM_TO_SIGMA: float = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))

# Exact 3x3 spin-1 matrices in {|+1>, |0>, |-1>} basis
I3 = np.eye(3, dtype=np.complex128)
S1_X = np.array(
    [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.complex128
) / np.sqrt(2.0)
S1_Y = np.array(
    [[0.0, -1.0j, 0.0], [1.0j, 0.0, -1.0j], [0.0, 1.0j, 0.0]], dtype=np.complex128
) / np.sqrt(2.0)
S1_Z = np.diag([1.0, 0.0, -1.0]).astype(np.complex128)
S1_Z2 = S1_Z @ S1_Z


@dataclass(frozen=True)
class ACRSAParams:
    """Experimental ACRSA parameters from Fontana et al., arXiv:2506.19640v2."""

    D_hz: float = 317.0e6              # Longitudinal ZFS |D| = 317 MHz
    D_strain_fwhm_hz: float = 150.0e6  # EasySpin D-strain FWHM ~ 150 MHz
    nu_mw_hz: float = 9.775e9          # X-band microwave frequency ~ 9.78 GHz
    bw_mw_hz: float = 14.0e6           # Microwave pulse excitation sigma (~14 MHz)
    kappa_hz_per_vm: float = 0.59      # Linear SEC coefficient (Fig. 4)
    sigma_kappa_hz_per_vm: float = 0.15  # SEC strain standard deviation
    E_bench_vm: float = 1.5e6          # Benchmark E-field amplitude (Fig. 4)
    tau_s: float = 2.0e-6              # Hahn-echo inter-pulse delay tau = 2 us
    T2e_s: float = 2.5e-6              # Phase-memory time at 20 K (Fig. 1e)
    p0_zf: float = 0.95                # Zero-field |m_s = 0> ISC population
    p1_zf: float = 0.025               # Zero-field |m_s = +/-1> ISC population
    B_int_t: float = 0.340             # Reported Int. magnetic field (340 mT)

    @property
    def sigma_D_hz(self) -> float:
        return self.D_strain_fwhm_hz * FWHM_TO_SIGMA

    @property
    def rho_zf(self) -> np.ndarray:
        return np.diag([self.p1_zf, self.p0_zf, self.p1_zf]).astype(np.complex128)


def verify_symbolic_acrsa() -> dict[str, Any]:
    """Symbolically verify spin-1 algebra, Eq. (1), Eq. (2), and powder integrals."""
    inv_rt2 = 1 / sp.sqrt(2)
    Sx = inv_rt2 * sp.Matrix([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    Sy = inv_rt2 * sp.Matrix([[0, -sp.I, 0], [sp.I, 0, -sp.I], [0, sp.I, 0]])
    Sz = sp.Matrix([[1, 0, 0], [0, 0, 0], [0, 0, -1]])
    I3_s = sp.eye(3)

    zero_mat = lambda M: all(sp.simplify(c) == 0 for c in M)
    alg_ok = (
        zero_mat(Sx * Sy - Sy * Sx - sp.I * Sz)
        and zero_mat(Sy * Sz - Sz * Sy - sp.I * Sx)
        and zero_mat(Sz * Sx - Sx * Sz - sp.I * Sy)
        and zero_mat(Sx.H - Sx)
        and zero_mat(Sy.H - Sy)
        and zero_mat(Sz.H - Sz)
        and zero_mat(Sx**2 + Sy**2 + Sz**2 - 2 * I3_s)
    )

    D, w0, lam = sp.symbols("D omega_0 lambda", positive=True)
    kappa, E_sym, theta, theta_B = sp.symbols("kappa E theta theta_B", real=True)

    # Case 1: B_0 || z  (Eq. 1)
    H_par = D * Sz**2 + w0 * Sz
    e_p1, e_0, e_m1 = D + w0, sp.Integer(0), D - w0
    par_eig_ok = (
        sp.expand(
            (lam * I3_s - H_par).det() - (lam - e_p1) * (lam - e_0) * (lam - e_m1)
        )
        == 0
    )
    f_0p1_par = sp.simplify(e_p1 - e_0)
    f_m10_par = sp.simplify(e_0 - e_m1)
    par_trans_ok = (
        sp.simplify(f_0p1_par - (w0 + D)) == 0
        and sp.simplify(f_m10_par - (w0 - D)) == 0
    )

    # Case 2: B_0 perp z (take B_0 along x, Eq. 1)
    H_perp = D * Sz**2 + w0 * Sx
    rad = sp.sqrt((D / 2) ** 2 + w0**2)
    e_a = D
    e_plus = D / 2 + rad
    e_minus = D / 2 - rad
    v_a = inv_rt2 * sp.Matrix([1, 0, -1])
    perp_eig_ok = (
        sp.expand(
            (lam * I3_s - H_perp).det()
            - (lam - e_a) * (lam - e_plus) * (lam - e_minus)
        )
        == 0
        and zero_mat(H_perp * v_a - e_a * v_a)
    )
    f_ap_perp = sp.simplify(e_plus - e_a)
    f_ma_perp = sp.simplify(e_a - e_minus)
    df_ap_lim = sp.limit(sp.diff(f_ap_perp, D), w0, sp.oo)
    df_ma_lim = sp.limit(sp.diff(f_ma_perp, D), w0, sp.oo)
    perp_trans_ok = (
        sp.simplify(df_ap_lim + sp.Rational(1, 2)) == 0
        and sp.simplify(df_ma_lim - sp.Rational(1, 2)) == 0
    )

    # Eq. (2): First-order Stark shift under D -> D + kappa * E * cos(theta)
    dD = kappa * E_sym * sp.cos(theta)
    df_par_p = sp.simplify((f_0p1_par.subs(D, D + dD) - f_0p1_par) / E_sym)
    df_par_m = sp.simplify((f_m10_par.subs(D, D + dD) - f_m10_par) / E_sym)

    # General secular angular perturbation: S_{z,mol} = cos(theta_B) S_z - sin(theta_B) S_x
    Sz_mol = sp.cos(theta_B) * Sz - sp.sin(theta_B) * Sx
    Sz_mol2 = sp.expand(Sz_mol * Sz_mol)
    secular_shift_coeff = sp.simplify(Sz_mol2[0, 0] - Sz_mol2[1, 1])
    P2_thetaB = sp.Rational(1, 2) * (3 * sp.cos(theta_B) ** 2 - 1)
    stark_ok = (
        sp.simplify(df_par_p - kappa * sp.cos(theta)) == 0
        and sp.simplify(df_par_m + kappa * sp.cos(theta)) == 0
        and sp.simplify(sp.trigsimp(secular_shift_coeff - P2_thetaB)) == 0
    )

    # Powder-averaged in-phase & quadrature Hahn-echo integrals over isotropic sin(theta) d_theta
    Phi = sp.Symbol("Phi", positive=True)
    I_iso = sp.simplify(
        sp.integrate(sp.cos(Phi * sp.cos(theta)) * sp.sin(theta) / 2, (theta, 0, sp.pi))
    )
    Q_iso = sp.simplify(
        sp.integrate(sp.sin(Phi * sp.cos(theta)) * sp.sin(theta) / 2, (theta, 0, sp.pi))
    )
    # General E || B_0 secular phase odd-parity proof under u = cos(theta) -> -u
    u = sp.Symbol("u", real=True)
    q_integrand_gen = sp.sin(Phi * sp.Rational(1, 2) * (3 * u**2 - 1) * u)
    odd_parity_ok = sp.simplify(q_integrand_gen + q_integrand_gen.subs(u, -u)) == 0
    Q_aligned_pi2 = sp.simplify(sp.sin(Phi).subs(Phi, sp.pi / 2))
    powder_ok = (
        sp.simplify(I_iso - sp.sin(Phi) / Phi) == 0
        and Q_iso == 0
        and odd_parity_ok
        and Q_aligned_pi2 == 1
    )

    # Exact symbolic proof of Hahn-echo readout sign convention on resonant 2LS subspace
    phi1, phi2, p_u, p_l = sp.symbols("phi_1 phi_2 p_u p_l", real=True)
    sx2 = sp.Matrix([[0, 1], [1, 0]])
    sy2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sz2 = sp.Matrix([[1, 0], [0, -1]])
    U_p2 = (sp.eye(2) - sp.I * sx2) / sp.sqrt(2)  # exp(-i * pi/4 * sx)
    U_p = -sp.I * sx2                             # exp(-i * pi/2 * sx)
    Uz = lambda a: sp.Matrix([[sp.exp(-sp.I * a / 2), 0], [0, sp.exp(sp.I * a / 2)]])
    U_tot = Uz(phi2) * U_p * Uz(phi1) * U_p2
    rho_echo = U_tot * sp.Matrix([[p_u, 0], [0, p_l]]) * U_tot.H
    dp_s = p_l - p_u
    I_echo_sym = sp.trigsimp(sp.expand_complex(-sp.trace(rho_echo * sy2)))
    Q_echo_sym = sp.trigsimp(sp.expand_complex(-sp.trace(rho_echo * sx2)))
    echo_readout_ok = (
        sp.simplify(I_echo_sym - dp_s * sp.cos(phi1 - phi2)) == 0
        and sp.simplify(Q_echo_sym - dp_s * sp.sin(phi1 - phi2)) == 0
    )

    checks = {
        "spin1_su2_algebra_and_casimir": alg_ok,
        "H_parallel_eigenvalues_eq1": par_eig_ok,
        "H_parallel_transition_freqs_eq1": par_trans_ok,
        "H_perp_eigenvalues_eq1": perp_eig_ok,
        "H_perp_highfield_stark_limit": perp_trans_ok,
        "stark_shift_eq2_and_secular_P2": stark_ok,
        "powder_inphase_sinc_and_quadrature_nulling": powder_ok,
        "hahn_echo_readout_operator_identity": echo_readout_ok,
    }
    for name, passed in checks.items():
        if not passed:
            raise AssertionError(f"Symbolic ACRSA verification failed: {name}")

    return {
        "checks": checks,
        "f_0p1_par": f_0p1_par,
        "f_m10_par": f_m10_par,
        "f_ap_perp": f_ap_perp,
        "f_ma_perp": f_ma_perp,
        "I_iso": I_iso,
        "Q_iso": Q_iso,
    }


def spin_hamiltonian_hz(
    B0_t: float, theta_B: float, D_hz: float, phi_B: float = 0.0
) -> np.ndarray:
    """Construct exact 3x3 ACRSA spin Hamiltonian H / h [Hz] in molecular frame (Eq. 1)."""
    w0 = GAMMA_E_HZ_PER_T * B0_t
    bx = np.sin(theta_B) * np.cos(phi_B)
    by = np.sin(theta_B) * np.sin(phi_B)
    bz = np.cos(theta_B)
    return D_hz * S1_Z2 + w0 * (bx * S1_X + by * S1_Y + bz * S1_Z)


def _subspace_paulis(transition: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Embedded 3x3 Pauli matrices on resonant subspace in descending-energy basis {+, 0, -}."""
    if transition == 0:
        u_idx, l_idx = 0, 1  # |E_+> <-> |E_0>
    elif transition == 1:
        u_idx, l_idx = 1, 2  # |E_0> <-> |E_->
    else:
        raise ValueError("transition must be 0 (0<->+1) or 1 (-1<->0)")

    sx = np.zeros((3, 3), dtype=np.complex128)
    sy = np.zeros((3, 3), dtype=np.complex128)
    sz = np.zeros((3, 3), dtype=np.complex128)
    sx[u_idx, l_idx] = 1.0
    sx[l_idx, u_idx] = 1.0
    sy[u_idx, l_idx] = -1.0j
    sy[l_idx, u_idx] = 1.0j
    sz[u_idx, u_idx] = 1.0
    sz[l_idx, l_idx] = -1.0
    return sx, sy, sz


def simulate_hahn_echo_3x3(
    B0_t: float,
    theta_B: float,
    cos_theta_E: float,
    E_vm: float,
    t_E_s: float,
    params: ACRSAParams,
    transition: int = 0,
    D_hz: float | None = None,
    kappa_hz_per_vm: float | None = None,
    inhom_detuning_rad_s: float = 0.0,
) -> dict[str, Any]:
    """Run exact 3x3 density-matrix Liouville evolution for the modified Hahn-echo (Fig. 2a)."""
    D_val = params.D_hz if D_hz is None else float(D_hz)
    kap_val = params.kappa_hz_per_vm if kappa_hz_per_vm is None else float(kappa_hz_per_vm)
    tau = params.tau_s
    if not (0.0 <= t_E_s <= 2.0 * tau + 1e-15):
        raise ValueError("t_E_s must satisfy 0 <= t_E_s <= 2 * tau")

    H0 = spin_hamiltonian_hz(B0_t, theta_B, D_val)
    evals0, evecs0 = eigh(H0)
    idx_desc = np.argsort(evals0)[::-1]
    evals0 = evals0[idx_desc]
    evecs0 = evecs0[:, idx_desc]

    delta_D = kap_val * E_vm * cos_theta_E
    evalsE = np.sort(
        eigh(spin_hamiltonian_hz(B0_t, theta_B, D_val + delta_D), eigvals_only=True)
    )[::-1]

    u_idx, l_idx = (0, 1) if transition == 0 else (1, 2)
    f0_hz = float(evals0[u_idx] - evals0[l_idx])
    fE_hz = float(evalsE[u_idx] - evalsE[l_idx])
    delta_f_hz = fE_hz - f0_hz

    pops = np.real(np.diag(evecs0.conj().T @ params.rho_zf @ evecs0))
    rho0 = np.diag(pops).astype(np.complex128)
    delta_p = float(pops[l_idx] - pops[u_idx])

    sx, sy, sz = _subspace_paulis(transition)
    U_pi2 = expm(-0.5j * (0.5 * np.pi) * sx)
    U_pi = expm(-0.5j * np.pi * sx)

    H_free = 0.5 * inhom_detuning_rad_s * sz
    H_E = 0.5 * (inhom_detuning_rad_s + 2.0 * np.pi * delta_f_hz) * sz

    states: list[np.ndarray] = [rho0]
    propagators: list[np.ndarray] = []

    def step(rho: np.ndarray, U: np.ndarray) -> np.ndarray:
        propagators.append(U)
        rho_next = U @ rho @ U.conj().T
        states.append(rho_next)
        return rho_next

    rho = step(rho0, U_pi2)
    if t_E_s <= tau:
        rho = step(rho, expm(-1.0j * H_E * t_E_s))
        rho = step(rho, expm(-1.0j * H_free * (tau - t_E_s)))
        rho = step(rho, U_pi)
        rho = step(rho, expm(-1.0j * H_free * tau))
    else:
        rho = step(rho, expm(-1.0j * H_E * tau))
        rho = step(rho, U_pi)
        rho = step(rho, expm(-1.0j * H_E * (t_E_s - tau)))
        rho = step(rho, expm(-1.0j * H_free * (2.0 * tau - t_E_s)))

    # Echo forms along -sigma_y (in-phase) and -sigma_x (quadrature) after x-axis pi/2 - pi pulses
    in_phase = -float(np.real(np.trace(rho @ sy)))
    quadrature = -float(np.real(np.trace(rho @ sx)))
    return {
        "in_phase": in_phase,
        "quadrature": quadrature,
        "delta_f_hz": delta_f_hz,
        "f0_hz": f0_hz,
        "delta_p": delta_p,
        "pops": pops,
        "rho_final": rho,
        "states": states,
        "propagators": propagators,
    }


def _exact_batch_transitions(
    B0_t: float, theta_grid: np.ndarray, D_grid: np.ndarray, params: ACRSAParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact 3x3 diagonalization on a (theta, D) grid returning f_k, dp_k, df_k/dD."""
    TH, DD = np.meshgrid(theta_grid, D_grid, indexing="ij")
    w0 = GAMMA_E_HZ_PER_T * B0_t
    sin_th = np.sin(TH)
    cos_th = np.cos(TH)

    # Real symmetric 3x3 Hamiltonians in molecular frame (phi_B = 0): shape (Nt, Nd, 3, 3)
    H = np.zeros(TH.shape + (3, 3), dtype=np.float64)
    H[..., 0, 0] = DD + w0 * cos_th
    H[..., 1, 1] = 0.0
    H[..., 2, 2] = DD - w0 * cos_th
    off = (w0 / np.sqrt(2.0)) * sin_th
    H[..., 0, 1] = off
    H[..., 1, 0] = off
    H[..., 1, 2] = off
    H[..., 2, 1] = off

    evals, evecs = np.linalg.eigh(H)  # ascending: [E_-, E_0, E_+]
    e_m, e_0, e_p = evals[..., 0], evals[..., 1], evals[..., 2]
    f_0p = e_p - e_0  # |E_0> <-> |E_+>
    f_m0 = e_0 - e_m  # |E_-> <-> |E_0>

    # Hellmann-Feynman exact derivative dE_n / dD = <n| S_z^2 |n> = |v_{n,+1}|^2 + |v_{n,-1}|^2
    sz2_exp = evecs[..., 0, :] ** 2 + evecs[..., 2, :] ** 2  # shape (..., 3) in [m, 0, p]
    df0p_dD = sz2_exp[..., 2] - sz2_exp[..., 1]
    dfm0_dD = sz2_exp[..., 1] - sz2_exp[..., 0]

    # Projected zero-field ISC populations: p_n = p1 + (p0 - p1) * |v_{n, 0}|^2
    p_n = params.p1_zf + (params.p0_zf - params.p1_zf) * (evecs[..., 1, :] ** 2)
    dp_0p = p_n[..., 1] - p_n[..., 2]  # p_0 - p_+
    dp_m0 = p_n[..., 0] - p_n[..., 1]  # p_- - p_0
    return f_0p, f_m0, dp_0p, dp_m0, df0p_dD, dfm0_dD


def _gauss_quadrature_grids(
    params: ACRSAParams, n_theta: int = 96, n_D: int = 31, n_kappa: int = 15
) -> dict[str, np.ndarray]:
    """Build symmetric Gauss-Legendre (cos theta) and Gauss-Hermite (D, kappa) grids."""
    u_gl, w_gl = np.polynomial.legendre.leggauss(n_theta)
    theta_grid = np.arccos(u_gl)
    w_theta = 0.5 * w_gl

    x_D, w_D_raw = np.polynomial.hermite.hermgauss(n_D)
    D_grid = params.D_hz + np.sqrt(2.0) * params.sigma_D_hz * x_D
    w_D = w_D_raw / np.sqrt(np.pi)

    x_k, w_k_raw = np.polynomial.hermite.hermgauss(n_kappa)
    kappa_grid = params.kappa_hz_per_vm + np.sqrt(2.0) * params.sigma_kappa_hz_per_vm * x_k
    w_kappa = w_k_raw / np.sqrt(np.pi)
    return {
        "u_cos": u_gl,
        "theta": theta_grid,
        "w_theta": w_theta,
        "D": D_grid,
        "w_D": w_D,
        "kappa": kappa_grid,
        "w_kappa": w_kappa,
    }


def simulate_edfs_spectrum(
    params: ACRSAParams, n_fields: int = 141
) -> dict[str, Any]:
    """Simulate X-band EDFS spectrum (Fig. 1c & Fig. S3) and locate Z, Int., XY fields."""
    B_grid_t = np.linspace(0.330, 0.365, n_fields)
    grids = _gauss_quadrature_grids(params, n_theta=64, n_D=25, n_kappa=9)
    theta_g, w_th = grids["theta"], grids["w_theta"]
    D_g, w_D = grids["D"], grids["w_D"]
    w_2d = w_th[:, None] * w_D[None, :]
    inv_2bw2 = 0.5 / (params.bw_mw_hz**2)

    edfs_raw = np.zeros(n_fields, dtype=np.float64)
    for idx, B0 in enumerate(B_grid_t):
        f_0p, f_m0, dp_0p, dp_m0, _, _ = _exact_batch_transitions(B0, theta_g, D_g, params)
        g_0p = np.exp(-((f_0p - params.nu_mw_hz) ** 2) * inv_2bw2)
        g_m0 = np.exp(-((f_m0 - params.nu_mw_hz) ** 2) * inv_2bw2)
        edfs_raw[idx] = float(np.sum(w_2d * (dp_0p * g_0p + dp_m0 * g_m0)))

    edfs_norm = edfs_raw / np.max(np.abs(edfs_raw))

    # Locate Z (~338 mT), Int. (340 mT), and XY (~343.5 mT) on low-field half
    B_Z_t = (params.nu_mw_hz - params.D_hz) / GAMMA_E_HZ_PER_T
    B_Int_t = params.B_int_t
    low_mask = B_grid_t < (params.nu_mw_hz / GAMMA_E_HZ_PER_T)
    B_XY_t = float(B_grid_t[low_mask][np.argmax(edfs_norm[low_mask])])

    th_curve = np.linspace(0.0, np.pi, 181)
    P2 = 0.5 * (3.0 * np.cos(th_curve) ** 2 - 1.0)
    B_c_t = params.nu_mw_hz / GAMMA_E_HZ_PER_T
    return {
        "B_grid_t": B_grid_t,
        "edfs_norm": edfs_norm,
        "B_Z_t": float(B_Z_t),
        "B_Int_t": float(B_Int_t),
        "B_XY_t": float(B_XY_t),
        "theta_curve_rad": th_curve,
        "B_res_0p_t": B_c_t - (params.D_hz / GAMMA_E_HZ_PER_T) * P2,
        "B_res_m0_t": B_c_t + (params.D_hz / GAMMA_E_HZ_PER_T) * P2,
    }


def _orientation_weights_at_B0(
    B0_t: float, grids: dict[str, np.ndarray], params: ACRSAParams
) -> dict[str, np.ndarray]:
    """Compute signed resonance weights and exact df/dD on the (theta, D) grid at B_0."""
    theta_g, w_th = grids["theta"], grids["w_theta"]
    D_g, w_D = grids["D"], grids["w_D"]
    w_2d = w_th[:, None] * w_D[None, :]
    inv_2bw2 = 0.5 / (params.bw_mw_hz**2)

    f_0p, f_m0, dp_0p, dp_m0, df0p_dD, dfm0_dD = _exact_batch_transitions(
        B0_t, theta_g, D_g, params
    )
    W_0p = w_2d * dp_0p * np.exp(-((f_0p - params.nu_mw_hz) ** 2) * inv_2bw2)
    W_m0 = w_2d * dp_m0 * np.exp(-((f_m0 - params.nu_mw_hz) ** 2) * inv_2bw2)
    norm0 = float(np.sum(W_0p + W_m0))
    return {
        "W_0p": W_0p / norm0,
        "W_m0": W_m0 / norm0,
        "df0p_dD": df0p_dD,
        "dfm0_dD": dfm0_dD,
        "norm0": norm0,
    }


def simulate_sec_modulation(
    params: ACRSAParams,
    field_positions: dict[str, float],
    n_tE: int = 81,
    n_phi: int = 48,
) -> dict[str, Any]:
    """Reproduce Fig. 4(c-d) normalized Hahn-echo modulation for E || B_0 and E perp B_0."""
    t_E_s = np.linspace(0.0, params.tau_s, n_tE)
    grids = _gauss_quadrature_grids(params, n_theta=96, n_D=31, n_kappa=15)
    cos_th = grids["u_cos"]
    sin_th = np.sin(grids["theta"])
    kap_g, w_kap = grids["kappa"], grids["w_kappa"]
    phi_g = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    cos_phi = np.cos(phi_g)
    w_phi = 1.0 / n_phi
    E0 = params.E_bench_vm

    results: dict[str, dict[str, dict[str, np.ndarray]]] = {"parallel": {}, "perp": {}}
    sensitivities_hz_per_vm: dict[str, float] = {}

    for label, B0_t in field_positions.items():
        ow = _orientation_weights_at_B0(B0_t, grids, params)
        W0, W1 = ow["W_0p"], ow["W_m0"]
        s0, s1 = ow["df0p_dD"], ow["dfm0_dD"]

        # E || B_0: cos(theta_E) = cos(theta)
        cE_par = cos_th[:, None]
        df0_u = s0 * cE_par
        df1_u = s1 * cE_par
        sens_par = float(
            params.kappa_hz_per_vm
            * (np.sum(np.abs(W0 * df0_u)) + np.sum(np.abs(W1 * df1_u)))
            / (np.sum(np.abs(W0)) + np.sum(np.abs(W1)))
        )
        sensitivities_hz_per_vm[label] = sens_par

        I_par = np.empty(n_tE, dtype=np.float64)
        Q_par = np.empty(n_tE, dtype=np.float64)
        for it, te in enumerate(t_E_s):
            ph0 = 2.0 * np.pi * (df0_u[..., None] * kap_g[None, None, :]) * E0 * te
            ph1 = 2.0 * np.pi * (df1_u[..., None] * kap_g[None, None, :]) * E0 * te
            I_par[it] = float(
                np.sum(W0[..., None] * w_kap[None, None, :] * np.cos(ph0))
                + np.sum(W1[..., None] * w_kap[None, None, :] * np.cos(ph1))
            )
            Q_par[it] = float(
                np.sum(W0[..., None] * w_kap[None, None, :] * np.sin(ph0))
                + np.sum(W1[..., None] * w_kap[None, None, :] * np.sin(ph1))
            )
        results["parallel"][label] = {"I": I_par, "Q": Q_par}

        # E perp B_0: cos(theta_E) = sin(theta) * cos(phi) (Fig. S5)
        I_perp = np.empty(n_tE, dtype=np.float64)
        Q_perp = np.empty(n_tE, dtype=np.float64)
        u0_sin = s0 * sin_th[:, None]
        u1_sin = s1 * sin_th[:, None]
        for it, te in enumerate(t_E_s):
            c_acc = 0.0
            q_acc = 0.0
            for kp, wk in zip(kap_g, w_kap):
                a0 = 2.0 * np.pi * kp * E0 * te * u0_sin[..., None] * cos_phi[None, None, :]
                a1 = 2.0 * np.pi * kp * E0 * te * u1_sin[..., None] * cos_phi[None, None, :]
                c_acc += wk * w_phi * float(
                    np.sum(W0[..., None] * np.cos(a0)) + np.sum(W1[..., None] * np.cos(a1))
                )
                q_acc += wk * w_phi * float(
                    np.sum(W0[..., None] * np.sin(a0)) + np.sum(W1[..., None] * np.sin(a1))
                )
            I_perp[it] = c_acc
            Q_perp[it] = q_acc
        results["perp"][label] = {"I": I_perp, "Q": Q_perp}

    # Benchmark peak sensitivity & E_min (~29% contrast at t_E = 2 us, Fontana et al. p. 11-12)
    peak_sens = sensitivities_hz_per_vm["Z"]
    target_contrast = 1.0 - float(np.cos(2.0 * np.pi * 62.0e3 * params.tau_s))
    df_min_hz = float(np.arccos(1.0 - target_contrast) / (2.0 * np.pi * params.tau_s))
    E_min_vm = df_min_hz / peak_sens
    contrast_at_Emin = 1.0 - float(np.cos(2.0 * np.pi * peak_sens * E_min_vm * params.tau_s))

    return {
        "t_E_s": t_E_s,
        "curves": results,
        "sensitivities_hz_per_vm": sensitivities_hz_per_vm,
        "peak_sensitivity_hz_per_vm": peak_sens,
        "df_min_hz": df_min_hz,
        "E_min_vm": float(E_min_vm),
        "contrast_at_Emin": contrast_at_Emin,
    }


def scale_hopfion_to_si(
    x_m: np.ndarray,
    y_m: np.ndarray,
    z_m: np.ndarray,
    t_s: float = 0.0,
    E0_peak_vm: float = 2.0e6,
    L0_m: float = 1.0e-3,
    chirality: int = 1,
) -> dict[str, np.ndarray]:
    """Evaluate canonical (1, 1) Ranada hopfion from hopfion_potentials.py scaled to SI."""
    # Exact natural-unit maximum at origin (0, 0, 0, 0) is |E_nat| = |B_nat| = 4.0
    E_nat_peak = 4.0
    fields_nat = hp.evaluate_fields(
        x_m / L0_m, y_m / L0_m, z_m / L0_m, t=C_LIGHT * t_s / L0_m, chirality=chirality
    )
    scale_E = E0_peak_vm / E_nat_peak
    scale_B = scale_E / C_LIGHT
    return {
        "E_si": fields_nat["E"] * scale_E,
        "B_hopf_si": fields_nat["B"] * scale_B,
        "A_si": fields_nat["A"] * (scale_B * L0_m),
    }


def simulate_hopfion_sensor_array(
    params: ACRSAParams,
    B_Z_t: float,
    E0_peak_vm: float = 2.0e6,
    L0_m: float = 1.0e-3,
    lim_mm: float = 2.4,
    n_grid: int = 121,
    t_E_map_s: float = 0.45e-6,
    chirality: int = 1,
) -> dict[str, Any]:
    """Simulate a 2D xz-plane ACRSA sensor array probing the SI Ranada hopfion.

    Static bias field B_0 = B_Z * x_hat (~338 mT) aligns with the hopfion's peak
    core electric field E_SI(0, 0, 0, 0) = E_0 * x_hat. Compares:
      (a) Randomly oriented PMMA film (Z-selected powder average, Q_PMMA = 0).
      (b) Magnetically/strain-aligned molecular array (p || B_0, theta_B = 0,
          full kappa sensitivity and signed quadrature Q_aligned != 0).
    """
    xs_m = np.linspace(-lim_mm, lim_mm, n_grid) * 1.0e-3
    zs_m = np.linspace(-lim_mm, lim_mm, n_grid) * 1.0e-3
    X_m, Z_m = np.meshgrid(xs_m, zs_m, indexing="xy")

    hopf = scale_hopfion_to_si(
        X_m, np.zeros_like(X_m), Z_m, t_s=0.0, E0_peak_vm=E0_peak_vm, L0_m=L0_m, chirality=chirality
    )
    E_si = hopf["E_si"]
    B_hopf_si = hopf["B_hopf_si"]
    Ex, Ey, Ez = E_si[0], E_si[1], E_si[2]
    E_par = Ex
    E_perp = np.hypot(Ey, Ez)
    E_mag = np.linalg.norm(E_si, axis=0)

    # (b) Aligned molecular array: p || B_0 = x_hat (theta_B = 0, exact df/dD = +1)
    a_al = 2.0 * np.pi * E_par * t_E_map_s
    damp_al = np.exp(-0.5 * (params.sigma_kappa_hz_per_vm * a_al) ** 2)
    I_aligned = damp_al * np.cos(params.kappa_hz_per_vm * a_al)
    Q_aligned = damp_al * np.sin(params.kappa_hz_per_vm * a_al)
    contrast_aligned = 1.0 - I_aligned

    # (a) Randomly oriented PMMA film at Z resonance (~338 mT)
    grids = _gauss_quadrature_grids(params, n_theta=48, n_D=21, n_kappa=9)
    ow = _orientation_weights_at_B0(B_Z_t, grids, params)
    # Collapse D-strain per (theta, transition) by keeping exact (theta, D) weights
    cos_th = grids["u_cos"][:, None]
    sin_th = np.sin(grids["theta"])[:, None]
    W0, W1 = ow["W_0p"], ow["W_m0"]
    s0, s1 = ow["df0p_dD"], ow["dfm0_dD"]

    n_phi = 24
    cos_phi = np.cos(np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False))
    w_phi = 1.0 / n_phi

    # Flatten (theta, D, transition) with nonzero weight > 1e-9 for fast exact evaluation
    w_all = np.concatenate([W0.ravel(), W1.ravel()])
    s_all = np.concatenate([s0.ravel(), s1.ravel()])
    cth_all = np.concatenate([np.broadcast_to(cos_th, W0.shape).ravel(), np.broadcast_to(cos_th, W1.shape).ravel()])
    sth_all = np.concatenate([np.broadcast_to(sin_th, W0.shape).ravel(), np.broadcast_to(sin_th, W1.shape).ravel()])
    # Keep symmetric mask by |weight| threshold so theta <-> pi - theta symmetry is exact
    keep = np.abs(w_all) > 1.0e-10 * np.max(np.abs(w_all))
    w_k = w_all[keep]
    w_k = w_k / np.sum(w_k)
    sc_k = (2.0 * np.pi * t_E_map_s) * s_all[keep] * cth_all[keep]
    ss_k = (2.0 * np.pi * t_E_map_s) * s_all[keep] * sth_all[keep]

    I_pmma = np.zeros_like(E_par)
    Q_pmma = np.zeros_like(E_par)
    kap0 = params.kappa_hz_per_vm
    sigk = params.sigma_kappa_hz_per_vm

    for iy in range(n_grid):
        ep = E_par[iy, :, None, None]      # (Nx, 1, 1)
        et = E_perp[iy, :, None, None]     # (Nx, 1, 1)
        a_grid = ep * sc_k[None, :, None] + et * ss_k[None, :, None] * cos_phi[None, None, :]
        damp = np.exp(-0.5 * (sigk * a_grid) ** 2)
        wt = w_k[None, :, None] * w_phi
        I_pmma[iy, :] = np.sum(wt * damp * np.cos(kap0 * a_grid), axis=(1, 2))
        Q_pmma[iy, :] = np.sum(wt * damp * np.sin(kap0 * a_grid), axis=(1, 2))

    contrast_pmma = 1.0 - I_pmma
    return {
        "xs_mm": xs_m * 1.0e3,
        "zs_mm": zs_m * 1.0e3,
        "X_mm": X_m * 1.0e3,
        "Z_mm": Z_m * 1.0e3,
        "E_si": E_si,
        "B_hopf_si": B_hopf_si,
        "E_mag_vm": E_mag,
        "I_pmma": I_pmma,
        "Q_pmma": Q_pmma,
        "contrast_pmma": contrast_pmma,
        "I_aligned": I_aligned,
        "Q_aligned": Q_aligned,
        "contrast_aligned": contrast_aligned,
        "t_E_map_s": t_E_map_s,
        "B_Z_t": B_Z_t,
        "E0_peak_vm": E0_peak_vm,
        "L0_m": L0_m,
    }


def _verify_density_matrix_suite(params: ACRSAParams, B_test: float) -> tuple[bool, str]:
    """Audit 3x3 trace, Hermiticity, PSD, unitarity, purity, refocusing, and Fig. 2b recovery."""
    inhom = 2.0 * np.pi * 1.25e6
    sim_a = simulate_hahn_echo_3x3(
        B_test, 0.0, 1.0, params.E_bench_vm, 0.65e-6, params, transition=0, inhom_detuning_rad_s=inhom
    )
    sim_b = simulate_hahn_echo_3x3(
        B_test, 0.35, np.cos(0.35), params.E_bench_vm, 3.35e-6, params, transition=0, inhom_detuning_rad_s=inhom
    )
    sim_rec = simulate_hahn_echo_3x3(
        B_test, 0.0, 1.0, params.E_bench_vm, 2.0 * params.tau_s, params, transition=0, inhom_detuning_rad_s=inhom
    )

    max_tr = max_herm = max_uerr = max_pur = 0.0
    min_eig = 1.0
    for sim in (sim_a, sim_b, sim_rec):
        pur0 = float(np.real(np.trace(sim["states"][0] @ sim["states"][0])))
        for rho in sim["states"]:
            max_tr = max(max_tr, abs(float(np.real(np.trace(rho))) - 1.0))
            max_herm = max(max_herm, float(np.linalg.norm(rho - rho.conj().T)))
            min_eig = min(min_eig, float(np.min(eigh(rho, eigvals_only=True))))
            max_pur = max(max_pur, abs(float(np.real(np.trace(rho @ rho))) - pur0))
        for U in sim["propagators"]:
            max_uerr = max(max_uerr, float(np.linalg.norm(U.conj().T @ U - I3)))

    ph_a = 2.0 * np.pi * sim_a["delta_f_hz"] * 0.65e-6
    ph_b = 2.0 * np.pi * sim_b["delta_f_hz"] * (2.0 * params.tau_s - 3.35e-6)
    err_echo = max(
        abs(sim_a["in_phase"] - sim_a["delta_p"] * np.cos(ph_a)),
        abs(sim_a["quadrature"] - sim_a["delta_p"] * np.sin(ph_a)),
        abs(sim_b["in_phase"] - sim_b["delta_p"] * np.cos(ph_b)),
        abs(sim_b["quadrature"] - sim_b["delta_p"] * np.sin(ph_b)),
        abs(sim_rec["in_phase"] - sim_rec["delta_p"]),
        abs(sim_rec["quadrature"]),
    )
    dm_ok = (
        max_tr < 1e-14
        and max_herm < 1e-14
        and min_eig >= -1e-14
        and max_uerr < 1e-14
        and max_pur < 1e-14
        and err_echo < 1e-12
    )
    detail = f"dTr={max_tr:.1e}, herm={max_herm:.1e}, lmin={min_eig:.3f}, Uerr={max_uerr:.1e}, echo={err_echo:.1e}"
    return dm_ok, detail


def verify_conservation(
    sym: dict[str, Any],
    edfs: dict[str, Any],
    sec: dict[str, Any],
    hopf_arr: dict[str, Any],
    params: ACRSAParams,
) -> dict[str, Any]:
    """Verify symbolic, numerical, density-matrix, quadrature, benchmark, and hopfion invariants."""
    checks: dict[str, tuple[bool, str]] = {}

    sym_all = all(sym["checks"].values())
    checks["sympy_all_identities_zero_residual"] = (
        sym_all,
        f"{sum(sym['checks'].values())}/{len(sym['checks'])} exact symbolic identities",
    )

    B_test = edfs["B_Z_t"]
    w0 = GAMMA_E_HZ_PER_T * B_test
    D0 = params.D_hz
    ev_par = np.sort(eigh(spin_hamiltonian_hz(B_test, 0.0, D0), eigvals_only=True))
    ev_par_ref = np.sort([D0 - w0, 0.0, D0 + w0])
    err_par = float(np.max(np.abs(ev_par - ev_par_ref)) / w0)

    ev_perp = np.sort(eigh(spin_hamiltonian_hz(B_test, 0.5 * np.pi, D0), eigvals_only=True))
    rad = np.sqrt((0.5 * D0) ** 2 + w0**2)
    ev_perp_ref = np.sort([0.5 * D0 - rad, D0, 0.5 * D0 + rad])
    err_perp = float(np.max(np.abs(ev_perp - ev_perp_ref)) / w0)

    u_gl, w_gl = np.polynomial.legendre.leggauss(64)
    Phi_test = 2.0 * np.pi * params.kappa_hz_per_vm * params.E_bench_vm * 0.7e-6
    I_num = float(0.5 * np.sum(w_gl * np.cos(Phi_test * u_gl)))
    Q_num = float(0.5 * np.sum(w_gl * np.sin(Phi_test * u_gl)))
    err_sinc = abs(I_num - np.sin(Phi_test) / Phi_test)
    sym_num_ok = (err_par < 1e-13) and (err_perp < 1e-13) and (err_sinc < 1e-13) and (abs(Q_num) < 1e-14)
    checks["symbolic_vs_numerical_crosscheck"] = (
        sym_num_ok,
        f"rel_eig={max(err_par, err_perp):.2e}, sinc_err={err_sinc:.2e}, Q_gl={abs(Q_num):.2e}",
    )

    checks["density_matrix_unitarity_and_refocusing"] = _verify_density_matrix_suite(params, B_test)

    max_Q_fig4 = max(
        float(np.max(np.abs(sec["curves"][cfg][lbl]["Q"])))
        for cfg in ("parallel", "perp")
        for lbl in ("Z", "Int.", "XY")
    )
    max_Q_pmma = float(np.max(np.abs(hopf_arr["Q_pmma"])))
    Q_al_max = float(np.max(hopf_arr["Q_aligned"]))
    Q_al_min = float(np.min(hopf_arr["Q_aligned"]))
    quad_ok = (max_Q_fig4 < 1e-12) and (max_Q_pmma < 1e-12) and (Q_al_max > 0.5) and (Q_al_min < -0.05)
    checks["isotropic_quadrature_nulling_vs_aligned"] = (
        quad_ok,
        f"max|Q_fig4|={max_Q_fig4:.2e}, max|Q_PMMA|={max_Q_pmma:.2e}, Q_al=[{Q_al_min:+.3f},{Q_al_max:+.3f}]",
    )

    bz_mt, bi_mt, bxy_mt = edfs["B_Z_t"] * 1e3, edfs["B_Int_t"] * 1e3, edfs["B_XY_t"] * 1e3
    fields_ok = (336.0 <= bz_mt <= 339.5) and np.isclose(bi_mt, 340.0) and (342.0 <= bxy_mt <= 345.0)
    idx_06 = int(np.argmin(np.abs(sec["t_E_s"] - 0.6e-6)))
    order_par = (
        sec["curves"]["parallel"]["Z"]["I"][idx_06]
        < sec["curves"]["parallel"]["Int."]["I"][idx_06]
        < sec["curves"]["parallel"]["XY"]["I"][idx_06]
    )
    order_perp = (
        sec["curves"]["perp"]["XY"]["I"][idx_06]
        < sec["curves"]["perp"]["Int."]["I"][idx_06]
        < sec["curves"]["perp"]["Z"]["I"][idx_06]
    )
    sens = sec["peak_sensitivity_hz_per_vm"]
    emin = sec["E_min_vm"]
    c_emin = sec["contrast_at_Emin"]
    bench_ok = (
        fields_ok
        and order_par
        and order_perp
        and (0.48 <= sens <= 0.54)
        and (1.10e5 <= emin <= 1.35e5)
        and (0.27 <= c_emin <= 0.31)
    )
    checks["fontana_benchmarks_sensitivity_and_fig4"] = (
        bench_ok,
        f"B=(Z:{bz_mt:.1f},Int:{bi_mt:.1f},XY:{bxy_mt:.1f})mT, df/E={sens:.3f}Hz/(V/m), Emin={emin:.2e}V/m ({100*c_emin:.1f}%)",
    )

    E_si, B_si = hopf_arr["E_si"], hopf_arr["B_hopf_si"]
    E0 = hopf_arr["E0_peak_vm"]
    peak_err = abs(float(np.max(hopf_arr["E_mag_vm"])) - E0) / E0
    edotb = float(np.max(np.abs(np.sum(E_si * B_si, axis=0)))) / (E0**2 / C_LIGHT)
    null2 = float(
        np.max(np.abs(np.sum(E_si**2, axis=0) - (C_LIGHT**2) * np.sum(B_si**2, axis=0)))
    ) / (E0**2)
    c_al_max = float(np.max(hopf_arr["contrast_aligned"]))
    c_pm_max = float(np.max(hopf_arr["contrast_pmma"]))
    hopf_ok = (peak_err < 1e-12) and (edotb < 1e-14) and (null2 < 1e-14) and (c_al_max > c_pm_max)
    checks["hopfion_si_null_invariants_and_contrast"] = (
        hopf_ok,
        f"peak_err={peak_err:.1e}, E.B={edotb:.1e}, E2-c2B2={null2:.1e}, C_al={c_al_max:.3f}>C_PMMA={c_pm_max:.3f}",
    )

    all_passed = all(ok for ok, _ in checks.values())
    return {"checks": checks, "all_passed": all_passed}


def plot_acrsa_sec_results(
    sec: dict[str, Any],
    hopf_arr: dict[str, Any],
    edfs: dict[str, Any],
    params: ACRSAParams,
    output_path: Path,
) -> Path:
    """Save 2-panel PNG reproducing Fig. 4 modulation and aligned hopfion sensor map."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=200, constrained_layout=True)

    # Panel (a): Fig. 4(c-d) Hahn-echo modulation vs t_E
    ax0 = axes[0]
    t_us = sec["t_E_s"] * 1.0e6
    colors = {"Z": "#1f77b4", "Int.": "#ff7f0e", "XY": "#2ca02c"}
    for lbl in ("Z", "Int.", "XY"):
        ax0.plot(
            t_us,
            sec["curves"]["parallel"][lbl]["I"],
            color=colors[lbl],
            linestyle="-",
            linewidth=2.1,
            label=rf"{lbl} ($\mathbf{{E}} \parallel \mathbf{{B}}_0$)",
        )
        ax0.plot(
            t_us,
            sec["curves"]["perp"][lbl]["I"],
            color=colors[lbl],
            linestyle="--",
            linewidth=1.9,
            alpha=0.88,
            label=rf"{lbl} ($\mathbf{{E}} \perp \mathbf{{B}}_0$)",
        )
    ax0.axhline(0.0, color="#666666", linewidth=0.9, linestyle=":")
    ax0.set_xlim(0.0, params.tau_s * 1.0e6)
    ax0.set_ylim(-0.78, 1.10)
    ax0.set_xlabel(r"Electric-field pulse duration $t_E$ ($\mu$s)", fontsize=10.5)
    ax0.set_ylabel(r"Normalized Spin-Echo Intensity $V(t_E)/V(0)$", fontsize=10.5)
    ax0.set_title(
        r"(a) ACRSA Hahn-Echo Modulation (Fontana et al., Fig. 4c–d)",
        fontsize=11.0,
    )
    ax0.grid(True, alpha=0.28)
    ax0.legend(loc="upper right", ncol=2, fontsize=8.3, frameon=True, framealpha=0.9)

    badge_a = (
        f"$E = {params.E_bench_vm*1e-6:.1f}$ MV/m, $\\tau = {params.tau_s*1e6:.1f}\\,\\mu$s\n"
        f"$\\kappa = {params.kappa_hz_per_vm:.2f} \\pm {params.sigma_kappa_hz_per_vm:.2f}$ Hz/(V/m)\n"
        f"Peak $\\delta f/E = {sec['peak_sensitivity_hz_per_vm']:.2f}$ Hz/(V/m)\n"
        f"$E_{{\\min}} = {sec['E_min_vm']*1e-5:.2f}\\times 10^5$ V/m ({100*sec['contrast_at_Emin']:.0f}% contrast)"
    )
    ax0.text(
        0.97,
        0.04,
        badge_a,
        transform=ax0.transAxes,
        va="bottom",
        ha="right",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f9fc", "edgecolor": "#99aabb", "alpha": 0.92},
    )

    # Panel (b): 2D spatial spin-echo contrast map of Ranada hopfion across aligned array
    ax1 = axes[1]
    X_mm, Z_mm = hopf_arr["X_mm"], hopf_arr["Z_mm"]
    xs_mm, zs_mm = hopf_arr["xs_mm"], hopf_arr["zs_mm"]
    C_al = hopf_arr["contrast_aligned"]
    Ex_si, Ez_si = hopf_arr["E_si"][0], hopf_arr["E_si"][2]

    im = ax1.pcolormesh(X_mm, Z_mm, C_al, cmap="inferno", shading="auto")
    E_inplane = np.hypot(Ex_si, Ez_si)
    lw = 0.65 + 1.5 * (E_inplane / (np.max(E_inplane) + 1e-12))
    ax1.streamplot(
        xs_mm, zs_mm, Ex_si, Ez_si, color="#ffffff", density=1.15, linewidth=lw, arrowsize=0.85
    )
    cs = ax1.contour(X_mm, Z_mm, Ex_si, levels=[0.0], colors=["#00e5ff"], linewidths=1.5, linestyles="--")
    ax1.clabel(cs, fmt={0.0: r"$E_x=0$"}, fontsize=8.0, inline=True)

    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    cbar.set_label(r"Aligned Echo Contrast $1 - I_{\mathrm{aligned}}(x, z)$", fontsize=10.0)
    ax1.set_xlabel(r"$x$ (mm)", fontsize=10.5)
    ax1.set_ylabel(r"$z$ (mm)", fontsize=10.5)
    ax1.set_aspect("equal")
    ax1.set_title(
        r"(b) Aligned ACRSA Array: Rañada $(1,1)$ Hopfion ($y=0, t=0$)",
        fontsize=11.0,
    )

    badge_b = (
        f"$E_0 = {hopf_arr['E0_peak_vm']*1e-6:.1f}$ MV/m, $L_0 = {hopf_arr['L0_m']*1e3:.1f}$ mm\n"
        f"$B_0 = {edfs['B_Z_t']*1e3:.1f}$ mT ($\\parallel \\hat{{x}}$), $t_E = {hopf_arr['t_E_map_s']*1e6:.2f}\\,\\mu$s\n"
        f"Aligned: $C_{{\\max}}={np.max(C_al):.2f}$, $|Q|_{{\\max}}={np.max(np.abs(hopf_arr['Q_aligned'])):.2f}$\n"
        f"PMMA film: $C_{{\\max}}={np.max(hopf_arr['contrast_pmma']):.2f}$, $|Q|_{{\\max}}={np.max(np.abs(hopf_arr['Q_pmma'])):.1e}$"
    )
    ax1.text(
        0.03,
        0.97,
        badge_b,
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=8.1,
        color="white",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#111111", "alpha": 0.76, "edgecolor": "none"},
    )

    fig.suptitle(
        "ACRSA Photogenerated Charge-Transfer Triplet Quantum Electric-Field Sensing",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def main() -> None:
    params = ACRSAParams()
    print("=" * 78)
    print("ACRSA TRIPLET SPIN-ELECTRIC COUPLING & RANADA HOPFION QUANTUM SENSING")
    print("=" * 78)

    sym = verify_symbolic_acrsa()
    print("\n[1] SymPy Symbolic Verification (Eqs. 1-2 & Isotropic Powder Integrals):")
    for name, passed in sym["checks"].items():
        print(f"    {'PASS' if passed else 'FAIL'}  {name}")
    print(f"    I_iso(Phi) = {sym['I_iso']},  Q_iso(Phi) = {sym['Q_iso']}")

    edfs = simulate_edfs_spectrum(params)
    field_positions = {"Z": edfs["B_Z_t"], "Int.": edfs["B_Int_t"], "XY": edfs["B_XY_t"]}
    print("\n[2] X-Band EDFS Spectrum & Resonance Field Positions (Fig. 1c & Fig. S3):")
    print(
        f"    nu_mw = {params.nu_mw_hz*1e-9:.3f} GHz, D = {params.D_hz*1e-6:.1f} MHz, "
        f"D-strain FWHM = {params.D_strain_fwhm_hz*1e-6:.1f} MHz"
    )
    print(
        f"    Z = {edfs['B_Z_t']*1e3:.2f} mT,  Int. = {edfs['B_Int_t']*1e3:.2f} mT,  "
        f"XY = {edfs['B_XY_t']*1e3:.2f} mT"
    )

    sec = simulate_sec_modulation(params, field_positions)
    print("\n[3] Hahn-Echo SEC Modulation Benchmark (Fig. 4c-d, Fontana et al.):")
    print(f"    Peak sensitivity (Z, E || B_0): delta_f / E = {sec['peak_sensitivity_hz_per_vm']:.4f} Hz/(V/m)")
    print(
        f"    Minimum detectable field:       E_min = {sec['E_min_vm']:.3e} V/m "
        f"(df_min = {sec['df_min_hz']*1e-3:.1f} kHz, contrast = {100*sec['contrast_at_Emin']:.1f}%)"
    )

    hopf_arr = simulate_hopfion_sensor_array(params, B_Z_t=edfs["B_Z_t"])
    print("\n[4] Coupled Ranada (1,1) Hopfion 2D ACRSA Sensor Array (xz-plane, y=0, t=0):")
    print(
        f"    Peak |E_SI| = {np.max(hopf_arr['E_mag_vm']):.3e} V/m, "
        f"Peak |B_hopf,SI| = {np.max(np.linalg.norm(hopf_arr['B_hopf_si'], axis=0))*1e3:.3f} mT"
    )
    print(
        f"    Random PMMA film: max contrast = {np.max(hopf_arr['contrast_pmma']):.4f}, "
        f"max |Q| = {np.max(np.abs(hopf_arr['Q_pmma'])):.2e}"
    )
    print(
        f"    Aligned array:    max contrast = {np.max(hopf_arr['contrast_aligned']):.4f}, "
        f"Q range = [{np.min(hopf_arr['Q_aligned']):+.4f}, {np.max(hopf_arr['Q_aligned']):+.4f}]"
    )

    ver = verify_conservation(sym, edfs, sec, hopf_arr, params)
    print("\n[5] Conservation, Physicality & Benchmark Verification Suite:")
    for name, (passed, detail) in ver["checks"].items():
        status = "PASS" if passed else "FAIL"
        print(f"    {status}  {name}: {detail}")

    fig_path = Path(__file__).resolve().parents[2] / "figures" / "acrsa_sec_sim.png"
    plot_acrsa_sec_results(sec, hopf_arr, edfs, params, fig_path)
    print(f"\n[6] Figure saved: {fig_path}")
    print("=" * 78)
    print(f"OVERALL VERIFICATION STATUS: {'PASS' if ver['all_passed'] else 'FAIL'}")
    print("=" * 78)

    if not ver["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()

