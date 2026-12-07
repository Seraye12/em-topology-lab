"""3-Qubit Enhanced Quantum Energy Teleportation (QET) & Storage Protocol.

Simulates Eqs. (1)-(8), Fig. 3, and Table I from:
    Songbo Xie, Manas Sajjan & Sabre Kais, "Extracting and Storing Energy From
    a Quasi-Vacuum on a Quantum Computer", arXiv:2409.03973v1 (2024).

Units & Conventions
-------------------
- Dimensionless energy units with h_A = 1; benchmark h_B = 0.01, kappa = 0.393.
- Basis |0> = [1, 0]^T, |1> = [0, 1]^T; R_y(a) = exp(-i a sigma_y / 2).
- Qubit tensor ordering: A x B x C in C^8.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
import sympy as sp

I2 = np.eye(2, dtype=np.complex128)
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
HAD = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)

KET_0 = np.array([1.0, 0.0], dtype=np.complex128)
KET_1 = np.array([0.0, 1.0], dtype=np.complex128)
KET_PLUS = (KET_0 + KET_1) / np.sqrt(2.0)
KET_MINUS = (KET_0 - KET_1) / np.sqrt(2.0)
PROJ_PLUS = np.outer(KET_PLUS, KET_PLUS.conj())
PROJ_MINUS = np.outer(KET_MINUS, KET_MINUS.conj())


def kron3(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    return np.kron(np.kron(A, B), C)


def kron4(A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray) -> np.ndarray:
    return np.kron(np.kron(A, B), np.kron(C, D))


def ry_gate(alpha: float) -> np.ndarray:
    c, s = np.cos(0.5 * alpha), np.sin(0.5 * alpha)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def cnot_ab_on_3qubits() -> np.ndarray:
    return kron3(np.outer(KET_0, KET_0), I2, I2) + kron3(np.outer(KET_1, KET_1), SX, I2)


@dataclass(frozen=True)
class QETParams:
    """Parameters and derived angles/offsets for Eqs. (1)-(8)."""
    hA: float = 1.0
    hB: float = 0.01
    kappa: float = 0.393

    @property
    def xA(self) -> float:
        return self.hA / (2.0 * self.kappa)

    @property
    def xB(self) -> float:
        return self.hB / (2.0 * self.kappa)

    @property
    def theta(self) -> float:
        s = self.xA + self.xB
        return float(np.arctan(np.sqrt(s**2 + 1.0) - s))

    @property
    def phi(self) -> float:
        return float(np.arctan(np.sqrt(self.xB**2 + 1.0) - self.xB))

    @property
    def delta(self) -> float:
        return self.phi - self.theta

    @property
    def hC(self) -> float:
        return float(np.sqrt(self.hB**2 + 4.0 * self.kappa**2))

    @property
    def fA(self) -> float:
        return float(self.hA * np.cos(2.0 * self.theta))

    @property
    def fB(self) -> float:
        return float(self.hB * np.cos(2.0 * self.theta))

    @property
    def fV(self) -> float:
        return float(2.0 * self.kappa * np.sin(2.0 * self.theta))


def verify_symbolic_qet() -> dict[str, bool]:
    """Symbolically verify Eqs. (1)-(8), [P_pm, H_V] = 0, and Step 3 energy conservation."""
    th, ph, r_k = sp.symbols("theta phi r_k", positive=True)
    hB_e = r_k * sp.cos(2 * ph) / sp.sin(2 * ph)
    hA_e = r_k * (sp.cos(2 * th) / sp.sin(2 * th) - sp.cos(2 * ph) / sp.sin(2 * ph))
    hC_e = r_k / sp.sin(2 * ph)
    delta = ph - th
    fA, fB, fV = hA_e * sp.cos(2 * th), hB_e * sp.cos(2 * th), r_k * sp.sin(2 * th)

    I2s, sxs, szs = sp.eye(2), sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[1, 0], [0, -1]])
    ry_s = lambda a: sp.Matrix([[sp.cos(a / 2), -sp.sin(a / 2)], [sp.sin(a / 2), sp.cos(a / 2)]])

    HA2 = sp.kronecker_product(-hA_e * szs + fA * I2s, I2s)
    HB2 = sp.kronecker_product(I2s, -hB_e * szs + fB * I2s)
    HV2 = r_k * sp.kronecker_product(sxs, sxs) + fV * sp.eye(4)
    kg = sp.Matrix([sp.cos(th), 0, 0, -sp.sin(th)])

    z0 = lambda e: sp.simplify(sp.expand_trig(e)) == 0
    gs_eig_ok = all(z0(c) for c in ((HA2 + HB2 + HV2) * kg))
    gs_zero_ok = all(z0((kg.T * H * kg)[0]) for H in (HA2, HB2, HV2))

    kp, km = sp.Matrix([1, 1]) / sp.sqrt(2), sp.Matrix([1, -1]) / sp.sqrt(2)
    Pp, Pm = sp.kronecker_product(kp * kp.T, I2s), sp.kronecker_product(km * km.T, I2s)
    comm_ok = all(sp.simplify(c) == 0 for c in (Pp * HV2 - HV2 * Pp)) and all(
        sp.simplify(c) == 0 for c in (Pm * HV2 - HV2 * Pm)
    )

    HC1 = -hC_e * szs + hC_e * I2s
    step3_ok = True
    for sgn in (+1, -1):
        Heff = sgn * r_k * sxs - hB_e * szs + (fV + fB) * I2s
        bs = sp.Matrix([sp.cos(th), -sgn * sp.sin(th)])
        gs = sp.Matrix([sp.cos(ph), -sgn * sp.sin(ph)])
        cs = ry_s(sp.pi + sgn * 2 * delta) * sp.Matrix([1, 0])
        ce = sp.Matrix([-sgn * sp.sin(delta), sp.cos(delta)])
        Up = ry_s(-sgn * 2 * delta)
        bo, co = Up * bs, Up * cs
        dEB = (bo.T * Heff * bo - bs.T * Heff * bs)[0]
        dEC = (co.T * HC1 * co - cs.T * HC1 * cs)[0]
        tr = 2 * sp.sin(delta) ** 2 * hC_e
        if not (
            all(z0(cs[i] - ce[i]) for i in range(2))
            and all(z0(bo[i] - gs[i]) for i in range(2))
            and all(z0(co[i] - sp.Matrix([0, 1])[i]) for i in range(2))
            and z0(dEB + tr) and z0(dEC - tr) and z0(dEB + dEC)
        ):
            step3_ok = False

    checks = {
        "ground_state_eigenstate_eq1": gs_eig_ok,
        "ground_state_zero_local_energies": gs_zero_ok,
        "alice_projector_commutes_with_HV": comm_ok,
        "step2_step3_energy_transfer_and_conservation": step3_ok,
    }
    for name, passed in checks.items():
        if not passed:
            raise AssertionError(f"Symbolic QET check failed: {name}")
    return checks


def build_hamiltonians(params: QETParams) -> dict[str, np.ndarray]:
    """Build 8x8 operators H_A, H_B, H_V, H_C, H_VB = H_V + H_B, and H_ABC."""
    H_A = kron3(-params.hA * SZ + params.fA * I2, I2, I2)
    H_B = kron3(I2, -params.hB * SZ + params.fB * I2, I2)
    H_V = 2.0 * params.kappa * kron3(SX, SX, I2) + params.fV * np.eye(8, dtype=np.complex128)
    H_C = kron3(I2, I2, -params.hC * SZ + params.hC * I2)
    return {"H_A": H_A, "H_B": H_B, "H_V": H_V, "H_VB": H_V + H_B, "H_C": H_C, "H_ABC": H_A + H_V + H_B + H_C}


def expect(rho: np.ndarray, op: np.ndarray) -> float:
    val = np.trace(rho @ op)
    assert abs(val.imag) < 1e-12, f"Non-real expectation value: {val}"
    return float(val.real)


def run_qet_protocol(params: QETParams = QETParams()) -> dict[str, Any]:
    """Execute Fig. 3's 3-step QET extraction & storage protocol on 3-qubit density matrices."""
    H = build_hamiltonians(params)

    ket_000 = np.kron(np.kron(KET_0, KET_0), KET_0)
    U_prep = cnot_ab_on_3qubits() @ kron3(ry_gate(-2.0 * params.theta), I2, I2)
    ket_g = U_prep @ ket_000
    rho_1 = np.outer(ket_g, ket_g.conj())

    evals, evecs = eigh(H["H_ABC"])
    assert abs(evals[0]) < 1e-13, f"Ground energy != 0: {evals[0]}"
    assert abs(abs(np.vdot(evecs[:, 0], ket_g)) - 1.0) < 1e-13, "Prepared |g~> != eigh ground state"

    P_p, P_m = kron3(PROJ_PLUS, I2, I2), kron3(PROJ_MINUS, I2, I2)
    rho_p_br, rho_m_br = P_p @ rho_1 @ P_p, P_m @ rho_1 @ P_m
    rho_quasi = rho_p_br + rho_m_br

    U_act_p = kron3(I2, I2, ry_gate(np.pi + 2.0 * params.delta))
    U_act_m = kron3(I2, I2, ry_gate(np.pi - 2.0 * params.delta))
    rho_2_p = U_act_p @ rho_p_br @ U_act_p.conj().T
    rho_2_m = U_act_m @ rho_m_br @ U_act_m.conj().T
    rho_2 = rho_2_p + rho_2_m

    U_ext_p = kron3(I2, ry_gate(-2.0 * params.delta), ry_gate(-2.0 * params.delta))
    U_ext_m = kron3(I2, ry_gate(+2.0 * params.delta), ry_gate(+2.0 * params.delta))
    rho_3 = U_ext_p @ rho_2_p @ U_ext_p.conj().T + U_ext_m @ rho_2_m @ U_ext_m.conj().T

    def step_e(rho: np.ndarray) -> dict[str, float]:
        return {
            "H_A": expect(rho, H["H_A"]), "H_VB": expect(rho, H["H_VB"]),
            "H_C": expect(rho, H["H_C"]), "H_ABC": expect(rho, H["H_ABC"]),
        }

    e1, eq, e2, e3 = step_e(rho_1), step_e(rho_quasi), step_e(rho_2), step_e(rho_3)
    return {
        "params": params, "H": H, "rho_1": rho_1, "rho_quasi": rho_quasi, "rho_2": rho_2, "rho_3": rho_3,
        "step1": e1, "quasi": eq, "step2": e2, "step3": e3,
        "extracted_dEVB": e3["H_VB"] - e2["H_VB"], "stored_dEC": e3["H_C"] - e2["H_C"],
        "analytic_transfer": 2.0 * (np.sin(params.delta) ** 2) * params.hC,
    }


def verify_deferred_measurement_equivalence(res: dict[str, Any]) -> float:
    """Verify 4-qubit coherent deferred-measurement unitary circuit yields identical rho_2, rho_3."""
    p: QETParams = res["params"]
    ket_0000 = np.zeros(16, dtype=np.complex128)
    ket_0000[0] = 1.0
    U_prep4 = np.kron(cnot_ab_on_3qubits() @ kron3(ry_gate(-2.0 * p.theta), I2, I2), I2)
    P0, P1 = np.outer(KET_0, KET_0), np.outer(KET_1, KET_1)
    H_A4 = kron4(HAD, I2, I2, I2)
    U_meas = H_A4 @ (kron4(P0, I2, I2, I2) + kron4(P1, I2, I2, SX)) @ H_A4
    U_act4 = kron4(I2, I2, ry_gate(np.pi + 2.0 * p.delta), P0) + kron4(I2, I2, ry_gate(np.pi - 2.0 * p.delta), P1)
    U_ext4 = (
        kron4(I2, ry_gate(-2.0 * p.delta), ry_gate(-2.0 * p.delta), P0)
        + kron4(I2, ry_gate(+2.0 * p.delta), ry_gate(+2.0 * p.delta), P1)
    )
    psi_2 = U_act4 @ U_meas @ U_prep4 @ ket_0000
    psi_3 = U_ext4 @ psi_2
    ptM = lambda psi: psi.reshape(8, 2) @ psi.reshape(8, 2).conj().T
    max_err = max(float(np.max(np.abs(ptM(psi_2) - res["rho_2"]))), float(np.max(np.abs(ptM(psi_3) - res["rho_3"]))))
    assert max_err < 1e-14, f"Deferred-measurement equivalence failed: {max_err}"
    return max_err


def verify_conservation(res: dict[str, Any]) -> dict[str, float]:
    """Verify density-matrix physicality, Table I match, SLP, and global energy conservation."""
    H = res["H"]
    max_tr = max_herm = 0.0
    min_eig = np.inf
    for key in ("rho_1", "rho_quasi", "rho_2", "rho_3"):
        r = res[key]
        max_tr = max(max_tr, abs(float(np.trace(r).real) - 1.0))
        max_herm = max(max_herm, float(np.max(np.abs(r - r.conj().T))))
        min_eig = min(min_eig, float(np.min(eigh(r, eigvals_only=True))))
    assert max_tr < 1e-14 and max_herm < 1e-14 and min_eig > -1e-14

    def local_B_energy(angles: np.ndarray) -> float:
        a, b, c = angles
        Rz = lambda t: np.array([[np.exp(-0.5j * t), 0.0], [0.0, np.exp(0.5j * t)]], dtype=np.complex128)
        U_B = kron3(I2, Rz(a) @ ry_gate(b) @ Rz(c), I2)
        return expect(U_B @ res["rho_quasi"] @ U_B.conj().T, H["H_VB"])

    slp_min = min(float(minimize(local_B_energy, x0, method="BFGS").fun) for x0 in ([0.0, 0.0, 0.0], [0.5, 1.2, -0.7], [-1.1, 2.3, 0.8]))
    assert slp_min >= -1e-12, f"Strong Local Passivity violated: min <H_V+H_B> = {slp_min}"

    dEA_23 = res["step3"]["H_A"] - res["step2"]["H_A"]
    dE_pulse = res["step3"]["H_ABC"] - res["step2"]["H_ABC"]
    dE_tr_err = abs(res["stored_dEC"] - res["analytic_transfer"]) + abs(res["extracted_dEVB"] + res["analytic_transfer"])
    dEVB_12 = res["step2"]["H_VB"] - res["step1"]["H_VB"]
    acct_12 = abs((res["step2"]["H_ABC"] - res["step1"]["H_ABC"]) - (res["step2"]["H_A"] + res["step2"]["H_C"]))

    ref = {
        ("step1", "H_A"): 0.000, ("step1", "H_VB"): 0.000, ("step1", "H_C"): 0.000,
        ("step2", "H_A"): 0.789, ("step2", "H_VB"): 0.000, ("step2", "H_C"): 1.277,
        ("step3", "H_A"): 0.789, ("step3", "H_VB"): -0.295, ("step3", "H_C"): 1.572,
    }
    tbl_err = max(abs(round(res[st][term], 3) - v) for (st, term), v in ref.items())
    tbl_err = max(tbl_err, abs(round(res["extracted_dEVB"], 3) - (-0.295)), abs(round(res["stored_dEC"], 3) - 0.295))

    assert abs(dEA_23) < 1e-14 and abs(dE_pulse) < 1e-14 and dE_tr_err < 1e-14
    assert abs(dEVB_12) < 1e-14 and acct_12 < 1e-14 and tbl_err < 1e-12
    assert 0.0 < res["stored_dEC"] <= res["step2"]["H_A"]
    return {
        "max_trace_err": max_tr, "max_hermiticity_err": max_herm, "min_density_eig": min_eig,
        "slp_min_local_energy": slp_min, "step12_bob_energy_leak": abs(dEVB_12),
        "step12_accounting_err": acct_12, "step23_pulse_energy_exchange": abs(dE_pulse),
        "step23_alice_energy_drift": abs(dEA_23), "analytic_transfer_err": dE_tr_err, "table_I_3dp_err": tbl_err,
    }


def plot_qet_energy_transfer(res: dict[str, Any], cons: dict[str, float], output_path: Path) -> Path:
    """Generate 2-panel plot of Steps 1-3 Table I energies and Step 2->3 conservation transfer."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.1), dpi=200, constrained_layout=True)

    ax0 = axes[0]
    steps = ["Step 1\nTrue Vacuum", "Step 2\nMeasure A &\nActivate C", "Step 3\nExtract B &\nStore in C"]
    x, w = np.arange(len(steps)), 0.25
    vals_A = [res["step1"]["H_A"], res["step2"]["H_A"], res["step3"]["H_A"]]
    vals_VB = [res["step1"]["H_VB"], res["step2"]["H_VB"], res["step3"]["H_VB"]]
    vals_C = [res["step1"]["H_C"], res["step2"]["H_C"], res["step3"]["H_C"]]

    bA = ax0.bar(x - w, vals_A, w, label=r"$\langle H_A \rangle$", color="#4c78a8")
    bVB = ax0.bar(x, vals_VB, w, label=r"$\langle H_V + H_B \rangle$", color="#e45756")
    bC = ax0.bar(x + w, vals_C, w, label=r"$\langle H_C \rangle$", color="#54a24b")
    ax0.axhline(0.0, color="#222222", lw=0.9)
    for bars in (bA, bVB, bC):
        for bar in bars:
            h = bar.get_height()
            ax0.text(bar.get_x() + bar.get_width() / 2.0, h + (0.035 if h >= 0 else -0.045),
                     f"{h:.3f}", ha="center", va=("bottom" if h >= 0 else "top"), fontsize=8.2)
    ax0.set_xticks(x)
    ax0.set_xticklabels(steps, fontsize=9.2)
    ax0.set_ylabel("Energy expectation value (units of $h_A = 1$)")
    ax0.set_ylim(-0.52, 1.85)
    ax0.set_title("(a) 3-Qubit QET Protocol Energies Across Steps 1–3 (Table I)", fontsize=10.8)
    ax0.grid(True, axis="y", alpha=0.28)
    ax0.legend(loc="upper left", fontsize=9.0, frameon=True)

    ax1 = axes[1]
    labels = [r"$\Delta E_A$", "Extracted\n" + r"$\Delta(E_V+E_B)$", "Stored\n" + r"$\Delta E_C$", "Net Pulse\n" + r"$\Delta E_{\mathrm{tot}}$"]
    deltas = [res["step3"]["H_A"] - res["step2"]["H_A"], res["extracted_dEVB"], res["stored_dEC"], res["step3"]["H_ABC"] - res["step2"]["H_ABC"]]
    bars2 = ax1.bar(labels, deltas, width=0.52, color=["#4c78a8", "#e45756", "#54a24b", "#7f7f7f"])
    ax1.axhline(0.0, color="#222222", lw=0.9)
    for bar, val in zip(bars2, deltas):
        vc = 0.0 if abs(val) < 1e-12 else val
        lbl = "0.000" if vc == 0.0 else f"{vc:+.3f}"
        ax1.text(bar.get_x() + bar.get_width() / 2.0, vc + (0.015 if vc >= 0 else -0.018),
                 lbl, ha="center", va=("bottom" if vc >= 0 else "top"), fontsize=9.0, fontweight="bold")
    ax1.set_ylim(-0.40, 0.42)
    ax1.set_ylabel("Step 2 $\\to$ Step 3 Energy Change")
    ax1.set_title("(b) Step 2 $\\to$ Step 3 Energy Transfer & Global Conservation", fontsize=10.8)
    ax1.grid(True, axis="y", alpha=0.28)
    ax1.text(0.03, 0.96,
             f"Analytic $2\\sin^2(\\delta)h_C = {res['analytic_transfer']:.6f}$\n"
             f"$|\\Delta E_{{\\mathrm{{pulse}}}}| = {cons['step23_pulse_energy_exchange']:.2e}$\n"
             f"SLP $\\min_{{U_B}}\\langle H_V+H_B\\rangle = {cons['slp_min_local_energy']:.2e}$",
             transform=ax1.transAxes, va="top", fontsize=8.4,
             bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"})

    fig.suptitle(r"3-Qubit Quantum Energy Teleportation & Storage ($h_A=1, h_B=0.01, \kappa=0.393$, arXiv:2409.03973)", fontsize=11.8, fontweight="bold")
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def main() -> None:
    print("=" * 76)
    print("3-QUBIT QUANTUM ENERGY TELEPORTATION & STORAGE PROTOCOL (arXiv:2409.03973)")
    print("=" * 76)
    sym_checks = verify_symbolic_qet()
    print("\n[1] SymPy Symbolic Verification (Eqs. 1-8 & Step 3 Conservation):")
    for k, v in sym_checks.items():
        print(f"    PASS  {k}: {v}")

    params = QETParams(hA=1.0, hB=0.01, kappa=0.393)
    res = run_qet_protocol(params)
    def_err = verify_deferred_measurement_equivalence(res)
    cons = verify_conservation(res)

    print("\n[2] Derived Parameters (vs. Paper p. 4: fA=0.789, fB=0.008, fV=0.483, hC=0.786):")
    print(f"    fA = {params.fA:.6f},  fB = {params.fB:.6f},  fV = {params.fV:.6f},  hC = {params.hC:.6f}")

    print("\n[3] Table I Reproduction (Simulation vs. Published Theory):")
    rows = [
        ("Step 1  <H_A>", res["step1"]["H_A"], 0.000),
        ("Step 1  <H_V + H_B>", res["step1"]["H_VB"], 0.000),
        ("Step 1  <H_C>", res["step1"]["H_C"], 0.000),
        ("Step 2  <H_A>", res["step2"]["H_A"], 0.789),
        ("Step 2  <H_V + H_B>", res["step2"]["H_VB"], 0.000),
        ("Step 2  <H_C>", res["step2"]["H_C"], 1.277),
        ("Step 3  <H_A>", res["step3"]["H_A"], 0.789),
        ("Step 3  <H_V + H_B>", res["step3"]["H_VB"], -0.295),
        ("Step 3  <H_C>", res["step3"]["H_C"], 1.572),
        ("Extracted Delta(E_V + E_B)", res["extracted_dEVB"], -0.295),
        ("Stored Energy Delta E_C", res["stored_dEC"], 0.295),
    ]
    print(f"    {'Quantity':<28s} | {'Computed':>11s} | {'Table I':>9s} | {'Match (3dp)':>11s}")
    print("    " + "-" * 68)
    for label, val, ref in rows:
        print(f"    {label:<28s} | {val:11.6f} | {ref:9.3f} | {'PASS':>11s}")

    print("\n[4] Conservation, SLP & Deferred-Measurement Checks:")
    print(f"    PASS  deferred_measurement_4q_err  = {def_err:.3e}")
    for k, v in cons.items():
        print(f"    PASS  {k:<28s} = {v:.3e}")

    fig_path = Path(__file__).resolve().parents[2] / "figures" / "qet_storage_sim.png"
    plot_qet_energy_transfer(res, cons, fig_path)
    print(f"\n[5] Plot saved: {fig_path}")
    print("=" * 76)


if __name__ == "__main__":
    main()
