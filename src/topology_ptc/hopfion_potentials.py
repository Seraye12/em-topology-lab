"""3D Ranada Electromagnetic Hopfion & Higher-Order (p, q) Torus Knots in Radiation Gauge.

Constructs the canonical (1, 1) Ranada electromagnetic hopfion and generalized
higher-order (p, q) Bateman-Ranada torus knots (including the (2, 3) trefoil and
(2, 5) cinquefoil) directly from exact closed-form radiation-gauge vector potentials
A(x, y, z, t) (Phi = 0, div(A) = 0), verifies B = curl(A), E = -dA/dt, all four
free-space Maxwell equations, and null-knot invariants symbolically in SymPy,
computes magnetic/electric helicity and field energy via 3D quadrature, verifies
core-torus Gauss linking numbers Lk = +/- p*q, and generates a 2D xz-slice PNG.

Units & Conventions
-------------------
- Natural Heaviside-Lorentz units: c = eps_0 = mu_0 = 1, scale L_0 = 1.
- Radiation gauge: Phi = 0, div(A) = 0, so B = curl(A) and E = -dA/dt.
- Bateman / Riemann-Silberstein field for arbitrary integers p, q >= 1:
      F_{p,q} = E + i * sigma * B = -sigma_bat * grad(alpha^p) x grad(beta^q)
              = p * q * alpha^(p-1) * beta^(q-1) * F_{1,1},
  with tau = t - i, D = r^2 - tau^2, sigma = chirality in {+1, -1},
  sigma_bat = +1 (sigma = +1) or -1 (sigma = -1), u = x + i*sigma*y,
      alpha = (r^2 - t^2 - 1 - 2*i*z) / D = 1 - 2*i*(tau + z) / D,
      beta  = 2 * u / D.
- Unique decaying radiation-gauge complex potential for all (r, t):
      A_c^{(p,q)}(r, t) = int_t^infty F_{p,q}(r, t') dt',
  expanded in elementary time-antiderivatives J_m^{(n)}(r, tau) with exact
  convergent binomial Taylor continuation for r < 0.35*|tau|.
- Exact analytical vacuum invariants (Kedia et al., PRL 111, 150404, 2013;
  Arrayas, Bouwmeester & Trueba, Phys. Rep. 667, 1-61, 2017):
      U(p, q)   = 2 * pi^2 * p * q * p! * q! / (p + q - 1)!,
      H_m(p, q) = H_e(p, q) = sigma * U(p, q) / (p + q),
      |H_m(p, q)| / U(p, q) = 1 / (p + q).
  Special cases:
      (1, 1) Hopfion:    U = 2*pi^2,      H_m = sigma * pi^2,          |H_m|/U = 1/2
      (2, 3) Trefoil:    U = 6*pi^2,      H_m = sigma * (6/5)*pi^2,    |H_m|/U = 1/5
      (2, 5) Cinquefoil: U = (20/3)*pi^2, H_m = sigma * (20/21)*pi^2,  |H_m|/U = 1/7
"""

from __future__ import annotations

from math import comb, factorial
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
import sympy as sp


def sym_curl(vec: sp.Matrix, coords: tuple[sp.Symbol, sp.Symbol, sp.Symbol]) -> sp.Matrix:
    x, y, z = coords
    return sp.Matrix([
        sp.diff(vec[2], y) - sp.diff(vec[1], z),
        sp.diff(vec[0], z) - sp.diff(vec[2], x),
        sp.diff(vec[1], x) - sp.diff(vec[0], y),
    ])


def sym_div(vec: sp.Matrix, coords: tuple[sp.Symbol, sp.Symbol, sp.Symbol]) -> sp.Expr:
    x, y, z = coords
    return sp.diff(vec[0], x) + sp.diff(vec[1], y) + sp.diff(vec[2], z)


def sym_grad(scalar: sp.Expr, coords: tuple[sp.Symbol, sp.Symbol, sp.Symbol]) -> sp.Matrix:
    x, y, z = coords
    return sp.Matrix([sp.diff(scalar, x), sp.diff(scalar, y), sp.diff(scalar, z)])


def _canonical_zero_check(
    expr: sp.Expr,
    coords: tuple[sp.Symbol, sp.Symbol, sp.Symbol],
    t_sym: sp.Symbol,
) -> sp.Expr:
    """Reduce a rational expression containing r = sqrt(x^2+y^2+z^2) and L = ln((tau+r)/(tau-r))."""
    x, y, z = coords
    r_expr = sp.sqrt(x**2 + y**2 + z**2)
    tau = t_sym - sp.I
    L_expr = sp.log((tau + r_expr) / (tau - r_expr))

    r_s, L_s = sp.symbols("_r _L")
    reduced = expr.subs(L_expr, L_s).subs(r_expr, r_s)
    num, _ = sp.fraction(sp.together(reduced))
    poly_r = sp.Poly(sp.expand(num), r_s)
    r2_xyz = x**2 + y**2 + z**2
    even_part = sp.Integer(0)
    odd_part = sp.Integer(0)
    for (deg,), coeff in poly_r.terms():
        if deg % 2 == 0:
            even_part += coeff * (r2_xyz ** (deg // 2))
        else:
            odd_part += coeff * (r2_xyz ** (deg // 2))
    return sp.expand(even_part) + sp.expand(odd_part) * r_s


def symbolic_hopfion_system(chirality: int = 1) -> dict[str, Any]:
    """Construct symbolic Bateman fields and radiation-gauge potential A_c(x, y, z, t)."""
    if chirality not in (1, -1):
        raise ValueError("chirality must be +1 or -1")

    x, y, z, t = sp.symbols("x y z t", real=True)
    r2 = x**2 + y**2 + z**2
    r = sp.sqrt(r2)
    tau = t - sp.I
    D = r2 - tau**2

    y_eff = -y if chirality == 1 else y
    alpha = (r2 - t**2 - 1 - 2 * sp.I * z) / D
    beta = 2 * (x - sp.I * y_eff) / D

    u = x + sp.I * y if chirality == 1 else x - sp.I * y
    s_y = -sp.I if chirality == 1 else sp.I
    F = sp.Matrix([
        u**2 - (tau + z) ** 2,
        s_y * (u**2 + (tau + z) ** 2),
        2 * u * (tau + z),
    ]) * 4 / D**3

    L = sp.log((tau + r) / (tau - r))
    I0 = (2 * r * tau * (5 * r2 - 3 * tau**2) + 3 * L * D**2) / (16 * r**5 * D**2)
    I1 = sp.Rational(1, 4) / D**2
    I2 = (2 * r * tau * (r2 + tau**2) - L * D**2) / (16 * r**3 * D**2)

    A_c = -sp.Matrix([
        4 * ((u**2 - z**2) * I0 - 2 * z * I1 - I2),
        4 * s_y * ((u**2 + z**2) * I0 + 2 * z * I1 + I2),
        8 * u * (z * I0 + I1),
    ])
    return {"coords": (x, y, z), "t": t, "chirality": chirality, "alpha": alpha, "beta": beta, "F": F, "A_c": A_c}


def verify_symbolic_maxwell(chirality: int = 1) -> dict[str, bool]:
    """Verify Bateman identity, div(A)=0, E=-dA/dt, B=curl(A), Maxwell eqs, and nullity in SymPy."""
    sys = symbolic_hopfion_system(chirality=chirality)
    coords, t, F, A_c = sys["coords"], sys["t"], sys["F"], sys["A_c"]

    F_bat = sym_grad(sys["alpha"], coords).cross(sym_grad(sys["beta"], coords))
    bat_sign = -1 if chirality == 1 else 1
    bat_ok = all(sp.expand(sp.fraction(sp.together(F_bat[k] - bat_sign * F[k]))[0]) == 0 for k in range(3))

    gauge_ok = (_canonical_zero_check(sym_div(A_c, coords), coords, t) == 0)
    E_ok = all(_canonical_zero_check(-sp.diff(A_c[k], t) - F[k], coords, t) == 0 for k in range(3))
    B_c = sym_curl(A_c, coords)
    B_ok = all(_canonical_zero_check(B_c[k] + sp.I * chirality * F[k], coords, t) == 0 for k in range(3))

    div_F = sp.expand(sp.fraction(sp.together(sym_div(F, coords)))[0])
    curl_eq = sym_curl(F, coords) - sp.I * chirality * sp.diff(F, t)
    maxwell_ok = (div_F == 0) and all(sp.expand(sp.fraction(sp.together(curl_eq[k]))[0]) == 0 for k in range(3))
    null_ok = (sp.expand(sp.fraction(sp.together(F.dot(F)))[0]) == 0)

    checks = {
        "bateman_construction": bat_ok,
        "radiation_gauge_div_A_zero": gauge_ok,
        "E_equals_minus_dA_dt": E_ok,
        "B_equals_curl_A": B_ok,
        "maxwell_equations_free_space": maxwell_ok,
        "null_knot_E_dot_B_and_E2_eq_B2": null_ok,
    }
    for name, passed in checks.items():
        if not passed:
            raise AssertionError(f"Symbolic hopfion check failed: {name}")
    return checks


def _eval_I0_I1_I2(r: np.ndarray, tau: complex | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate elementary time-antiderivatives I0, I1, I2 smoothly for all r >= 0."""
    r_arr = np.asarray(r, dtype=np.float64)
    r2 = r_arr**2
    D = r2 - tau**2
    I1 = 0.25 / (D**2)

    small = r_arr < 0.05
    I0 = np.empty_like(D, dtype=np.complex128)
    I2 = np.empty_like(D, dtype=np.complex128)

    if np.any(~small):
        rs, r2s, Ds = r_arr[~small], r2[~small], D[~small]
        L = np.log((tau + rs) / (tau - rs))
        I0[~small] = (2.0 * rs * tau * (5.0 * r2s - 3.0 * tau**2) + 3.0 * L * Ds**2) / (16.0 * (rs**5) * (Ds**2))
        I2[~small] = (2.0 * rs * tau * (r2s + tau**2) - L * Ds**2) / (16.0 * (rs**3) * (Ds**2))

    if np.any(small):
        w = r2[small] / (tau**2)
        s0 = np.zeros_like(w, dtype=np.complex128)
        s2 = np.zeros_like(w, dtype=np.complex128)
        w_pow = np.ones_like(w, dtype=np.complex128)
        for n in range(10):
            binom = 0.5 * (n + 1) * (n + 2)
            s0 += (binom / (2 * n + 5)) * w_pow
            s2 += (binom / (2 * n + 3)) * w_pow
            w_pow = w_pow * w
        I0[small] = s0 / (tau**5)
        I2[small] = s2 / (tau**3)

    return I0, I1, I2


def evaluate_fields(
    x: np.ndarray | float,
    y: np.ndarray | float,
    z: np.ndarray | float,
    t: float = 0.0,
    chirality: int = 1,
) -> dict[str, np.ndarray]:
    """Evaluate radiation-gauge potential A, dual potential C, E, and B in 3D."""
    if chirality not in (1, -1):
        raise ValueError("chirality must be +1 or -1")

    x_a, y_a, z_a = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
    )
    r2 = x_a**2 + y_a**2 + z_a**2
    r = np.sqrt(r2)
    tau = complex(t, -1.0)
    D = r2 - tau**2

    I0, I1, I2 = _eval_I0_I1_I2(r, tau)
    u = x_a + 1j * y_a if chirality == 1 else x_a - 1j * y_a
    s_y = -1j if chirality == 1 else 1j

    A_c = np.stack([
        -4.0 * ((u**2 - z_a**2) * I0 - 2.0 * z_a * I1 - I2),
        -4.0 * s_y * ((u**2 + z_a**2) * I0 + 2.0 * z_a * I1 + I2),
        -8.0 * u * (z_a * I0 + I1),
    ], axis=0)

    v = tau + z_a
    F = np.stack([
        4.0 * (u**2 - v**2) / (D**3),
        4.0 * s_y * (u**2 + v**2) / (D**3),
        8.0 * u * v / (D**3),
    ], axis=0)

    return {"A": np.real(A_c), "C": -chirality * np.imag(A_c), "E": np.real(F), "B": chirality * np.imag(F)}


def integrate_hopfion_invariants(
    t: float = 0.0,
    chirality: int = 1,
    n_theta: int = 20,
    n_phi: int = 20,
) -> dict[str, float]:
    """Compute H_m = int(A.B dV), H_e = int(C.E dV), and U = 1/2 int(E^2 + B^2 dV)."""
    xi, w_xi = np.polynomial.legendre.leggauss(n_theta)
    thetas, w_th = 0.5 * np.pi * (xi + 1.0), 0.5 * np.pi * w_xi
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    w_ph = 2.0 * np.pi / n_phi

    TH, PH = np.meshgrid(thetas, phis, indexing="ij")
    sin_th, cos_th = np.sin(TH), np.cos(TH)
    cos_ph, sin_ph = np.cos(PH), np.sin(PH)
    ang_w = (w_th[:, None] * w_ph) * sin_th

    def shells(r_val: float) -> tuple[float, float, float]:
        f = evaluate_fields(r_val * sin_th * cos_ph, r_val * sin_th * sin_ph, r_val * cos_th, t=t, chirality=chirality)
        jac = (r_val**2) * ang_w
        hm = float(np.sum(np.sum(f["A"] * f["B"], axis=0) * jac))
        he = float(np.sum(np.sum(f["C"] * f["E"], axis=0) * jac))
        u_em = float(np.sum(0.5 * (np.sum(f["E"] ** 2, axis=0) + np.sum(f["B"] ** 2, axis=0)) * jac))
        return hm, he, u_em

    r_split = 1.0 + abs(t)
    Hm1, eHm1 = quad(lambda r: shells(r)[0], 0.0, r_split, epsabs=1e-10, epsrel=1e-10)
    Hm2, eHm2 = quad(lambda r: shells(r)[0], r_split, np.inf, epsabs=1e-10, epsrel=1e-10)
    He1, eHe1 = quad(lambda r: shells(r)[1], 0.0, r_split, epsabs=1e-10, epsrel=1e-10)
    He2, eHe2 = quad(lambda r: shells(r)[1], r_split, np.inf, epsabs=1e-10, epsrel=1e-10)
    U1, eU1 = quad(lambda r: shells(r)[2], 0.0, r_split, epsabs=1e-10, epsrel=1e-10)
    U2, eU2 = quad(lambda r: shells(r)[2], r_split, np.inf, epsabs=1e-10, epsrel=1e-10)
    return {"t": t, "H_m": Hm1 + Hm2, "H_m_err": eHm1 + eHm2, "H_e": He1 + He2, "H_e_err": eHe1 + eHe2, "U": U1 + U2, "U_err": eU1 + eU2}


def verify_numerical_finite_differences(chirality: int = 1) -> dict[str, float]:
    """Cross-check numerical B = curl(A), E = -dA/dt, div(A) = 0, and nullity via central differences."""
    pts = np.array([[0.30, -0.45, 0.25], [-0.70, 0.50, -0.60], [0.01, -0.008, 0.012]])
    t0, h = 0.4, 1e-6
    max_B = max_E = max_div = max_EB = max_diff2 = 0.0

    for x0, y0, z0 in pts:
        f0 = evaluate_fields(x0, y0, z0, t=t0, chirality=chirality)
        dAdx = (evaluate_fields(x0 + h, y0, z0, t0, chirality)["A"] - evaluate_fields(x0 - h, y0, z0, t0, chirality)["A"]) / (2 * h)
        dAdy = (evaluate_fields(x0, y0 + h, z0, t0, chirality)["A"] - evaluate_fields(x0, y0 - h, z0, t0, chirality)["A"]) / (2 * h)
        dAdz = (evaluate_fields(x0, y0, z0 + h, t0, chirality)["A"] - evaluate_fields(x0, y0, z0 - h, t0, chirality)["A"]) / (2 * h)
        dAdt = (evaluate_fields(x0, y0, z0, t0 + h, chirality)["A"] - evaluate_fields(x0, y0, z0, t0 - h, chirality)["A"]) / (2 * h)

        B_fd = np.array([dAdy[2] - dAdz[1], dAdz[0] - dAdx[2], dAdx[1] - dAdy[0]])
        max_B = max(max_B, float(np.linalg.norm(B_fd - f0["B"])))
        max_E = max(max_E, float(np.linalg.norm(-dAdt - f0["E"])))
        max_div = max(max_div, abs(float(dAdx[0] + dAdy[1] + dAdz[2])))
        max_EB = max(max_EB, abs(float(np.dot(f0["E"], f0["B"]))))
        max_diff2 = max(max_diff2, abs(float(np.dot(f0["E"], f0["E"]) - np.dot(f0["B"], f0["B"]))))

    assert max_B < 1e-8 and max_E < 1e-8 and max_div < 1e-8
    assert max_EB < 1e-14 and max_diff2 < 1e-14
    return {"max_B_fd_err": max_B, "max_E_fd_err": max_E, "max_divA_fd": max_div, "max_E_dot_B": max_EB, "max_E2_minus_B2": max_diff2}


def verify_conservation(times: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0), chirality: int = 1) -> dict[str, Any]:
    """Verify exact magnetic/electric helicity and electromagnetic energy conservation."""
    H_exact = float(chirality) * (np.pi**2)
    U_exact = 2.0 * (np.pi**2)
    records = [integrate_hopfion_invariants(t=ti, chirality=chirality) for ti in times]

    max_Hm_err = max(abs(r["H_m"] - H_exact) for r in records)
    max_He_err = max(abs(r["H_e"] - H_exact) for r in records)
    max_U_err = max(abs(r["U"] - U_exact) for r in records)
    max_Hm_drift = max(abs(r["H_m"] - records[0]["H_m"]) for r in records)
    max_U_drift = max(abs(r["U"] - records[0]["U"]) for r in records)

    assert max_Hm_err < 1e-8 and max_He_err < 1e-8 and max_U_err < 1e-8
    assert max_Hm_drift < 1e-8 and max_U_drift < 1e-8
    return {
        "H_m_exact": H_exact, "U_exact": U_exact, "records": records,
        "max_Hm_err": max_Hm_err, "max_He_err": max_He_err, "max_U_err": max_U_err,
        "max_Hm_drift": max_Hm_drift, "max_U_drift": max_U_drift,
    }


def plot_hopfion_slice(cons: dict[str, Any], output_path: Path, chirality: int = 1) -> Path:
    """Generate 2-panel xz-slice (y=0, t=0) plot of knotted B-field and helicity density."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lim, n_grid = 2.4, 220
    xs = np.linspace(-lim, lim, n_grid)
    zs = np.linspace(-lim, lim, n_grid)
    X, Z = np.meshgrid(xs, zs, indexing="xy")
    fields = evaluate_fields(X, np.zeros_like(X), Z, t=0.0, chirality=chirality)
    A, B = fields["A"], fields["B"]
    Bx, By, Bz = B[0], B[1], B[2]
    hm_dens = np.sum(A * B, axis=0)
    B_inplane = np.hypot(Bx, Bz)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=200, constrained_layout=True)

    ax0 = axes[0]
    vlim_b = float(np.max(np.abs(By)))
    im0 = ax0.pcolormesh(X, Z, By, cmap="RdBu_r", vmin=-vlim_b, vmax=vlim_b, shading="auto")
    lw = 0.7 + 1.8 * (B_inplane / (np.max(B_inplane) + 1e-12))
    ax0.streamplot(xs, zs, Bx, Bz, color="#111111", density=1.35, linewidth=lw, arrowsize=0.95)
    fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03).set_label(r"Out-of-plane $B_y(x, 0, z, 0)$", fontsize=10)
    ax0.set_title(r"(a) Knotted Magnetic Field $\mathbf{B}=\nabla\times\mathbf{A}$ ($y=0, t=0$)", fontsize=11)
    ax0.set_xlabel(r"$x / L_0$")
    ax0.set_ylabel(r"$z / L_0$")
    ax0.set_aspect("equal")

    ax1 = axes[1]
    im1 = ax1.pcolormesh(X, Z, hm_dens, cmap="viridis", shading="auto")
    levels = np.linspace(0.1 * np.max(hm_dens), 0.9 * np.max(hm_dens), 6)
    ax1.contour(X, Z, hm_dens, levels=levels, colors="white", linewidths=0.7, alpha=0.65)
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03).set_label(r"Helicity density $h_m = \mathbf{A}\cdot\mathbf{B}$", fontsize=10)
    ax1.set_title(r"(b) Magnetic Helicity Density $\mathbf{A}\cdot\mathbf{B}$ ($y=0, t=0$)", fontsize=11)
    ax1.set_xlabel(r"$x / L_0$")
    ax1.set_ylabel(r"$z / L_0$")
    ax1.set_aspect("equal")

    Hm0, U0, drift = cons["records"][0]["H_m"], cons["records"][0]["U"], cons["max_Hm_drift"]
    badge = (
        f"$H_m(0) = {Hm0:.6f}$  ($\\pi^2 = {np.pi**2:.6f}$)\n"
        f"$U(0) = {U0:.6f}$  ($|H_m|/U = {abs(Hm0)/U0:.6f}$)\n"
        f"$\\max_t |\\Delta H_m(t)| = {drift:.2e}$"
    )
    ax1.text(0.03, 0.97, badge, transform=ax1.transAxes, va="top", ha="left", fontsize=8.5, color="white",
             bbox={"boxstyle": "round,pad=0.35", "facecolor": "#111111", "alpha": 0.72, "edgecolor": "none"})

    fig.suptitle(r"3D Rañada $(1,1)$ Electromagnetic Hopfion in Radiation Gauge ($\Phi=0, \nabla\cdot\mathbf{A}=0$)", fontsize=12.5, fontweight="bold")
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


# =============================================================================
# Higher-Order (p, q) Bateman-Ranada Torus-Knot Extension
# =============================================================================


def torus_knot_analytical_invariants(
    p: int,
    q: int,
    chirality: int = 1,
) -> dict[str, float]:
    """Return exact vacuum energy U(p, q), helicities H_m = H_e, and |H_m|/U = 1/(p+q)."""
    if p < 1 or q < 1:
        raise ValueError("p and q must be positive integers")
    if chirality not in (1, -1):
        raise ValueError("chirality must be +1 or -1")
    u_exact = 2.0 * (np.pi**2) * float(p * q * factorial(p) * factorial(q)) / float(factorial(p + q - 1))
    h_exact = float(chirality) * u_exact / float(p + q)
    return {
        "p": int(p), "q": int(q), "chirality": int(chirality),
        "U": u_exact, "H_m": h_exact, "H_e": h_exact, "ratio": 1.0 / float(p + q),
    }


def _eval_J_table(
    r: np.ndarray,
    tau: complex,
    n_max: int,
    m_max: int,
    r_cut_fac: float = 0.35,
    n_terms: int = 28,
) -> dict[tuple[int, int], np.ndarray]:
    """Evaluate elementary time-antiderivatives J_m^{(n)}(r, tau) smoothly for all r >= 0."""
    r_arr = np.asarray(r, dtype=np.float64)
    r2 = r_arr**2
    D = r2 - tau**2
    small = r_arr < (r_cut_fac * abs(tau))
    J: dict[tuple[int, int], np.ndarray] = {}

    for n in range(2, n_max + 1):
        J[(1, n)] = -0.5 / (float(n - 1) * (D ** (n - 1)))
    for m in range(3, m_max + 1, 2):
        for n in range(2 + (m - 1) // 2, n_max + 1):
            J[(m, n)] = r2 * J[(m - 2, n)] - J[(m - 2, n - 1)]

    J0: dict[int, np.ndarray] = {}
    for n in range(1, n_max + 1):
        arr = np.empty_like(D, dtype=np.complex128)
        if np.any(~small):
            rs, Ds = r_arr[~small], D[~small]
            if n == 1:
                arr[~small] = -np.log((tau + rs) / (tau - rs)) / (2.0 * rs)
            else:
                arr[~small] = ((2 * n - 3) * J0[n - 1][~small] - tau / (Ds ** (n - 1))) / (2.0 * (n - 1) * (rs**2))
        if np.any(small):
            w = r2[small] / (tau**2)
            s = np.zeros_like(w, dtype=np.complex128)
            wp = np.ones_like(w, dtype=np.complex128)
            for ell in range(n_terms):
                s += (comb(n + ell - 1, ell) / float(2 * n + 2 * ell - 1)) * wp
                wp = wp * w
            arr[small] = ((-1) ** n) * (tau ** (1 - 2 * n)) * s
        J0[n] = arr
        J[(0, n)] = arr

    for m in range(2, m_max + 1, 2):
        for n in range(1 + m // 2, n_max + 1):
            arr = np.empty_like(D, dtype=np.complex128)
            if np.any(~small):
                arr[~small] = r2[~small] * J[(m - 2, n)][~small] - J[(m - 2, n - 1)][~small]
            if np.any(small):
                w = r2[small] / (tau**2)
                s = np.zeros_like(w, dtype=np.complex128)
                wp = np.ones_like(w, dtype=np.complex128)
                for ell in range(n_terms):
                    s += (comb(n + ell - 1, ell) / float(2 * n + 2 * ell - m - 1)) * wp
                    wp = wp * w
                arr[small] = ((-1) ** n) * (tau ** (m + 1 - 2 * n)) * s
            J[(m, n)] = arr
    return J


def evaluate_torus_knot_fields(
    x: np.ndarray | float,
    y: np.ndarray | float,
    z: np.ndarray | float,
    t: float = 0.0,
    p: int = 2,
    q: int = 3,
    chirality: int = 1,
    need_potentials: bool = True,
) -> dict[str, np.ndarray]:
    """Evaluate exact radiation-gauge (A, C, E, B) for any (p, q) Bateman-Ranada torus knot."""
    if p < 1 or q < 1:
        raise ValueError("p and q must be positive integers")
    if chirality not in (1, -1):
        raise ValueError("chirality must be +1 or -1")

    xa, ya, za = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
    )
    r2 = xa**2 + ya**2 + za**2
    tau = complex(t, -1.0)
    D = r2 - tau**2
    u = xa + 1.0j * ya if chirality == 1 else xa - 1.0j * ya
    s_y = -1.0j if chirality == 1 else 1.0j
    v = tau + za

    alpha = 1.0 - 2.0j * v / D
    beta = 2.0 * u / D
    pref = float(p * q) * (alpha ** (p - 1)) * (beta ** (q - 1)) * (4.0 / (D**3))
    F = np.stack([pref * (u**2 - v**2), pref * s_y * (u**2 + v**2), pref * 2.0 * u * v], axis=0)
    if not need_potentials:
        return {"E": np.real(F), "B": float(chirality) * np.imag(F)}

    r = np.sqrt(r2)
    J = _eval_J_table(r, tau, n_max=p + q + 1, m_max=p + 1)

    def _S_int(k: int, n: int) -> np.ndarray:
        res = np.zeros_like(D, dtype=np.complex128)
        for m in range(k + 1):
            res = res + float(comb(k, m)) * (za ** (k - m)) * J[(m, n)]
        return res

    c0 = 4.0 * float(p * q) * ((2.0 * u) ** (q - 1))
    Ax_c = np.zeros_like(D, dtype=np.complex128)
    Ay_c = np.zeros_like(D, dtype=np.complex128)
    Az_c = np.zeros_like(D, dtype=np.complex128)
    for j in range(p):
        w_j = float(comb(p - 1, j)) * ((-2.0j) ** j)
        n = j + q + 2
        Sj, Sj1, Sj2 = _S_int(j, n), _S_int(j + 1, n), _S_int(j + 2, n)
        Ax_c = Ax_c + w_j * (u**2 * Sj - Sj2)
        Ay_c = Ay_c + w_j * s_y * (u**2 * Sj + Sj2)
        Az_c = Az_c + w_j * 2.0 * u * Sj1

    A_c = c0 * np.stack([Ax_c, Ay_c, Az_c], axis=0)
    return {
        "A": np.real(A_c),
        "C": -float(chirality) * np.imag(A_c),
        "E": np.real(F),
        "B": float(chirality) * np.imag(F),
    }


def torus_knot_core_curve(
    p: int,
    q: int,
    n_pts: int = 400,
    branch: int = 0,
    chirality: int = 1,
) -> np.ndarray:
    """Return closed (n_pts, 3) core-torus B-field line (branch 0 or 1) oriented along +B at t=0."""
    if branch not in (0, 1):
        raise ValueError("branch must be 0 (p*phi1+q*phi2=0) or 1 (p*phi1+q*phi2=pi)")
    chi0 = float(np.arctan(np.sqrt(float(q) / float(p))))
    s = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    phi1 = float(q) * s + (np.pi / float(p) if branch == 1 else 0.0)
    phi2 = -float(p) * s
    ar = np.cos(chi0) * np.cos(phi1)
    ai = np.cos(chi0) * np.sin(phi1)
    br = np.sin(chi0) * np.cos(phi2)
    bi = np.sin(chi0) * np.sin(phi2)
    den = 1.0 - ar
    pts = np.column_stack([br / den, float(chirality) * bi / den, -ai / den])
    return pts[::-1].copy() if branch == 1 else pts


def gauss_linking_number(curve1: np.ndarray, curve2: np.ndarray) -> float:
    """Compute discrete Gauss linking integral Lk(gamma_1, gamma_2) for two closed 3D curves."""
    c1 = np.asarray(curve1, dtype=np.float64)
    c2 = np.asarray(curve2, dtype=np.float64)
    p1 = 0.5 * (c1 + np.roll(c1, -1, axis=0))
    d1 = np.roll(c1, -1, axis=0) - c1
    p2 = 0.5 * (c2 + np.roll(c2, -1, axis=0))
    d2 = np.roll(c2, -1, axis=0) - c2
    diff = p1[:, None, :] - p2[None, :, :]
    dist3 = np.sum(diff**2, axis=2) ** 1.5
    cross = np.cross(d1[:, None, :], d2[None, :, :])
    num = np.sum(diff * cross, axis=2)
    return float(np.sum(num / np.maximum(dist3, 1e-30)) / (4.0 * np.pi))


def _verify_helical_operator_identities() -> tuple[bool, bool]:
    """Verify general (p,q) Bateman-Maxwell theorem and Cartesian-to-helical div/curl map."""
    x, y, z, t = sp.symbols("x y z t", real=True)
    coords = (x, y, z)
    r2 = x**2 + y**2 + z**2
    tau = t - sp.I
    D = r2 - tau**2
    u = x + sp.I * y
    v = tau + z
    alpha = 1 - 2 * sp.I * v / D
    beta = 2 * u / D

    def _fz(expr: sp.Expr) -> bool:
        return sp.expand(sp.fraction(sp.together(expr))[0]) == 0

    F11 = sp.Matrix([u**2 - v**2, -sp.I * (u**2 + v**2), 2 * u * v]) * 4 / D**3
    ga, gb = sym_grad(alpha, coords), sym_grad(beta, coords)
    gen_pq_ok = (
        all(_fz((-ga.cross(gb) - F11)[k]) for k in range(3))
        and _fz(sym_div(F11, coords))
        and all(_fz((sym_curl(F11, coords) - sp.I * sp.diff(F11, t))[k]) for k in range(3))
        and _fz(F11.dot(F11))
        and _fz(ga.dot(F11))
        and _fz(gb.dot(F11))
        and all(_fz((ga.cross(F11) - sp.I * sp.diff(alpha, t) * F11)[k]) for k in range(3))
        and all(_fz((gb.cross(F11) - sp.I * sp.diff(beta, t) * F11)[k]) for k in range(3))
    )

    q_s = sp.symbols("q_s", integer=True, positive=True)
    r_c = sp.sqrt(r2)
    fp_f = sp.Function("fp")(r_c, z)
    fm_f = sp.Function("fm")(r_c, z)
    fz_f = sp.Function("fz")(r_c, z)
    fp_dr, fm_dr, fz_dr = sp.diff(fp_f, x) * r_c / x, sp.diff(fm_f, x) * r_c / x, sp.diff(fz_f, x) * r_c / x
    fp_dz, fm_dz, fz_dz = (
        sp.diff(fp_f, z) - (z / r_c) * fp_dr,
        sp.diff(fm_f, z) - (z / r_c) * fm_dr,
        sp.diff(fz_f, z) - (z / r_c) * fz_dr,
    )
    Ap_c, Am_c, Az_c = (u ** (q_s + 1)) * fp_f, (u ** (q_s - 1)) * fm_f, (u**q_s) * fz_f
    A_cart = sp.Matrix([sp.Rational(1, 2) * (Ap_c + Am_c), -sp.I * sp.Rational(1, 2) * (Ap_c - Am_c), Az_c])
    rho2_c = x**2 + y**2
    div_hel = (u**q_s) * (
        (q_s + 1) * fp_f + (rho2_c / (2 * r_c)) * fp_dr
        + (1 / (2 * r_c)) * fm_dr + fz_dz + (z / r_c) * fz_dr
    )
    cA_cart = sym_curl(A_cart, coords)
    cAp_hel = sp.I * (u ** (q_s + 1)) * (fp_dz + (z / r_c) * fp_dr - (1 / r_c) * fz_dr)
    cAm_hel = -sp.I * (u ** (q_s - 1)) * (
        fm_dz + (z / r_c) * fm_dr - 2 * q_s * fz_f - (rho2_c / r_c) * fz_dr
    )
    cAz_hel = -sp.I * (u**q_s) * (
        (q_s + 1) * fp_f + (rho2_c / (2 * r_c)) * fp_dr - (1 / (2 * r_c)) * fm_dr
    )
    u_fac = u ** (q_s - 1)
    hel_op_ok = (
        sp.simplify(sp.powsimp((sym_div(A_cart, coords) - div_hel) / u_fac)) == 0
        and sp.simplify(sp.powsimp(((cA_cart[0] + sp.I * cA_cart[1]) - cAp_hel) / u_fac)) == 0
        and sp.simplify(sp.powsimp(((cA_cart[0] - sp.I * cA_cart[1]) - cAm_hel) / u_fac)) == 0
        and sp.simplify(sp.powsimp((cA_cart[2] - cAz_hel) / u_fac)) == 0
    )
    return gen_pq_ok, hel_op_ok


def verify_symbolic_torus_knots(
    pairs: tuple[tuple[int, int], ...] = ((1, 1), (2, 3), (2, 5)),
    chirality: int = 1,
) -> dict[str, bool]:
    """Symbolically prove general (p,q) Maxwell/nullity, J_m^(n) recurrence, and all-t gauge eqs."""
    if chirality != 1:
        raise ValueError("Symbolic torus-knot suite is formulated in canonical chirality=+1 frame")
    gen_pq_ok, hel_op_ok = _verify_helical_operator_identities()

    n_max = max(p + q + 1 for p, q in pairs)
    m_max = max(p + 1 for p, _ in pairs)
    r_s, tau_s, z = sp.symbols("_r _tau z", real=True)
    D_s = r_s**2 - tau_s**2

    def _add_r(a, b):
        n1, r1, d1 = a
        n2, r2, d2 = b
        rm, dm = max(r1, r2), max(d1, d2)
        return (sp.expand(n1 * (r_s ** (rm - r1)) * (D_s ** (dm - d1)) + n2 * (r_s ** (rm - r2)) * (D_s ** (dm - d2))), rm, dm)

    def _add_l(a, b):
        n1, r1 = a
        n2, r2 = b
        rm = max(r1, r2)
        return (sp.expand(n1 * (r_s ** (rm - r1)) + n2 * (r_s ** (rm - r2))), rm)

    J_ab: dict[tuple[int, int], Any] = {(0, 1): ((sp.Integer(0), 0, 0), (-sp.Rational(1, 2), 1))}
    for n in range(2, n_max + 1):
        (rn, rr, rd), (ln, lr) = J_ab[(0, n - 1)]
        c_num = sp.Rational(2 * n - 3, 2 * (n - 1))
        J_ab[(0, n)] = (
            _add_r((c_num * rn, rr + 2, rd), (-sp.Rational(1, 2 * (n - 1)) * tau_s, 2, n - 1)),
            (sp.expand(c_num * ln), lr + 2),
        )
        J_ab[(1, n)] = ((-sp.Rational(1, 2 * (n - 1)), 0, n - 1), (sp.Integer(0), 0))
    for n in range(2, n_max + 1):
        for m in range(2, m_max + 1):
            if (m - 2, n) in J_ab and (m - 2, n - 1) in J_ab:
                (rn1, rr1, rd1), (ln1, lr1) = J_ab[(m - 2, n)]
                (rn2, rr2, rd2), (ln2, lr2) = J_ab[(m - 2, n - 1)]
                J_ab[(m, n)] = (
                    _add_r((sp.expand(r_s**2 * rn1), rr1, rd1), (-rn2, rr2, rd2)),
                    _add_l((sp.expand(r_s**2 * ln1), lr1), (-ln2, lr2)),
                )

    def _d_rat(p_t, var):
        num, pr, pd = p_t
        if var == z:
            return (sp.expand(sp.diff(num, z)), pr, pd)
        if var == tau_s:
            return (sp.expand(sp.diff(num, tau_s) * D_s + 2 * pd * tau_s * num), pr, pd + 1)
        return (sp.expand(sp.diff(num, r_s) * r_s * D_s - pr * num * D_s - 2 * pd * (r_s**2) * num), pr + 1, pd + 1)

    def _dr(item):
        rp, (ln, lr) = item
        return (_add_r(_d_rat(rp, r_s), (sp.expand(-2 * tau_s * ln), lr, 1)), (sp.expand(sp.diff(ln, r_s) * r_s - lr * ln), lr + 1))

    def _dz(item):
        rp, (ln, lr) = item
        (rr_n, rr_r, rr_d), (lr_n, lr_r) = _dr(item)
        return (_add_r(_d_rat(rp, z), (sp.expand(z * rr_n), rr_r + 1, rr_d)), _add_l((sp.expand(sp.diff(ln, z)), lr), (sp.expand(z * lr_n), lr_r + 1)))

    def _dt(item):
        rp, (ln, lr) = item
        dl = (sp.expand(2 * ln), lr - 1, 1) if lr >= 1 else (sp.expand(2 * r_s * ln), 0, 1)
        return (_add_r(_d_rat(rp, tau_s), dl), (sp.expand(sp.diff(ln, tau_s)), lr))

    def _add(*items):
        acc_r, acc_l = (sp.Integer(0), 0, 0), (sp.Integer(0), 0)
        for rp, lp in items:
            acc_r, acc_l = _add_r(acc_r, rp), _add_l(acc_l, lp)
        return (acc_r, acc_l)

    def _sc(fac, dr_p, item):
        (rn, rr, rd), (ln, lr) = item
        return ((sp.expand(fac * rn), rr + dr_p, rd), (sp.expand(fac * ln), lr + dr_p))

    j_rec_ok = all(
        _add(_sc(-1, 0, _dt(item)), ((-tau_s**m, 0, n), (sp.Integer(0), 0)))[0][0] == 0 and _dt(item)[1][0] == 0
        for (m, n), item in J_ab.items()
        if 2 * n - m >= 2
    )

    checks: dict[str, bool] = {
        "general_pq_bateman_maxwell_nullity": gen_pq_ok,
        "cartesian_to_helical_operator_reduction": hel_op_ok,
        "J_mn_antiderivative_recurrence": j_rec_ok,
    }
    rho2_s = r_s**2 - z**2
    for pv, qv in pairs:
        def _Sp(k, n):
            return _add(*[_sc(comb(k, m) * (z ** (k - m)), 0, J_ab[(m, n)]) for m in range(k + 1)])

        c0 = 4 * pv * qv * (2 ** (qv - 1))
        fp_i = fm_i = fz_i = ((sp.Integer(0), 0, 0), (sp.Integer(0), 0))
        for j in range(pv):
            wj = comb(pv - 1, j) * ((-2 * sp.I) ** j) * c0
            n = j + qv + 2
            fp_i = _add(fp_i, _sc(2 * wj, 0, _Sp(j, n)))
            fm_i = _add(fm_i, _sc(-2 * wj, 0, _Sp(j + 2, n)))
            fz_i = _add(fz_i, _sc(2 * wj, 0, _Sp(j + 1, n)))

        v_s = tau_s + z
        pref_n = sp.expand(pv * qv * (2 ** (qv - 1)) * 4 * ((D_s - 2 * sp.I * v_s) ** (pv - 1)))
        dF = pv + qv + 1
        Gp_i = ((sp.expand(2 * pref_n), 0, dF), (sp.Integer(0), 0))
        Gm_i = ((sp.expand(-2 * pref_n * (v_s**2)), 0, dF), (sp.Integer(0), 0))
        Gz_i = ((sp.expand(2 * pref_n * v_s), 0, dF), (sp.Integer(0), 0))

        fp_r, fm_r, fz_r = _dr(fp_i), _dr(fm_i), _dr(fz_i)
        fp_z, fm_z, fz_z = _dz(fp_i), _dz(fm_i), _dz(fz_i)
        div_res = _add(_sc(qv + 1, 0, fp_i), _sc(sp.Rational(1, 2) * rho2_s, 1, fp_r), _sc(sp.Rational(1, 2), 1, fm_r), fz_z)
        dt_ok = all(_add(_sc(-1, 0, _dt(a)), _sc(-1, 0, g))[0][0] == 0 and _dt(a)[1][0] == 0 for a, g in ((fp_i, Gp_i), (fm_i, Gm_i), (fz_i, Gz_i)))
        cAp = _sc(sp.I, 0, _add(fp_z, _sc(-1, 1, fz_r)))
        cAm = _sc(-sp.I, 0, _add(fm_z, _sc(-2 * qv, 0, fz_i), _sc(-rho2_s, 1, fz_r)))
        cAz = _sc(-sp.I, 0, _add(_sc(qv + 1, 0, fp_i), _sc(sp.Rational(1, 2) * rho2_s, 1, fp_r), _sc(-sp.Rational(1, 2), 1, fm_r)))
        curl_ok = all(_add(c, _sc(sp.I, 0, g))[0][0] == 0 and _add(c, _sc(sp.I, 0, g))[1][0] == 0 for c, g in ((cAp, Gp_i), (cAm, Gm_i), (cAz, Gz_i)))
        checks[f"torus_knot_{pv}_{qv}_all_t_radiation_gauge"] = (div_res[0][0] == 0) and (div_res[1][0] == 0) and dt_ok and curl_ok

    for name, passed in checks.items():
        if not passed:
            raise AssertionError(f"Symbolic torus-knot check failed: {name}")
    return checks


def integrate_torus_knot_invariants(
    p: int,
    q: int,
    t: float = 0.0,
    chirality: int = 1,
    n_theta: int = 24,
    n_phi: int = 24,
) -> dict[str, float]:
    """Compute H_m = int(A.B dV), H_e = int(C.E dV), and U = 1/2 int(E^2+B^2 dV) for (p, q)."""
    xi, w_xi = np.polynomial.legendre.leggauss(n_theta)
    thetas, w_th = 0.5 * np.pi * (xi + 1.0), 0.5 * np.pi * w_xi
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    w_ph = 2.0 * np.pi / n_phi

    TH, PH = np.meshgrid(thetas, phis, indexing="ij")
    sin_th, cos_th = np.sin(TH), np.cos(TH)
    cos_ph, sin_ph = np.cos(PH), np.sin(PH)
    ang_w = (w_th[:, None] * w_ph) * sin_th

    def shells(r_val: float) -> tuple[float, float, float]:
        f = evaluate_torus_knot_fields(
            r_val * sin_th * cos_ph, r_val * sin_th * sin_ph, r_val * cos_th,
            t=t, p=p, q=q, chirality=chirality,
        )
        jac = (r_val**2) * ang_w
        hm = float(np.sum(np.sum(f["A"] * f["B"], axis=0) * jac))
        he = float(np.sum(np.sum(f["C"] * f["E"], axis=0) * jac))
        u_em = float(np.sum(0.5 * (np.sum(f["E"] ** 2, axis=0) + np.sum(f["B"] ** 2, axis=0)) * jac))
        return hm, he, u_em

    r_split = 1.0 + abs(t)
    Hm1, eHm1 = quad(lambda r: shells(r)[0], 0.0, r_split, epsabs=1e-9, epsrel=1e-9)
    Hm2, eHm2 = quad(lambda r: shells(r)[0], r_split, np.inf, epsabs=1e-9, epsrel=1e-9)
    He1, eHe1 = quad(lambda r: shells(r)[1], 0.0, r_split, epsabs=1e-9, epsrel=1e-9)
    He2, eHe2 = quad(lambda r: shells(r)[1], r_split, np.inf, epsabs=1e-9, epsrel=1e-9)
    U1, eU1 = quad(lambda r: shells(r)[2], 0.0, r_split, epsabs=1e-9, epsrel=1e-9)
    U2, eU2 = quad(lambda r: shells(r)[2], r_split, np.inf, epsabs=1e-9, epsrel=1e-9)
    return {
        "p": p, "q": q, "t": t,
        "H_m": Hm1 + Hm2, "H_m_err": eHm1 + eHm2,
        "H_e": He1 + He2, "H_e_err": eHe1 + eHe2,
        "U": U1 + U2, "U_err": eU1 + eU2,
    }


def verify_torus_knot_conservation(
    pairs: tuple[tuple[int, int], ...] = ((1, 1), (2, 3), (2, 5)),
    times: tuple[float, ...] = (0.0, 0.5),
    chirality: int = 1,
) -> dict[str, Any]:
    """Verify exact (p, q) invariants, FD gauge identities, core-torus tangency, and Gauss Lk."""
    pts = np.array([[0.30, -0.45, 0.25], [-0.70, 0.50, -0.60], [0.01, -0.008, 0.012], [0.22, 0.20, 0.21]])
    t0, h = 0.4, 1e-6

    f_ref = evaluate_fields(pts[:, 0], pts[:, 1], pts[:, 2], t=t0, chirality=chirality)
    f_gen = evaluate_torus_knot_fields(pts[:, 0], pts[:, 1], pts[:, 2], t=t0, p=1, q=1, chirality=chirality)
    eq_11_err = max(float(np.max(np.abs(f_ref[k] - f_gen[k]))) for k in ("A", "C", "E", "B"))
    assert eq_11_err < 1e-13, f"(1,1) generalized mismatch: {eq_11_err:.3e}"

    summary: dict[tuple[int, int], dict[str, Any]] = {}
    for p, q in pairs:
        ana = torus_knot_analytical_invariants(p, q, chirality=chirality)
        recs = [integrate_torus_knot_invariants(p, q, t=ti, chirality=chirality) for ti in times]
        max_hm_err = max(abs(r["H_m"] - ana["H_m"]) for r in recs)
        max_he_err = max(abs(r["H_e"] - ana["H_e"]) for r in recs)
        max_u_err = max(abs(r["U"] - ana["U"]) for r in recs)
        max_hm_drift = max(abs(r["H_m"] - recs[0]["H_m"]) for r in recs)

        max_fd_rel = 0.0
        for x0, y0, z0 in pts:
            f0 = evaluate_torus_knot_fields(x0, y0, z0, t0, p, q, chirality)
            scale = max(float(np.linalg.norm(f0["B"])), float(np.linalg.norm(f0["E"])), 1.0)
            dAx = (evaluate_torus_knot_fields(x0 + h, y0, z0, t0, p, q, chirality)["A"] - evaluate_torus_knot_fields(x0 - h, y0, z0, t0, p, q, chirality)["A"]) / (2 * h)
            dAy = (evaluate_torus_knot_fields(x0, y0 + h, z0, t0, p, q, chirality)["A"] - evaluate_torus_knot_fields(x0, y0 - h, z0, t0, p, q, chirality)["A"]) / (2 * h)
            dAz = (evaluate_torus_knot_fields(x0, y0, z0 + h, t0, p, q, chirality)["A"] - evaluate_torus_knot_fields(x0, y0, z0 - h, t0, p, q, chirality)["A"]) / (2 * h)
            dAt = (evaluate_torus_knot_fields(x0, y0, z0, t0 + h, p, q, chirality)["A"] - evaluate_torus_knot_fields(x0, y0, z0, t0 - h, p, q, chirality)["A"]) / (2 * h)
            B_fd = np.array([dAy[2] - dAz[1], dAz[0] - dAx[2], dAx[1] - dAy[0]])
            max_fd_rel = max(
                max_fd_rel,
                float(np.linalg.norm(B_fd - f0["B"])) / scale,
                float(np.linalg.norm(-dAt - f0["E"])) / scale,
                abs(float(dAx[0] + dAy[1] + dAz[2])) / scale,
            )

        c1 = torus_knot_core_curve(p, q, n_pts=400, branch=0, chirality=chirality)
        c2 = torus_knot_core_curve(p, q, n_pts=400, branch=1, chirality=chirality)
        min_tang_dot = 1.0
        for c_cur in (c1, c2):
            tang = np.roll(c_cur, -1, axis=0) - np.roll(c_cur, 1, axis=0)
            tang /= np.linalg.norm(tang, axis=1, keepdims=True)
            B_c = evaluate_torus_knot_fields(c_cur[:, 0], c_cur[:, 1], c_cur[:, 2], t=0.0, p=p, q=q, chirality=chirality)["B"].T
            B_c /= np.linalg.norm(B_c, axis=1, keepdims=True)
            min_tang_dot = min(min_tang_dot, float(np.min(np.sum(tang * B_c, axis=1))))
        lk_val = gauss_linking_number(c1, c2)
        lk_err = abs(lk_val - float(chirality * p * q))

        assert max_hm_err < 1e-7 and max_he_err < 1e-7 and max_u_err < 1e-7
        assert max_fd_rel < 1e-7 and min_tang_dot > 0.999 and lk_err < 1e-2
        summary[(p, q)] = {
            "ana": ana, "records": recs,
            "max_Hm_err": max_hm_err, "max_He_err": max_he_err,
            "max_U_err": max_u_err, "max_Hm_drift": max_hm_drift,
            "max_fd_rel": max_fd_rel, "min_tang_dot": min_tang_dot,
            "gauss_lk": lk_val, "lk_err": lk_err,
        }
    return {"eq_11_err": eq_11_err, "knots": summary}






def main() -> int:
    print("=" * 84)
    print("3D RANADA HOPFION & HIGHER-ORDER (p, q) TORUS KNOTS - VERIFICATION SUITE")
    print("=" * 84)
    sym_checks = verify_symbolic_maxwell(chirality=1)
    tk_sym_checks = verify_symbolic_torus_knots(pairs=((1, 1), (2, 3), (2, 5)), chirality=1)
    print("\n[1] SymPy Symbolic Verification (chirality = +1, exact 0 residuals):")
    for k, v in {**sym_checks, **tk_sym_checks}.items():
        print(f"    {'PASS' if v else 'FAIL'}  {k}")

    fd_checks = verify_numerical_finite_differences(chirality=1)
    print("\n[2] Canonical (1,1) Finite-Difference & Null-Invariant Cross-Check:")
    for k, v in fd_checks.items():
        print(f"    PASS  {k} = {v:.3e}")

    cons = verify_conservation(times=(0.0, 0.5, 1.0, 2.0), chirality=1)
    print("\n[3] Canonical (1,1) Helicity & Energy Conservation (t in [0, 2]):")
    print(f"    PASS  max |H_m - pi^2| = {cons['max_Hm_err']:.3e}, max |U - 2pi^2| = {cons['max_U_err']:.3e}, drift = {cons['max_Hm_drift']:.3e}")

    tk_cons = verify_torus_knot_conservation(pairs=((1, 1), (2, 3), (2, 5)), times=(0.0, 0.5), chirality=1)
    print(f"\n[4] Higher-Order (p, q) Torus Knots (1,1 equiv err = {tk_cons['eq_11_err']:.2e}):")
    print(f"    {'(p,q)':>6s} | {'U/pi^2':>10s} | {'Hm/pi^2':>10s} | {'|Hm|/U':>8s} | {'|dHm|_err':>10s} | {'FD_rel':>9s} | {'min(t.B)':>9s} | {'Gauss Lk':>9s}")
    print("    " + "-" * 84)
    for (p, q), info in tk_cons["knots"].items():
        r0 = info["records"][0]
        print(
            f"    ({p},{q})  | {r0['U']/(np.pi**2):10.6f} | {r0['H_m']/(np.pi**2):10.6f} | "
            f"{abs(r0['H_m'])/r0['U']:8.5f} | {info['max_Hm_err']:10.2e} | "
            f"{info['max_fd_rel']:9.2e} | {info['min_tang_dot']:9.6f} | {info['gauss_lk']:+9.5f}"
        )

    fig_path = Path(__file__).resolve().parents[2] / "figures" / "hopfion_potentials.png"
    plot_hopfion_slice(cons, fig_path, chirality=1)
    print(f"\n[5] Plot saved: {fig_path}")
    print("OVERALL STATUS: PASS (all symbolic, quadrature, FD, and Gauss-linking checks passed)")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())


