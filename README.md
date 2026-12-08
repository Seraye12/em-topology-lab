[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24918423.svg)](https://doi.org/10.5281/zenodo.24918423)

# em-topology-lab

**Symbolic and 3D Yee FDTD Exploration of Electromagnetic Torus Knots, Photonic Time-Crystal Slabs, and Quantum Sensor Coupling**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](requirements.txt)
[![Verification: SymPy + Numerical](https://img.shields.io/badge/Verification-SymPy%20Exact%200%20%2B%20Conservation%20Suites-brightgreen.svg)](docs/LAB_NOTEBOOK.md)

## Overview

`em-topology-lab` is a self-contained computational physics laboratory of seventeen standalone, importable Python modules organized into two research tracks—**Electromagnetic Topology & Photonic Time Crystals** (`src/topology_ptc/`) and **Quantum Sensing, Superconducting Junctions & Gravity/QET** (`src/quantum_sensing/`).

Every module enforces a strict two-tier verification discipline (documented in `.clinerules` and [`docs/LAB_NOTEBOOK.md`](docs/LAB_NOTEBOOK.md)):
1. **Symbolic verification in SymPy**: Every analytical derivation, vector-calculus identity, gauge relation, ODE/PDE reduction, transfer-matrix identity, and quantum operator commutator is reduced symbolically to exact `0` residuals.
2. **Numerical conservation & benchmark audits**: Every CLI entry point runs an explicit conservation/invariant verification suite (exact discrete $\nabla_h\cdot\mathbf{B} = 0$, radiation-gauge tracking $\mathbf{B} = \nabla_h\times\mathbf{A}$, quadrature invariants, density-matrix physicality, unitarity, and published literature benchmark tables), prints a structured `PASS`/`FAIL` summary, and exits non-zero if any check fails.

Full mathematical derivations, audited paper typo/constant corrections, and quantitative findings across Entries #1–#14 are recorded in **[`docs/LAB_NOTEBOOK.md`](docs/LAB_NOTEBOOK.md)**.

---

## `v1.6.0` Capstone Headline Results

| Milestone | Module(s) | Key Continuum / Saturated Quantitative Result | Verified Residual |
|---|---|---|---|
| **Baseline $(2,3)$ Trefoil Open PTC Slab** | `torus_knot_causal_ptc.py`, `anapole_grid_convergence.py` | Continuum gain threshold $m_{\mathrm{crit}}^{\mathrm{trefoil}} = 0.3399$ ($\gamma/\omega_0 = 0.02$, vs. bulk Floquet floor $m_{\mathrm{bulk}} = 0.0583$) | 6/6 SymPy `0`; PEC $\|\Delta U/U_0\| = 2.95\times 10^{-16}$ |
| **Super-Light-Line Toroidal Anapole (`N12_R200`)** | `anapole_vortex_ring_ptc.py`, `anapole_grid_convergence.py` | $10.4\times$ axial leakage suppression ($\Phi_z/U_0: 0.6338 \to 0.0610$); continuum $m_{\mathrm{crit}} = 0.1705$ (**$-49.8\%$** vs. trefoil) | 10/10 SymPy `0`; parity `0.00e+00`; $\max\|\nabla_h\cdot\mathbf{B}\| \le 1.2\times 10^{-13}$ |
| **Concentric Radial Bragg Cavity (`d55_G065`)** | `anapole_radial_bragg.py`, `anapole_radial_bragg_convergence.py` | $\partial_\phi\varepsilon = 0$ DBR ($G_r = 6.5\,L_0^{-1}, \delta_{\mathrm{DBR}} = 0.55$): **$-19.2\%$ continuum lateral leakage**, $\Delta m_{\mathrm{crit}}(\Delta x\to 0) = +0.0102$ ($m_{\mathrm{crit}}: 0.1707 \to \mathbf{0.1605}$, **$52.8\%$ cumulative reduction** vs. trefoil) | 11/11 SymPy `0`; parity `0.00e+00`; $\max\|\nabla_h\cdot\mathbf{B}\| = 1.2\times 10^{-14}$, $\max\|\nabla_h^*\cdot\mathbf{D}\| = 2.5\times 10^{-14}$ |
| **Causal Nonlinear Saturation & Beltrami Relaxation** | `anapole_nonlinear_saturation.py` | Over $T = 50.0\,L_0/c$: Model A **$37\times$ amplitude clamping**; `dbr_modA_m24` **$98.62\%$ mode-locked steady state**; Model B Kerr/Duffing **Taylor–Beltrami relaxation to $\mathcal{B}_{\mathrm{align}} = 0.809$** | 4/4 SymPy `0`; parity `0.00e+00`; exact discrete Poynting balance **$6.32\times 10^{-16}$** |
| **Driven Toroidal Flux Anapole Quantum AB Transducer (`T00_dbr_m35`)** | `toroidal_ab_transducer.py` | Axisymmetric ($M=0$) toroidal flux anapole (`T00`) + radial DBR (`d55_G050`) + Model A concentrates **79.2%** (**91.2%** linear) of poloidal holonomy on its exact $\mathbf{B}(0,0,z,t)=0$ axis ($\|\mathbf{B}(0)\|_{\max} = 5.72\times 10^{-16}$): **99.99%** AB fringe swing (**99.90%** Rich. continuum), $\mathrm{AB}/L(R=0) = 2.22\times 10^{15}$ (**90.5** continuum at $R \le 0.2\,L_0$; **53.4** at $R \le 0.4\,L_0$), and **$r = 0.9999$** Track 2 Josephson quadrupole envelope modulation | 7/7 SymPy `0`; disk quad `5.55e-16`; Stokes $\le$ `3.3e-16`; Poynting $\le$ `7.3e-16`; MassErr $\le$ `2.2e-15` |
| **SI-Unit 3D Microwave Varactor Toroidal Cavity (GPU FP64)** | `microwave_gpu_fdtd.py`, `microwave_toroidal_cavity.py` | $129^3 \times 3000$ ($\Delta x = 1\ \mathrm{mm}$, $T = 5.00\ \mathrm{ns}$) copper toroid + 8 GaAs varactors ($R_s = 1.2\,\Omega$) + 2-ring Alumina DBR on AMD RX 6700 XT (`1363.0 Mcells/s` FP64): exact **`-320.0 dB`** on-axis bore null (`-38.5 dB` worst-case under $\pm 2\%\ C_0, \pm 5\%\ R_s$ MC); $2f_0$ pumping achieves **`+37.18 dB` $\|S_{21}\|$ boost / `284x` bore holonomy** (`dbr_m35`) and **`3.85x` nonlinear clamping** + $2.635 \to 2.708\ \mathrm{GHz}$ blue-shift (`closed_m38_sat`) | 8/8 SymPy `0`; GPU/CPU parity $\le$ `3.54e-15`; PEC $\|\Delta U_{\mathrm{tot}}/U_0\| = 3.53\times 10^{-16}$; CPML `-90.83 dB`; `divH` $\le$ `3.27e-14` |

---

## Visual Highlights

### SI-Unit 3D Microwave Varactor-Loaded Toroidal Anapole Cavity (`v1.6.0`)

![SI-Unit 3D Microwave Varactor-Loaded Toroidal Anapole Cavity](figures/microwave_toroidal_cavity.png)

*Entry #14 benchtop GHz hardware simulation (`src/topology_ptc/microwave_gpu_fdtd.py`, `src/topology_ptc/microwave_toroidal_cavity.py`, $129^3 \times 3000$, $\Delta x = 1.0\ \mathrm{mm}$, $T = 5.00\ \mathrm{ns}$, full FP64 on AMD RX 6700 XT / `gfx1031`). Promotes the dimensionless toroidal flux anapole into machined copper plates ($\sigma = 5.8\times 10^7\ \mathrm{S/m}$, $r_{\mathrm{in}} = 6\ \mathrm{mm}$, $r_{\mathrm{out}} = 13\ \mathrm{mm}$, height $8\ \mathrm{mm}$), 8 inner-rim GaAs hyperabrupt varactors ($C_0 = 0.25\ \mathrm{pF}$, $R_s = 1.2\,\Omega$, $L_p = 0.45\ \mathrm{nH}$, $V_{\mathrm{sat}} = 1.5\ \mathrm{V}$), 2-ring Alumina DBR ($\varepsilon_r = 9.8$, $\tan\delta = 10^{-4}$), and symmetric $50\,\Omega$ Wilkinson SMA feeds. Symmetric excitation preserves a **`-320.0 dB`** exact on-axis bore null (`-38.5 dB` worst-case under $\pm 2\%\ C_0, \pm 5\%\ R_s$ Monte Carlo jitter), while $2f_0$ pumping drives **`+37.18 dB` $|S_{21}|$ gain / `284x` bore holonomy** in the open Alumina DBR (`dbr_m35`) and **`3.85x` nonlinear capacitive clamping** (`closed_m38_sat`).*

### Driven Toroidal Flux Anapole Quantum Aharonov–Bohm Transducer (`v1.5.0`)

![Driven Toroidal Flux Anapole Quantum AB Transducer](figures/toroidal_ab_transducer.png)

*Entry #13 Track 1 $\to$ Track 2 bridge study (`src/topology_ptc/toroidal_ab_transducer.py`). An axisymmetric ($M=0$) toroidal flux anapole (`T00`) paired with a concentric radial DBR (`d55_G050`) and Model A causal pump depletion concentrates **79.2%** (**91.2%** linear) of its poloidal vector-potential holonomy along its exact $\mathbf{B}(0,0,z,t)=0$ central bore ($\|\mathbf{B}(0)\|_{\max} = 5.72\times 10^{-16}$). This yields a **99.99%** dynamic Aharonov–Bohm fringe swing (**99.90%** Richardson continuum), $\mathrm{AB}/L(R=0) = 2.22\times 10^{15}$ (**90.5** continuum at $R \le 0.2\,L_0$; **53.4** at $R \le 0.4\,L_0$), and **$r = 0.9999$** Track 2 Josephson quadrupole envelope modulation.*

### Concentric Radial Bragg Cavity, 3-Level Continuum Convergence & Nonlinear Helical Self-Organization (`v1.4.0`)

![Concentric Radial Bragg Anapole Cavity](figures/anapole_radial_bragg.png)

![Radial Bragg 3-Level Continuum Convergence](figures/anapole_radial_bragg_convergence.png)

![Causal Nonlinear Saturation and Helical Self-Organization](figures/anapole_nonlinear_saturation.png)

*Capstone Stage 1B & Stage 2 studies (`src/topology_ptc/anapole_radial_bragg.py`, `src/topology_ptc/anapole_radial_bragg_convergence.py`, `src/topology_ptc/anapole_nonlinear_saturation.py`). Etching an azimuthally invariant ($\partial_\phi\varepsilon = 0$) concentric radial DBR (`d55_G065`, $\delta_{\mathrm{DBR}} = 0.55, G_r = 6.5\,L_0^{-1}$) around `N12_R200` cuts continuum lateral radiative leakage by **$-19.2\%$** and lowers the $64^3 \to 96^3 \to 128^3$ Richardson-extrapolated threshold from $0.1707 \to \mathbf{0.1605}$ ($\Delta m_{\mathrm{crit}} = +0.0102$, **$52.8\%$ cumulative reduction** below continuum trefoil `0.3399`). Above threshold over $T = 50.0\,L_0/c$, causal pump depletion (Model A) delivers **$37\times$ amplitude clamping** with exact **$6.32\times 10^{-16}$** Poynting power balance and locks `dbr_modA_m24` into a **$98.62\%$** $M=6$ steady state, while Kerr/Duffing polariton detuning (Model B) drives Woltjer–Taylor force-free relaxation to **$\mathcal{B}_{\mathrm{align}} = 0.809$**.*

### Super-Light-Line Toroidal Anapole Vortex Rings & 3-Level Grid-Convergence Audit (`v1.3.0`)

![Super-Light-Line Toroidal Anapole PTC](figures/anapole_vortex_ring_ptc.png)

![3-Level Yee-ADE Grid-Convergence Audit](figures/anapole_grid_convergence.png)

*3D causal Drude–Lorentz Yee–ADE FDTD study (`src/topology_ptc/anapole_vortex_ring_ptc.py`, `src/topology_ptc/anapole_grid_convergence.py`) testing alternating $N$-vortex toroidal anapole rings ($M = N/2$, locked to $k_{\mathrm{eff}} = 5.000\,L_0^{-1}$) inside an open damped PTC slab ($\gamma/\omega_0 = 0.02$). Pushing the azimuthal wavenumber above the vacuum light line ($k_\phi = M/R_0 > k_{\mathrm{vac}} = 2.50\,L_0^{-1}$) suppresses lossless axial Poynting leakage **$10.4\times$** ($\Phi_z/U_0: 0.6338 \to 0.0610$) and cuts the $64^3$ parametric gain threshold by **$50.0\%$** ($m_{\mathrm{crit}}: 0.31 \to 0.155$). A 3-level ($64^3, 96^3, 128^3$) $\mathcal{O}(\Delta x^2)$ Richardson convergence audit ($p_{\mathrm{obs}} \approx 2.0$, exact $T = 20.0\,L_0/c$) proves continuum thresholds $m_{\mathrm{crit}}^{\mathrm{trefoil}} = 0.3399$ vs. $m_{\mathrm{crit}}^{\mathrm{N12\_R200}} = 0.1705$ ($\Delta m_{\mathrm{crit}} = 0.1693$, **$-49.8\%$ reduction**).*

### Higher-Order $(2,3)$ Trefoil Knot vs. $(1,1)$ Hopfion in Photonic Time-Crystal Slabs

![Torus Knot PTC](figures/torus_knot_ptc.png)

*3D staggered Yee FDTD ($64^3$, 200 steps) comparing a $(2,3)$ Bateman–Rañada trefoil torus knot ($\mathrm{Lk}=+6.00105$) against a canonical $(1,1)$ hopfion ($\mathrm{Lk}=+1$) in uniform and finite-thickness PTC slabs (`src/topology_ptc/torus_knot_ptc.py`). Parametric $k$-gap amplification drives an **inverted topological-ratio shift** (`0.177 -> 0.313` upward for $(2,3)$ vs. `0.500 -> 0.397` downward for $(1,1)$ toward $1/k_{\mathrm{peak}} = 0.4167$), while slab reflections decouple global helicity (`f_neg = 4.3%`) from local knot topology (`Closed: 100% -> 0%`).*

### Spatial Symmetry Breaking: Uniform PTC vs. Finite-Thickness PTC Slabs

![Hopfion PTC Slab](figures/hopfion_ptc_slab_comparison.png)

*Controlled 3D Yee FDTD comparison (`src/topology_ptc/ptc_slab_experiment.py`) of a $(1,1)$ hopfion in a full-volume PTC vs. finite slabs ($z_{\mathrm{slab}} \in \{1.0, 2.0, 3.5\}\,L_0$). Sharp spatial interfaces break Minkowski $z$-momentum conservation ($\Delta P_{M,z}$ up to `60.36%`), maximize Fresnel opposite-helicity mixing at $\chi_- = 18.10\%$ ($z_{\mathrm{slab}} = 2.0\,L_0$), and redirect `86.1%` of boundary radiation into laterally guided waveguide leakage.*

---

## Research Tracks & Verified Modules

See **[`docs/LAB_NOTEBOOK.md`](docs/LAB_NOTEBOOK.md)** for full analytical derivations, SymPy proofs, and quantitative tables for all fourteen entries.

### Track 1: Electromagnetic Topology & Photonic Time Crystals (`src/topology_ptc/`)

| Entry | Module | Physics Domain & Source Basis | Key Verified Result / Residual | Run Command |
|---|---|---|---|---|
| [#1](docs/LAB_NOTEBOOK.md#entry-1-hopfion-radiation-gauge-potentials) | [`hopfion_potentials.py`](src/topology_ptc/hopfion_potentials.py) | 3D Rañada $(1,1)$ hopfion & generalized $(p,q)$ torus knots in closed-form radiation gauge ($\Phi=0$, $\nabla\cdot\mathbf{A}=0$) | 6/6 (+6/6 $(p,q)$) SymPy `0`; $\|H_m - \pi^2\| = 2.13\times 10^{-14}$; null invariants $< 10^{-15}$ | `python src/topology_ptc/hopfion_potentials.py` |
| [#6](docs/LAB_NOTEBOOK.md#entry-6-3d-yee-fdtd-hopfion-in-vacuum-and-uniform-ptc) | [`hopfion_fdtd.py`](src/topology_ptc/hopfion_fdtd.py) | 3D Yee FDTD ($64^3$, 200 steps, 2nd-order Mur ABC) of a $(1,1)$ hopfion in vacuum, static dielectric & uniform PTC | 6/6 SymPy `0`; $\|\Delta\nabla_h\cdot\mathbf{B}\| = 3.78\times 10^{-14}$; $24.75\times$ energy / $39.50\times$ peak helicity gain | `python src/topology_ptc/hopfion_fdtd.py` |
| [#7](docs/LAB_NOTEBOOK.md#entry-7-spatial-symmetry-breaking-in-finite-ptc-slabs) | [`ptc_slab_experiment.py`](src/topology_ptc/ptc_slab_experiment.py) | Uniform PTC vs. finite-thickness PTC slabs ($z_{\mathrm{slab}} \in \{1.0, 2.0, 3.5\}\,L_0$) spatial symmetry-breaking comparison | 5/5 SymPy `0`; $\|\Delta\nabla_h\cdot\mathbf{B}\| = 4.75\times 10^{-14}$; peak $\chi_- = 18.10\%$ at $z_{\mathrm{slab}} = 2.0\,L_0$ | `python src/topology_ptc/ptc_slab_experiment.py` |
| [#8](docs/LAB_NOTEBOOK.md#entry-8-trefoil-torus-knot-vs-hopfion-in-ptc-slabs) | [`torus_knot_ptc.py`](src/topology_ptc/torus_knot_ptc.py) | Higher-order $(2,3)$ trefoil knot ($\mathrm{Lk}=+6$) vs. $(1,1)$ hopfion ($\mathrm{Lk}=+1$) in uniform PTC & finite PTC slabs | 10/10 SymPy `0`; $\|\Delta\nabla_h\cdot\mathbf{B}\| = 3.4\times 10^{-14}$; $\mathrm{Lk}(2,3) = +6.00105$; inverted $\langle H_m/U\rangle$ `0.177 -> 0.313` | `python src/topology_ptc/torus_knot_ptc.py` |
| [#9](docs/LAB_NOTEBOOK.md#entry-9-causal-dispersive-drude-lorentz-ptc-slab-for-a-trefoil-torus-knot) | [`torus_knot_causal_ptc.py`](src/topology_ptc/torus_knot_causal_ptc.py) | 3D Yee–ADE FDTD ($64^3$, 250 steps) of a $(2,3)$ trefoil knot in a causal dispersive & damped Drude–Lorentz PTC slab vs. instantaneous $\varepsilon(t)$ & $4\times 4$ Floquet map | 6/6 SymPy `0`; static PEC $\|\Delta U_{\mathrm{tot}}/U_0\| = 2.95\times 10^{-16}$; $\max\|\nabla_h\cdot\mathbf{B}\| = 8.17\times 10^{-13}$; finite-slab gain threshold $m \ge 0.31$ at $\gamma/\omega_0 = 0.02$ | `python src/topology_ptc/torus_knot_causal_ptc.py` |
| [#10](docs/LAB_NOTEBOOK.md#entry-10-super-light-line-toroidal-anapole-vortex-rings-and-3-level-grid-convergence-audit) | [`anapole_vortex_ring_ptc.py`](src/topology_ptc/anapole_vortex_ring_ptc.py) | 5-config ($64^3$, 250 steps) super-light-line alternating $N$-vortex toroidal anapole sweep ($k_\phi = M/R_0$ vs. $k_{\mathrm{vac}} = 2.50\,L_0^{-1}$) in open causal Drude–Lorentz PTC slab | 4/4 SymPy `0`; $\max\|\nabla_h\cdot\mathbf{B}\| = 3.6\times 10^{-14}$; $10.4\times$ axial leakage suppression ($\Phi_z/U_0: 0.6338 \to 0.0610$); $50.0\%$ raw $m_{\mathrm{crit}}$ reduction ($0.31 \to 0.155$) | `python src/topology_ptc/anapole_vortex_ring_ptc.py` |
| [#10](docs/LAB_NOTEBOOK.md#entry-10-super-light-line-toroidal-anapole-vortex-rings-and-3-level-grid-convergence-audit) | [`anapole_grid_convergence.py`](src/topology_ptc/anapole_grid_convergence.py) | 3-level ($64^3, 96^3, 128^3$) $\mathcal{O}(\Delta x^2)$ Richardson grid-convergence audit ($L=12.8\,L_0, S=0.40, T=20.0\,L_0/c$) comparing `N12_R200` anapole vs. $(2,3)$ trefoil | 6/6 SymPy `0`; $\max\|\nabla_h\cdot\mathbf{B}\| = 1.2\times 10^{-13}$; $p_{\mathrm{obs}} \approx 2.0$; continuum $m_{\mathrm{crit}}^{\mathrm{trefoil}} = 0.3399$ vs. $m_{\mathrm{crit}}^{\mathrm{N12\_R200}} = 0.1705$ ($\Delta m_{\mathrm{crit}} = 0.1693$, **$-49.8\%$**) | `python src/topology_ptc/anapole_grid_convergence.py` |
| [#11](docs/LAB_NOTEBOOK.md#entry-11-concentric-radial-bragg-anapole-cavity-and-3-level-continuum-convergence) | [`anapole_radial_bragg.py`](src/topology_ptc/anapole_radial_bragg.py) | Symmetry-preserving ($\partial_\phi\varepsilon = 0$) concentric radial Bragg cavity two-stage pitch & contrast sweep ($64^3$, 250 steps) around `N12_R200` | 3/3 SymPy `0`; parity `0.00e+00`; $\max\|\nabla_h\cdot\mathbf{B}\| = 5.1\times 10^{-15}$; `d55_G065` ($G_r=6.5$) cuts $64^3$ lateral leakage $-22.3\%$ ($m_{\mathrm{crit}}: 0.1572 \to 0.1403$) | `python src/topology_ptc/anapole_radial_bragg.py` |
| [#11](docs/LAB_NOTEBOOK.md#entry-11-concentric-radial-bragg-anapole-cavity-and-3-level-continuum-convergence) | [`anapole_radial_bragg_convergence.py`](src/topology_ptc/anapole_radial_bragg_convergence.py) | 3-level ($64^3, 96^3, 128^3$) $\mathcal{O}(\Delta x^2)$ continuum convergence audit comparing unpatterned `N12_R200` vs. radial DBR `d55_G065` at exact $T=20.0\,L_0/c$ | 8/8 SymPy `0`; $\max\|\nabla_h\cdot\mathbf{B}\| = 1.2\times 10^{-14}$; $-19.2\%$ continuum lateral leakage; $\Delta m_{\mathrm{crit}}(\Delta x\to 0) = +0.0102$ ($0.1707 \to 0.1605$, **$-52.8\%$** vs. trefoil) | `python src/topology_ptc/anapole_radial_bragg_convergence.py` |
| [#12](docs/LAB_NOTEBOOK.md#entry-12-causal-nonlinear-saturation-and-helical-self-organization-of-the-super-light-line-anapole) | [`anapole_nonlinear_saturation.py`](src/topology_ptc/anapole_nonlinear_saturation.py) | Causal nonlinear ADE saturation (Model A pump depletion & Model B Kerr/Duffing detuning) & helical self-organization of `N12_R200` over $T = 50.0\,L_0/c$ ($64^3$, 625 steps) | 4/4 SymPy `0`; parity `0.00e+00`; Poynting err $6.32\times 10^{-16}$; Model A $37\times$ clamping; `dbr_modA_m24` $98.62\%$ mode-locked; Model B $\mathcal{B}_{\mathrm{align}} = 0.809$ | `python src/topology_ptc/anapole_nonlinear_saturation.py` |
| [#13](docs/LAB_NOTEBOOK.md#entry-13-driven-toroidal-flux-anapole-quantum-aharonov-bohm-transducer) | [`toroidal_ab_transducer.py`](src/topology_ptc/toroidal_ab_transducer.py) | Driven Toroidal Flux Anapole Quantum AB Transducer — axisymmetric ($M=0$) toroidal flux anapole (`T00`) + radial DBR (`d55_G050`) + Model A saturation with dynamic AB interferometer & Track 2 Josephson quadrupole readout | 7/7 SymPy `0`; disk quad `5.55e-16`; Stokes $\le$ `3.3e-16`; Poynting $\le$ `7.3e-16`; MassErr $\le$ `2.2e-15`; concentrates 79.2% (91.2% linear) of poloidal holonomy on exact $\mathbf{B}(0,0,z,t)=0$ axis ($\|\mathbf{B}(0)\|_{\max} = 5.72\times 10^{-16}$); 99.99% AB fringe swing (99.90% Rich. continuum); $\mathrm{AB}/L(R=0) = 2.22\times 10^{15}$ (90.5 continuum at $R \le 0.2\,L_0$; 53.4 at $R \le 0.4\,L_0$); $r = 0.9999$ Track 2 Josephson quadrupole envelope modulation | `.venv\Scripts\python.exe src/topology_ptc/toroidal_ab_transducer.py` |
| [#14](docs/LAB_NOTEBOOK.md#entry-14-si-unit-3d-microwave-varactor-loaded-toroidal-anapole-cavity-on-gpu) | [`microwave_gpu_fdtd.py`](src/topology_ptc/microwave_gpu_fdtd.py) | SI-unit FP64 OpenCL GPU + NumPy 3D Yee FDTD engine with 10-cell CPML, ETD metals, lumped nonlinear series-RLC varactors & $50\,\Omega$ Kurokawa VNA ports | 5/5 SymPy `0`; $32^3 \times 120$ GPU/CPU parity $\le 3.54\times 10^{-15}$ (`divH` `4.38e-15`); PEC $\|\Delta U_{\mathrm{tot}}/U_0\| = 3.53\times 10^{-16}$; CPML `-90.83 dB`; RX 6700 XT FP64 `1363.0 Mcells/s` (`196.3 GB/s`) at $192^3$ | `.venv\Scripts\python.exe src/topology_ptc/microwave_gpu_fdtd.py` |
| [#14](docs/LAB_NOTEBOOK.md#entry-14-si-unit-3d-microwave-varactor-loaded-toroidal-anapole-cavity-on-gpu) | [`microwave_toroidal_cavity.py`](src/topology_ptc/microwave_toroidal_cavity.py) | SI-unit 3D GHz copper toroidal anapole cavity + 8 GaAs varactors ($R_s=1.2\,\Omega$) + 2-ring Alumina DBR ($129^3 \times 3000$, $\Delta x = 1\ \mathrm{mm}$, $T = 5.00\ \mathrm{ns}$) with VNA, $2f_0$ pumping, $R_s$ sweep & tolerance MC | 8/8 SymPy `0`; `divH` $\le 3.27\times 10^{-14}$; exact `-320.0 dB` bore null (`-38.5 dB` worst MC); `dbr_m35` `+37.18 dB` $\|S_{21}\|$ boost / `284x` holonomy; `closed_m38_sat` `3.85x` clamping + blue-shift | `.venv\Scripts\python.exe src/topology_ptc/microwave_toroidal_cavity.py` |

### Track 2: Quantum Sensing, Superconducting Junctions & Gravity/QET (`src/quantum_sensing/`)

| Entry | Module | Physics Domain & Source Basis | Key Verified Result / Residual | Run Command |
|---|---|---|---|---|
| [#2](docs/LAB_NOTEBOOK.md#entry-2-josephson-quadrupole-vector-potential-modulation) | [`josephson_quadrupole.py`](src/quantum_sensing/josephson_quadrupole.py) | Nonlinear two-level superconducting tunnel junction & opposing quadrupole $\mathbf{A}$-modulation coupled to a 3D hopfion (arXiv:2307.00503v2) | 6/6 SymPy `0`; $\|\rho_1 + \rho_2 - 2\rho_0\| = 1.33\times 10^{-15}$; Eq. (24) residual $2.79\times 10^{-14}$; $r = 0.9998$ | `python src/quantum_sensing/josephson_quadrupole.py` |
| [#3](docs/LAB_NOTEBOOK.md#entry-3-three-qubit-qet-and-energy-storage) | [`qet_storage_sim.py`](src/quantum_sensing/qet_storage_sim.py) | 3-qubit enhanced Quantum Energy Teleportation (QET), Strong Local Passivity (SLP), and energy storage (arXiv:2409.03973v1) | 4/4 SymPy `0`; Table I 3-d.p. err `0.000`; $\|\Delta E_{\mathrm{pulse}}\| = 8.88\times 10^{-16}$; $\Delta E_C = +0.295444$ | `python src/quantum_sensing/qet_storage_sim.py` |
| [#4](docs/LAB_NOTEBOOK.md#entry-4-layered-gravitational-wave-mirror-and-emitter-deflector) | [`gw_layered_mirror.py`](src/quantum_sensing/gw_layered_mirror.py) | Layered fcc Al–Ir gravitational-wave mirror $SU(1,1)$ transfer matrices & coupled quadrupole emitter-deflector scaling (arXiv:2502.01687v2, arXiv:2307.00503v2) | 11/11 SymPy `0`; float64 flux err $2.22\times 10^{-14}$; 140-digit `mpmath` saturation flux err $8.25\times 10^{-122}$ | `python src/quantum_sensing/gw_layered_mirror.py` |
| [#5](docs/LAB_NOTEBOOK.md#entry-5-acrsa-triplet-spin-electric-coupling-and-hopfion-sensing) | [`acrsa_sec_sim.py`](src/quantum_sensing/acrsa_sec_sim.py) | ACRSA photogenerated charge-transfer triplet ($S=1$) spin-electric coupling, X-band Hahn-echo modulation & 2D hopfion sensor array (arXiv:2506.19640v2) | 8/8 SymPy `0`; $\|\Delta\mathrm{Tr}\,\rho\| = 2.2\times 10^{-16}$; $\|Q_{\mathrm{PMMA}}\| = 1.03\times 10^{-14}$; $E_{\min} = 1.24\times 10^5\ \mathrm{V/m}$ | `python src/quantum_sensing/acrsa_sec_sim.py` |

---

## Repository Structure

```text
em-topology-lab/
├── src/
│   ├── topology_ptc/                           # Track 1: Electromagnetic field topology & PTC FDTD
│   │   ├── hopfion_potentials.py               # (1,1) hopfion & (p,q) torus-knot radiation-gauge potentials
│   │   ├── hopfion_fdtd.py                     # 3D Yee FDTD hopfion in vacuum & uniform PTC
│   │   ├── ptc_slab_experiment.py              # Uniform PTC vs. finite-thickness PTC slabs
│   │   ├── torus_knot_ptc.py                   # (2,3) trefoil knot vs. (1,1) hopfion in PTC slabs
│   │   ├── torus_knot_causal_ptc.py            # (2,3) trefoil knot in a causal Drude-Lorentz ADE PTC slab
│   │   ├── anapole_vortex_ring_ptc.py          # Super-light-line alternating N-vortex toroidal anapole sweep
│   │   ├── anapole_grid_convergence.py         # 3-level (64^3, 96^3, 128^3) O(dx^2) Richardson convergence audit
│   │   ├── anapole_radial_bragg.py             # Symmetry-preserving concentric radial Bragg anapole cavity sweep
│   │   ├── anapole_radial_bragg_convergence.py # 3-level (64^3, 96^3, 128^3) radial Bragg continuum convergence
│   │   ├── anapole_nonlinear_saturation.py     # Causal nonlinear saturation & Taylor-Beltrami self-organization
│   │   ├── toroidal_ab_transducer.py           # Driven toroidal flux anapole quantum AB & Josephson transducer
│   │   ├── microwave_gpu_fdtd.py               # SI-unit FP64 OpenCL GPU + NumPy 3D Yee FDTD engine (CPML/RLC/VNA)
│   │   └── microwave_toroidal_cavity.py        # SI-unit 3D GHz microwave varactor-loaded toroidal anapole cavity
│   └── quantum_sensing/                        # Track 2: Quantum sensing, superconducting junctions & QET
│       ├── qet_storage_sim.py                  # 3-qubit Quantum Energy Teleportation & storage
│       ├── josephson_quadrupole.py             # Superconducting tunnel junction & quadrupole A-modulation
│       ├── gw_layered_mirror.py                # Layered Al-Ir GW mirror & emitter-deflector scaling
│       └── acrsa_sec_sim.py                    # ACRSA triplet spin-electric coupling & hopfion sensing
├── docs/
│   └── LAB_NOTEBOOK.md                         # Full derivations, audited paper corrections & verification logs
├── figures/                                    # Headless Matplotlib (Agg) output PNGs (16 figures across 17 modules)
│   ├── microwave_toroidal_cavity.png           # Entry #14 SI-unit 3D microwave varactor toroidal cavity figure
│   └── toroidal_ab_transducer.png              # Entry #13 toroidal flux anapole quantum AB transducer figure (plus 14 module PNGs)
├── papers/                                     # Local reference directory (third-party PDFs excluded via .gitignore)
├── pyproject.toml                              # PEP 621 package metadata (v1.4.0)
├── requirements.txt                    # Exact pinned dependencies from Python 3.12.10 .venv
├── .zenodo.json                        # Zenodo software archive metadata
├── CITATION.cff                        # Citation File Format (CFF 1.2.0) metadata
├── LICENSE                             # MIT License
└── .gitignore                          # Excludes .venv/, __pycache__/, *.pyc, papers/*.pdf
```

---

## Environment Setup & Reproduction

All simulations were developed and validated with **Python 3.12.10** and the pinned packages in [`requirements.txt`](requirements.txt) (`numpy==2.5.5`, `scipy==1.18.1`, `matplotlib==3.11.2`, `sympy==1.14.0`, `mpmath==1.3.0`). Figures are rendered non-interactively via Matplotlib `Agg` and saved to the root `figures/` folder regardless of working directory.

> **OpenCL FP64 GPU Acceleration (Entry #14)**: `src/topology_ptc/microwave_gpu_fdtd.py` and `src/topology_ptc/microwave_toroidal_cavity.py` use optional [`pyopencl`](https://documen.tician.de/pyopencl/) with native `cl_khr_fp64` double-precision OpenCL C99 kernels (validated on an AMD Radeon RX 6700 XT / `gfx1031`, 12.87 GB VRAM, achieving up to `1363.0 Mcells/s` FP64 and `4.62 s/run` at $129^3 \times 3000$). Install `pyopencl` in `.venv` for GPU execution; if no FP64 OpenCL device is present (or when `--cpu-only` is passed), both modules fall back cleanly to an algebraically identical NumPy FP64 backend verified to $\le 3.54\times 10^{-15}$ parity.

### 1. Create and populate the virtual environment (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install --upgrade pip
& '.\.venv\Scripts\pip.exe' install -r requirements.txt
# Optional for Entry #14 GPU FP64 acceleration:
& '.\.venv\Scripts\pip.exe' install pyopencl
```

### 2. Run individual modules

```bash
# Track 1: Electromagnetic Topology & Photonic Time Crystals
python src/topology_ptc/hopfion_potentials.py
python src/topology_ptc/hopfion_fdtd.py
python src/topology_ptc/ptc_slab_experiment.py
python src/topology_ptc/torus_knot_ptc.py
python src/topology_ptc/torus_knot_causal_ptc.py
python src/topology_ptc/anapole_vortex_ring_ptc.py
python src/topology_ptc/anapole_grid_convergence.py   # Full 64^3/96^3/128^3 audit (~30 min); use --levels 64 for fast check
python src/topology_ptc/anapole_radial_bragg.py
python src/topology_ptc/anapole_radial_bragg_convergence.py   # Full 64^3/96^3/128^3 audit; use --levels 64 for fast check
python src/topology_ptc/anapole_nonlinear_saturation.py
.venv\Scripts\python.exe src/topology_ptc/toroidal_ab_transducer.py
.venv\Scripts\python.exe src/topology_ptc/microwave_gpu_fdtd.py
.venv\Scripts\python.exe src/topology_ptc/microwave_toroidal_cavity.py

# Track 2: Quantum Sensing, Superconducting Junctions & Gravity/QET
python src/quantum_sensing/qet_storage_sim.py
python src/quantum_sensing/josephson_quadrupole.py
python src/quantum_sensing/gw_layered_mirror.py
python src/quantum_sensing/acrsa_sec_sim.py
```

### 3. Optional CLI flags for 3D Yee FDTD modules

The 3D FDTD modules support CLI flags for fast coarse-grid verification or serial debugging:

```bash
python src/topology_ptc/hopfion_fdtd.py --grid 32 --steps 60 --ptc-mode ptc_full
python src/topology_ptc/ptc_slab_experiment.py --grid 32 --steps 60 --serial
python src/topology_ptc/torus_knot_ptc.py --grid 32 --steps 60 --serial
python src/topology_ptc/torus_knot_causal_ptc.py --grid 32 --steps 80 --serial
python src/topology_ptc/anapole_vortex_ring_ptc.py --n-cells 32 --n-steps 80 --no-parallel
python src/topology_ptc/anapole_grid_convergence.py --levels 64
python src/topology_ptc/anapole_radial_bragg.py --n-cells 64 --n-steps 60
python src/topology_ptc/anapole_radial_bragg_convergence.py --levels 64
python src/topology_ptc/anapole_nonlinear_saturation.py --n-cells 32 --n-steps 100 --no-parallel
.venv\Scripts\python.exe src/topology_ptc/toroidal_ab_transducer.py --n-cells 32 --skip-convergence --no-parallel
.venv\Scripts\python.exe src/topology_ptc/microwave_gpu_fdtd.py --cpu-only
.venv\Scripts\python.exe src/topology_ptc/microwave_toroidal_cavity.py --nx 65 --n-steps 600 --n-mc 2 --cpu-only
```

### 4. Run the full 17-module verification suite (PowerShell)

```powershell
$scripts = @(
    @('src/topology_ptc/hopfion_potentials.py'),
    @('src/topology_ptc/hopfion_fdtd.py'),
    @('src/topology_ptc/ptc_slab_experiment.py'),
    @('src/topology_ptc/torus_knot_ptc.py'),
    @('src/topology_ptc/torus_knot_causal_ptc.py'),
    @('src/topology_ptc/anapole_vortex_ring_ptc.py'),
    @('src/topology_ptc/anapole_grid_convergence.py', '--levels', '64'),
    @('src/topology_ptc/anapole_radial_bragg.py'),
    @('src/topology_ptc/anapole_radial_bragg_convergence.py', '--levels', '64'),
    @('src/topology_ptc/anapole_nonlinear_saturation.py'),
    @('src/topology_ptc/toroidal_ab_transducer.py'),
    @('src/topology_ptc/microwave_gpu_fdtd.py'),
    @('src/topology_ptc/microwave_toroidal_cavity.py'),
    @('src/quantum_sensing/qet_storage_sim.py'),
    @('src/quantum_sensing/josephson_quadrupole.py'),
    @('src/quantum_sensing/gw_layered_mirror.py'),
    @('src/quantum_sensing/acrsa_sec_sim.py')
)
foreach ($cmd in $scripts) {
    Write-Host "`n>>> Running $($cmd -join ' ') ..." -ForegroundColor Cyan
    & '.\.venv\Scripts\python.exe' @cmd
    if ($LASTEXITCODE -ne 0) { throw "Verification FAILED in $($cmd[0]) (exit code $LASTEXITCODE)" }
}
Write-Host "`nAll 17 verification suites completed with exit code 0." -ForegroundColor Green
```


---

## AI-Assisted Research & Verification Disclosure

In the interest of full scientific transparency and reproducibility, please note that **the simulation code, SymPy symbolic verification proofs, numerical conservation harnesses, and lab-notebook documentation in this repository were generated and iteratively audited via AI-assisted workflows** grounded in curated open-access physics literature (arXiv preprints and peer-reviewed foundational papers).

To guard against unverified algebra, sign errors, or unphysical approximations, every computational claim in `em-topology-lab` is subjected to programmatic verification:
- All analytical derivations, vector-calculus identities, gauge relations, ODE/PDE reductions, and quantum operator identities are verified symbolically in **SymPy** to exact `0` residuals.
- All numerical kernels are cross-checked via explicit conservation laws, high-precision quadrature (`scipy.integrate.quad` / `mpmath`), and direct comparison against published benchmark tables and equations (with discovered typographical/constant discrepancies documented in [`docs/LAB_NOTEBOOK.md`](docs/LAB_NOTEBOOK.md)).

Independent review, replication, and scrutiny by domain researchers are explicitly welcomed and encouraged prior to building upon or citing any derived numerical findings.

---

## Referenced Literature

Third-party PDFs are **not redistributed** in this public repository (excluded via `.gitignore` under `papers/*.pdf`). Readers should retrieve the original open-access preprints directly from arXiv using the identifiers and DOIs below.

### Curated arXiv Preprints

1. **V. Atanasov & A. Saxena (2024)** — *Mass Oscillations in Superconducting Junctions for Gravitational Wave Emission and Detection*  
   - arXiv: [`arXiv:2307.00503v2`](https://arxiv.org/abs/2307.00503) | DOI: [`10.48550/arXiv.2307.00503`](https://doi.org/10.48550/arXiv.2307.00503)  
   - *Used in*: `src/quantum_sensing/josephson_quadrupole.py`, `src/quantum_sensing/gw_layered_mirror.py`

2. **W. Lin, N. Mata-Cervera, Y. Ota, Y. Shen & S. Iwamoto (2024)** — *Space-Time Hopfion Crystals*  
   - arXiv: [`arXiv:2406.06096v1`](https://arxiv.org/abs/2406.06096) | DOI: [`10.48550/arXiv.2406.06096`](https://doi.org/10.48550/arXiv.2406.06096)  
   - *Context*: Space-time optical hopfion topology motivating `src/topology_ptc/hopfion_fdtd.py`, `src/topology_ptc/ptc_slab_experiment.py`, `src/topology_ptc/torus_knot_ptc.py`, and `src/topology_ptc/torus_knot_causal_ptc.py`

3. **S. Xie, M. Sajjan & S. Kais (2024)** — *Extracting and Storing Energy From a Quasi-Vacuum on a Quantum Computer*  
   - arXiv: [`arXiv:2409.03973v1`](https://arxiv.org/abs/2409.03973) | DOI: [`10.48550/arXiv.2409.03973`](https://doi.org/10.48550/arXiv.2409.03973)  
   - *Used in*: `src/quantum_sensing/qet_storage_sim.py`

4. **V. Atanasov & A. Saxena (2025)** — *Gravitational Waves beyond the Linear Approximation and Gravitational Wave Reflection*  
   - arXiv: [`arXiv:2502.01687v2`](https://arxiv.org/abs/2502.01687) | DOI: [`10.48550/arXiv.2502.01687`](https://doi.org/10.48550/arXiv.2502.01687)  
   - *Used in*: `src/quantum_sensing/gw_layered_mirror.py`

5. **N. Fontana, M. V. Vaganov, G. Moise, W. K. Myers, K. Peng, A. Ardavan & J. Liu (2025)** — *Electric-field Quantum Sensing Exploiting a Photogenerated Charge-transfer Triplet State in an Organic Molecule*  
   - arXiv: [`arXiv:2506.19640v2`](https://arxiv.org/abs/2506.19640) | DOI: [`10.48550/arXiv.2506.19640`](https://doi.org/10.48550/arXiv.2506.19640)  
   - *Used in*: `src/quantum_sensing/acrsa_sec_sim.py`

6. **O. Segal, N. Konforty, O. Schiller, M. J. Tolchin, T. Yasniger, M. Birk, A. Palatnik, S. Saha, P. Sidorenko, J.-P. Maria, Y. Plotnik & M. Segev (2026)** — *About Time: Observation of Time-Reflection at Optical Frequencies*  
   - arXiv: [`arXiv:2605.15632v1`](https://arxiv.org/abs/2605.15632) | DOI: [`10.48550/arXiv.2605.15632`](https://doi.org/10.48550/arXiv.2605.15632)  
   - *Context*: Optical time-interface / photonic time-crystal physics motivating `src/topology_ptc/hopfion_fdtd.py`, `src/topology_ptc/ptc_slab_experiment.py`, `src/topology_ptc/torus_knot_ptc.py`, and `src/topology_ptc/torus_knot_causal_ptc.py`

### Foundational Electromagnetic Topology, FDTD & PTC Literature

- **A. F. Rañada (1989)**, *A topological theory of the electromagnetic field*, Lett. Math. Phys. **18**, 97–106. DOI: [`10.1007/BF00401864`](https://doi.org/10.1007/BF00401864)
- **H. Kedia, I. Bialynicki-Birula, D. Peralta-Salas & W. T. M. Irvine (2013)**, *Tying Knots in Light Fields*, Phys. Rev. Lett. **111**, 150404. arXiv: [`arXiv:1302.0342`](https://arxiv.org/abs/1302.0342) | DOI: [`10.1103/PhysRevLett.111.150404`](https://doi.org/10.1103/PhysRevLett.111.150404)
- **M. Arrayás, D. Bouwmeester & J. L. Trueba (2017)**, *Knots in electromagnetism*, Phys. Rep. **667**, 1–61. DOI: [`10.1016/j.physrep.2016.11.001`](https://doi.org/10.1016/j.physrep.2016.11.001)
- **K. S. Yee (1966)**, *Numerical solution of initial boundary value problems involving Maxwell's equations in isotropic media*, IEEE Trans. Antennas Propag. **14**(3), 302–307. DOI: [`10.1109/TAP.1966.1138693`](https://doi.org/10.1109/TAP.1966.1138693)
- **G. Mur (1981)**, *Absorbing boundary conditions for the finite-difference approximation of the time-domain electromagnetic-field equations*, IEEE Trans. Electromagn. Compat. **EMC-23**(4), 377–382. DOI: [`10.1109/TEMC.1981.303970`](https://doi.org/10.1109/TEMC.1981.303970)
- **A. Taflove & S. C. Hagness (2005)**, *Computational Electrodynamics: The Finite-Difference Time-Domain Method*, 3rd ed., Ch. 9 (Artech House).
- **E. Lustig, Y. Sharabi & M. Segev (2018)**, *Topological aspects of photonic time crystals*, Optica **5**, 1390–1395. DOI: [`10.1364/OPTICA.5.001390`](https://doi.org/10.1364/OPTICA.5.001390)
- **D. M. Solís, R. Kastner & N. Engheta (2021)**, *Time-varying materials in the presence of dispersion: plane-wave propagation in a Lorentzian medium with temporal discontinuity*, Photonics Res. **9**, 1842–1853. DOI: [`10.1364/PRJ.427368`](https://doi.org/10.1364/PRJ.427368)
- **M. Lyubarov, Y. Lumer, A. Dikopoltsev, E. Lustig, Y. Sharabi & M. Segev (2022)**, *Amplified emission and lasing in photonic time crystals*, Science **377**, 425–428. DOI: [`10.1126/science.abo3324`](https://doi.org/10.1126/science.abo3324)
- **A. E. Miroshnichenko et al. (2015)**, *Nonradiating anapole modes in dielectric nanoparticles*, Nat. Commun. **6**, 8069. DOI: [`10.1038/ncomms9069`](https://doi.org/10.1038/ncomms9069)
- **N. Papasimakis, V. A. Fedotov, V. Savinov, T. A. Raybould & N. I. Zheludev (2016)**, *Electromagnetic toroidal excitations in matter and free space*, Nat. Mater. **15**, 263–271. DOI: [`10.1038/nmat4563`](https://doi.org/10.1038/nmat4563)
- **L. F. Richardson (1911)**, *The approximate arithmetical solution by finite differences of physical problems involving differential equations*, Phil. Trans. R. Soc. Lond. A **210**, 307–357. DOI: [`10.1098/rsta.1911.0009`](https://doi.org/10.1098/rsta.1911.0009)
- **J. Scheuer & A. Yariv (2003)**, *Annular Bragg defect mode resonators*, IEEE J. Quantum Electron. **39**, 1555–1562. DOI: [`10.1109/JQE.2003.819548`](https://doi.org/10.1109/JQE.2003.819548)
- **L. Woltjer (1958)**, *A theorem on force-free magnetic fields*, Proc. Natl. Acad. Sci. USA **44**, 489–491. DOI: [`10.1073/pnas.44.6.489`](https://doi.org/10.1073/pnas.44.6.489)
- **J. B. Taylor (1974; 1986)**, *Relaxation of toroidal plasma and generation of reverse magnetic fields*, Phys. Rev. Lett. **33**, 1139–1141; *Relaxation and magnetic reconnection in plasmas*, Rev. Mod. Phys. **58**, 741–763. DOI: [`10.1103/PhysRevLett.33.1139`](https://doi.org/10.1103/PhysRevLett.33.1139) | [`10.1103/RevModPhys.58.741`](https://doi.org/10.1103/RevModPhys.58.741)
- **J. A. Roden & S. D. Gedney (2000)**, *Convolution PML (CPML): An efficient FDTD implementation of the CFS-PML for arbitrary media*, Microw. Opt. Technol. Lett. **27**(5), 334–339. DOI: [`10.1002/1098-2760(20001205)27:5<334::AID-MOP14>3.0.CO;2-A`](https://doi.org/10.1002/1098-2760(20001205)27:5<334::AID-MOP14>3.0.CO;2-A)
- **K. Kurokawa (1965)**, *Power waves and the scattering matrix*, IEEE Trans. Microw. Theory Tech. **13**(2), 194–202. DOI: [`10.1109/TMTT.1965.1125964`](https://doi.org/10.1109/TMTT.1965.1125964)

---

## Citation & License

This software is released under the **MIT License** (see [`LICENSE`](LICENSE)).  
Machine-readable citation and Zenodo archive metadata are provided in [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json).

