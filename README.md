[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24918423.svg)](https://doi.org/10.5281/zenodo.24918423)

# em-topology-lab

**Symbolic and 3D Yee FDTD Exploration of Electromagnetic Torus Knots, Photonic Time-Crystal Slabs, and Quantum Sensor Coupling**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](requirements.txt)
[![Verification: SymPy + Numerical](https://img.shields.io/badge/Verification-SymPy%20Exact%200%20%2B%20Conservation%20Suites-brightgreen.svg)](docs/LAB_NOTEBOOK.md)

## Overview

`em-topology-lab` is a self-contained computational physics laboratory of eleven standalone, importable Python modules organized into two research tracks—**Electromagnetic Topology & Photonic Time Crystals** (`src/topology_ptc/`) and **Quantum Sensing, Superconducting Junctions & Gravity/QET** (`src/quantum_sensing/`).

Every module enforces a strict two-tier verification discipline (documented in `.clinerules` and [`docs/LAB_NOTEBOOK.md`](docs/LAB_NOTEBOOK.md)):
1. **Symbolic verification in SymPy**: Every analytical derivation, vector-calculus identity, gauge relation, ODE/PDE reduction, transfer-matrix identity, and quantum operator commutator is reduced symbolically to exact `0` residuals.
2. **Numerical conservation & benchmark audits**: Every CLI entry point runs an explicit conservation/invariant verification suite (exact discrete $\nabla_h\cdot\mathbf{B} = 0$, radiation-gauge tracking $\mathbf{B} = \nabla_h\times\mathbf{A}$, quadrature invariants, density-matrix physicality, unitarity, and published literature benchmark tables), prints a structured `PASS`/`FAIL` summary, and exits non-zero if any check fails.

Full mathematical derivations, audited paper typo/constant corrections, and quantitative findings across Entries #1–#10 are recorded in **[`docs/LAB_NOTEBOOK.md`](docs/LAB_NOTEBOOK.md)**.

---

## Visual Highlights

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

See **[`docs/LAB_NOTEBOOK.md`](docs/LAB_NOTEBOOK.md)** for full analytical derivations, SymPy proofs, and quantitative tables for all ten entries.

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
│   ├── topology_ptc/                   # Track 1: Electromagnetic field topology & PTC FDTD
│   │   ├── hopfion_potentials.py       # (1,1) hopfion & (p,q) torus-knot radiation-gauge potentials
│   │   ├── hopfion_fdtd.py             # 3D Yee FDTD hopfion in vacuum & uniform PTC
│   │   ├── ptc_slab_experiment.py      # Uniform PTC vs. finite-thickness PTC slabs
│   │   ├── torus_knot_ptc.py           # (2,3) trefoil knot vs. (1,1) hopfion in PTC slabs
│   │   ├── torus_knot_causal_ptc.py    # (2,3) trefoil knot in a causal Drude-Lorentz ADE PTC slab
│   │   ├── anapole_vortex_ring_ptc.py  # Super-light-line alternating N-vortex toroidal anapole sweep
│   │   └── anapole_grid_convergence.py # 3-level (64^3, 96^3, 128^3) O(dx^2) Richardson convergence audit
│   └── quantum_sensing/                # Track 2: Quantum sensing, superconducting junctions & QET
│       ├── qet_storage_sim.py          # 3-qubit Quantum Energy Teleportation & storage
│       ├── josephson_quadrupole.py     # Superconducting tunnel junction & quadrupole A-modulation
│       ├── gw_layered_mirror.py        # Layered Al-Ir GW mirror & emitter-deflector scaling
│       └── acrsa_sec_sim.py            # ACRSA triplet spin-electric coupling & hopfion sensing
├── docs/
│   └── LAB_NOTEBOOK.md                 # Full derivations, audited paper corrections & verification logs
├── figures/                            # Headless Matplotlib (Agg) output PNGs for all 11 modules
├── papers/                             # Local reference directory (third-party PDFs excluded via .gitignore)
├── pyproject.toml                      # PEP 621 package metadata (v1.3.0)
├── requirements.txt                    # Exact pinned dependencies from Python 3.12.10 .venv
├── .zenodo.json                        # Zenodo software archive metadata
├── CITATION.cff                        # Citation File Format (CFF 1.2.0) metadata
├── LICENSE                             # MIT License
└── .gitignore                          # Excludes .venv/, __pycache__/, *.pyc, papers/*.pdf
```

---

## Environment Setup & Reproduction

All simulations were developed and validated with **Python 3.12.10** and the pinned packages in [`requirements.txt`](requirements.txt) (`numpy==2.5.5`, `scipy==1.18.1`, `matplotlib==3.11.2`, `sympy==1.14.0`, `mpmath==1.3.0`). Figures are rendered non-interactively via Matplotlib `Agg` and saved to the root `figures/` folder regardless of working directory.

### 1. Create and populate the virtual environment (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install --upgrade pip
& '.\.venv\Scripts\pip.exe' install -r requirements.txt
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
```

### 4. Run the full 11-module verification suite (PowerShell)

```powershell
$scripts = @(
    @('src/topology_ptc/hopfion_potentials.py'),
    @('src/topology_ptc/hopfion_fdtd.py'),
    @('src/topology_ptc/ptc_slab_experiment.py'),
    @('src/topology_ptc/torus_knot_ptc.py'),
    @('src/topology_ptc/torus_knot_causal_ptc.py'),
    @('src/topology_ptc/anapole_vortex_ring_ptc.py'),
    @('src/topology_ptc/anapole_grid_convergence.py', '--levels', '64'),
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
Write-Host "`nAll 11 verification suites completed with exit code 0." -ForegroundColor Green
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

---

## Citation & License

This software is released under the **MIT License** (see [`LICENSE`](LICENSE)).  
Machine-readable citation and Zenodo archive metadata are provided in [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json).

