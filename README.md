[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.YOUR_DOI_NUMBER.svg)](https://doi.org/10.5281/zenodo.YOUR_DOI_NUMBER)

# em-topology-lab

**Symbolic and 3D Yee FDTD Exploration of Electromagnetic Torus Knots, Photonic Time-Crystal Slabs, and Quantum Sensor Coupling**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](requirements.txt)
[![Verification: SymPy + Numerical](https://img.shields.io/badge/Verification-SymPy%20Exact%200%20%2B%20Conservation%20Suites-brightgreen.svg)](LAB_NOTEBOOK.md)

## Overview

`em-topology-lab` is a self-contained computational physics laboratory of eight standalone, importable Python modules investigating electromagnetic field topology, time-varying photonic media, superconducting tunnel-junction dynamics, gravitational-wave reflection scaling, and quantum sensing/energy-teleportation protocols.

Every module enforces a strict two-tier verification discipline (documented in `.clinerules` and [`LAB_NOTEBOOK.md`](LAB_NOTEBOOK.md)):
1. **Symbolic verification in SymPy**: Every analytical derivation, vector-calculus identity, gauge relation, ODE/PDE reduction, transfer-matrix identity, and quantum operator commutator is reduced symbolically to exact `0` residuals.
2. **Numerical conservation & benchmark audits**: Every CLI entry point runs an explicit conservation/invariant verification suite (exact discrete $\nabla_h\cdot\mathbf{B} = 0$, radiation-gauge tracking $\mathbf{B} = \nabla_h\times\mathbf{A}$, quadrature invariants, density-matrix physicality, unitarity, and published literature benchmark tables), prints a structured `PASS`/`FAIL` summary, and exits non-zero if any check fails.

Full mathematical derivations, audited paper typo/constant corrections, and quantitative findings are recorded in [`LAB_NOTEBOOK.md`](LAB_NOTEBOOK.md).

---

## Verified Computational Physics Modules & Figures

| # | Module | Physics Domain & Source Basis | SymPy Exact `0` Checks | Key Verified Residual / Result | Generated Figure | Status |
|---|---|---|---|---|---|---|
| 1 | [`hopfion_potentials.py`](hopfion_potentials.py) | 3D Rañada $(1,1)$ Hopfion & generalized $(p,q)$ Bateman–Rañada torus knots in closed-form radiation gauge ($\Phi=0$, $\nabla\cdot\mathbf{A}=0$) | 6 / 6 (plus 6 / 6 $(p,q)$ checks) | $\|H_m - \pi^2\| = 2.13\times 10^{-14}$, $\|U - 2\pi^2\| = 4.26\times 10^{-14}$, null invariants $< 10^{-15}$ | `figures/hopfion_potentials.png` | **PASS** |
| 2 | [`josephson_quadrupole.py`](josephson_quadrupole.py) | Nonlinear two-level superconducting tunnel junction & opposing quadrupole $\mathbf{A}$-modulation coupled to a 3D hopfion (arXiv:2307.00503v2) | 6 / 6 | $\|\rho_1 + \rho_2 - 2\rho_0\| = 1.33\times 10^{-15}$, Eq. (24) residual $2.79\times 10^{-14}$, envelope correlation $r = 0.9998$ | `figures/josephson_quadrupole.png` | **PASS** |
| 3 | [`qet_storage_sim.py`](qet_storage_sim.py) | 3-qubit enhanced Quantum Energy Teleportation (QET), Strong Local Passivity (SLP), and energy storage (arXiv:2409.03973v1) | 4 / 4 | Table I 3-d.p. err `0.000`, $\|\Delta E_{\mathrm{pulse}}\| = 8.88\times 10^{-16}$, $\Delta E_C = +0.295444$ | `figures/qet_storage_sim.png` | **PASS** |
| 4 | [`gw_layered_mirror.py`](gw_layered_mirror.py) | Layered fcc Al–Ir gravitational-wave mirror $SU(1,1)$ transfer matrices & coupled quadrupole emitter-deflector scaling (arXiv:2502.01687v2, arXiv:2307.00503v2) | 11 / 11 | Float64 flux err $2.22\times 10^{-14}$; 140-digit `mpmath` saturation ($N = 2.74\times 10^{23}$) flux err $8.25\times 10^{-122}$ | `figures/gw_layered_mirror.png` | **PASS** |
| 5 | [`acrsa_sec_sim.py`](acrsa_sec_sim.py) | ACRSA photogenerated charge-transfer triplet ($S=1$) spin-electric coupling, X-band Hahn-echo modulation, and 2D hopfion quantum sensor array (arXiv:2506.19640v2) | 8 / 8 | $\|\Delta\mathrm{Tr}\,\rho\| = 2.2\times 10^{-16}$, isotropic $\|Q_{\mathrm{PMMA}}\| = 1.03\times 10^{-14}$, $E_{\min} = 1.24\times 10^5\ \mathrm{V/m}$ | `figures/acrsa_sec_sim.png` | **PASS** |
| 6 | [`hopfion_fdtd.py`](hopfion_fdtd.py) | 3D staggered Yee FDTD ($64^3$, 200 steps, 2nd-order Mur ABC) of a $(1,1)$ hopfion in vacuum, static dielectric, and uniform Photonic Time Crystal ($k$-gap) | 6 / 6 | $\|\Delta\nabla_h\cdot\mathbf{B}\| = 3.78\times 10^{-14}$, $\|\mathbf{B} - \nabla_h\times\mathbf{A}\|_{\mathrm{rel}} = 6.26\times 10^{-16}$, $24.75\times$ energy / $39.50\times$ peak helicity gain | `figures/hopfion_fdtd.png` | **PASS** |
| 7 | [`ptc_slab_experiment.py`](ptc_slab_experiment.py) | Controlled 3D Yee FDTD spatial symmetry-breaking comparison: uniform PTC vs. finite-thickness PTC slabs ($z_{\mathrm{slab}} \in \{1.0, 2.0, 3.5\}\,L_0$) | 5 / 5 | $\|\Delta\nabla_h\cdot\mathbf{B}\| = 4.75\times 10^{-14}$, Parseval err $6.40\times 10^{-16}$, peak opposite-helicity mixing $\chi_- = 18.10\%$ at $z_{\mathrm{slab}} = 2.0\,L_0$ | `figures/hopfion_ptc_slab_comparison.png` | **PASS** |
| 8 | [`torus_knot_ptc.py`](torus_knot_ptc.py) | Higher-order $(2,3)$ trefoil torus knot ($\mathrm{Lk} = +6$) vs. $(1,1)$ hopfion ($\mathrm{Lk} = +1$) in uniform PTC & finite PTC slabs ($64^3$, 200 steps) | 10 / 10 | $\|\Delta\nabla_h\cdot\mathbf{B}\| = 3.4\times 10^{-14}$, $\mathrm{Lk}(2,3) = +6.00105$, inverted $\langle H_m/U\rangle$ shift `0.177 -> 0.313` vs. `0.500 -> 0.397` | `figures/torus_knot_ptc.png` | **PASS** |

---

## Repository Structure

```text
em-topology-lab/
├── hopfion_potentials.py       # Module 1: (1,1) hopfion & (p,q) torus-knot radiation-gauge potentials
├── josephson_quadrupole.py     # Module 2: Superconducting tunnel junction & quadrupole A-modulation
├── qet_storage_sim.py          # Module 3: 3-qubit Quantum Energy Teleportation & storage
├── gw_layered_mirror.py        # Module 4: Layered Al-Ir GW mirror & emitter-deflector scaling
├── acrsa_sec_sim.py            # Module 5: ACRSA triplet spin-electric coupling & hopfion sensing
├── hopfion_fdtd.py             # Module 6: 3D Yee FDTD hopfion in vacuum & uniform PTC
├── ptc_slab_experiment.py      # Module 7: Uniform PTC vs. finite-thickness PTC slabs
├── torus_knot_ptc.py           # Module 8: (2,3) trefoil knot vs. (1,1) hopfion in PTC slabs
├── figures/                    # Headless Matplotlib (Agg) output PNGs for all 8 modules
├── papers/                     # Local reference directory (third-party PDFs excluded via .gitignore)
├── LAB_NOTEBOOK.md             # Full derivations, audited paper corrections & verification logs
├── requirements.txt            # Exact pinned dependencies from Python 3.12.10 .venv
├── .zenodo.json                # Zenodo software archive metadata
├── CITATION.cff                # Citation File Format (CFF 1.2.0) metadata
├── LICENSE                     # MIT License
└── .gitignore                  # Excludes .venv/, __pycache__/, *.pyc, papers/*.pdf
```

---

## Environment Setup & Reproduction (Windows PowerShell)

All simulations were developed and validated with **Python 3.12.10** and the pinned packages in [`requirements.txt`](requirements.txt) (`numpy==2.5.5`, `scipy==1.18.1`, `matplotlib==3.11.2`, `sympy==1.14.0`, `mpmath==1.3.0`). Figures are rendered non-interactively using the Matplotlib `Agg` backend and saved directly under `figures/`.

### 1. Create and populate the virtual environment

```powershell
# From the repository root:
py -3.12 -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install --upgrade pip
& '.\.venv\Scripts\pip.exe' install -r requirements.txt
```

### 2. Run each verified module individually

```powershell
# Module 1: 3D Ranada (1,1) Hopfion & (p,q) Torus Knots in Radiation Gauge
& '.\.venv\Scripts\python.exe' .\hopfion_potentials.py

# Module 2: Nonlinear Superconducting Tunnel Junction & Quadrupole A-Modulation
& '.\.venv\Scripts\python.exe' .\josephson_quadrupole.py

# Module 3: 3-Qubit Quantum Energy Teleportation & Storage Protocol
& '.\.venv\Scripts\python.exe' .\qet_storage_sim.py

# Module 4: Layered Al-Ir Gravitational Wave Mirror & Emitter-Deflector Scaling
& '.\.venv\Scripts\python.exe' .\gw_layered_mirror.py

# Module 5: ACRSA Charge-Transfer Triplet SEC & 2D Hopfion Quantum Sensor Array
& '.\.venv\Scripts\python.exe' .\acrsa_sec_sim.py

# Module 6: 3D Yee FDTD (64^3, 200 steps) of (1,1) Hopfion in Vacuum & Uniform PTC
& '.\.venv\Scripts\python.exe' .\hopfion_fdtd.py

# Module 7: Uniform PTC vs. Finite-Thickness PTC Slabs (z_slab in {1.0, 2.0, 3.5} L_0)
& '.\.venv\Scripts\python.exe' .\ptc_slab_experiment.py

# Module 8: Higher-Order (2,3) Trefoil Knot vs. (1,1) Hopfion in PTC Slabs (64^3, 200 steps)
& '.\.venv\Scripts\python.exe' .\torus_knot_ptc.py
```

### 3. Optional CLI flags for 3D Yee FDTD modules

The three 3D FDTD modules (`hopfion_fdtd.py`, `ptc_slab_experiment.py`, and `torus_knot_ptc.py`) support optional CLI flags for quick coarse-grid verification or serial debugging:

```powershell
& '.\.venv\Scripts\python.exe' .\hopfion_fdtd.py --grid 32 --steps 60 --ptc-mode ptc_full
& '.\.venv\Scripts\python.exe' .\ptc_slab_experiment.py --grid 32 --steps 60 --serial
& '.\.venv\Scripts\python.exe' .\torus_knot_ptc.py --grid 32 --steps 60 --serial
```

### 4. Run the full 8-module verification suite

```powershell
$scripts = @(
    'hopfion_potentials.py',
    'josephson_quadrupole.py',
    'qet_storage_sim.py',
    'gw_layered_mirror.py',
    'acrsa_sec_sim.py',
    'hopfion_fdtd.py',
    'ptc_slab_experiment.py',
    'torus_knot_ptc.py'
)
foreach ($s in $scripts) {
    Write-Host "`n>>> Running $s ..." -ForegroundColor Cyan
    & '.\.venv\Scripts\python.exe' ".\$s"
    if ($LASTEXITCODE -ne 0) { throw "Verification FAILED in $s (exit code $LASTEXITCODE)" }
}
Write-Host "`nAll 8 verification suites completed with exit code 0." -ForegroundColor Green
```


---

## AI-Assisted Research & Verification Disclosure

In the interest of full scientific transparency and reproducibility, please note that **the simulation code, SymPy symbolic verification proofs, numerical conservation harnesses, and lab-notebook documentation in this repository were generated and iteratively audited via AI-assisted workflows** grounded in curated open-access physics literature (arXiv preprints and peer-reviewed foundational papers).

To guard against unverified algebra, sign errors, or unphysical approximations, every computational claim in `em-topology-lab` is subjected to programmatic verification:
- All analytical derivations, vector-calculus identities, gauge relations, ODE/PDE reductions, and quantum operator identities are verified symbolically in **SymPy** to exact `0` residuals.
- All numerical kernels are cross-checked via explicit conservation laws, high-precision quadrature (`scipy.integrate.quad` / `mpmath`), and direct comparison against published benchmark tables and equations (with discovered typographical/constant discrepancies documented in [`LAB_NOTEBOOK.md`](LAB_NOTEBOOK.md)).

Independent review, replication, and scrutiny by domain researchers are explicitly welcomed and encouraged prior to building upon or citing any derived numerical findings.

---

## Referenced Literature

Third-party PDFs are **not redistributed** in this public repository (excluded via `.gitignore` under `papers/*.pdf`). Readers should retrieve the original open-access preprints directly from arXiv using the identifiers and DOIs below.

### Curated arXiv Preprints

1. **V. Atanasov & A. Saxena (2024)** — *Mass Oscillations in Superconducting Junctions for Gravitational Wave Emission and Detection*  
   - arXiv: [`arXiv:2307.00503v2`](https://arxiv.org/abs/2307.00503) | DOI: [`10.48550/arXiv.2307.00503`](https://doi.org/10.48550/arXiv.2307.00503)  
   - *Used in*: `josephson_quadrupole.py`, `gw_layered_mirror.py`

2. **W. Lin, N. Mata-Cervera, Y. Ota, Y. Shen & S. Iwamoto (2024)** — *Space-Time Hopfion Crystals*  
   - arXiv: [`arXiv:2406.06096v1`](https://arxiv.org/abs/2406.06096) | DOI: [`10.48550/arXiv.2406.06096`](https://doi.org/10.48550/arXiv.2406.06096)  
   - *Context*: Space-time optical hopfion topology motivating `hopfion_fdtd.py`, `ptc_slab_experiment.py`, and `torus_knot_ptc.py`

3. **S. Xie, M. Sajjan & S. Kais (2024)** — *Extracting and Storing Energy From a Quasi-Vacuum on a Quantum Computer*  
   - arXiv: [`arXiv:2409.03973v1`](https://arxiv.org/abs/2409.03973) | DOI: [`10.48550/arXiv.2409.03973`](https://doi.org/10.48550/arXiv.2409.03973)  
   - *Used in*: `qet_storage_sim.py`

4. **V. Atanasov & A. Saxena (2025)** — *Gravitational Waves beyond the Linear Approximation and Gravitational Wave Reflection*  
   - arXiv: [`arXiv:2502.01687v2`](https://arxiv.org/abs/2502.01687) | DOI: [`10.48550/arXiv.2502.01687`](https://doi.org/10.48550/arXiv.2502.01687)  
   - *Used in*: `gw_layered_mirror.py`

5. **N. Fontana, M. V. Vaganov, G. Moise, W. K. Myers, K. Peng, A. Ardavan & J. Liu (2025)** — *Electric-field Quantum Sensing Exploiting a Photogenerated Charge-transfer Triplet State in an Organic Molecule*  
   - arXiv: [`arXiv:2506.19640v2`](https://arxiv.org/abs/2506.19640) | DOI: [`10.48550/arXiv.2506.19640`](https://doi.org/10.48550/arXiv.2506.19640)  
   - *Used in*: `acrsa_sec_sim.py`

6. **O. Segal, N. Konforty, O. Schiller, M. J. Tolchin, T. Yasniger, M. Birk, A. Palatnik, S. Saha, P. Sidorenko, J.-P. Maria, Y. Plotnik & M. Segev (2026)** — *About Time: Observation of Time-Reflection at Optical Frequencies*  
   - arXiv: [`arXiv:2605.15632v1`](https://arxiv.org/abs/2605.15632) | DOI: [`10.48550/arXiv.2605.15632`](https://doi.org/10.48550/arXiv.2605.15632)  
   - *Context*: Optical time-interface / photonic time-crystal physics motivating `hopfion_fdtd.py`, `ptc_slab_experiment.py`, and `torus_knot_ptc.py`

### Foundational Electromagnetic Topology, FDTD & PTC Literature

- **A. F. Rañada (1989)**, *A topological theory of the electromagnetic field*, Lett. Math. Phys. **18**, 97–106. DOI: [`10.1007/BF00401864`](https://doi.org/10.1007/BF00401864)
- **H. Kedia, I. Bialynicki-Birula, D. Peralta-Salas & W. T. M. Irvine (2013)**, *Tying Knots in Light Fields*, Phys. Rev. Lett. **111**, 150404. arXiv: [`arXiv:1302.0342`](https://arxiv.org/abs/1302.0342) | DOI: [`10.1103/PhysRevLett.111.150404`](https://doi.org/10.1103/PhysRevLett.111.150404)
- **M. Arrayás, D. Bouwmeester & J. L. Trueba (2017)**, *Knots in electromagnetism*, Phys. Rep. **667**, 1–61. DOI: [`10.1016/j.physrep.2016.11.001`](https://doi.org/10.1016/j.physrep.2016.11.001)
- **K. S. Yee (1966)**, *Numerical solution of initial boundary value problems involving Maxwell's equations in isotropic media*, IEEE Trans. Antennas Propag. **14**(3), 302–307. DOI: [`10.1109/TAP.1966.1138693`](https://doi.org/10.1109/TAP.1966.1138693)
- **G. Mur (1981)**, *Absorbing boundary conditions for the finite-difference approximation of the time-domain electromagnetic-field equations*, IEEE Trans. Electromagn. Compat. **EMC-23**(4), 377–382. DOI: [`10.1109/TEMC.1981.303970`](https://doi.org/10.1109/TEMC.1981.303970)
- **E. Lustig, Y. Sharabi & M. Segev (2018)**, *Topological aspects of photonic time crystals*, Optica **5**, 1390–1395. DOI: [`10.1364/OPTICA.5.001390`](https://doi.org/10.1364/OPTICA.5.001390)
- **M. Lyubarov, Y. Lumer, A. Dikopoltsev, E. Lustig, Y. Sharabi & M. Segev (2022)**, *Amplified emission and lasing in photonic time crystals*, Science **377**, 425–428. DOI: [`10.1126/science.abo3324`](https://doi.org/10.1126/science.abo3324)

---

## Citation & License

This software is released under the **MIT License** (see [`LICENSE`](LICENSE)).  
Machine-readable citation and Zenodo archive metadata are provided in [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json).

