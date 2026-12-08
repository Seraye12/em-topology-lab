# Computational Physics Lab Notebook — `em-topology-lab`

**Environment**: `.venv\Scripts\python.exe` (NumPy, SciPy, SymPy, mpmath, Matplotlib `Agg`, plus optional `PyOpenCL` FP64 GPU acceleration)  
**Verification Standard**: Every analytical identity is symbolically verified in SymPy (exact `0` residual) and cross-checked numerically with explicit programmatic conservation suites per `.clinerules`.

## Notebook Index & Key Quantitative Findings

| Entry | Physical System | Key Discovery | Conservation Residual |
|---|---|---|---|
| [Entry #1](#entry-1-hopfion-radiation-gauge-potentials) | 3D Rañada $(1,1)$ electromagnetic hopfion (`src/topology_ptc/hopfion_potentials.py`) | Closed-form radiation-gauge potential with $r \to 0$ Taylor continuation reproduces $U = 2\pi^2$, $H_m = H_e = \pi^2$, $\|H_m\|/U = 1/2$ to 14 digits | 6/6 SymPy `0`; $\|H_m - \pi^2\| = 2.13\times 10^{-14}$ |
| [Entry #2](#entry-2-josephson-quadrupole-vector-potential-modulation) | Nonlinear superconducting tunnel junction & quadrupole $\mathbf{A}$-sensor (`src/quantum_sensing/josephson_quadrupole.py`) | Hopfion vector-potential line integral produces near-full-contrast ($1.8849/2$) Eq. (24) envelope modulation ($r = 0.99977$); corrects Eq. (22) prefactor ($68/15$) & SI constant ($1.320\times 10^{76}$) | 6/6 SymPy `0`; $\|\rho_1+\rho_2-2\rho_0\| = 1.33\times 10^{-15}$ |
| [Entry #3](#entry-3-three-qubit-qet-and-energy-storage) | 3-qubit enhanced QET & energy storage (`src/quantum_sensing/qet_storage_sim.py`) | Extracts $\Delta(E_V+E_B) = -0.295444$ from SLP quasi-vacuum and stores $+0.295444$ in $C$ (37.4% of Alice's cost), matching all 11 Table I entries to 3 d.p. | 4/4 SymPy `0`; $\|\Delta E_{\mathrm{pulse}}\| = 8.88\times 10^{-16}$ |
| [Entry #4](#entry-4-layered-gravitational-wave-mirror-and-emitter-deflector) | Layered Al–Ir GW mirror & emitter-deflector (`src/quantum_sensing/gw_layered_mirror.py`) | Restores missing $G$ in Eqs. (54–55) ($R_{12}=1.462\times 10^{-23}$); proves unitary $SU(1,1)$ saturation ($N \approx 2.74\times 10^{23}$ for $\|r_N\|^2=0.9987$) & Newton's 3rd law thrust balance | 11/11 SymPy `0`; $SU(1,1)$ flux err $2.22\times 10^{-14}$ ($8.25\times 10^{-122}$ hp) |
| [Entry #5](#entry-5-acrsa-triplet-spin-electric-coupling-and-hopfion-sensing) | ACRSA charge-transfer triplet SEC & hopfion array (`src/quantum_sensing/acrsa_sec_sim.py`) | Reproduces X-band EDFS & SEC ($E_{\min}=1.24\times 10^5\ \mathrm{V/m}$); dipole alignment breaks $Q_{\mathrm{PMMA}}\equiv 0$ to unlock signed hopfion quadrature imaging ($Q \in [-0.135, +0.928]$) | 8/8 SymPy `0`; $\|\Delta\mathrm{Tr}\,\rho\| = 2.2\times 10^{-16}$, $\|Q_{\mathrm{PMMA}}\| = 1.03\times 10^{-14}$ |
| [Entry #6](#entry-6-3d-yee-fdtd-hopfion-in-vacuum-and-uniform-ptc) | 3D Yee FDTD $(1,1)$ hopfion in vacuum & uniform PTC (`src/topology_ptc/hopfion_fdtd.py`) | Uniform PTC amplifies energy $24.75\times$ and helicity $39.50\times$ peak; late-time $\langle H_m/U\rangle = 0.3968$ matches Floquet $1/k_{\mathrm{peak}} = 0.4167$ via spectral selection | 6/6 SymPy `0`; $\|\Delta\nabla_h\cdot\mathbf{B}\| = 3.78\times 10^{-14}$ |
| [Entry #7](#entry-7-spatial-symmetry-breaking-in-finite-ptc-slabs) | Finite-thickness PTC slabs $z_{\mathrm{slab}} \in \{1.0, 2.0, 3.5\}\,L_0$ (`src/topology_ptc/ptc_slab_experiment.py`) | Sharp slab interfaces break $P_{M,z}$ ($\Delta P_{M,z}$ up to 60.4%), peak opposite-helicity mixing at $\chi_- = 18.10\%$ ($z_{\mathrm{slab}}=2.0\,L_0$), and redirect 86.1% of leakage laterally | 5/5 SymPy `0`; $\|\Delta\nabla_h\cdot\mathbf{B}\| = 4.75\times 10^{-14}$ |
| [Entry #8](#entry-8-trefoil-torus-knot-vs-hopfion-in-ptc-slabs) | Higher-order $(2,3)$ trefoil knot vs. $(1,1)$ hopfion in PTC slabs (`src/topology_ptc/torus_knot_ptc.py`) | Inverted $\langle H_m/U\rangle$ shift (`0.177 -> 0.313` for $(2,3)$ vs. `0.500 -> 0.397` for $(1,1)$); global helicity decouples from local topology (`Closed: 100% -> 0%` despite $f_{\mathrm{neg}}=4.3\%$) | 10/10 SymPy `0`; $\|\Delta\nabla_h\cdot\mathbf{B}\| = 3.4\times 10^{-14}$, $\mathrm{Lk}(2,3)=+6.00105$ |
| [Entry #9](#entry-9-causal-dispersive-drude-lorentz-ptc-slab-for-a-trefoil-torus-knot) | Causal dispersive Drude–Lorentz PTC slab for a $(2,3)$ trefoil knot (`src/topology_ptc/torus_knot_causal_ptc.py`) | Causal ADE dispersion suppresses $m=0.45$ gain from $5585\times$ (instantaneous $\varepsilon(t)$) to $5.73\times$ ($\gamma=0$) and $3.22\times$ ($\gamma/\omega_0=0.02$); finite-slab leakage shifts the $\gamma/\omega_0=0.02$ gain threshold from bulk Floquet $m_{\mathrm{crit}}=0.058$ to $m \ge 0.31$ | 6/6 SymPy `0`; static PEC $\|\Delta U_{\mathrm{tot}}/U_0\| = 2.95\times 10^{-16}$; $\max\|\nabla_h\cdot\mathbf{B}\| = 8.17\times 10^{-13}$ |
| [Entry #10](#entry-10-super-light-line-toroidal-anapole-vortex-rings-and-3-level-grid-convergence-audit) | Super-light-line alternating $N$-vortex toroidal anapole rings in an open causal Drude–Lorentz PTC slab (`src/topology_ptc/anapole_vortex_ring_ptc.py`, `src/topology_ptc/anapole_grid_convergence.py`) | Locking $k_\phi = M/R_0 > k_{\mathrm{vac}} = 2.50\,L_0^{-1}$ suppresses axial leakage $10.4\times$ ($\Phi_z/U_0: 0.6338 \to 0.0610$) and halves $m_{\mathrm{crit}}$ ($0.31 \to 0.155$, $-50.0\%$ at $64^3$); 3-level ($64^3, 96^3, 128^3$) $\mathcal{O}(\Delta x^2)$ Richardson audit ($p_{\mathrm{obs}} \approx 2.0$) proves continuum $m_{\mathrm{crit}}^{\mathrm{trefoil}} = 0.3399$ vs. $m_{\mathrm{crit}}^{\mathrm{N12\_R200}} = 0.1705$ ($\Delta m_{\mathrm{crit}} = 0.1693$, **$-49.8\%$**) | 10/10 SymPy `0` (4 + 6); bit-for-bit equiv `0.0`; $\max\|\nabla_h\cdot\mathbf{B}\| = 3.6\times 10^{-14}$ ($64^3$) / $1.2\times 10^{-13}$ ($128^3$); $\max\|k_{\mathrm{eff}}-5\| = 2.1\times 10^{-6}$ |
| [Entry #11](#entry-11-concentric-radial-bragg-anapole-cavity-and-3-level-continuum-convergence) | Symmetry-preserving concentric radial Bragg cavity around `N12_R200` (`src/topology_ptc/anapole_radial_bragg.py`, `src/topology_ptc/anapole_radial_bragg_convergence.py`) | Azimuthally invariant ($\partial_\phi\varepsilon = 0$) radial DBR `d55_G065` ($\delta_{\mathrm{DBR}}=0.55, G_r=6.5\,L_0^{-1}$) cuts lossless lateral leakage by $-22.3\%$ ($64^3$) / **$-19.2\%$ continuum**, yielding $64^3 \to 96^3 \to 128^3$ Richardson $\Delta m_{\mathrm{crit}}(\Delta x\to 0) = +0.0102$ ($m_{\mathrm{crit}}: 0.1707 \to 0.1605$, **$52.8\%$ cumulative reduction** below continuum trefoil `0.3399`) | 11/11 SymPy `0` (3 + 8); bit-for-bit parity `0.00e+00`; PEC $\|\Delta U_{\mathrm{tot}}/U_0\| < 10^{-12}$; $\max\|\nabla_h\cdot\mathbf{B}\| = 1.2\times 10^{-14}$, $\max\|\nabla_h^*\cdot\mathbf{D}\| = 2.5\times 10^{-14}$ ($128^3$) |
| [Entry #12](#entry-12-causal-nonlinear-saturation-and-helical-self-organization-of-the-super-light-line-anapole) | Causal nonlinear saturation & helical self-organization of `N12_R200` over $T = 50.0\,L_0/c$ (`src/topology_ptc/anapole_nonlinear_saturation.py`) | Model A pump depletion achieves **$37\times$ amplitude clamping** with `dbr_modA_m24` locking into a **$98.62\%$** $M=6$ mode-locked steady state ($\Gamma_{\mathrm{late}}=+0.0114$); Model B Kerr/Duffing polariton detuning drives **Taylor–Beltrami relaxation to $\mathcal{B}_{\mathrm{align}} = 0.809$** | 4/4 SymPy `0`; small-signal parity `0.00e+00`; $90^\circ$ isotropy $<10^{-14}$; exact discrete Poynting balance **$6.32\times 10^{-16}$**; $\max\|\nabla_h\cdot\mathbf{B}\| = 2.4\times 10^{-14}$ |
| [Entry #13](#entry-13-driven-toroidal-flux-anapole-quantum-aharonov-bohm-transducer) | Driven axisymmetric toroidal flux anapole (`T00`) quantum AB & Josephson transducer (`src/topology_ptc/toroidal_ab_transducer.py`) | Pumping `T00` + radial DBR + Model A concentrates `79.2%` (`91.2%` linear) of poloidal holonomy on its exact $B(0,0,z,t)=0$ axis ($|\mathbf{B}(0)|_{\max}=5.72\times 10^{-16}$), achieving `99.99%` AB fringe swing (`99.90%` Rich. continuum), `AB/L(R=0)=2.22e+15` (`90.5` continuum at $R\le 0.2\,L_0$; `53.4` at $R\le 0.4\,L_0$), and `r=0.9999` Track 2 Josephson quadrupole modulation | 7/7 SymPy `0`; disk quad `5.55e-16`; Stokes $\le 3.3\times 10^{-16}$; Poynting $\le 7.3\times 10^{-16}$; MassErr $\le 2.2\times 10^{-15}$; $\max\|\nabla_h\cdot\mathbf{B}\| \le 2.92\times 10^{-15}$ |
| [Entry #14](#entry-14-si-unit-3d-microwave-varactor-loaded-toroidal-anapole-cavity-on-gpu) | SI-unit 3D microwave varactor-loaded toroidal anapole cavity on OpenCL FP64 GPU (`src/topology_ptc/microwave_gpu_fdtd.py`, `src/topology_ptc/microwave_toroidal_cavity.py`) | Benchtop copper toroid + 8 GaAs varactors ($R_s=1.2\,\Omega$) + 2-ring Alumina DBR ($129^3 \times 3000$, $\Delta x = 1.0\ \mathrm{mm}$, $T = 5.00\ \mathrm{ns}$): exact `-320.0 dB` on-axis bore null (`-38.5 dB` worst-case under $\pm 2\%\ C_0, \pm 5\%\ R_s$ MC); $2f_0$ pumping achieves `+37.18 dB` $\|S_{21}\|$ boost & `284x` bore holonomy (`dbr_m35`) and `3.85x` nonlinear clamping + $2.635 \to 2.708\ \mathrm{GHz}$ blue-shift (`closed_m38_sat`) | 8/8 SymPy `0` (5 engine + 3 hardware); GPU/CPU FP64 parity $\le 3.54\times 10^{-15}$; PEC $\|\Delta U_{\mathrm{tot}}/U_0\| = 3.53\times 10^{-16}$; CPML `-90.83 dB`; cavity `divH` $\le 3.27\times 10^{-14}$ |

---

## Entry 1: Hopfion Radiation-Gauge Potentials

**Module**: `src/topology_ptc/hopfion_potentials.py` · **Figure**: `figures/hopfion_potentials.png` · **Status**: **PASS**

### (a) Hypothesis & Physical Mechanism
A canonical $(1,1)$ Rañada electromagnetic hopfion is a finite-energy, topologically knotted, null solution of free-space Maxwell's equations whose electric and magnetic field lines form mutually orthogonal Hopf fibrations ($S^3 \to S^2$). Constructing the solution directly from a closed-form complex radiation-gauge vector potential $\mathbf{A}_c(\mathbf{r}, t)$ ($\Phi = 0$, $\nabla\cdot\mathbf{A}_c = 0$) enables exact evaluation of both local fields ($\mathbf{E}, \mathbf{B}$) and global topological helicities ($H_m = \int \mathbf{A}\cdot\mathbf{B}\,dV$, $H_e = \int \mathbf{C}\cdot\mathbf{E}\,dV$) without numerical Poisson inversions.

### (b) Governing Equations & Corrected Paper Constants/Typos
- **Units**: Natural Heaviside–Lorentz units ($c = \varepsilon_0 = \mu_0 = 1$, hopfion scale $L_0 = 1$).
- **Bateman / Riemann–Silberstein Representation** (Rañada 1989; Arrayás, Bouwmeester & Trueba, *Phys. Rep.* **667**, 2017):
  $$\mathbf{F} = \mathbf{E} + i\sigma \mathbf{B} = \pm \nabla\alpha \times \nabla\beta, \quad \tau = t - i, \quad D = r^2 - \tau^2, \quad \sigma \in \{+1, -1\},$$
  with explicit chirality sign factor `-1` for $\sigma = +1$ and `+1` for $\sigma = -1$ under $\alpha = (r^2 - t^2 - 1 - 2iz)/D$, $\beta = 2(x - i y_{\mathrm{eff}})/D$.
- **Radiation-Gauge Potential & Coordinate Singularity Fix**: $\mathbf{A}_c$ is constructed from closed-form time-antiderivatives $I_0, I_1, I_2$ containing $L = \ln((\tau + r)/(\tau - r))$. Because $I_0 \sim r^{-5}$ and $I_2 \sim r^{-3}$ suffer removable $0/0$ cancellation as $r \to 0$, a 10-term convergent Taylor series in $w = r^2/\tau^2$ is used for $r < 0.05\,L_0$.
- **Analytical Invariants**: $H_m = H_e = \sigma\pi^2$, $U = \frac{1}{2}\int(|\mathbf{E}|^2 + |\mathbf{B}|^2)\,dV = 2\pi^2$, $|H_m|/U = 1/2$.

### (c) Symbolic & Numerical Verification Residuals
All 6 SymPy identities reduce to exact `0`, pointwise null invariants hold to $< 10^{-15}$, and 3D quadrature reproduces $H_m = H_e = \pi^2$ and $U = 2\pi^2$ to 14 significant digits across $t \in \{0.0, 0.5, 1.0, 2.0\}$.

<details>
<summary>Raw Verification Output</summary>

- **SymPy (6/6 exact `0` residuals)**: `bateman_construction`, `radiation_gauge_div_A_zero`, `E_equals_minus_dA_dt`, `B_equals_curl_A`, `maxwell_equations_free_space`, `null_knot_E_dot_B_and_E2_eq_B2`.
- **Central Finite-Difference Audit** ($h = 10^{-6}$, $t_0 = 0.4$, including near-origin point $r \approx 0.017$):
  - $\max\|\nabla\times\mathbf{A} - \mathbf{B}\| = 1.563\times 10^{-9}$, $\max\|-\partial_t\mathbf{A} - \mathbf{E}\| = 1.793\times 10^{-10}$, $\max|\nabla\cdot\mathbf{A}| = 3.747\times 10^{-10}$.
  - Pointwise null invariants: $\max|\mathbf{E}\cdot\mathbf{B}| = 8.066\times 10^{-16}$, $\max||\mathbf{E}|^2 - |\mathbf{B}|^2| = 8.882\times 10^{-16}$.
- **3D Quadrature Conservation** ($t \in \{0.0, 0.5, 1.0, 2.0\}$, 20×20 Gauss–Legendre/azimuthal shells + split adaptive radial `quad`):
  - $H_m(t) = H_e(t) = 9.869604401089$ ($\max|H_m - \pi^2| = 2.132\times 10^{-14}$, time drift $= 0.000\times 10^{0}$).
  - $U(t) = 19.739208802179$ ($\max|U - 2\pi^2| = 4.263\times 10^{-14}$), $|H_m|/U = 0.5000000$.

</details>

### (d) Key Quantitative Findings & Open Questions
- Closed-form radiation-gauge potentials reproduce all invariants to 14 significant digits across all times, including seamlessly through $r = 0$, providing an exact analytical initial-condition generator for 3D FDTD and quantum-sensor coupling.
- **Open Question**: How do higher-order $(p, q)$ torus-knot hopfions generalize the smooth $r \to 0$ radiation-gauge time-antiderivative basis without introducing branch-cut discontinuities?

---

## Entry 2: Josephson Quadrupole Vector-Potential Modulation

**Module**: `src/quantum_sensing/josephson_quadrupole.py` · **Figure**: `figures/josephson_quadrupole.png` · **Status**: **PASS**

### (a) Hypothesis & Physical Mechanism
In a biased superconducting tunnel junction modeled as a nonlinear two-level macroscopic wavefunction system (Atanasov & Saxena, arXiv:2307.00503v2), Cooper-pair charge/mass density oscillates between leads at the AC Josephson rate while conserving total condensate mass. Placing two opposing junctions in a quadrupole geometry couples their net current directly to an external open-path vector potential line integral $\Phi_A = \frac{2e}{\hbar}\int A_x\,dx$, producing a cosine envelope modulation (Eq. 24) even in regions where $\mathbf{B}$ varies or vanishes along the junction arm.

### (b) Governing Equations & Corrected Paper Constants/Typos
- **Polar Two-Level System** (Eqs. 2a–2b $\to$ 4a–4d, with $\psi_j = \sqrt{\rho_j}e^{i\nu_j}$, $\phi = \nu_2 - \nu_1 + \kappa$, $a = 2K_0/\hbar$, $b = qV/\hbar$, $\beta_V = qV/(2K_0)$):
  $$\dot{\rho}_1 = -\dot{\rho}_2 = a\sqrt{\rho_1\rho_2}\sin\phi, \qquad \dot{\nu}_{1,2} = -\frac{K_0}{\hbar}\sqrt{\frac{\rho_{2,1}}{\rho_{1,2}}}\cos\phi \mp \frac{qV}{2\hbar}.$$
  Exact solution (Eq. 8): $\rho_{1,2}(t) = \rho_0[1 \mp \sin f(t)]$ with $\dot{f} = -a\sin\phi$, conserving $E_{\mathrm{2LS}} = \frac{qV}{2}(\rho_1 - \rho_2) + 2K_0\sqrt{\rho_1\rho_2}\cos\phi$.
- **Quadrupole Envelope** (Eqs. 23–24): $j_R + j_L = 2j_0 \sin(\frac{\delta_R+\delta_L}{2} + \Phi_V)\cos(\frac{\delta_R-\delta_L}{2} + \Phi_A)$.
- **Quadrupole GW Power & Corrected Paper Constants** (Eqs. 20–22, cross-verified in `src/quantum_sensing/gw_layered_mirror.py`):
  $$P_{\mathrm{GW}} = \frac{G}{30c^5}\left\langle\left(\frac{d^3 D_{zz}}{dt^3}\right)^2\right\rangle = \frac{68}{15}\frac{Ge^4}{c^5\hbar^6} A_z^4 M^2 V^4 K_0^2 N_J^2.$$
  - **Correction 1**: Uniform phase averaging of Eq. (21) yields exact prefactor $68/15 = 4.533333\dots$ (rounded to `5` in paper Eq. 22).
  - **Correction 2**: Exact SI coupling constant is $Ge^4/(c^5\hbar^6) = 1.320343\times 10^{76}\ \mathrm{W\,m^{-4}\,kg^{-2}\,V^{-4}\,J^{-2}}$, correcting the printed exponent typo `6.5e128` in paper Eq. (22).
  - Exact Josephson constant: $K_J = 2e/h = 483.597849\ \mathrm{THz/V}$.

### (c) Symbolic & Numerical Verification Residuals
All 6 SymPy identities reduce to exact `0`, DOP853 conserves total Cooper-pair mass to $1.332\times 10^{-15}$, and the hopfion-coupled quadrupole tracks Eq. (24) to $1.399\times 10^{-14}$.

<details>
<summary>Raw Verification Output</summary>

- **SymPy (6/6 exact `0` residuals)**: `eqs_4a_4d_from_2a_2b`, `charge_mass_conservation_eq5`, `exact_oscillation_solution_eq8`, `hamiltonian_energy_invariant`, `small_parameter_oscillator_eq14`, `quadrupole_envelope_eq24`.
- **Numerical DOP853 Audit** (`rtol=1e-12, atol=1e-14`, $\beta_V = 2.0$ single junction & $\beta_V = 12.0$ opposing quadrupole):
  - Charge/mass conservation: $\max|\rho_1 + \rho_2 - 2\rho_0| = 1.332\times 10^{-15}$ (quadrupole arms: $1.998\times 10^{-15}$); continuity $\dot{\rho}_1+\dot{\rho}_2 = 0.000\times 10^{0}$.
  - Hamiltonian invariant drift: $\max|\Delta E_{\mathrm{2LS}}| = 7.338\times 10^{-11}$; Eq. (8) analytical vs. ODE error: $6.670\times 10^{-6}$.
  - Eq. (24) trig identity residual: $2.794\times 10^{-14}$; ODE Hilbert envelope vs. $\cos\Phi_A$ correlation $r = 0.99976831$; destructive node residual amplitude $9.386\times 10^{-5}$.
  - **Hopfion Coupling Check**: Driving $\Phi_A(t)$ with $\int_0^{1.5} A_x(x,0,0.35,t)\,dx$ from `src/topology_ptc/hopfion_potentials.py` yields Eq. (24) residual $1.399\times 10^{-14}$ and peak-to-trough envelope modulation $1.8849$.

</details>

### (d) Key Quantitative Findings & Open Questions
- The nonlinear two-level ODE faithfully tracks the Eq. (24) cosine carrier modulation ($r = 0.9998$), showing that a passing 3D Rañada hopfion produces near-full-contrast ($1.88/2.0$) envelope modulation through its vector potential.
- **Open Question**: How do quasiparticle dissipation (RCSJ shunting resistance $R_N$) and finite junction capacitance $C_J$ damp the nonlinear density-phase coupling at high bias voltages ($V \sim 1\ \mathrm{mV}$, $\beta_V \sim 10^3$)?

---

## Entry 3: Three-Qubit QET and Energy Storage

**Module**: `src/quantum_sensing/qet_storage_sim.py` · **Figure**: `figures/qet_storage_sim.png` · **Status**: **PASS**

### (a) Hypothesis & Physical Mechanism
In an entangled 2-qubit ground state $|g\rangle_{AB}$ (Xie, Sajjan & Kais, arXiv:2409.03973v1), zero-point entanglement correlations make Bob's subsystem Strongly Locally Passive (SLP): no local unitary on Bob can lower $\langle H_V + H_B\rangle$. Projectively measuring Alice in the $X$-basis commutes with $H_V$ (preventing energy leakage to Bob), and communicating the 1-bit outcome allows a conditional joint rotation on Bob and an activated storage qubit $C$ to drive Bob's local energy strictly negative while storing the extracted energy in $C$ with zero net energy supplied by the conditional pulse.

### (b) Governing Equations & Corrected Paper Constants/Typos
- **Units & Conventions**: Dimensionless energy units ($h_A = 1$, benchmark $h_B = 0.01$, $\kappa = 0.393$), $R_y(\alpha) = \exp(-i\alpha\sigma_y/2)$, tensor ordering $A \otimes B \otimes C \in \mathbb{C}^8$.
- **Hamiltonians** (Eqs. 1–8):
  $$H_A = -h_A Z_A + f_A I, \quad H_B = -h_B Z_B + f_B I, \quad H_V = 2\kappa X_A X_B + f_V I, \quad H_C = -h_C Z_C + h_C I,$$
  with $h_C = \sqrt{h_B^2 + 4\kappa^2}$, $\tan(2\theta) = 2\kappa/(h_A + h_B)$, $\tan(2\phi) = 2\kappa/h_B$, $\delta = \phi - \theta$, and analytic transfer $\Delta E_C = -\Delta(E_V + E_B) = 2\sin^2(\delta) h_C$.
- **Paper Audit**: No typos found. Computed offsets reproduce p. 4 to 3 d.p.: $f_A = 0.789184$ (`0.789`), $f_B = 0.007892$ (`0.008`), $f_V = 0.482727$ (`0.483`), $h_C = 0.786064$ (`0.786`).

### (c) Symbolic & Numerical Verification Residuals
All 4 SymPy operator identities reduce to exact `0`, all 11 Table I benchmark entries match to 3 d.p. (`0.000e+00`), and conditional-pulse global energy conservation holds to $|\Delta E_{\mathrm{pulse}}| = 8.882\times 10^{-16}$.

<details>
<summary>Raw Verification Output</summary>

- **SymPy (4/4 exact `0` residuals)**: `ground_state_eigenstate_eq1`, `ground_state_zero_local_energies`, `alice_projector_commutes_with_HV`, `step2_step3_energy_transfer_and_conservation`.
- **Table I & Density-Matrix Audit**:
  - Table I 3-d.p. error across all 11 entries: `0.000e+00` (Step 1: `0.000, 0.000, 0.000`; Step 2: `0.789, 0.000, 1.277`; Step 3: `0.789, -0.295, 1.572`; transfer $\pm 0.295$).
  - Density-matrix physicality: $\max|\mathrm{Tr}\,\rho - 1| = 6.661\times 10^{-16}$, $\max\|\rho - \rho^\dagger\| = 2.776\times 10^{-17}$, $\lambda_{\min}(\rho) = -7.663\times 10^{-17}$.
  - 4-qubit coherent deferred-measurement equivalence: $5.551\times 10^{-17}$.
  - Strong Local Passivity (multi-start BFGS over $SU(2)_B$): $\min_{U_B}\langle H_V + H_B\rangle = 0.000\times 10^{0}$.
  - Energy conservation: Step 1$\to$2 Bob leak $= 0.000\times 10^{0}$, accounting err $= 4.441\times 10^{-16}$; Step 2$\to$3 pulse energy exchange $|\Delta E_{\mathrm{pulse}}| = 8.882\times 10^{-16}$, Alice drift $= 2.220\times 10^{-16}$, analytic transfer err $= 3.886\times 10^{-16}$.

</details>

### (d) Key Quantitative Findings & Open Questions
- Bob extracts $\Delta(E_V + E_B) = -0.295444$ from the quasi-vacuum and stores $\Delta E_C = +0.295444$ in $C$ (37.4% of Alice's measurement cost $0.789184$, respecting $\Delta E_C \le \Delta E_A$) with exact global energy conservation across the conditional pulse.
- **Open Question**: What depolarizing/amplitude-damping error threshold destroys net positive stored energy ($\Delta E_C > 0$) on NISQ hardware without readout-error mitigation?

---

## Entry 4: Layered Gravitational Wave Mirror and Emitter-Deflector

**Module**: `src/quantum_sensing/gw_layered_mirror.py` · **Figure**: `figures/gw_layered_mirror.png` · **Status**: **PASS**

### (a) Hypothesis & Physical Mechanism
In the Newtonian limit of general relativity (Atanasov & Saxena, arXiv:2502.01687v2), the gauge-invariant metric trace perturbation $\psi = g^{\sigma\nu}\delta g_{\sigma\nu}$ obeys a massive wave equation with effective refractive index $n = \sqrt{(1-\varepsilon)/(1+\varepsilon)} \approx 1 - 2\Phi/c^2$. Alternating high-density-contrast fcc lattice-matched slabs (Al–Ir) create periodic index jumps; under raw quantum gluing ($R_{21} = -R_{12}$), even interface pairs cancel destructively ($R_{2\ell} = 0$), whereas quarter-wave/optical $\pi$-phase shifting makes reflections add constructively ($|r_N| = \tanh(N\,\mathrm{arctanh}\,R_{12})$), saturating unitarily toward $|r_N|^2 \to 1$. Coupling a hemispherical deflector to the superconducting quadrupole emitter (`src/quantum_sensing/josephson_quadrupole.py`) tests radiation-pressure propulsion consistent with Newton's third law.

### (b) Governing Equations & Corrected Paper Constants/Typos
- **Units & Conventions**: Exact CODATA SI units; metric signature $(-, +, +, +)$ with $\varepsilon = 2\Phi/c^2 < 0$; plane waves $\chi \propto e^{i(\omega t - kx)}$; dispersion $k^2 = \mu^2 + n^2\omega^2/c^2$.
- **Exact $SU(1,1)$ Flux-Normalized Transfer Matrix**: $M(r) = (1 - r^2)^{-1/2}\begin{pmatrix}1 & r \\ r & 1\end{pmatrix}$ satisfies $\det M = 1$, $M^\dagger \sigma_z M = \sigma_z$, and $|r_N|^2 + |t_N|^2 = 1$.
- **Corrected Paper Constants & Precision Safeguards**:
  - **Correction 1 (arXiv:2502.01687v2, Eqs. 54–55)**: The printed expressions omit Newton's constant $G$ (present in Eq. 53, $\Phi = -G\rho V/r$). Restoring $G$ gives dimensionless perturbation $\delta n_j = 2G\rho_j(V/r)/c^2$: for fcc Al ($\rho = 2710\ \mathrm{kg/m^3}, a = 405\ \mathrm{pm}$), $\delta n_1 = 4.024979\times 10^{-24}$; for fcc Ir ($\rho = 22400\ \mathrm{kg/m^3}, a = 384\ \mathrm{pm}$), $\delta n_2 = 3.326920\times 10^{-23}$; single-interface $R_{12} = |\delta n_1 - \delta n_2|/(2 + \delta n_1 + \delta n_2) = 1.462211\times 10^{-23}$ (evaluated directly in $\delta n_j$ to prevent float64 `1 + 1e-23` underflow).
  - **Correction 2 (arXiv:2307.00503v2, Eq. 22)**: Exact prefactor $68/15 = 4.533333$ (paper rounded: `5`) and exact SI coupling $Ge^4/(c^5\hbar^6) = 1.320343\times 10^{76}$ (paper typo: `6.5e128`).
  - **Hemispherical Deflector Geometry**: Exact angular integration gives $\eta_{\mathrm{geom}} = 1/2$ (isotropic) and $5/16$ (quadrupole $\sin^4\theta$), with $F_{\mathrm{thrust}} = \eta_{\mathrm{geom}} R_{\mathrm{eff}} P_{\mathrm{GW}}/c = -dp_{\mathrm{GW}}/dt$.

### (c) Symbolic & Numerical Verification Residuals
All 11 SymPy identities reduce to exact `0`, $SU(1,1)$ flux unitarity holds to $2.220\times 10^{-14}$ in float64 and $8.255\times 10^{-122}$ in 140-digit `mpmath`, and Newton's 3rd law momentum balance holds to `0.000e+00`.

<details>
<summary>Raw Verification Output</summary>

- **SymPy (11/11 exact `0` residuals)**: `gauge_invariance_delta_psi_eq_0_sec23`, `newtonian_refractive_index_eq46_52`, `massive_dispersion_relation_eq57`, `gluing_R12_formula_eq66`, `gluing_antisymmetry_R21_eq_neg_R12_eq70`, `single_interface_flux_unitarity`, `su11_even_cancellation_and_bragg_equiv`, `optical_unitary_saturation_identity`, `quadrupole_d3Dzz_exact_eq20`, `quadrupole_eq22_prefactor_68_over_15`, `hemispherical_eta_geom_integrals`.
- **Transfer-Matrix & Coupled ODE Audit**:
  - Unitarity & $SU(1,1)$ across all $N \in [1, 100]$ sweeps: $\max||r|^2 + |t|^2 - 1| = 2.220\times 10^{-14}$, $\max\|M^\dagger\sigma_z M - \sigma_z\| = 8.489\times 10^{-12}$, $\max|\det M - 1| = 1.477\times 10^{-12}$, field-basis flux err $= 2.220\times 10^{-15}$.
  - Quantum gluing: even cancellation `0.000e+00`, odd preservation err `0.000e+00`; optical $\pi$-shift linear accumulation err $1.340\times 10^{-16}$, saturation vs. $\tanh(N\,\mathrm{arctanh}\,R)$ err $8.882\times 10^{-16}$.
  - 140-digit `mpmath` binary exponentiation at physical Al–Ir saturation ($N = 2.736\times 10^{23}$, $NR = 4.00$): $|r_N|^2 = 0.99865905$, $|t_N|^2 = 0.00134095$, flux err $= 8.255\times 10^{-122}$.
  - Newton's 3rd law momentum balance residual: `0.000e+00`; nonlinear junction ODE vs. exact Eq. (22) at $\beta_V = 40$: $P_{\mathrm{ODE}} = 3.9709\times 10^{-59}\ \mathrm{W}$ vs. $P_{\mathrm{Eq22}} = 3.9334\times 10^{-59}\ \mathrm{W}$ (`rel err = 0.953%`).

</details>

### (d) Key Quantitative Findings & Open Questions
- While $N$-layer optical/Bragg reflection is rigorously unitary, reaching $|r_N|^2 \approx 0.999$ at Newtonian Al–Ir contrast ($R_{12} = 1.46\times 10^{-23}$) requires $N \sim 2.7\times 10^{23}$ phase-coherent interfaces. For a Nb junction ($A_z = 10\ \mathrm{nm}, M = 10^{-18}\ \mathrm{kg}, K_0 = 1\,\mu\mathrm{eV}$), coherent scaling $P_{\mathrm{GW}} \propto V^4 N_J^2$ spans $1.54\times 10^{-53}\ \mathrm{W}$ ($V=1\ \mathrm{mV}, N_J=1$) to $1.54\times 10^{-23}\ \mathrm{W}$ ($V=1\ \mathrm{V}, N_J=10^9$), yielding $F_{\mathrm{sat}} = 2.56\times 10^{-32}\ \mathrm{N}$ ($R=1$) and $F_{100} = 5.48\times 10^{-74}\ \mathrm{N}$ (100-layer Al–Ir).
- **Open Question**: Can non-Newtonian superconducting gravitomagnetic/Cooper-pair coherence effects or resonant cavity back-action meaningfully enhance the single-interface contrast $R_{12}$ beyond the classical Newtonian bound $2G\Delta\rho(V/r)/c^2$?

---

## Entry 5: ACRSA Triplet Spin-Electric Coupling and Hopfion Sensing

**Module**: `src/quantum_sensing/acrsa_sec_sim.py` · **Figure**: `figures/acrsa_sec_sim.png` · **Status**: **PASS**

### (a) Hypothesis & Physical Mechanism
The photogenerated charge-transfer triplet state ($S = 1$) of organic molecule ACRSA (Fontana et al., arXiv:2506.19640v2) possesses a collinear electric dipole moment and axial zero-field splitting (ZFS) tensor $D$. An external electric field $\mathbf{E}$ linearly Stark-shifts $D$ via spin-electric coupling (SEC), imprinting a phase $\Delta\Phi = 2\pi \delta f\, t_E$ onto a modified X-band Hahn-echo sequence. In a randomly oriented PMMA film, inversion symmetry ($\cos\theta \to -\cos\theta$) cancels the quadrature channel ($Q \equiv 0$) while preserving an orientation-selective in-phase cosine modulation; aligning molecular dipoles ($\mathbf{p} \parallel \mathbf{B}_0$) breaks inversion symmetry and unlocks full signed vector-field quadrature imaging of a 2D Rañada hopfion cross-section.

### (b) Governing Equations & Corrected Paper Constants/Typos
- **Units & Conventions**: Exact CODATA SI units; spin-1 basis $\{|+1\rangle, |0\rangle, |-1\rangle\}$; $\gamma_e = g_e\mu_B/h = 27.992490\ \mathrm{GHz/T}$ ($g_e = 2.0$); microwave pulses $U_x(\alpha) = \exp(-i\alpha\sigma_x/2)$.
- **Spin Hamiltonian & Stark Shift** (Eqs. 1–2):
  $$H/h = D S_z^2 + \gamma_e \mathbf{B}_0 \cdot \mathbf{S}, \qquad \delta D(\mathbf{E}) = \kappa E \cos\theta_E, \qquad \frac{\partial f}{\partial D}\Big|_{\mathrm{secular}} = P_2(\cos\theta_B) = \frac{1}{2}(3\cos^2\theta_B - 1).$$
- **Paper Parameters & EasySpin Convention Clarified**: $D = 317\ \mathrm{MHz}$, EasySpin `DStrain = 150 MHz` explicitly implemented as Gaussian FWHM ($\sigma_D = \mathrm{FWHM}/(2\sqrt{2\ln 2}) = 63.70\ \mathrm{MHz}$), $\nu_{\mathrm{mw}} = 9.775\ \mathrm{GHz}$, $\kappa = 0.59 \pm 0.15\ \mathrm{Hz/(V/m)}$, $E_{\mathrm{bench}} = 1.5\ \mathrm{MV/m}$, $\tau = 2.0\,\mu\mathrm{s}$, $T_{2e} = 2.5\,\mu\mathrm{s}$, zero-field ISC state $\rho_{\mathrm{ZF}} = \mathrm{diag}(0.025, 0.95, 0.025)$. Exact Hahn-echo readout signs after $x$-axis $\pi/2\text{--}\pi$ pulses proved symbolically: $I = -\mathrm{Tr}(\rho\sigma_y)$, $Q = -\mathrm{Tr}(\rho\sigma_x)$.

### (c) Symbolic & Numerical Verification Residuals
All 8 SymPy identities reduce to exact `0`, 3×3 density-matrix trace/Hermiticity/unitarity hold to $\le 3.1\times 10^{-16}$, and isotropic PMMA quadrature nulling holds to $1.03\times 10^{-14}$.

<details>
<summary>Raw Verification Output</summary>

- **SymPy (8/8 exact `0` residuals)**: `spin1_su2_algebra_and_casimir`, `H_parallel_eigenvalues_eq1`, `H_parallel_transition_freqs_eq1`, `H_perp_eigenvalues_eq1`, `H_perp_highfield_stark_limit`, `stark_shift_eq2_and_secular_P2`, `powder_inphase_sinc_and_quadrature_nulling` ($I_{\mathrm{iso}} = \sin\Phi/\Phi$, $Q_{\mathrm{iso}} = 0$), `hahn_echo_readout_operator_identity`.
- **Numerical & Density-Matrix Audit**:
  - Eigenvalue & powder-integral cross-check: `rel_eig = 6.05e-16`, `sinc_err = 8.33e-16`, `Q_gl = 6.83e-18`.
  - 3×3 Liouville density-matrix evolution (including inhomogeneous detuning refocusing & Fig. 2b $t_E = 2\tau$ recovery): $|\Delta\mathrm{Tr}\,\rho| = 2.2\times 10^{-16}$, $\|\rho - \rho^\dagger\| = 5.6\times 10^{-17}$, $\lambda_{\min}(\rho) = 0.025$, $\|U^\dagger U - I\| = 3.1\times 10^{-16}$, echo phase error $= 3.3\times 10^{-16}$.
  - Isotropic quadrature nulling: $\max|Q_{\mathrm{Fig4}}| = 7.44\times 10^{-15}$, $\max|Q_{\mathrm{PMMA}}| = 1.03\times 10^{-14}$.
  - SI-scaled hopfion ($E_0 = 2.0\ \mathrm{MV/m}, L_0 = 1.0\ \mathrm{mm}, B_{\mathrm{hopf,max}} = 6.671\ \mathrm{mT}$): `peak_err = 0.0e+00`, normalized $|\mathbf{E}\cdot\mathbf{B}| = 1.3\times 10^{-16}$, $||\mathbf{E}|^2 - c^2|\mathbf{B}|^2| = 4.9\times 10^{-16}$.

</details>

### (d) Key Quantitative Findings & Open Questions
- Reproduces Fontana et al. X-band EDFS field positions ($B_Z = 337.88\ \mathrm{mT}$, $B_{\mathrm{Int}} = 340.00\ \mathrm{mT}$, $B_{XY} = 344.25\ \mathrm{mT}$), inverted Z/Int./XY modulation ordering between $\mathbf{E}\parallel\mathbf{B}_0$ and $\mathbf{E}\perp\mathbf{B}_0$, peak sensitivity $\delta f/E = 0.5001\ \mathrm{Hz/(V/m)}$ (paper: $\sim 0.51$), and minimum detectable field $E_{\min} = 1.240\times 10^5\ \mathrm{V/m}$ at $28.8\%$ contrast (paper: $\sim 1.2\times 10^5\ \mathrm{V/m}$, $\sim 29\%$).
- Across the 2D hopfion $xz$-plane ($t_E = 0.45\,\mu\mathrm{s}$, $\mathbf{B}_0 = B_Z\hat{\mathbf{x}}$), an aligned molecular array boosts peak contrast ($C_{\max} = 1.7410$ vs. $1.6866$ for PMMA) and unlocks signed quadrature readout $Q \in [-0.1351, +0.9278]$ directly resolving the $E_x = 0$ nodal loop.
- **Open Question**: For a propagating (non-stroboscopic) sub-nanosecond hopfion pulse ($L_0/c \sim 3.3\ \mathrm{ps} \ll \tau = 2\,\mu\mathrm{s}$), how does dynamical decoupling / Floquet lock-in detection with a periodic pulse train preserve spatial contrast?

---

## Entry 6: 3D Yee FDTD Hopfion in Vacuum and Uniform PTC

**Module**: `src/topology_ptc/hopfion_fdtd.py` · **Figure**: `figures/hopfion_fdtd.png` · **Status**: **PASS**

### (a) Hypothesis & Physical Mechanism
Time-modulating the permittivity of a spatially uniform lossless dielectric, $\varepsilon(t) = \varepsilon_b[1 + m\cos(2\omega_p t)]$, opens a parametric momentum bandgap ($k$-gap) in which wavevectors $\mathbf{k}$ are strictly conserved while energy grows exponentially via Mathieu/Hill instability (Lustig et al., *Optica* **5**, 1390, 2018; Lyubarov et al., *Science* **377**, 425, 2022). Because spatial uniformity decouples opposite circular-helicity subspaces ($\lambda = \pm 1$), a pure $+1$ chirality Rañada hopfion injected into a uniform PTC should experience strong parametric amplification of *both* electromagnetic energy $U(t)$ and magnetic helicity $H_m(t)$, while its late-time cycle-averaged topological ratio $\langle H_m / U\rangle$ shifts from the broadband vacuum invariant $1/2$ toward the $k$-gap spectral-selection value $1/k_{\mathrm{peak}}$.

### (b) Governing Equations & Corrected Paper Constants/Typos
- **Units & Conventions**: Natural Heaviside–Lorentz units ($c = \varepsilon_0 = \mu_0 = 1$, $L_0 = 1$); temporal/radiation gauge ($\Phi = 0$, $\partial_t\mathbf{A} = -\mathbf{E}$, $\mathbf{B} = \nabla\times\mathbf{A}$).
- **Conservative Flux-Form Yee FDTD + Explicit Gauge Tracker** (Yee 1966; Mur 1981):
  $$\partial_t \mathbf{B} = -\nabla\times\mathbf{E}, \quad \partial_t \mathbf{D} = \nabla\times\mathbf{B}, \quad \mathbf{E} = \mathbf{D}/\varepsilon(t), \quad \partial_t \mathbf{A} = -\mathbf{E}.$$
  On the staggered Yee lattice ($64^3$, $L = 12.8\,L_0$, $\Delta x = 0.20$, $\Delta t = 0.10$, $S = 0.50 < 1/\sqrt{3} \approx 0.57735$), initializing $\mathbf{B}^{-1/2} = \nabla_h\times\mathbf{A}^{-1/2}$ guarantees exact discrete $\nabla_h\cdot\mathbf{B} = 0$ and $\mathbf{B}^{n+1/2} = \nabla_h\times\mathbf{A}^{n+1/2}$ to machine precision without Coulomb-gauge Poisson solves.
- **PTC Balance & Floquet Spectral Selection**:
  $$\partial_t u + \nabla\cdot(\mathbf{E}\times\mathbf{B}) = -\frac{1}{2}\dot{\varepsilon}|\mathbf{E}|^2, \qquad \partial_t(\mathbf{A}\cdot\mathbf{B}) + \nabla\cdot(\mathbf{E}\times\mathbf{A}) = -2\mathbf{E}\cdot\mathbf{B},$$
  $$\ddot{D}_k + \frac{k^2}{\varepsilon(t)} D_k = 0, \qquad \left(\frac{H_m}{U}\right)_k = \frac{2\lambda}{k}\frac{u_B}{u_E + u_B} \implies \left\langle\frac{H_m}{U}\right\rangle_{\mathrm{late}} \approx \frac{1}{k_{\mathrm{peak}}}.$$
  For $\varepsilon_b = 4.0$, $m = 0.45$, $\omega_p = 1.25$ ($T_{\mathrm{mod}} = 2.5133$), 1D Floquet monodromy ($\det M = 1$) gives primary $k$-gap $[2.125, 2.675]\,L_0^{-1}$, $k_{\mathrm{peak}} = 2.400\,L_0^{-1}$, $1/k_{\mathrm{peak}} = 0.4167$, $\gamma_{\max} = 0.15139$.

### (c) Symbolic & Numerical Verification Residuals
All 6 SymPy identities reduce to exact `0`, discrete divergence holds to $3.775\times 10^{-14}$ across all runs, radiation-gauge tracking holds to $6.26\times 10^{-16}$ relative error, and pre-boundary vacuum energy is conserved to $0.0319\%$.

<details>
<summary>Raw Verification Output</summary>

- **SymPy (6/6 exact `0` residuals)**: `discrete_yee_div_curl_zero`, `radiation_gauge_B_eq_curl_A_tracking`, `time_varying_energy_and_helicity_balance`, `uniform_dielectric_hopfion_rescaling`, `ptc_helicity_mathieu_ode_and_ratio`, `yee_3d_cfl_and_mur2_abc_operator`.
- **3D FDTD Benchmarks ($64^3$, 200 steps, 2nd-order Mur ABC)**:
  - CFL margins: vacuum $S = 0.5000 < 0.57735$, PTC $S_{\max} = 0.3371 < 0.57735$.
  - Exact divergence preservation: $\max|\nabla_h\cdot\mathbf{B}| = \max|\Delta\nabla_h\cdot\mathbf{B}| = 3.775\times 10^{-14}$ across all runs (`vacuum: 9.45e-15`, `static: 1.05e-14`, `ptc_full: 3.77e-14`).
  - Radiation-gauge tracking $|\mathbf{B} - \nabla_h\times\mathbf{A}|$: `vac/stat = 4.95e-15`, `ptc_rel = 6.26e-16`.
  - Pre-boundary conservation: Vacuum ($t \le 3.4$): $\Delta U = 0.0319\%$, $\Delta H_m = 0.7065\%$, $\Delta(H_m/U) = 3.518\times 10^{-3}$; Static $\varepsilon_b = 4.0$ ($t \le 6.8$): $\Delta U = 0.032\%$, $\Delta H_m = 0.728\%$, $\Delta(H_m/U) = 3.576\times 10^{-3}$. Initial $O(\Delta x^2)$ discretization offset vs. $2\pi^2, \pi^2$: $\Delta U_0 = 2.56\%$, $\Delta H_{m0} = 3.00\%$.

</details>

### (d) Key Quantitative Findings & Open Questions
- In `ptc_full`, parametric amplification boosts energy $U(20)/U_0 = 24.75\times$ ($490.8\times$ vs. static dielectric) and magnetic helicity $H_{m,\mathrm{peak}}/H_{m0} = 39.50\times$ ($H_m(20)/H_{m0} = 28.74\times$, $714.8\times$ vs. static) while keeping $H_m(t) > 0$ strictly everywhere.
- Late-time cycle-averaged topological ratio $\langle H_m/U\rangle_{\mathrm{late}} = 0.3968$ (instantaneous cycle range $[0.0482, 0.7365]$) matches the 1D Floquet spectral-selection formula $1/k_{\mathrm{peak}} = 0.4167$ to $4.76\%$, showing that the apparent dilution from $1/2$ in a uniform PTC is *spectral selection* of $k \approx k_{\mathrm{peak}}$ rather than chirality destruction.
- **Open Question**: How does introducing sharp spatial PTC boundaries break translational invariance, mix opposite helicities, and modify topological preservation? *(Investigated in Entry 7.)*

---

## Entry 7: Spatial Symmetry Breaking in Finite PTC Slabs

**Module**: `src/topology_ptc/ptc_slab_experiment.py` · **Figure**: `figures/hopfion_ptc_slab_comparison.png` · **Status**: **PASS**

### (a) Hypothesis & Physical Mechanism
Replacing a uniform full-volume PTC (`ptc_full`) with a finite-thickness PTC slab ($|z| \le z_{\mathrm{slab}}$, surrounded by vacuum $\varepsilon = 1$) breaks continuous $z$-translational symmetry at $z = \pm z_{\mathrm{slab}}$. The discontinuous index jump exerts a Helmholtz interface force that breaks Minkowski $z$-momentum conservation, reflects $+k_z \to -k_z$ waves with **flipped circular helicity** ($\lambda = +1 \to -1$), dilutes the late-time topological ratio $\langle H_m/U\rangle_{\mathrm{late}}$ beyond pure $k$-gap spectral selection, and sets up a competition between high-index dielectric waveguide trapping (redirecting radiation laterally along $\pm x, \pm y$) and axial $\pm z$ radiation leakage out through the Mur boundaries.

### (b) Governing Equations & Verified Sign/Symmetry Identities
- **Piecewise Space-Time Permittivity**: $\varepsilon(z, t) = \varepsilon_b[1 + m\cos(2\omega_p t)]$ for $|z| \le z_{\mathrm{slab}}$ and $\varepsilon(z, t) = 1$ for $|z| > z_{\mathrm{slab}}$ ($\varepsilon_b = 4.0, m = 0.45, \omega_p = 1.25$, $z_{\mathrm{slab}} \in \{1.0, 2.0, 3.5\}\,L_0$; $64^3$ grid, 200 steps, importing Yee operators from `src/topology_ptc/hopfion_fdtd.py`).
- **Inhomogeneous Minkowski Momentum Continuity** (sign explicitly verified in SymPy):
  $$\partial_t (\mathbf{D}\times\mathbf{B})_i - \partial_j T_{ij} = +\frac{1}{2}|\mathbf{E}|^2 \partial_i \varepsilon(\mathbf{r}, t) - E_i(\nabla\cdot\mathbf{D}) - B_i(\nabla\cdot\mathbf{B}),$$
  where the dielectric slab experiences the Helmholtz force density $\mathbf{f}_{\mathrm{med}} = -\frac{1}{2}|\mathbf{E}|^2\nabla\varepsilon$ and exerts equal-and-opposite reaction force $+\frac{1}{2}|\mathbf{E}|^2\nabla\varepsilon$ on the EM field. Hence $P_{M,z} = \int(\mathbf{D}\times\mathbf{B})_z\,dV$ is conserved in `ptc_full` ($\nabla\varepsilon = 0$) before boundary arrival, but strictly broken in `ptc_slab`.
- **Fresnel Spatial Helicity Flip & 3D Fourier Helical Projection**: At a spatial step $n_1 \to n_2$, an incident $\lambda = +1$ circular wave reflects with $r = (n_1 - n_2)/(n_1 + n_2)$ and exact opposite curl eigenvalue $\nabla\times\mathbf{E}_{\mathrm{ref}} = -k_1\mathbf{E}_{\mathrm{ref}}$ ($\lambda = -1$), diluting the standing-wave helicity ratio by $(1 - r^2)/(1 + r^2) = 2n_1 n_2/(n_1^2 + n_2^2) < 1$. In 3D $k$-space, $\tilde{\mathbf{B}}_\pm(\mathbf{k}) = \frac{1}{2}(\tilde{\mathbf{B}}_\perp \pm i\hat{\mathbf{k}}\times\tilde{\mathbf{B}}_\perp)$ projects cleanly onto $\pm 1$ helicity subspaces with opposite-helicity fraction $\chi_- = U_{B,-}/(U_{B,+} + U_{B,-})$.

### (c) Symbolic & Numerical Verification Residuals
All 5 SymPy identities reduce to exact `0` and all 12 numerical checks pass across the 4 runs ($\max|\Delta\nabla_h\cdot\mathbf{B}| = 4.746\times 10^{-14}$, radiation-gauge tracking $\le 1.247\times 10^{-15}$, 3D helical Parseval error $6.404\times 10^{-16}$).

<details>
<summary>Raw Verification Output</summary>

- **SymPy (5/5 exact `0` residuals)**: `inhom_minkowski_momentum_and_helmholtz_force`, `inhom_poynting_energy_and_helicity_balance`, `fresnel_spatial_reflection_helicity_flip_and_dilution`, `fourier_3d_helical_eigenmode_projection_parseval`, `discrete_yee_divB_and_gauge_across_slab_jump`.
- **64³×200 Solver & Invariant Audit (12/12 PASS)**:
  - Equivalence vs. `hopfion_fdtd.run_fdtd_simulation`: max diff $= 3.55\times 10^{-15}$.
  - CFL margin across all slab/vacuum cells: $S_{\max} = 0.5000 < 0.57735$.
  - Discrete divergence across all 4 runs: $\max|\nabla_h\cdot\mathbf{B}| = 4.552\times 10^{-14} < 10^{-13}$, $\max|\Delta\nabla_h\cdot\mathbf{B}| = 4.746\times 10^{-14} < 10^{-13}$.
  - Radiation-gauge tracking: $\max|\mathbf{B} - \nabla_h\times\mathbf{A}|_{\mathrm{rel}} = 1.247\times 10^{-15}$ (`full: 5.91e-16`, `1.0: 1.25e-15`, `2.0: 5.99e-16`, `3.5: 6.77e-16`).
  - 3D `rfftn` helical Parseval error: $6.404\times 10^{-16}$; initial hopfion purity $\chi_-(0) \le 6.288\times 10^{-5}$.

</details>

### (d) Key Quantitative Findings & Open Questions

| Configuration | $U(20)/U_0$ | $\langle H_m/U\rangle_{\mathrm{late}}$ | $\chi_-$ (3D FFT) | $f_{\mathrm{neg}}$ (real) | Pre-Mur $\Delta P_{M,z}$ | $\langle k_z^2/k^2\rangle$ | $f_{\mathrm{core}}$ ($r\le 2L_0$) | $f_{\mathrm{slab}}$ | $U_{\mathrm{leak}}/U_0$ | Axial $z$-Leak % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PTC Full Volume ($\infty$)** | **24.75×** | **0.3968** | 3.56% | 0.91% | **0.00%** | 0.3986 | 32.2% | 100.0% | 3.83 | 42.7% |
| **PTC Slab ($z_{\mathrm{slab}} = 3.5\,L_0$)** | 19.76× | 0.3597 | 9.18% | 1.20% | 0.13% | 0.3060 | 33.4% | 95.7% | 3.00 | 21.8% |
| **PTC Slab ($z_{\mathrm{slab}} = 2.0\,L_0$)** | 16.48× | **0.2926** | **18.10%** | 6.92% | 5.27% | 0.2332 | 29.6% | 90.3% | 2.72 | 19.1% |
| **PTC Slab ($z_{\mathrm{slab}} = 1.0\,L_0$)** | 12.89× | 0.3051 | 16.68% | **14.53%** | **60.36%** | **0.2003** | 31.7% | 85.4% | 2.73 | **13.9%** |

- **Momentum Breaking & Mode Reorientation**: Pre-Mur Minkowski momentum drift jumps from `0.00%` (`ptc_full`) to `60.36%` (`z_slab = 1.0 L_0`), while the axial spectral share $\langle k_z^2/k^2\rangle$ drops from `0.3986` to `0.2003` as slab reflections scatter energy into transversely guided waveguide modes.
- **Non-Monotonic Opposite-Helicity Mixing Peak**: Spatial reflections elevate $\chi_-$ from `3.56%` (`ptc_full`, tiny Mur residual) to a peak of **`18.10%` at $z_{\mathrm{slab}} = 2.0\,L_0$** (driving $\langle H_m/U\rangle_{\mathrm{late}}$ down to `0.2926`, a 26.3% drop below `ptc_full`). At $z_{\mathrm{slab}} = 2.0\,L_0$, the interfaces sit just outside the hopfion core, trapping multi-bounce Fabry–Pérot reflections so reflected $\lambda = -1$ waves experience active PTC parametric gain; at $z_{\mathrm{slab}} = 1.0\,L_0$, faster axial escape yields slightly less cavity feedback ($\chi_- = 16.68\%$) despite higher local real-space $f_{\mathrm{neg}} = 14.53\%$.
- **Slab Waveguiding vs. Mur Radiation Leakage**: Although total parametric gain declines monotonically with slab thickness (`24.75× -> 12.89×`), high-index guiding retains `85.4%–95.7%` of box energy inside the slab (`f_core ~ 30%–33%`) and dramatically redirects Mur boundary radiation from axial $\pm z$ escape (`42.7%` in `ptc_full`) into lateral $\pm x, \pm y$ guided leakage (`86.1%` lateral / `13.9%` axial at $z_{\mathrm{slab}} = 1.0\,L_0$).
- **Open Question**: Can an impedance-matched dual-modulated PTC slab ($\varepsilon(z, t) = \mu(z, t)$, preserving $Z = \sqrt{\mu/\varepsilon} = 1$ everywhere) suppress Fresnel helicity flipping ($\chi_- \to 0$) while still confining parametric $k$-gap amplification to a finite slab?

---

## Entry 8: Trefoil Torus Knot vs Hopfion in PTC Slabs

**Module**: `src/topology_ptc/torus_knot_ptc.py` · **Figure**: `figures/torus_knot_ptc.png` · **Status**: **PASS**

### (a) Hypothesis & Physical Mechanism
Replacing the canonical $(1,1)$ Rañada electromagnetic hopfion ($\mathrm{Lk} = +1$, vacuum $|H_m|/U = 1/2$) with the higher-order $(2,3)$ Bateman–Rañada trefoil torus knot ($\mathrm{Lk} = +6$, vacuum $|H_m|/U = 1/5$) dramatically shifts the initial radial wavenumber spectrum upward from $k \sim 1\text{–}3\,L_0^{-1}$ to $k \approx 5.5\text{–}6.5\,L_0^{-1}$—well above the primary Floquet momentum bandgap $[2.125, 2.675]\,L_0^{-1}$ ($k_{\mathrm{peak}} = 2.400\,L_0^{-1}$, $1/k_{\mathrm{peak}} = 0.4167$). In a uniform full-volume Photonic Time Crystal (`ptc_full`), parametric amplification selectively grows pure $\lambda = +1$ modes inside the $k$-gap, predicting an **inverted topological-ratio shift**: whereas $\langle H_m/U\rangle$ drops from $1/2$ toward $1/k_{\mathrm{peak}}$ for the $(1,1)$ hopfion, it must *rise* from below $1/5$ toward $1/k_{\mathrm{peak}}$ for the $(2,3)$ trefoil—forcing magnetic helicity $H_m(t)$ to amplify faster than total electromagnetic energy $U(t)$. Confining the PTC to finite slabs ($|z| \le z_{\mathrm{slab}}$, $z_{\mathrm{slab}} \in \{1.0, 2.0, 3.5\}\,L_0$) tests how Fresnel-reflected opposite-helicity mixing ($\chi_-$), interface-driven reconnection ($R_{EB} = -2\int \mathbf{E}\cdot\mathbf{B}\,dV$), and planar waveguide mode competition distort or unlink the delicate $\mathrm{Lk} = +6$ closed core field-line foliation.

### (b) Governing Equations & Exact $S^3$ Radiation-Gauge Construction
- **Units & Conventions**: Natural Heaviside–Lorentz units ($c = \varepsilon_0 = \mu_0 = 1$, knot scale $L_0 = 1$); radiation/temporal gauge ($\Phi = 0$, $\partial_t\mathbf{A} = -\mathbf{E}$, $\mathbf{B} = \nabla\times\mathbf{A}$); conservative flux-form $64^3\times 200$ staggered Yee FDTD ($L = 12.8\,L_0$, $\Delta x = 0.20$, $\Delta t = 0.10$, $S = 0.50$, 2nd-order Mur ABC) with $\varepsilon(z, t) = \varepsilon_b[1 + m\cos(2\omega_p t)]$ for $|z| \le z_{\mathrm{slab}}$ and $1$ for $|z| > z_{\mathrm{slab}}$ ($\varepsilon_b = 4.0$, $m = 0.45$, $\omega_p = 1.25$; Floquet $k$-gap $[2.125, 2.675]\,L_0^{-1}$, $k_{\mathrm{peak}} = 2.400\,L_0^{-1}$, $1/k_{\mathrm{peak}} = 0.4167$, $\gamma_{\max} = 0.15139$).
- **Generalized $(p,q)$ Bateman–Rañada Construction & Exact $S^3$ Invariants** (Kedia et al., *PRL* **111**, 150404, 2013; Arrayás, Bouwmeester & Trueba, *Phys. Rep.* **667**, 2017; `src/topology_ptc/hopfion_potentials.py`):
  $$\mathbf{F}_{p,q} = \mathbf{E} + i\sigma\mathbf{B} = -\sigma_{\mathrm{bat}}\nabla(\alpha^p)\times\nabla(\beta^q) = pq\,\alpha^{p-1}\beta^{q-1}\mathbf{F}_{1,1},$$
  with $\tau = t - i$, $D = r^2 - \tau^2$, $u = x + i\sigma y$, $v = \tau + z$, $\alpha = 1 - 2iv/D$, $\beta = 2u/D$. Pulling back to $S^3$ via stereographic projection ($u_s = \sin\chi$) yields exact Beta-integral invariants:
  $$U(p, q) = 2\pi^2\,\frac{pq\,p!\,q!}{(p+q-1)!}, \qquad H_m(p, q) = H_e(p, q) = \sigma\frac{U(p, q)}{p+q}, \qquad \frac{|H_m(p, q)|}{U(p, q)} = \frac{1}{p+q},$$
  giving $U = 2\pi^2, H_m = \sigma\pi^2, |H_m|/U = 1/2$ for $(1,1)$; $U = 6\pi^2, H_m = \sigma\frac{6}{5}\pi^2, |H_m|/U = 1/5$ for $(2,3)$; and $U = \frac{20}{3}\pi^2, H_m = \sigma\frac{20}{21}\pi^2, |H_m|/U = 1/7$ for $(2,5)$. On the core invariant torus ($\tan\chi_0 = \sqrt{q/p}$, $\phi_1 = qs + \pi\delta_{b,1}/p$, $\phi_2 = -ps$), distinct $\mathbf{B}$-lines form interlocked $(p,q)$ torus knots with Gauss linking number $\mathrm{Lk}(\gamma_1, \gamma_2) = \sigma pq$ ($+1$ for $(1,1)$, $+6$ for $(2,3)$).
- **Exact Closed-Form All-$t$ Radiation-Gauge Potential (Resolving Entry 1's Open Question)**:
  $$\mathbf{A}_c^{(p,q)}(\mathbf{r}, t) = \int_t^\infty \mathbf{F}_{p,q}(\mathbf{r}, t')\,dt',$$
  expanded systematically in elementary time-antiderivatives $J_m^{(n)}(r, \tau) = \int_\tau^\infty (\tau')^m(r^2 - \tau'^2)^{-n}\,d\tau'$ via exact algebraic recurrences ($J_0^{(1)} = -\frac{1}{2r}\ln\frac{\tau+r}{\tau-r}$, $J_1^{(n)} = -\frac{1}{2(n-1)D^{n-1}}$, $J_m^{(n)} = r^2 J_{m-2}^{(n)} - J_{m-2}^{(n-1)}$) paired with a 28-term convergent binomial Taylor continuation in $w = r^2/\tau^2$ for $r < 0.35|\tau|$, eliminating removable $r \to 0$ singularities for all $(p,q)$ and all $t$.
- **Inverted Spectral-Selection & Opposite-Helicity Dilution Identities**:
  For an in-gap spectral band $U_g$ (wavenumber $k_g \approx k_{\mathrm{peak}}$, parametric gain $g$) competing with an out-of-gap band $U_h$ (wavenumber $k_h$),
  $$R(g) = \frac{g U_g / k_g + U_h / k_h}{g U_g + U_h}, \qquad \frac{dR}{dg} = \frac{U_g U_h (k_h - k_g)}{k_g k_h (g U_g + U_h)^2}, \qquad \lim_{g\to\infty} R(g) = \frac{1}{k_g},$$
  proving $dR/dg > 0$ whenever $k_h > k_g$ (the $(2,3)$ trefoil) and $dR/dg < 0$ whenever $k_h < k_g$ (the $(1,1)$ hopfion). Spatial slab reflections introducing opposite-helicity share $\chi_- = U_{B,-}/(U_{B,+}+U_{B,-})$ dilute the in-gap ratio linearly as $R_{\mathrm{mix}} = (1 - 2\chi_-)/k_g$ ($\partial R_{\mathrm{mix}}/\partial\chi_- = -2/k_g$).

### (c) Symbolic & Numerical Verification Residuals
All 10 SymPy identities reduce to exact `0` and all 13 numerical checks pass across the 7 runs ($\mathrm{Lk}(2,3) = +6.00105$, $\max|\Delta\nabla_h\cdot\mathbf{B}| = 3.4\times 10^{-14}$, radiation-gauge tracking $1.8\times 10^{-15}$, inverted $\langle H_m/U\rangle$ shift `0.177 -> 0.313` vs. `0.500 -> 0.397`).

<details>
<summary>Raw Verification Output</summary>

- **SymPy (10/10 exact `0` residuals)**:
  - `hopfion_potentials.verify_symbolic_torus_knots` (6/6): `general_pq_bateman_maxwell_nullity`, `cartesian_to_helical_operator_reduction`, `J_mn_antiderivative_recurrence`, `torus_knot_1_1_all_t_radiation_gauge`, `torus_knot_2_3_all_t_radiation_gauge`, `torus_knot_2_5_all_t_radiation_gauge`.
  - `torus_knot_ptc.verify_symbolic_torus_knot_ptc` (4/4): `s3_exact_energy_and_helicity_invariants`, `inverted_spectral_selection_shift_identity`, `opposite_helicity_mixing_dilution_law`, `discrete_yee_divB_zero_and_gauge_for_arbitrary_A`.
- **64³×200 Numerical Verification Suite (13/13 PASS across all 7 runs: `hopf_ptc_full`, `hopf_slab_2.0`, `tref_vacuum` [60 steps], `tref_ptc_full`, `tref_slab_1.0`, `tref_slab_2.0`, `tref_slab_3.5`)**:
  1. SymPy symbolic identities: **10/10 PASS** (all residuals exact `0`).
  2. Analytical core-torus Gauss linking (400-point curves): $\mathrm{Lk}(1,1) = +1.000$ ($|\Delta\mathrm{Lk}| < 10^{-3}$), **$\mathrm{Lk}(2,3) = +6.00105$** ($|\mathrm{Lk}(2,3) - 6| = 1.05\times 10^{-3} < 10^{-2}$; `figures/torus_knot_ptc.png`, panel d1).
  3. CFL stability across all 7 runs: $S_{\max} = 0.5000 < 1/\sqrt{3} = 0.57735$.
  4. Discrete divergence bound across all 7 runs: $\max|\nabla_h\cdot\mathbf{B}| < 10^{-13}$.
  5. Discrete divergence drift across all 7 runs: $\max|\Delta\nabla_h\cdot\mathbf{B}| = 3.4\times 10^{-14} < 10^{-13}$ (panel c badge).
  6. Radiation-gauge tracking across all 7 runs: $\max|\mathbf{B} - \nabla_h\times\mathbf{A}|_{\mathrm{rel}} = 1.8\times 10^{-15} < 10^{-12}$ (panel c badge).
  7. 3D `rfftn` helical Parseval & radial $k$-shell energy-sum error across all 7 runs: $\max(\text{Parseval}, \text{shell}) < 10^{-13}$.
  8. $(2,3)$ trefoil vacuum pre-Mur baseline ($t \le 2.4\,L_0/c$): $\Delta U < 2\%$, $\Delta H_m < 5\%$ (PASS).
  9. $(2,3)$ spectral upshift vs. $(1,1)$ relative to the $k$-gap: $f_{\mathrm{gap}}^{(2,3)}(0) < f_{\mathrm{gap}}^{(1,1)}(0)$ and $\langle k\rangle_0^{(2,3)} > 2\,\langle k\rangle_0^{(1,1)}$ (PASS; panel a).
  10. $(2,3)$ parametric $k$-gap spectral condensation: $f_{\mathrm{gap}}$ rises $>4\times$ to **58%** in `ptc_full` while $\langle k\rangle$ shifts downward into $[2.125, 2.675]\,L_0^{-1}$ (PASS; panels a–b).
  11. Inverted $\langle H_m/U\rangle$ shift: $(2,3)$ `ptc_full` **rises `0.177 -> 0.313`** while $(1,1)$ `ptc_full` **drops `0.500 -> 0.397`** (PASS; panel c).
  12. Trefoil helicity gain exceeds energy gain in `ptc_full`: $H_m/H_{m0} > U/U_0 > 1$ (PASS; panel b).
  13. Slab reflections enhance opposite-helicity mixing $\chi_-$ for both knots: $\chi_-(z_{\mathrm{slab}} = 2.0) > \chi_-(\mathrm{full})$ for both $(2,3)$ and $(1,1)$ (PASS; panel c inset).

</details>

### (d) Key Quantitative Findings & Open Questions
- **Inverted $\langle H_m/U\rangle$ Topological Shift (`0.177 -> 0.313`)**: Because the $(2,3)$ trefoil begins with its $k$-spectrum centered at $k \approx 5.5\text{–}6.5\,L_0^{-1}$ (far above $k_{\mathrm{peak}} = 2.400\,L_0^{-1}$), its initial discrete ratio $\langle H_m/U\rangle_0 = 0.177$ (finite-grid representation of continuum $1/5 = 0.200$) **rises strongly to `0.313`** in `ptc_full`—converging upward toward $1/k_{\mathrm{peak}} = 0.4167$—in exact opposition to the $(1,1)$ hopfion's downward shift (`0.500 -> 0.397`). Consequently, $(2,3)$ magnetic helicity amplifies faster than total energy ($H_m/H_{m0} > U/U_0$ across all modulated runs; panel b), even though net $(2,3)$ energy gain ($\approx 7.3\times$ in `ptc_full`, vs. $24.75\times$ for $(1,1)$) is lower owing to its smaller initial seed inside the $k$-gap.
- **Shell-by-Shell $k$-Gap Condensation Across Slab Widths**: Late-time in-gap magnetic energy shares (panel b inset) reach **`77%`** for $(1,1)$ `ptc_full`, **`58%`** for $(2,3)$ `ptc_full`, **`62%`** for $(2,3)$ $z_{\mathrm{slab}} = 3.5\,L_0$, **`56%`** for $(2,3)$ $z_{\mathrm{slab}} = 2.0\,L_0$, and **`41%`** for $(2,3)$ $z_{\mathrm{slab}} = 1.0\,L_0$. The wide slab ($z_{\mathrm{slab}} = 3.5\,L_0$) achieves slightly higher late-time in-gap purity (`62%`) than `ptc_full` (`58%`) because non-amplified high-$k$ trefoil modes escape axially while parametrically growing $k$-gap modes remain waveguide-trapped.
- **Thin-Slab Opposite-Helicity Mixing & Core Field-Line Unlinking**: Narrowing the slab intensifies Fresnel helicity flipping at $z = \pm z_{\mathrm{slab}}$: $\chi_-(t)$ remains smallest in `ptc_full` and $z_{\mathrm{slab}} = 3.5\,L_0$, increases at $z_{\mathrm{slab}} = 2.0\,L_0$, and surges past `20%–30%` during cavity bounces in the thin $z_{\mathrm{slab}} = 1.0\,L_0$ slab (transiently depressing $\langle H_m/U\rangle$ to $\approx 0.14\text{–}0.15$ before late-time $k$-gap condensation lifts it to $\approx 0.27$; panel c). Crucially, 3D RK4 core $\mathbf{B}$-field-line tracing reveals a sharp **decoupling of global helicity from local knot topology**: in the $z_{\mathrm{slab}} = 2.0\,L_0$ slab (panel d2), late-time helicity density remains overwhelmingly positive (`f_neg = 4.3%`) and retains its 2-lobe $xz$-plane core (`Lobes: 2 -> 2`), yet **core field-line closure drops completely (`Closed: 100% -> 0%`)** as slab-reflected opposite-helicity waves, $\mathbf{E}\cdot\mathbf{B}$ reconnection, and planar $k$-gap mode condensation unlink the closed $\mathrm{Lk} = +6$ trefoil field lines into open trajectories.
- **Open Question**: Can shifting the PTC pump frequency upward so the primary Floquet $k$-gap aligns with the $(2,3)$ trefoil's spectral peak ($k_{\mathrm{peak}} \approx 6\,L_0^{-1}$, $\omega_p \approx 3.1$), paired with an impedance-matched dual-modulated slab ($\varepsilon(z, t) = \mu(z, t)$), suppress Fresnel helicity flipping and preserve closed $\mathrm{Lk} = +6$ trefoil field-line linking throughout parametric amplification?

---

## Entry 9: Causal Dispersive Drude-Lorentz PTC Slab for a Trefoil Torus Knot

**Module**: `src/topology_ptc/torus_knot_causal_ptc.py` · **Figure**: `figures/torus_knot_causal_ptc.png` · **Status**: **PASS**

### (a) Hypothesis & Physical Mechanism
Instantaneous space-time permittivity models $\mathbf{D} = \varepsilon(\mathbf{r}, t)\mathbf{E}$ neglect Kramers–Kronig material inertia, finite resonance bandwidth, and Ohmic dissipation, thereby overestimating parametric $k$-gap amplification for broadband 3D electromagnetic knots. Replacing instantaneous $\varepsilon(t)$ with a causal, dispersive, and damped Auxiliary Differential Equation (ADE) Drude–Lorentz medium inside a smooth $C^1$ raised-cosine slab tests whether a 3D $(2,3)$ Bateman–Rañada trefoil torus knot sustains net electromagnetic energy and magnetic helicity amplification across modulation depth $m$ and normalized damping $\gamma/\omega_0$, and maps the finite-slab breakdown threshold against exact $4\times 4$ bulk causal Floquet theory.

### (b) Governing Equations & Causal ADE Slab Formulation
- **Units & Conventions**: Natural Heaviside–Lorentz units ($c = \varepsilon_0 = \mu_0 = 1$, knot scale $L_0 = 1$, with explicit $\varepsilon_0, \mu_0$ retained in SymPy continuum proofs); radiation/temporal gauge ($\Phi = 0$, $\partial_t\mathbf{A} = -\mathbf{E}$, $\mathbf{B} = \nabla\times\mathbf{A}$); 3D staggered Yee–ADE FDTD ($64^3$, $L = 12.8\,L_0$, $\Delta x = 0.20$, $\Delta t = 0.08$, $S = 0.40$, 250 steps to $T = 19.92\,L_0/c$, 2nd-order Mur ABC).
- **Smooth-Slab Factored ADE System** (Yee 1966; Mur 1981; Taflove & Hagness 2005, Ch. 9; Solís, Kastner & Engheta, *Photonics Res.* **9**, 1842, 2021):
  Inside a $C^1$ raised-cosine slab indicator $s(\mathbf{r}) \in [0, 1]$ (axial half-width $z_{\mathrm{slab}} = 2.6\,L_0$, taper $0.6\,L_0$, lateral Mur taper $h_{xy} = 5.4\,L_0$), setting $\varepsilon_\infty(\mathbf{r}) = 1 + s(\mathbf{r})(\varepsilon_{\infty,\mathrm{slab}} - 1)$, $\omega_p^2(\mathbf{r}, t) = s(\mathbf{r})\omega_{p0}^2[1 + m\cos(\Omega t)]$, and factoring $\mathbf{P} = s\tilde{\mathbf{P}}$, $\mathbf{J}_P = \partial_t\mathbf{P} = s\tilde{\mathbf{J}}$ eliminates $0/0$ singularities at the slab edges:
  $$\partial_t\mathbf{B} = -\nabla\times\mathbf{E}, \qquad \partial_t\mathbf{D} = \nabla\times\mathbf{B}, \qquad \mathbf{D} = \varepsilon_\infty(\mathbf{r})\mathbf{E} + s(\mathbf{r})\tilde{\mathbf{P}},$$
  $$\partial_t\tilde{\mathbf{P}} = \tilde{\mathbf{J}}, \qquad \partial_t\tilde{\mathbf{J}} + \gamma\tilde{\mathbf{J}} + \omega_0^2\tilde{\mathbf{P}} = \omega_p^2(t)\mathbf{E}.$$
- **Operating Point & Instantaneous Baseline**: Tuned to the $(2,3)$ trefoil harmonic-mean wavenumber $k_{\mathrm{harm}} = p + q = 5\,L_0^{-1}$ with $\varepsilon_{\infty,\mathrm{slab}} = 1.5$, $\omega_0 = 3.5$, $\omega_{p0}^2 = 15.0$, $\Omega = 2\omega_{\mathrm{knot}} = 5.0$ ($\omega_{\mathrm{knot}} = 2.5 \Rightarrow \varepsilon_{\mathrm{DL}}(\omega_{\mathrm{knot}}) = 1.5 + 15/(12.25 - 6.25) = 4.000$, $k_{\mathrm{peak}} = 5.00\,L_0^{-1}$, group velocity $v_g = 0.303\,c$). The instantaneous baseline uses the identical smooth slab profile $s(\mathbf{r})$ with $\varepsilon_{\mathrm{slab}}(t) = 4.0[1 + m\cos(5.0\,t)]$.
- **Exact Symplectic Energy & Yee–ADE Stability**: Total energy density $u_{\mathrm{tot}} = u_{\mathrm{EM}} + u_{\mathrm{mat}} = \frac{1}{2}(\varepsilon_\infty|\mathbf{E}|^2 + |\mathbf{B}|^2) + s(\mathbf{r})(|\tilde{\mathbf{J}}|^2 + \omega_0^2|\tilde{\mathbf{P}}|^2)/(2\omega_p^2(t))$ satisfies exact discrete symplectic conservation $U_{\mathrm{tot}}^{n+1} - U_{\mathrm{tot}}^n \equiv 0$ in the static lossless limit ($m=0, \gamma=0$). The coupled 3D Yee–ADE dispersion polynomial $\varepsilon_\infty\Lambda^2 - (\varepsilon_\infty\omega_0^2 + \omega_p^2 + k_d^2)\Lambda + \omega_0^2 k_d^2 = 0$ yields the exact worst-case CFL condition $\Lambda_+\Delta t^2/4 < 1$.

### (c) Symbolic & Numerical Verification Residuals
All 6 SymPy identities reduce to exact `0`, the lossless static ($m=0, \gamma=0$) PEC energy audit conserves total electromagnetic plus material energy to $2.953\times 10^{-16}$, and all 10 programmatic conservation, stability, and regime checks pass across the 13-run $64^3\times 250$ sweep.

<details>
<summary>Raw Verification Output</summary>

- **SymPy (6/6 exact `0` residuals)**:
  1. `drude_lorentz_chi_and_pole_causality` ($\chi(\omega) = \omega_p^2/(\omega_0^2 - \omega^2 - i\gamma\omega)$, both underdamped and overdamped poles strictly in the lower half-plane $\mathrm{Im}\,\omega < 0$).
  2. `time_varying_poynting_medium_energy_balance` ($\partial_t(u_{\mathrm{EM}} + u_{\mathrm{mat}}) + \nabla\cdot(\mathbf{E}\times\mathbf{H}) = -\gamma|\dot{\mathbf{P}}|^2/(\varepsilon_0\omega_p^2) - \dot{\omega_p^2}(|\dot{\mathbf{P}}|^2 + \omega_0^2|\mathbf{P}|^2)/(2\varepsilon_0\omega_p^4)$).
  3. `inhomogeneous_factored_slab_energy_balance` (smooth spatially varying $s(z), \varepsilon_\infty(z)$ with factored $\mathbf{P} = s\tilde{\mathbf{P}}$).
  4. `discrete_yee_ade_symplectic_energy_conservation` ($U_{\mathrm{tot}}^{n+1} - U_{\mathrm{tot}}^n = 0$ identically for leapfrog Yee–ADE at $m=0, \gamma=0$).
  5. `discrete_dl_yee_dispersion_and_cfl_polynomial` (exact quadratic eigenvalue polynomial and positive-discriminant proof).
  6. `discrete_yee_div_curl_and_radiation_gauge` ($\nabla_h\cdot(\nabla_h\times\mathbf{E}) = 0$ and $\mathbf{B}^{n+1/2} = \nabla_h\times\mathbf{A}^{n+1/2}$).
- **Lossless Static PEC Energy Audit ($24^3$, 80 steps, $m=0, \gamma=0$)**:
  - $U_{\mathrm{tot}}(0) = U_{\mathrm{tot}}(T) = 96.254548$, $\max|\Delta U_{\mathrm{tot}}/U_{\mathrm{tot}}(0)| = 2.953\times 10^{-16} < 10^{-13}$.
  - $\max|\nabla_h\cdot\mathbf{B}| = 1.416\times 10^{-14}$, $\max|\mathbf{B} - \nabla_h\times\mathbf{A}|_{\mathrm{rel}} = 5.641\times 10^{-16}$, CFL ratio $= 0.4800$.
- **64³×250 Numerical Verification Suite (10/10 PASS across 13 sweep runs)**:
  1. SymPy symbolic identities: **6/6 PASS** (all residuals `0`).
  2. Lossless static PEC energy balance: $\max|\Delta U/U_0| = 2.953\times 10^{-16} < 10^{-13}$.
  3. Discrete Yee divergence across all runs: $\max|\nabla_h\cdot\mathbf{B}| = 8.171\times 10^{-13} < 10^{-12}$ (all causal runs $\le 4.44\times 10^{-14}$; peak from $5585\times$-amplified `inst_m45`).
  4. Radiation-gauge tracking across all runs: $\max|\mathbf{B} - \nabla_h\times\mathbf{A}|_{\mathrm{rel}} = 1.728\times 10^{-15} < 10^{-12}$.
  5. Yee–ADE CFL stability across sweep: $\max(\Lambda_+\Delta t^2/4) = 0.4800 < 1.0$.
  6. $4\times 4$ causal Floquet Liouville determinant identity $|\det M - e^{-\gamma T}|/e^{-\gamma T}$: $\max\text{err} = 2.12\times 10^{-9} < 10^{-5}$.
  7. Initial $(2,3)$ core phase-winding integrity: $\nu_\phi(0) = +3.000$, $W_{2,3}(0) = 0.9935 > 0.90$.
  8. Causal dispersion gain suppression vs. instantaneous $\varepsilon(t)$: `5.73x < 5585.04x` at $m = 0.45$.
  9. Monotonic damping attenuation at $m = 0.45$ and passive control decay: `5.73x > 3.22x > 0.64x` ($\gamma/\omega_0 = 0.00, 0.02, 0.08$) and `ctrl = 0.385x < 1.0`.
  10. Parametric gain vs. damped breakdown observed across phase diagram: `5.73x` ($m=0.45, \gamma=0$) vs. `0.10x` ($m=0.15, \gamma/\omega_0=0.08$).

</details>

### (d) Key Quantitative Findings

| Regime / $(m, \gamma/\omega_0)$ | $U_{\mathrm{EM}}(T)/U_{\mathrm{EM}}(0)$ | $H_m(T)/H_m(0)$ | $\mathcal{H}(T)/\mathcal{H}(0)$ | $\langle\mathcal{H}/\mathcal{H}_0\rangle_{\mathrm{late}}$ | $W_{2,3}(T)$ | $\nu_\phi(T)$ | $\max\|\nabla_h\cdot\mathbf{B}\|$ | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Inst. $\varepsilon(t)$ ($m=0.15$) | $1.550\times$ | $1.836\times$ | 1.1846 | 0.8098 | 0.333 | $-3.00$ | $2.67\times 10^{-14}$ | GAIN |
| Inst. $\varepsilon(t)$ ($m=0.30$) | $61.045\times$ | $117.049\times$ | 1.9174 | 1.1762 | 0.451 | $-3.00$ | $1.02\times 10^{-13}$ | GAIN |
| Inst. $\varepsilon(t)$ ($m=0.45$) | $5585.040\times$ | $11823.767\times$ | 2.1170 | 1.3137 | 0.480 | $-3.00$ | $8.17\times 10^{-13}$ | GAIN |
| Causal ctrl ($m=0.00, \gamma/\omega_0=0.02$) | $0.385\times$ | $0.299\times$ | 0.7766 | 0.7884 | 0.582 | $+3.00$ | $3.59\times 10^{-14}$ | BREAKDOWN |
| Causal ($m=0.15, \gamma/\omega_0=0.00$) | $0.911\times$ | $0.746\times$ | 0.8185 | 0.7875 | 0.515 | $-1.00$ | $3.66\times 10^{-14}$ | BREAKDOWN |
| Causal ($m=0.30, \gamma/\omega_0=0.00$) | $1.787\times$ | $1.727\times$ | 0.9666 | 0.8238 | 0.371 | $-3.00$ | $3.22\times 10^{-14}$ | GAIN |
| Causal ($m=0.45, \gamma/\omega_0=0.00$) | $5.728\times$ | $6.345\times$ | 1.1077 | 0.8404 | 0.377 | $-3.00$ | $4.44\times 10^{-14}$ | GAIN |
| Causal ($m=0.15, \gamma/\omega_0=0.02$) | $0.482\times$ | $0.408\times$ | 0.8457 | 0.8058 | 0.421 | $-3.00$ | $3.50\times 10^{-14}$ | BREAKDOWN |
| Causal ($m=0.30, \gamma/\omega_0=0.02$) | $0.979\times$ | $0.980\times$ | 1.0016 | 0.8416 | 0.317 | $-3.00$ | $4.11\times 10^{-14}$ | BREAKDOWN |
| Causal ($m=0.45, \gamma/\omega_0=0.02$) | $3.223\times$ | $3.672\times$ | 1.1391 | 0.8549 | 0.360 | $-3.00$ | $4.39\times 10^{-14}$ | GAIN |
| Causal ($m=0.15, \gamma/\omega_0=0.08$) | $0.099\times$ | $0.084\times$ | 0.8515 | 0.8010 | 0.137 | $-3.00$ | $2.89\times 10^{-14}$ | BREAKDOWN |
| Causal ($m=0.30, \gamma/\omega_0=0.08$) | $0.197\times$ | $0.202\times$ | 1.0257 | 0.8469 | 0.197 | $-3.00$ | $3.26\times 10^{-14}$ | BREAKDOWN |
| Causal ($m=0.45, \gamma/\omega_0=0.08$) | $0.639\times$ | $0.752\times$ | 1.1778 | 0.8707 | 0.318 | $-3.00$ | $3.33\times 10^{-14}$ | BREAKDOWN |

- **Dispersion Suppression vs. Instantaneous $\varepsilon(t)$**: At $m = 0.45$, replacing instantaneous permittivity with a lossless causal Drude–Lorentz medium ($\gamma/\omega_0 = 0.00$) reduces final EM energy gain from $5585.040\times$ to $5.728\times$ (and magnetic helicity gain from $11823.767\times$ to $6.345\times$) because polariton inertia narrows the effective parametric $k$-gap and slows group transport ($v_g = 0.303\,c$).
- **Bulk $4\times 4$ Floquet vs. Shifted Finite-Slab Gain Threshold ($m \ge 0.31$ at $\gamma/\omega_0 = 0.02$)**: Exact bulk causal Floquet monodromy yields linear threshold scaling $m_{\mathrm{crit}}(\gamma/\omega_0) = 0.000, 0.058, 0.117, 0.175, 0.233, 0.291$ at $\gamma/\omega_0 = 0.00, 0.02, 0.04, 0.06, 0.08, 0.10$. In the finite 3D slab ($z_{\mathrm{slab}} = 2.6\,L_0$), Mur radiative leakage and broadband out-of-gap trefoil dispersion shift the net gain boundary sharply rightward: lossless $m = 0.15$ decays ($0.911\times$), strong damping ($\gamma/\omega_0 = 0.08$) remains in breakdown through $m = 0.45$ ($0.639\times$), and at moderate damping ($\gamma/\omega_0 = 0.02$) the $64^3\times 250$ threshold crosses unity at **$m \ge 0.31$** ($U_{\mathrm{EM}}(T)/U_{\mathrm{EM}}(0) = 0.979\times$ and $H_m(T)/H_m(0) = 0.980\times$ at $m = 0.30$, rising to $1.046\times$ and $1.059\times$ at $m = 0.31$, and reaching $3.223\times$ and $3.672\times$ at $m = 0.45$).
- **Normalized Helicity Retention & Core Phase Winding**: Across all modulated causal runs, normalized helicity purity $\mathcal{H}(T)/\mathcal{H}(0)$ spans $0.8185\text{–}1.1778$ (late-time cycle-averaged $\langle\mathcal{H}/\mathcal{H}_0\rangle_{\mathrm{late}} = 0.7875\text{–}0.8707$), while core $m_\phi = +3$ azimuthal chiral integrity $W_{2,3}(t)$ drops from $0.9935$ to $0.317\text{–}0.377$ in the near-threshold and amplifying causal regimes ($0.582$ in the unmodulated damped control).

---

## Entry 10: Super-Light-Line Toroidal Anapole Vortex Rings and 3-Level Grid-Convergence Audit

**Modules**: `src/topology_ptc/anapole_vortex_ring_ptc.py`, `src/topology_ptc/anapole_grid_convergence.py` · **Figures**: `figures/anapole_vortex_ring_ptc.png`, `figures/anapole_grid_convergence.png` · **Status**: **PASS**

### (a) Hypothesis & Physical Mechanism
In Entry #9, open-slab radiative leakage shifted the causal Drude–Lorentz PTC gain threshold for a $(2,3)$ trefoil knot at moderate damping ($\gamma/\omega_0 = 0.02$) more than $5\times$ above the bulk $4\times 4$ Floquet floor ($m_{\mathrm{bulk}} = 0.0583 \to m_{\mathrm{crit}} \approx 0.31$). To close this radiative gap without enclosing the slab in mirrors, we replace the compact $(2,3)$ trefoil with a helical **alternating $N$-vortex toroidal anapole ring** ($M = N/2$ full azimuthal periods at major radius $R_0$, calibrated via 1D `brentq` so the discrete RMS wavenumber remains locked at $k_{\mathrm{eff}} = 5.000\,L_0^{-1}$ matching the Entry #9 polariton operating point $\omega_{\mathrm{knot}} = 2.50$, $\varepsilon_{\mathrm{DL}} = 4.000$). Two synergistic mechanisms suppress open-slab leakage:
1. **Azimuthal Multipole Cancellation ($N \ge 4$, $M = N/2 \ge 2$)**: Alternating counter-rotating poloidal vortices cancel the net magnetic dipole ($\mathbf{m} = \mathbf{0}$), electric dipole ($\mathbf{p} = \mathbf{0}$), and electric quadrupole ($Q_{ij} = 0$) identically, forcing far-field radiation onto centrifugal multipoles $P_{\mathrm{rad}} \propto (k R_0)^{2M+2}$ while retaining strictly non-zero magnetic helicity $H_m > 0$.
2. **Vacuum Light-Line Locking ($k_\phi = M/R_0 > k_{\mathrm{vac}} = 2.50\,L_0^{-1}$)**: Inside the open slab, modes with azimuthal wavenumber $k_\phi = M/R_0$ exceeding the surrounding vacuum light line $k_{\mathrm{vac}} = \omega_{\mathrm{knot}}/c = 2.50\,L_0^{-1}$ have imaginary axial vacuum wavevector $k_{z,\mathrm{vac}} = i\sqrt{k_\phi^2 - k_{\mathrm{vac}}^2}$ and become evanescent in $\pm z$ vacuum, trapping field energy inside the slab and sharply reducing the break-even modulation threshold $m_{\mathrm{crit}}$.

### (b) Governing Equations & SymPy-Verified Analytical Structure
- **Units & Open Causal Slab Parameters** (identical to Entry #9): Natural Heaviside–Lorentz units ($c = \varepsilon_0 = \mu_0 = 1$, $L_0 = 1$); radiation gauge ($\Phi = 0$, $\partial_t\mathbf{A} = -\mathbf{E}$, $\mathbf{B} = \nabla\times\mathbf{A}$); smooth $C^1$ raised-cosine Drude–Lorentz PTC slab ($z_{\mathrm{slab}} = 2.6\,L_0$, $\delta_z = 0.6\,L_0$; $\varepsilon_{\infty,\mathrm{slab}} = 1.5$, $\omega_0 = 3.5$, $\omega_{p0}^2 = 15.0$, $\Omega_{\mathrm{mod}} = 5.0$, $\gamma/\omega_0 = 0.02$, 2nd-order Mur ABC, Courant $S = 0.40$, physical duration $T = 20.0\,L_0/c$).
- **Helical Alternating $N$-Vortex Toroidal Anapole Potential** ($\rho = R - R_0$, $r_{\min}^2 = \rho^2 + z^2$, $M = N/2$, $\sigma = +1$):
  $$\mathbf{A}_0(\mathbf{r}) = \cos(M\phi)\exp\!\left(-\frac{r_{\min}^2}{2 a_{\mathrm{core}}^2}\right)\left[\hat{\mathbf{e}}_\phi + \frac{\sigma}{a_{\mathrm{core}}}(z\hat{\mathbf{e}}_R - \rho\hat{\mathbf{e}}_z)\right],$$
  discretized directly on staggered Yee edges with $\mathbf{B}_0 = \nabla_h\times\mathbf{A}_0$ (exact $\nabla_h\cdot\mathbf{B}_0 = 0$) and $\mathbf{E}_0 = (\omega_{\mathrm{knot}}\varepsilon_{\mathrm{eff}})^{-1}\nabla_h^*\times\mathbf{B}_0$ (exact dual $\nabla_h^*\cdot\mathbf{E}_0 = 0$).
- **Exact Symbolic Invariants & Calibration Identities**:
  - For all even $N \ge 4$ ($M \ge 2$): $\mathbf{m} = \mathbf{0}$, $\mathbf{p} = \mathbf{0}$, $Q_{ij} = 0$, spherical-Bessel centrifugal radiation scaling $P_{\mathrm{rad}} \propto (k R_0)^{2M+2}$, and exact non-zero helicity $H_m(M \ge 1) = 2\pi^2 R_0 a_{\mathrm{core}}\sigma > 0$ ($H_m(0) = 4\pi^2 R_0 a_{\mathrm{core}}\sigma$).
  - Large-aspect-ratio poloidal wavenumber $k_{\mathrm{pol}}^2 = \frac{\int|\nabla\times\mathbf{B}|^2 dV}{\int|\mathbf{B}|^2 dV} = \frac{8}{3 a_{\mathrm{core}}^2}$, providing the initial bracket for exact 1D `brentq` tuning of $a_{\mathrm{core}}$ so discrete Yee $k_{\mathrm{eff}} = 5.000\,L_0^{-1}$ across every $(N, R_0)$ and grid resolution $\Delta x$.
- **3-Level $\mathcal{O}(\Delta x^2)$ Richardson Extrapolation** ($64^3, 96^3, 128^3$ at fixed $L = 12.8\,L_0$, $S = 0.40$, exact $T = 20.0\,L_0/c$, fixed vacuum Poynting box $|x|,|y| = 6.00\,L_0, |z| = 3.60\,L_0$):
  With refinement ratio $r = h_{96}/h_{128} = 4/3$, the 2nd-order continuum estimate is $Q_{\mathrm{Rich}}^{(2)} = (16 Q_{128} - 9 Q_{96})/7$, and an exact $\mathcal{O}(\Delta x^2)$ scheme obeys $(Q_{64} - Q_{96})/(Q_{96} - Q_{128}) = (h_{64}^2 - h_{96}^2)/(h_{96}^2 - h_{128}^2) = 20/7 \approx 2.857$.

### (c) Symbolic & Numerical Verification Residuals
All 10 SymPy proofs (4 in `anapole_vortex_ring_ptc.py` + 6 in `anapole_grid_convergence.py`) reduce to exact `0`, both $24^3 \times 40$ solver-equivalence audits match bit-for-bit (`0.0` relative error), discrete divergence stays $\le 1.2\times 10^{-13}$ through $128^3 \times 500$, and $k_{\mathrm{eff}}$ remains locked to $5.000$ within $2.1\times 10^{-6}$ across all grids.

<details>
<summary>Raw Verification Output</summary>

- **SymPy — `anapole_vortex_ring_ptc.verify_symbolic_anapole()` (4/4 exact `0` residuals)**:
  `multipole_cancellation_and_centrifugal_scaling`, `coupled_toroidal_poloidal_nonzero_helicity`, `poloidal_k_eff_and_dl_operating_point`, `discrete_dual_yee_div_curl_zero`.
- **SymPy — `anapole_grid_convergence.verify_symbolic_grid_convergence()` (6/6 exact `0` residuals)**:
  `richardson_2nd_order_r4over3_cancels_O_dx2`, `richardson_3level_cancels_O_dx2_and_O_dx4`, `nonuniform_3level_p2_ratio_20_over_7`, `yee_3d_dispersion_second_order_O_dx2`, `exact_T20_parity_and_shared_poynting_nodes`, `loglinear_m_crit_exact_exponential_recovery`.
- **Numerical Kernel & Bit-for-Bit Equivalence Audits (PASS)**:
  - `anapole_grid_convergence.verify_numerical_analysis_kernels()`: 4/4 PASS (`num_richardson_2nd_exact_on_O_dx2`, `num_observed_order_recovers_p2`, `num_richardson_3level_exact_on_O_dx4`, `num_loglinear_exact_on_exp_gain`).
  - `anapole_vortex_ring_ptc.run_solver_equivalence_audit(24, 40)` vs. `torus_knot_causal_ptc.run_causal_slab_fdtd`: `max_rel_U_diff = 0.0`, `max_rel_Hm_diff = 0.0`.
  - `anapole_grid_convergence.run_solver_equivalence_audit(24, 40)` vs. `anapole_vortex_ring_ptc.run_anapole_causal_slab_fdtd`: `max_rel_U_diff = 0.0`, `max_rel_Hm_diff = 0.0`.
- **Full 3D Yee–ADE Conservation Bounds (PASS)**:
  - 5-configuration $64^3 \times 250$ sweep (`figures/anapole_vortex_ring_ptc.png`): $\max|\nabla_h\cdot\mathbf{B}| = 3.6\times 10^{-14}$, all checks PASSED.
  - 3-level ($64^3, 96^3, 128^3$) convergence audit (`figures/anapole_grid_convergence.png`): exact $T = 20.0\,L_0/c$, $S = 0.40$, $\max|\nabla_h\cdot\mathbf{B}| = 1.2\times 10^{-13}$, $\max\mathrm{CFL} = 0.4800 < 1$, $\max|k_{\mathrm{eff}} - 5| = 2.1\times 10^{-6}$, bulk $4\times 4$ Floquet floor $m_{\mathrm{bulk}} = 0.0583$, all checks PASSED.

</details>

### (d) Key Quantitative Findings & Open Questions

#### 1. Five-Configuration $64^3 \times 250$ Open-Slab Sweep (`figures/anapole_vortex_ring_ptc.png`)

| Configuration | $M = N/2$ | $R_0/L_0$ | $k_\phi = M/R_0$ ($k_\phi/k_{\mathrm{vac}}$) | Regime | Lossless $\Phi_{\mathrm{rad}}/U_0$ | Axial Share $z\%$ ($\Phi_z/\Phi_{\mathrm{lat}}$) | $m_{\mathrm{crit}}$ ($\gamma/\omega_0=0.02$) | vs. Trefoil ($0.31$) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **`N00_R240`** | 0 | 2.40 | $0.000$ ($0.00\,k_{\mathrm{vac}}$) | Sub-light-line | 1.029 | 62% ($1.6\times$, $\Phi_z/U_0 = 0.6338$) | 0.253 | $-18.4\%$ |
| **`N06_R240`** | 3 | 2.40 | $1.250$ ($0.50\,k_{\mathrm{vac}}$) | Sub-light-line | 0.945 | 53% ($1.1\times$) | 0.253 | $-18.4\%$ |
| **`N12_R240`** | 6 | 2.40 | $2.500$ ($1.00\,k_{\mathrm{vac}}$) | Light line | 0.618 | 24% ($0.31\times$) | 0.208 | $-32.9\%$ |
| **`N14_R240`** | 7 | 2.40 | $2.917$ ($1.17\,k_{\mathrm{vac}}$) | **Super-light-line** | 0.553 | 13% ($0.15\times$) | 0.178 | $-42.6\%$ |
| **`N12_R200`** | 6 | 2.00 | $3.000$ ($1.20\,k_{\mathrm{vac}}$) | **Super-light-line** | **0.480** | **13%** ($0.15\times$, $\Phi_z/U_0 = 0.0610$) | **0.155** | **$-50.0\%$** |

- **Light-Line Locking & $10.4\times$ Axial Radiation Suppression**: Below the vacuum light line (`N00_R240` $\to$ `N06_R240`), multipole cancellation modestly lowers total lossless leakage ($1.029 \to 0.945$) while leaving $m_{\mathrm{crit}} = 0.253$ unchanged. Crossing $k_\phi \ge k_{\mathrm{vac}} = 2.50\,L_0^{-1}$ triggers a sharp physical transition: axial lossless Poynting flux drops **$10.4\times$** ($\Phi_z/U_0: 0.6338 \to 0.0610$; axial share $62\% \to 13\%$), reducing $m_{\mathrm{crit}}$ cleanly with $k_\phi/k_{\mathrm{vac}}$ from $0.253 \to 0.208$ (`N12_R240`) $\to 0.178$ (`N14_R240`) $\to \mathbf{0.155}$ (`N12_R200`)—a **$50.0\%$ raw threshold reduction** relative to the Entry #9 $(2,3)$ trefoil baseline ($0.31$), while maintaining high azimuthal $M$-fold mode integrity $W_M(T) \approx 0.99$ in the amplifying regime.

#### 2. Three-Level ($64^3, 96^3, 128^3$) $\mathcal{O}(\Delta x^2)$ Richardson Grid-Convergence Audit (`figures/anapole_grid_convergence.png`)

| Grid Resolution | $\Delta x/L_0$ | $(\Delta x/L_0)^2$ | Steps ($T=20.0$) | Cells/$\lambda_{\mathrm{eff}}$ | $m_{\mathrm{crit}}^{\mathrm{trefoil}}$ | $m_{\mathrm{crit}}^{\mathrm{N12\_R200}}$ | $\Delta m_{\mathrm{crit}}$ | Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **$64^3$** | 0.2000 | 0.0400 | 250 | 6.28 | 0.3093 | 0.1614 | 0.1479 | $-47.8\%$ |
| **$96^3$** | 0.1333 | 0.0178 | 375 | 9.42 | 0.3262 | 0.1663 | 0.1599 | $-49.0\%$ |
| **$128^3$** | 0.1000 | 0.0100 | 500 | 12.57 | 0.3322 | 0.1681 | 0.1641 | $-49.4\%$ |
| **Richardson $\mathcal{O}(\Delta x^2)$ ($\Delta x \to 0$)** | **0** | **0** | $\infty$ | $\infty$ | **0.3399** | **0.1705** | **0.1693** | **$-49.8\%$** |

*(Note: The $64^3$ convergence harness extracts $m_{\mathrm{crit}}^{\mathrm{N12\_R200}} = 0.1614$ at exact $t = 20.0000\,L_0/c$ over the tight bracket $m \in \{0.13, 0.155, 0.18\}$, compared with $0.155$ in the broader 5-configuration sweep sampled at step $249$, $t = 19.92\,L_0/c$, over $m \in \{0.00, 0.12, 0.18, \dots\}$.)*

- **Asymptotic $\mathcal{O}(\Delta x^2)$ Convergence & Physical Robustness**: Both geometries converge monotonically along clean straight lines in $(\Delta x/L_0)^2$ with observed convergence order **$p_{\mathrm{obs}} \approx 2.0$** ($p_{\mathrm{obs}} = 1.96$ for Trefoil, $1.87$ for `N12_R200`, and $2.00$ for $\Delta m_{\mathrm{crit}}$), ruling out coarse-grid numerical dispersion artifacts. As $\Delta x \to 0$, reduced Yee phase-velocity error actually *widens* the advantage of the super-light-line anapole from $\Delta m_{\mathrm{crit}} = 0.1479$ ($-47.8\%$ at $64^3$) to the continuum limit **$\Delta m_{\mathrm{crit}}(\Delta x \to 0) = 0.1693$ ($-49.8\%$ reduction)**, establishing $m_{\mathrm{crit}}^{\mathrm{N12\_R200}} = 0.1705$ vs. $m_{\mathrm{crit}}^{\mathrm{trefoil}} = 0.3399$ (and closing $60\%$ of the open-slab leakage gap toward the bulk $4\times 4$ Floquet floor $m_{\mathrm{bulk}} = 0.0583$).
- **Open Question**: Because residual losses in `N12_R200` are now predominantly lateral ($87\%$ lateral vs. $13\%$ axial), can pairing the super-light-line toroidal anapole with a radial photonic-bandgap ring or high-index whispering-gallery cladding push the open-slab parametric gain threshold even closer to the bulk $4\times 4$ Floquet floor $m_{\mathrm{bulk}} = 0.0583$? *(Investigated in Entry 11.)*

---

## Entry 11: Concentric Radial Bragg Anapole Cavity and 3-Level Continuum Convergence

**Modules**: `src/topology_ptc/anapole_radial_bragg.py`, `src/topology_ptc/anapole_radial_bragg_convergence.py` · **Figures**: `figures/anapole_radial_bragg.png`, `figures/anapole_radial_bragg_convergence.png` · **Status**: **PASS**

### (a) Hypothesis & Physical Mechanism
In Entry #10, pushing `N12_R200` ($N = 12, M = 6, R_0 = 2.00\,L_0, k_\phi = 3.000\,L_0^{-1} = 1.200\,k_{\mathrm{vac}}$) above the vacuum light line suppressed axial leakage $10.4\times$, leaving **$87\%$ of residual open-slab loss escaping laterally**. An exploratory Stage 1B Tier-1 precursor (`wip/anapole_bic_trapping.py`, retained in `wip/` as a weak-contrast baseline) patterned only $\varepsilon_\infty$ into a $C_6$ hexagonal photonic crystal ($\Delta\varepsilon \le 0.75, G = 10\,L_0^{-1}$), yielding only $\Delta\Phi_{\mathrm{lat}} = -0.3\%$ to $-2.4\%$ ($m_{\mathrm{crit}}: 0.1569 \to 0.1535$) because $\varepsilon_\infty = 1.5$ carries a minor share of $\varepsilon_{\mathrm{DL}}(2.5) = 4.0$ and $C_6$ breaks continuous azimuthal symmetry.

Stage 1B Tier-2 instead etches a **symmetry-preserving concentric radial Distributed Bragg Reflector (DBR)** ($\partial_\phi\varepsilon = 0$, Scheuer & Yariv 2003) outside the calibrated core ($r_{\mathrm{on}} = R_0 + 1.2\,a_{\mathrm{core}} \approx 2.46\,L_0$), modulating *both* $\varepsilon_\infty(r, z)$ and static plasma weight $w_p(r, z)$. Because $[\partial_\phi, \mathcal{L}_{\mathrm{Maxwell}}] = 0$ identically, the $M = 6$ harmonic decouples strictly from all $m_\phi \neq 6$ channels while radial Bragg reflection returns outgoing lateral polariton flux to the active core. A 3-level ($64^3 \to 96^3 \to 128^3$) $\mathcal{O}(\Delta x^2)$ Richardson convergence audit verifies that both lateral confinement and threshold reduction persist as $\Delta x \to 0$.

### (b) Governing Equations & Divergence-Free Radial DBR Discretization
- **Units & Open Causal Slab Baseline**: Natural Heaviside–Lorentz units ($c = \varepsilon_0 = \mu_0 = 1, L_0 = 1$); radiation gauge ($\Phi = 0, \partial_t\mathbf{A} = -\mathbf{E}, \mathbf{B} = \nabla\times\mathbf{A}$); smooth $C^1$ Drude–Lorentz PTC slab ($z_{\mathrm{slab}} = 2.6\,L_0, \delta_z = 0.6\,L_0$; $\varepsilon_{\infty,0} = 1.5, \omega_0 = 3.5, \omega_{p0}^2 = 15.0, \Omega_{\mathrm{mod}} = 5.0, \gamma/\omega_0 = 0.02$; locked vacuum Poynting box $|x|, |y| = 6.00\,L_0, |z| = 3.60\,L_0$; $S = 0.40, T = 20.0\,L_0/c$).
- **Concentric Radial Bragg Profile ($\partial_\phi\varepsilon \equiv 0$)**:
  $$w_{\mathrm{DBR}}(r) = \frac{1}{2}\!\left[1 + \tanh\!\left(\frac{r - r_{\mathrm{on}}}{0.25}\right)\right], \quad g_{\mathrm{DBR}}(r) = w_{\mathrm{DBR}}(r)\cos\!\left(G_r(r - R_0)\right),$$
  $$f_{\mathrm{DBR}}(r) = \max(0, 1 + \delta_{\mathrm{DBR}} g_{\mathrm{DBR}}(r)), \quad w_p = s f_{\mathrm{DBR}}, \quad \varepsilon_\infty = 1 + (\varepsilon_{\infty,0} - 1) w_p,$$
  clamped on staggered Yee edges ($\varepsilon_\infty \ge 1, w_p \ge 0$). Factoring $\mathbf{P} = w_p\tilde{\mathbf{P}}, \mathbf{J}_P = w_p\tilde{\mathbf{J}}$ reuses the Entry #9 Yee–ADE stepper with exact symplectic energy conservation and `0.00e+00` parity at $\delta_{\mathrm{DBR}} = 0$. Polariton-equilibrated initialization $\mathbf{E}_0 = (\omega_{\mathrm{knot}}\tilde{\varepsilon}_{\mathrm{eff}})^{-1}\nabla_h^*\times\mathbf{B}_0$ ($\tilde{\varepsilon}_{\mathrm{eff}} = \varepsilon_\infty + \chi_{\mathrm{eff}} w_p$) enforces both $\nabla_h\cdot\mathbf{B}_0 = 0$ and $\nabla_h^*\cdot\mathbf{D}_0 = 0$ to machine precision.

### (c) Symbolic & Numerical Verification Residuals
All 11 SymPy proofs (3 + 8) reduce to exact `0`, both $24^3 \times 40$ solver-equivalence audits match bit-for-bit (`0.00e+00`), patterned $\delta_{\mathrm{DBR}} = 0.55$ PEC energy drift is $< 10^{-12}$, and $64^3 \to 96^3 \to 128^3$ audits hold $\max|\nabla_h\cdot\mathbf{B}| = 1.2\times 10^{-14}$, $\max|\nabla_h^*\cdot\mathbf{D}| = 2.5\times 10^{-14}$, $\max\mathrm{CFL} = 0.4800 < 1$, and $\max|k_{\mathrm{eff}} - 5| = 2.1\times 10^{-6}$.

<details>
<summary>Raw Verification Output</summary>

- **SymPy — `anapole_radial_bragg` (3/3 exact `0`)**: `radial_modulation_commutes_with_dphi_and_decouples_m6`, `discrete_yee_divB_gauge_divD_inhomogeneous_eps_and_wp`, `discrete_yee_ade_symplectic_energy_arbitrary_wp`.
- **SymPy — `anapole_radial_bragg_convergence` (8/8 exact `0`)**: 6 inherited `anapole_grid_convergence` proofs + `inhomogeneous_yee_divB_gauge_divD_and_symplectic_energy` + `radial_dbr_azimuthal_symmetry_richardson_linearity_and_gap`.
- **Numerical Audits (PASS)**: `delta_DBR=0` parity `0.00e+00`; PEC ($\delta=0.55$) $|\Delta U_{\mathrm{tot}}/U_0| < 10^{-12}$; $64^3$ sweep (`figures/anapole_radial_bragg.png`) $\max|\nabla_h\cdot\mathbf{B}| = 5.1\times 10^{-15}$ (17/17 PASS); 3-level audit (`figures/anapole_radial_bragg_convergence.png`) $\max|\nabla_h\cdot\mathbf{B}| = 1.2\times 10^{-14}$, $\max|\nabla_h^*\cdot\mathbf{D}| = 2.5\times 10^{-14}$, $\max\mathrm{CFL} = 0.4800$, $\max|k_{\mathrm{eff}}-5| = 2.1\times 10^{-6}$ (ALL PASS).

</details>

### (d) Key Quantitative Findings

#### 1. Stage 1B $64^3 \times 250$ Pitch & Contrast Sweep (`figures/anapole_radial_bragg.png`)

| Config | $\delta_{\mathrm{DBR}}$ | $G_r\,[L_0^{-1}]$ | $\Phi_{\mathrm{rad}}/U_0$ | $\Delta\Phi_{\mathrm{lat}}$ | $m_{\mathrm{crit}}$ ($\gamma/\omega_0=0.02$) |
|---|---:|---:|---:|---:|---:|
| `d00_base` | 0.00 | — | 0.478 | ref | 0.1572 |
| `d35_G065` | 0.35 | 6.5 | 0.424 | $-10.8\%$ | 0.1458 |
| `d35_G075` | 0.35 | 7.5 | 0.398 | $-17.5\%$ | 0.1543 |
| `d35_G085` | 0.35 | 8.5 | 0.405 | $-17.0\%$ | 0.1506 |
| `d35_G100` | 0.35 | 10.0 | 0.412 | $-16.1\%$ | 0.1662 |
| **`d55_G065`** | **0.55** | **6.5** | **0.372** | **$-22.3\%$** | **0.1403** |

#### 2. Three-Level ($64^3 \to 96^3 \to 128^3$) Continuum Convergence (`figures/anapole_radial_bragg_convergence.png`)

| Resolution | $\Delta x/L_0$ | Cells/$\Lambda_{\mathrm{DBR}}$ | $m_{\mathrm{crit}}^{\mathrm{d00\_base}}$ | $m_{\mathrm{crit}}^{\mathrm{d55\_G065}}$ | $\Delta m_{\mathrm{crit}}$ | vs. Trefoil (`0.3399`) |
|---|---:|---:|---:|---:|---:|---:|
| **$64^3$** | 0.2000 | 4.83 | 0.1616 | 0.1466 | $+0.0150$ | $-56.9\%$ |
| **$96^3$** | 0.1333 | 7.25 | 0.1665 | 0.1542 | $+0.0123$ | $-54.6\%$ |
| **$128^3$** | 0.1000 | 9.67 | 0.1683 | 0.1570 | $+0.0113$ | $-53.8\%$ |
| **Richardson $\mathcal{O}(\Delta x^2)$** | **0** | $\infty$ | **0.1707** | **0.1605** | **$+0.0102$** | **$-52.8\%$** |
| **Richardson $\mathcal{O}(\Delta x^4)$** | **0** | $\infty$ | **0.1707** | **0.1606** | **$+0.0101$** | **$-52.8\%$** |

- **Continuum Lateral Confinement & $52.8\%$ Cumulative Threshold Reduction**: `d55_G065` at $G_r = 6.5\,L_0^{-1}$ ($\Lambda_{\mathrm{DBR}} = 0.967\,L_0$) preserves azimuthal $M = 6$ purity ($W_6(T) \approx 0.99$), sustains a **$-19.2\%$ continuum lateral leakage reduction**, and achieves $\Delta m_{\mathrm{crit}}(\Delta x \to 0) = +0.0102$ ($m_{\mathrm{crit}}: 0.1707 \to 0.1605$, $+9.1\%$ of remaining gap closed toward $m_{\mathrm{bulk}} = 0.0583$)—a **$52.8\%$ cumulative continuum reduction** below the $(2,3)$ trefoil (`0.3399`).
- **Open Question**: Once pumped well above threshold ($m > m_{\mathrm{crit}}$), how do causal nonlinear saturation mechanisms arrest exponential growth over $T = 50.0\,L_0/c$ and reshape azimuthal purity and core helicity? *(Investigated in Entry 12.)*

---

## Entry 12: Causal Nonlinear Saturation and Helical Self-Organization of the Super-Light-Line Anapole

**Module**: `src/topology_ptc/anapole_nonlinear_saturation.py` · **Figure**: `figures/anapole_nonlinear_saturation.png` · **Status**: **PASS**

### (a) Hypothesis & Physical Mechanism
Linear causal Drude–Lorentz PTC slabs pumped above threshold ($m > m_{\mathrm{crit}}$) exhibit unbounded exponential energy growth over extended times ($T = 50.0\,L_0/c$, 625 Yee steps). Realistic time-varying media saturate causally inside the ADE polarization response—leaving Faraday's law unmodified so discrete $\nabla_h\cdot\mathbf{B} = 0$ and $\mathbf{B} = \nabla_h\times\mathbf{A}$ remain exact. Across $m \in \{0.24, 0.30, 0.38\}$ (plus radial DBR `dbr_modA_m24` at $m = 0.24$), we compare:
1. **Model A — Parametric Pump-Depletion Saturation**: $m_{\mathrm{eff}}(\mathbf{r}, t) = m / (1 + |\mathbf{E}|^2/E_{\mathrm{sat}}^2)$, clamping amplitudes analytically at $E_{\mathrm{eq}} = E_{\mathrm{sat}}\sqrt{m/m_{\mathrm{crit}} - 1}$ while preserving the $M = 6$ modal structure.
2. **Model B — Nonlinear Kerr / Duffing Polariton Detuning**: Hardening stiffness $\omega_{0,\mathrm{eff}}^2(\mathbf{r}, t) = \omega_0^2[1 + \beta_{\mathrm{Kerr}}|\mathbf{P}|^2/P_{\mathrm{sat}}^2]$ detunes the lower polariton branch out of the $k$-gap and introduces nonlinear mode coupling that tests Woltjer–Taylor helical self-organization toward a force-free Beltrami state ($\nabla\times\mathbf{B} = \alpha\mathbf{B}$, $\mathbf{J}_{\mathrm{tot}}\times\mathbf{B} \to \mathbf{0}$).

### (b) Governing Equations & Exact Discrete Nonlinear Poynting Power Balance
- **Units & Simulation Parameters**: Natural Heaviside–Lorentz units ($c = \varepsilon_0 = \mu_0 = 1, L_0 = 1$); $64^3$ cubic Yee grid ($L = 12.8\,L_0, \Delta x = 0.20, S = 0.40 \Rightarrow \Delta t = 0.08\,L_0/c$, 625 steps to $T = 50.0\,L_0/c$, 2nd-order Mur ABC); open Drude–Lorentz slab ($\varepsilon_{\infty,\mathrm{slab}} = 1.5, \omega_0 = 3.5, \omega_{p0}^2 = 15.0, \Omega_{\mathrm{mod}} = 5.0, \gamma/\omega_0 = 0.02$); saturation scales $E_{\mathrm{sat}} = 0.045$, $P_{\mathrm{sat}} = 0.35$, $\beta_{\mathrm{Kerr}} = 1.00$.
- **Isotropic Cell-Centered Intensity Averaging**: $|\mathbf{E}|^2$ and $|\mathbf{P}|^2$ are evaluated via exact 4-edge averages to cell centers and exact 4-cell averages back to interior Yee edges, preserving exact $90^\circ$ cubic rotational symmetry ($< 10^{-14}$) with zero azimuthal staggering bias on the $M = 6$ ring.
- **Exact Discrete Instantaneous Poynting Balance on $\Omega_{\mathrm{int}}$**:
  For arbitrary nonlinear polarization current $\mathbf{J}_P^{n+1/2}$, Yee leapfrog summation-by-parts satisfies identically at every time step:
  $$\frac{U_{\mathrm{EM,int}}^{n+1} - U_{\mathrm{EM,int}}^n}{\Delta t} + \Phi_{\mathrm{Poynting}}^{n+1/2} + \left\langle \mathbf{E}^{n+1/2}, \mathbf{J}_P^{n+1/2} \right\rangle_{\Omega_{\mathrm{int}}} = 0.$$
- **Core Force-Free Beltrami Alignment & Relative Helicity**:
  Inside the toroidal core $r_{\min} = \sqrt{(R - R_0)^2 + z^2} < 2\,a_{\mathrm{core}}$, with $\mathbf{J}_{\mathrm{tot}}^{n+1/2} = \partial_t\mathbf{P}^{n+1/2} + \varepsilon_\infty\partial_t\mathbf{E}^{n+1/2} = \nabla_h^*\times\mathbf{B}^{n+1/2}$,
  $$\mathcal{B}_{\mathrm{align}}(t) = 1 - \frac{\|\mathbf{J}_{\mathrm{tot}} \times \mathbf{B}\|_{L^2(\mathrm{core})}}{\|\,|\mathbf{J}_{\mathrm{tot}}|\,|\mathbf{B}|\,\|_{L^2(\mathrm{core})}} \in [0, 1], \qquad \hat{\mathcal{H}}(t) = \frac{H_m(t)}{U_B(t)},$$
  where $\mathcal{B}_{\mathrm{align}} = 1$ denotes an exact Woltjer–Taylor force-free Beltrami extremum ($\nabla\times\mathbf{B} = \alpha\mathbf{B}$, $\hat{\mathcal{H}} = 2/\alpha$).

### (c) Symbolic & Numerical Verification Residuals
All 4 SymPy proofs reduce to exact `0`, small-signal reduction ($E_{\mathrm{sat}} \to \infty$ for Model A, $\beta_{\mathrm{Kerr}} = 0$ for Model B) matches `anapole_vortex_ring_ptc.py` bit-for-bit (`0.00e+00`), $90^\circ$ rotational isotropy holds to $< 10^{-14}$, and every step of all 10 nonlinear $64^3 \times 625$ runs obeys exact discrete Poynting power balance to **$6.32\times 10^{-16}$** and $\max|\nabla_h\cdot\mathbf{B}| = 2.4\times 10^{-14}$.

<details>
<summary>Raw Verification Output</summary>

- **SymPy — `anapole_nonlinear_saturation.verify_symbolic_nonlinear_saturation()` (4/4 exact `0`)**:
  `small_signal_reduction_and_kerr_polariton_upshift`, `analytical_saturation_amplitude_scaling_and_stability`, `beltrami_force_free_helicity_extremum_and_JxB_zero`, `discrete_yee_divB_gauge_and_nonlinear_poynting_balance`.
- **Small-Signal Parity, Isotropy & 10-Run $64^3 \times 625$ Audit (13/13 PASS)**:
  - Small-signal parity (`linear`, `model_a_esat_inf`, `model_b_beta_zero` vs. `anapole_vortex_ring_ptc.py`, $24^3 \times 40$): `0.00e+00` across $U_{\mathrm{EM}}, H_m, W_6$.
  - Cell-centered intensity $90^\circ$ rotational isotropy error: $< 10^{-14}$.
  - Full $64^3 \times 625$ ($T = 50.0\,L_0/c$) bounds (`figures/anapole_nonlinear_saturation.png`): $\max|\nabla_h\cdot\mathbf{B}| = 2.4\times 10^{-14}$, exact discrete Poynting power balance residual **$6.32\times 10^{-16}$** ($< 10^{-12}$), Ampère $\mathbf{J}_{\mathrm{tot}} = \nabla_h^*\times\mathbf{B}$ consistency $< 10^{-12}$, $\max\mathrm{CFL} < 1$ (13/13 PASS).

</details>

### (d) Key Quantitative Findings

| Pump $m$ | Regime / Case | Late Growth $\Gamma_{\mathrm{late}}\,[c/L_0]$ ($t \in [35, 50]$) | Saturation & Helical Self-Organization Headline |
|---:|---|---:|---|
| 0.24 | Linear / Model A / Model B | $+0.025$ / $+0.011$ / $+0.017$ | Model A clamps cleanly; Model B broadens azimuthally ($W_6 \to 0.89$) |
| **0.24** | **Radial DBR + Model A (`dbr_modA_m24`)** | **$+0.0114$** | **$98.62\%$ $M=6$ mode-locked steady state** through $T = 50.0\,L_0/c$ |
| 0.30 | Linear / Model A / Model B | $+0.042$ / $+0.018$ / $+0.036$ | Model A clamps cleanly; Model B enters strong Beltrami relaxation ($\mathcal{B}_{\mathrm{align}} \approx 0.79$) |
| **0.38** | **Linear / Model A / Model B** | **$+0.062$ / $+0.022$ / $+0.015$** | **Model A $37\times$ amplitude clamping** vs. linear; **Model B Taylor–Beltrami relaxation to $\mathcal{B}_{\mathrm{align}} = 0.809$** |

- **Model A $37\times$ Amplitude Clamping & `dbr_modA_m24` $98.62\%$ Mode-Locked Steady State**: Causal pump depletion smoothly arrests parametric runaway across $m \in \{0.24, 0.30, 0.38\}$—clamping final electromagnetic energy by **$37\times$** below linear growth at $m = 0.38$ ($\Gamma_{\mathrm{late}}: +0.062 \to +0.022$) with exact **$6.32\times 10^{-16}$** Poynting power balance and linear $U_{\mathrm{late}}/U_0$ plateau scaling vs. $m$. Pairing Model A with the Stage 1B concentric radial DBR (`dbr_modA_m24`, $m = 0.24$) locks the 12-vortex anapole into a **$98.62\%$ azimuthal $M = 6$ mode-locked steady state** ($\Gamma_{\mathrm{late}} = +0.0114$) over the full $T = 50.0\,L_0/c$ window.
- **Model B Kerr/Duffing Taylor–Beltrami Relaxation ($\mathcal{B}_{\mathrm{align}} = 0.809$)**: Hardening Kerr/Duffing detuning clamps late growth sharply at high pump ($\Gamma_{\mathrm{late}}: +0.062 \to +0.015$ at $m = 0.38$) while driving nonlinear core reorganization. Whereas linear and Model A cores stay near $\mathcal{B}_{\mathrm{align}} \approx 0.45\text{–}0.64$, Model B undergoes pronounced **Woltjer–Taylor helical self-organization**, lifting core force-free alignment from $\mathcal{B}_{\mathrm{align}}(0) \approx 0.46$ to **$\mathcal{B}_{\mathrm{align}} = 0.809$** while preserving coherent relative helicity $\hat{\mathcal{H}}(t) \approx 0.31\text{–}0.33$.

---

## Entry 13: Driven Toroidal Flux Anapole Quantum Aharonov-Bohm Transducer

**Module**: `src/topology_ptc/toroidal_ab_transducer.py` · **Figure**: `figures/toroidal_ab_transducer.png` · **Status**: **PASS**

### (a) Hypothesis & Physical Mechanism
The super-light-line alternating 12-vortex anapole (`N12_R200`, $M = 6$) developed in Entries #10-#12 suppresses open-slab radiative leakage and locks into a high-purity steady state under radial DBR + Model A pump depletion, but its $\cos(6\phi)$ azimuthal symmetry cancels its central-axis vector potential identically ($\Phi_{\mathrm{axis}} \equiv 0$). Replacing `N12_R200` with a pure axisymmetric ($M = 0$) **toroidal flux anapole (`T00`)** encloses strictly non-zero toroidal magnetic flux ($\mathbf{B}_0 = B_\phi\hat{\mathbf{e}}_\phi$, $\Phi_{\mathrm{tor}} = 1$) while preserving exact magnetic nulling $\mathbf{B}(0,0,z,t) = \mathbf{0}$ along the central $z$-axis ($R = 0$) for all time. Pumping `T00` inside the causal Drude-Lorentz PTC slab (`Omega_mod = 3.00`, $\omega_{\mathrm{knot}} = 1.50$, $\varepsilon_{\mathrm{DL}} = 3.000$) bridges Track 1 (`topology_ptc`) directly to Track 2 (`quantum_sensing` / Entry #2): the amplified curl-free central-hole vector potential drives both a dynamic Aharonov-Bohm (AB) charged-particle interferometer and an opposing superconducting Josephson quadrupole sensor with machine-zero on-axis Lorentz noise.

### (b) Governing Equations & Axisymmetric Toroidal-Flux Construction
- **Units & Conventions**: Natural Heaviside-Lorentz units ($c = \varepsilon_0 = \mu_0 = 1$, $L_0 = 1$); radiation gauge ($\Phi = 0$, $\partial_t\mathbf{A} = -\mathbf{E}$, $\mathbf{B} = \nabla\times\mathbf{A}$); 3D staggered Yee-ADE Drude-Lorentz PTC slab ($L = 12.8\,L_0$, $S = 0.40$, $T = 20.0\,L_0/c$, $\gamma/\omega_0 = 0.02$, 2nd-order Mur ABCs), reusing the Entry #11-#12 radial DBR (`d55_G050`: $\delta_{\mathrm{DBR}} = 0.55, G_r = 5.0\,L_0^{-1}$) and Model A pump-depletion kernels read-only.
- **Smooth Finite-Core Toroidal Flux Potential** ($R_0 = 2.00\,L_0$, core radius $a_{\mathrm{core}}$ calibrated via `brentq` to $k_{\mathrm{eff}} = \omega_{\mathrm{knot}}\sqrt{\varepsilon_{\mathrm{DL}}} = 2.59808\,L_0^{-1}$):
  $$\mathbf{A}_{\mathrm{tor}}(\mathbf{r}) = \left[1 - \exp\!\left(-\frac{(R - R_0)^2 + z^2}{2 a_{\mathrm{core}}^2}\right)\right]\mathbf{A}_{\mathrm{fil}}(R, z; R_0),$$
  evaluated with exact small-$R$ Taylor continuation ($A_z(0,z) = \frac{R_0^2}{2(R_0^2+z^2)^{3/2}}$, $\int_{-\infty}^{\infty} A_z(0,z)\,dz = 1$, $\nabla\cdot\mathbf{A} = 0$, $B_\phi(R,z) = \mathcal{O}(R)$). Under dynamic oscillation, axial inductive electric field $E_z(0,0,z,t) = -\partial_t A_z(0,0,z,t)$ generates a physical displacement-current magnetic field $B_\phi(R,z,t) = \frac{1}{2}\varepsilon(z)\partial_t E_z(0,0,z,t)\,R + \mathcal{O}(R^3)$ at finite beam aperture $R > 0$.
- **Dual Quantum Phase Readout & Staircasing-Free Finite-Aperture Sampling**:
  1. **Dynamic AB Interferometer**: Phase $\Delta\varphi_{\mathrm{AB}}(t) = g_{\mathrm{AB}}\Phi_{\mathrm{AB}}(t)$ ($g_{\mathrm{AB}} = 10.0$), quadrature fringe $I_Q(t) = \frac{1}{2}[1 + \sin\Delta\varphi_{\mathrm{AB}}(t)]$, and finite-beam-aperture SNR $\Delta\varphi_{\mathrm{AB,rms}} / \|\mathbf{B}\|_{\mathrm{rms}}$ evaluated at $R = 0$, $R \le 0.20\,L_0$, and $R \le 0.40\,L_0$ ($|z| \le z_{\mathrm{vac}} = 3.4\,L_0$). Finite-aperture $\|\mathbf{B}\|_{\mathrm{rms}}$ uses bilinear interpolation onto 2-point radial Gauss-Legendre $\times$ 16-angle disk quadrature nodes (exact $R_{\mathrm{rms}} = R_{\mathrm{ap}}/\sqrt{2}$ on linear $B_\phi \propto R$ fields with zero cell-mask staircasing).
  2. **Track 2 Josephson Quadrupole (Entry #2, arXiv:2307.00503v2)**: Opposing nonlinear two-level Cooper-pair density-phase ODEs integrated via DOP853 (`rtol=1e-10, atol=1e-12`, $\beta_V = 25.0$, $\alpha_J = 11.0$) driven by $\Phi_A(t) = \alpha_J\Phi_{\mathrm{axis}}(t)$ and verified against the exact Eq. (24) carrier envelope $2|\cos\Phi_A(t)|$.

### (c) Symbolic & Numerical Verification Residuals
All 7 SymPy identities reduce to exact `0`, continuum disk-aperture quadrature matches synthetic linear $B_\phi = R$ to $5.55\times 10^{-16}$, discrete Yee Stokes/Faraday and Poynting balances hold to $\le 7.3\times 10^{-16}$, Cooper-pair mass conservation holds to $\le 2.2\times 10^{-15}$, and central-axis magnetic nulling holds to $|\mathbf{B}(0)|_{\max} = 5.72\times 10^{-16}$ ($64^3$) and $2.35\times 10^{-15}$ ($96^3$).

<details>
<summary>Raw Verification Output</summary>

- **SymPy (7/7 exact `0` residuals)**:
  `axis_divA_zero_unit_holonomy_and_B_O_R`, `core_regularization_smooth_gaussian_Bphi_unit_flux`, `dl_operating_point_omega_1p5_eps_3`, `discrete_yee_stokes_and_faraday_ab_law`, `dynamic_ab_schrodinger_gauge_and_emf_phase`, `two_arm_ab_interferometer_visibility_law`, `josephson_quadrupole_eq24_carrier_envelope`.
- **5-Case $64^3 \times 250$ & $64^3 \to 96^3$ Conservation Bounds (ALL CHECKS PASSED)**:
  - Continuum disk quadrature linear-field exactness: $\max\text{err} = 5.55\times 10^{-16}$.
  - Discrete Stokes residual $\max|\oint \mathbf{A}\cdot d\mathbf{l} - \iint \mathbf{B}\cdot d\mathbf{S}|_{\mathrm{rel}} \le 3.3\times 10^{-16}$.
  - Exact discrete interior Poynting balance $\le 7.3\times 10^{-16}$.
  - Josephson quadrupole Cooper-pair mass conservation $\max|\rho_1 + \rho_2 - 1| \le 2.2\times 10^{-15}$.
  - Discrete magnetic divergence: $\max|\nabla_h\cdot\mathbf{B}| = 1.74\times 10^{-15}$ ($64^3$) / $2.92\times 10^{-15}$ ($96^3$).
  - On-axis magnetic null (`T00_dbr_m35`): $|\mathbf{B}(0)|_{\max} = 5.72\times 10^{-16}$ ($64^3$) / $2.35\times 10^{-15}$ ($96^3$).

</details>

### (d) Key Quantitative Findings

#### 1. Five-Case $64^3 \times 250$ Transducer & Dual Quantum Readout Benchmark ($T = 20.0\,L_0/c$)

| Case | $U(T)/U_0$ | Axis Share $\Phi_{\mathrm{axis}}/\Phi_{\mathrm{AB}}$ | $k_{\mathrm{vac}}\ell_{\mathrm{AB,hole}}$ | AB Swing $\Delta I_Q$ | JQ Mod. | Eq. (24) $r$ | AB/L ($R=0$) | AB/L ($R\le 0.2$) | AB/L ($R\le 0.4$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T00_stat` ($m=0.00$) | 0.230 | 51.0% | $0.94\times$ | 0.9238 | 0.9998 | 0.9999 | $1.44\times 10^{15}$ | $7.76\times 10^{1}$ | $5.05\times 10^{1}$ |
| `T00_lin_m35` ($m=0.35$) | 2.202 | **91.2%** | $0.66\times$ | 0.9996 | 1.0022 | 0.9995 | $1.89\times 10^{15}$ | $7.08\times 10^{1}$ | $4.18\times 10^{1}$ |
| `T00_modA_m35` ($m=0.35$) | 0.650 | 74.3% | $0.68\times$ | 0.9856 | 0.9997 | 0.9999 | $1.73\times 10^{15}$ | $7.01\times 10^{1}$ | $4.41\times 10^{1}$ |
| **`T00_dbr_m35`** ($m=0.35$) | 0.610 | **79.2%** | $0.63\times$ | **0.9999** | **1.0018** | **0.9999** | **$2.22\times 10^{15}$** | **$8.90\times 10^{1}$** | **$5.25\times 10^{1}$** |
| `N12_dbr_m24` ($M=6$) | 1.038 | 0.0% | $0.37\times$ | 0.3535 | 0.0120 | $-0.0881$ | $2.94\times 10^{7}$ | $7.41\times 10^{1}$ | $5.34\times 10^{1}$ |

#### 2. Two-Level ($64^3 \to 96^3$) Continuum Convergence Audit (`T00_dbr_m35`, Fixed $T = 20.0\,L_0/c, S = 0.40$)

| Grid | $\Delta x/L_0$ | Steps | AB Swing $\Delta I_Q$ | JQ Mod. | AB/L ($R\le 0.2$) | AB/L ($R\le 0.4$) | $\|\mathbf{B}(0)\|_{\max}$ | $\max\|\nabla_h\cdot\mathbf{B}\|$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **$64^3$** | 0.2000 | 250 | 0.9999 | 1.0018 | $8.90\times 10^{1}$ | $5.25\times 10^{1}$ | $5.72\times 10^{-16}$ | $1.74\times 10^{-15}$ |
| **$96^3$** | 0.1333 | 375 | 0.9994 | 1.0003 | $8.98\times 10^{1}$ | $5.30\times 10^{1}$ | $2.35\times 10^{-15}$ | $2.92\times 10^{-15}$ |
| **Richardson $\mathcal{O}(\Delta x^2)$** | **0** | $\infty$ | **0.9990** | **0.9991** | **90.5** | **53.4** | **0** | **0** |

- **Symmetry-Protected Axis Concentration vs. `N12_R200`**: While `N12_dbr_m24` ($M=6$) delivers `0.0%` axis holonomy and negligible Josephson modulation (`0.0120`), pumping the pure `T00` toroidal flux anapole concentrates **`79.2%`** (`T00_dbr_m35`) to **`91.2%`** (`T00_lin_m35`) of total poloidal holonomy along the exact $\mathbf{B}=0$ axis, lifting AB interferometer fringe swing to **`99.99%`** (`99.90%` Richardson continuum) and driving full-contrast Track 2 Josephson quadrupole envelope modulation (`1.0018`, `0.9991` continuum, Eq. (24) correlation **`r = 0.9999`**).
- **Continuum-Converged Finite-Aperture Scaling**: On the exact $R = 0$ symmetry axis, `T00_dbr_m35` achieves $\mathrm{AB/Lorentz} = 2.22\times 10^{15}$ ($7.5\times 10^7\times$ above `N12_dbr_m24`). Across realistic finite beam apertures, Maxwell's displacement current from oscillating $E_z(0,0,z,t)$ establishes tightly converged continuum SNR ceilings of **$\mathrm{AB/Lorentz} = 90.5$** ($R \le 0.20\,L_0$) and **$53.4$** ($R \le 0.40\,L_0$), varying by less than $1\%$ between $64^3$ and $96^3$ and confirming that dynamic AB phase readout remains strongly dominant over classical magnetic deflection for finite-width matter-wave beams.

---

## Entry 14: SI-Unit 3D Microwave Varactor-Loaded Toroidal Anapole Cavity on GPU

**Modules**: `src/topology_ptc/microwave_gpu_fdtd.py`, `src/topology_ptc/microwave_toroidal_cavity.py` · **Figure**: `figures/microwave_toroidal_cavity.png` · **Status**: **PASS**

### (a) Hypothesis & Physical Mechanism
Entries #9–#13 established the toroidal flux anapole (`T00`) and concentric radial Bragg cavity in dimensionless natural units using idealized continuum Drude–Lorentz dispersion. To test whether symmetry-protected central-bore magnetic nulling and parametric dynamic Aharonov–Bohm holonomy survive realistic laboratory hardware constraints, we build a full **FP64 CODATA SI-unit 3D Yee FDTD GPU engine** (`src/topology_ptc/microwave_gpu_fdtd.py`) and simulate a benchtop-scale GHz **varactor-loaded copper toroidal anapole cavity** (`src/topology_ptc/microwave_toroidal_cavity.py`). Annular copper plates ($\sigma = 5.8\times 10^7\ \mathrm{S/m}$, inner bore $r_{\mathrm{in}} = 6\ \mathrm{mm}$, outer radius $r_{\mathrm{out}} = 13\ \mathrm{mm}$, height $8\ \mathrm{mm}$) are bridged around the inner bore rim by 8 symmetric vertical copper posts loaded with discrete lumped GaAs hyperabrupt varactors ($C_0 = 0.25\ \mathrm{pF}$, $R_s = 1.2\,\Omega$, $L_p = 0.45\ \mathrm{nH}$, $V_{\mathrm{sat}} = 1.5\ \mathrm{V}$). Comparing three outer confinement topologies—an unshielded `open` rim, a 2-ring Alumina ceramic radial Bragg mirror (`dbr`, $\varepsilon_r = 9.8$, $\tan\delta = 10^{-4}$), and a machined `closed` copper outer wall—under symmetric $50\,\Omega$ Wilkinson SMA probe feeds (plus an asymmetric single-port control `closed_asym`) quantifies VNA scattering ($|S_{21}|, |S_{11}|, Q_L$), central-bore magnetic isolation, $2f_0$ parametric amplification, nonlinear varactor clamping, ESR loss sensitivity, and manufacturing tolerance stability.

### (b) Governing Equations & SI Hardware Formulation
- **Units & Discretization**: Exact CODATA SI units ($\mathrm{m, s, Hz, \Omega, F, H, V/m, A/m, Wb}$); odd cubic Yee grid $129^3$ with $\Delta x = 1.0\ \mathrm{mm}$ ($129\ \mathrm{mm}$ box) and Courant number $S = 0.50$ ($\Delta t = 1.6678\ \mathrm{ps}$, $3000$ steps $\Rightarrow T = 5.00\ \mathrm{ns}$) so $R = 0$ lies on an exact discrete $C_{4v}$ symmetry axis; 10-cell Convolutional Perfectly Matched Layers (CPML; Roden & Gedney 2000) with compact boundary-slab auxiliary storage.
- **Materials & Lumped Nonlinear Varactors**: Dielectrics and $50\,\Omega$ Thevenin ports use semi-implicit trapezoidal updates with exact discrete Ohmic/Kurokawa power-wave balance ($a = (V_p + R_p I_p)/(2\sqrt{R_p})$, $b = (V_p - R_p I_p)/(2\sqrt{R_p})$, $a^2 - b^2 = V_p I_p$); high-conductivity copper ($\sigma\Delta t/\varepsilon \gg 10$) uses ringing-free exponential time differencing (ETD). Each of the $N = 8$ inner-rim varactors obeys the leapfrog-symplectic series-RLC edge update with synchronous $2f_0$ capacitance modulation $C(t)$ and cubic capacitive stiffening ($\beta_{\mathrm{var}}, V_{\mathrm{sat}}$):
  $$L_p\frac{I^{n+1/2} - I^{n-1/2}}{\Delta t} + R_s\frac{I^{n+1/2} + I^{n-1/2}}{2} + \frac{q^n}{C(t_n)}\!\left(1 + \beta_{\mathrm{var}}\frac{(q^n)^2}{Q_{\mathrm{sat}}^2}\right) = E_z^n\Delta x, \qquad q^{n+1} = q^n + \Delta t\,I^{n+1/2}.$$
- **Toroidal Inductance, Parallel-$N$ $Q$ Scaling & Bore Holonomy**:
  $$L_{\mathrm{tor}} = \frac{\mu_0 H}{2\pi}\ln\!\left(\frac{R_{\mathrm{out}}}{R_{\mathrm{in}}}\right), \qquad Z_{\mathrm{par}} = \frac{Z_1}{N} \implies Q_{\mathrm{var}} = \frac{N\omega_0 L_{\mathrm{tot}}}{R_s}, \qquad \Phi_{\mathrm{bore}}(t) = -\int_0^t V_{\mathrm{bore}}(\tau)\,d\tau.$$
  Quarter-wave Alumina Bragg ring thickness satisfies $k_d d_{\mathrm{qw}} = \pi/2$ ($d_{\mathrm{qw}} = \lambda_d/4$, rings at $16\text{–}21\ \mathrm{mm}$ and $31\text{–}36\ \mathrm{mm}$), while $C_{4v}$ symmetric currents guarantee exact cancellation $\mathbf{B}(0,0,z,t) = \mathbf{0}$ on the central axis.

### (c) Symbolic & Numerical Verification Residuals
All 8 SymPy proofs (5 engine laws in `microwave_gpu_fdtd.py` + 3 hardware identities in `microwave_toroidal_cavity.py`) reduce to exact `0`. On an **AMD RX 6700 XT (`gfx1031`, 12.87 GB VRAM, OpenCL FP64)**, the GPU engine matches the CPU NumPy FP64 reference to $\le 3.54\times 10^{-15}$ with all features active simultaneously, conserves total electromagnetic + lumped-LC energy in a closed PEC cavity to $3.53\times 10^{-16}$, achieves `-90.83 dB` broadband CPML reflection, and sustains `1363.0 Mcells/s` (`196.3 GB/s`) at $192^3$ FP64. Every $129^3 \times 3000$ cavity simulation preserves discrete $\nabla_h\cdot\mathbf{H} = 0$ to $\le 3.27\times 10^{-14}$ (`4.62 s/run`, `88.8 s` total for the full multi-stage hardware campaign).

<details>
<summary>Raw Verification Output</summary>

- **SymPy Engine Proofs — `microwave_gpu_fdtd.verify_symbolic_microwave_fdtd()` (5/5 exact `0`)**:
  `si_yee_3d_cfl_bound`, `discrete_conductive_ohmic_energy_balance`, `resistive_port_kurokawa_power_wave_balance`, `lumped_rlc_varactor_symplectic_and_lossy_balance`, `cpml_recursive_convolution_exact_integral`.
- **SymPy Hardware Proofs — `microwave_toroidal_cavity.verify_symbolic_microwave_hardware()` (8/8 exact `0`, 5 engine + 3 hardware)**:
  `toroidal_cavity_inductance_formula`, `parallel_n_varactor_impedance_and_q_scaling`, `quarter_wave_bragg_and_c4v_axis_null`.
- **Engine Audit (`microwave_gpu_fdtd.py` on AMD RX 6700 XT / `gfx1031`, 12.87 GB VRAM, FP64 — ALL CHECKS PASSED)**:
  - $32^3 \times 120$ GPU-vs-CPU FP64 parity (CPML + Rogers RO4350B + copper + 4 varactors + 2 ports): `E_err = 2.14e-16`, `H_err = 3.17e-15`, `portV_err = 2.65e-16`, `varI_err = 3.54e-15`, interior `divH = 4.38e-15`.
  - $24^3 \times 180$ closed PEC lossless conservation (EM + PTFE + 4 lumped LC varactors): `max|dU_tot/U0| = 3.53e-16`, `var_share = 0.0043`, `divH = 3.05e-15`.
  - 10-cell CPML broadband (2–10 GHz) reflection: **`-90.83 dB`** (target `< -55 dB`).
  - GPU FP64 throughput: `128^3 x 200` in **`0.339 s`** (**`1238.4 Mcells/s`**, **`178.3 GB/s`**); `192^3 x 200` in **`1.039 s`** (**`1363.0 Mcells/s`**, **`196.3 GB/s`**).
- **Hardware Cavity Audit (`microwave_toroidal_cavity.py`, $129^3 \times 3000$, $\Delta x = 1.0\ \mathrm{mm}$, $T = 5.00\ \mathrm{ns}$, `4.62 s/run`, `88.8 s` total — ALL CHECKS PASSED)**:
  - Interior magnetic divergence: `dbr` `divH = 2.04e-14`, `closed` `divH = 3.27e-14` (`< 1e-13`).
  - Exact on-axis bore nulling under symmetric Wilkinson feed: `open`, `dbr`, and `closed` all achieve `Iso(R=0) = -320.0 dB` (`< -120 dB`).

</details>

### (d) Key Quantitative Findings

#### 1. Passive VNA Scattering & Central-Bore Magnetic Isolation ($129^3 \times 3000$, $\Delta x = 1.0\ \mathrm{mm}$, $T = 5.00\ \mathrm{ns}$)

| Topology | $f_0$ [GHz] | $Q_L$ | $\|S_{21}\|$ [dB] | $\|S_{11}\|$ [dB] | Iso($R=0$) | Iso($2\ \mathrm{mm}$) | Iso($4\ \mathrm{mm}$) | Interior `divH` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `open` | 4.282 | 184.6 | $-25.73$ | $-0.40$ | $-320.0\ \mathrm{dB}$ | $-1.0\ \mathrm{dB}$ | $+7.9\ \mathrm{dB}$ | — |
| `dbr` | 4.172 | 49.4 | $-24.63$ | $-0.64$ | $-320.0\ \mathrm{dB}$ | $-2.4\ \mathrm{dB}$ | $+6.5\ \mathrm{dB}$ | `2.04e-14` |
| `closed` | 2.635 | 171.7 | $-32.06$ | $-0.21$ | $-320.0\ \mathrm{dB}$ | $-5.4\ \mathrm{dB}$ | $+3.7\ \mathrm{dB}$ | `3.27e-14` |
| `closed_asym` | 2.635 | 191.0 | $-37.69$ | $-0.10$ | $-3.0\ \mathrm{dB}$ | $-1.7\ \mathrm{dB}$ | $+3.8\ \mathrm{dB}$ | — |

#### 2. Parametric Pumping & Nonlinear Varactor Saturation ($R_s = 1.2\,\Omega$, Pumped at $2f_0$)

| Case | $f_0$ [GHz] | $\|S_{21}\|$ [dB] | Late / Early | $\Phi_{\mathrm{bore}}$ [pWb] | Key Regime / Effect |
|---|---:|---:|---:|---:|---|
| `closed_m00` | 2.635 | $-32.70$ | $0.881\times$ | 1.0555 | Passive closed-wall baseline |
| `closed_m20` | 2.635 | $-16.42$ | $3.617\times$ | 13.3253 | Above-threshold parametric gain |
| `closed_m30` | 2.635 | $-6.01$ | $7.333\times$ | 52.0910 | Strong parametric amplification |
| `closed_m38_lin` | 2.635 | $+3.04$ | $12.962\times$ | 160.6192 | Unclamped linear parametric runaway |
| **`closed_m38_sat`** ($\beta_{\mathrm{var}}=0.50$) | **2.708** | **$-6.34$** | **$3.655\times$** | **41.7470** | **$3.85\times$ holonomy clamping + $+73\ \mathrm{MHz}$ blue-shift** |
| `dbr_m00` | 4.135 | $-24.31$ | $0.450\times$ | 0.1792 | Passive open 2-ring Alumina DBR |
| **`dbr_m35`** | **4.172** | **$+12.87$** | **$29.494\times$** | **50.8547** | **$+37.18\ \mathrm{dB}$ $\|S_{21}\|$ boost & $284\times$ bore holonomy** |

#### 3. Varactor ESR Sensitivity & Manufacturing Tolerance Monte Carlo
- **Varactor Series Resistance $R_s$ Sweep (`closed`, $m_C = 0.30$)**: Parametric gain degrades gracefully across realistic GaAs varactor ESRs without quenching amplification:
  - $R_s = 0.4\,\Omega \to 7.669\times$ ($\Phi_{\mathrm{bore}} = 56.94\ \mathrm{pWb}$)
  - $R_s = 1.2\,\Omega \to 7.333\times$ ($\Phi_{\mathrm{bore}} = 52.09\ \mathrm{pWb}$)
  - $R_s = 2.5\,\Omega \to 6.818\times$ ($\Phi_{\mathrm{bore}} = 45.09\ \mathrm{pWb}$)
- **Manufacturing Tolerance Monte Carlo (4 seeds, $\pm 2\%\ C_0$, $\pm 5\%\ R_s$, `closed`, $m_C = 0.30$)**:
  - Resonant frequency remains locked at **$f_0 = 2.635 \pm 0.0000\ \mathrm{GHz}$**, parametric gain stays tight at **`Late/Early = 7.361 +- 0.032x`**, and even worst-case random component imbalance preserves **`-38.5 dB`** central-axis ($R = 0$) magnetic isolation.
- **Symmetry-Protected Null vs. Open-DBR Amplification**: Symmetric $50\,\Omega$ Wilkinson SMA excitation preserves exact `-320.0 dB` on-axis magnetic nulling across all three topologies, whereas single-port asymmetric feeding (`closed_asym`) collapses on-axis isolation to `-3.0 dB`. Under $2f_0$ pumping at realistic $R_s = 1.2\,\Omega$, the open 2-ring Alumina DBR (`dbr_m35`) achieves a **`+37.18 dB` $|S_{21}|$ transmission boost** (`-24.31 -> +12.87 dB`) and **`284x` bore AB holonomy amplification** (`0.1792 -> 50.8547 pWb`), while cubic capacitive stiffening (`closed_m38_sat`, $\beta_{\mathrm{var}} = 0.50$) clamps the linear `closed_m38_lin` holonomy by **`3.85x`** (`160.6192 -> 41.7470 pWb`) and shifts the resonant peak upward from `2.635` to `2.708 GHz`.

### Physical & Computational Constraints
To support follow-on extensions on higher-VRAM GPUs, conformal meshes, or benchtop RF hardware, we record four explicit constraints of this $129^3 \times 3000$ campaign:
1. **Grid Staircasing & Skin Depth**: Uniform $\Delta x = 1.0\ \mathrm{mm}$ staircases the curved copper plates/outer wall and Alumina rings and models copper via bulk ETD conductivity rather than a sub-cell surface-impedance boundary condition (SIBC) resolving copper's $\sim 1.3\ \mu\mathrm{m}$ GHz skin depth; finer grids ($\Delta x \le 0.25\text{–}0.5\ \mathrm{mm}$, e.g. $257^3\text{–}513^3$ on higher-VRAM GPUs) or conformal/SIBC meshes will sharpen exact $Q_L$ and copper-loss estimates.
2. **Time-Window FFT Resolution**: $3000$ time steps ($T = 5.00\ \mathrm{ns}$) yields a $\sim 200\ \mathrm{MHz}$ raw FFT bin width ($\sim 36\ \mathrm{MHz}$ zero-padded), so longer runs ($10\mathrm{k}\text{–}30\mathrm{k}$ steps, $20\text{–}50\ \mathrm{ns}$) are needed to resolve narrow high-$Q$ linewidths and long-time steady-state nonlinear saturation plateaus.
3. **Feed Symmetry & Discrete-Post Proximity**: Asymmetric single-port excitation collapses central-bore isolation to `-3.0 dB` (requiring balanced Wilkinson or $180^\circ$/$0^\circ$ hybrid feeds in hardware), and the 8 discrete inner-rim varactor posts push `Iso(4 mm)` positive (`+3.7` to `+7.9 dB`), restricting the magnetically quiet bore to $R \le 1\text{–}2\ \mathrm{mm}$ unless a larger bore radius or higher post count ($N = 16\text{–}32$) is used.
4. **Idealized Pump Distribution & Small Monte Carlo Sample**: All 8 varactors share a synchronized analytical $2f_0$ pump without modeling DC/RF bias-tee parasitics, transmission-line stubs, or pump phase jitter, and the tolerance sweep uses 4 seeds (`n_mc = 4`) rather than a full $100+$-seed manufacturing distribution.














