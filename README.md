# Ab Initio Magnetism Pipeline: Quantum ESPRESSO & Wannier90 to Spin Monte Carlo

An end-to-end computational workflow for extracting anisotropic magnetic exchange tensors (\(J_{ij}^{\alpha\beta}\)) and Dzyaloshinskii–Moriya interaction (DMI) vectors (\(\mathbf{D}_{ij}\)) from relativistic DFT + Wannier90 tight-binding Hamiltonians, followed by CUDA-accelerated classical Monte Carlo simulations, finite-size scaling (Binder cumulant), and critical exponent analysis.

---

## 📂 Repository Structure

```text
├── main.py                  # Unified CLI pipeline orchestrator
├── main_config.py           # Default target compound directory selector
├── config.py                # Dynamic project loader and CLI lattice size (--L) override
├── wannier_io.py            # Parsers for soc.win, soc_centres.xyz, soc_hr.dat, and local spin splitting
├── exchange_gpu.py          # Full 3x3 exchange tensor J^{ab} & DMI via MFT (CuPy GPU)
├── exchange_cpu.py          # Full 3x3 exchange tensor J^{ab} & DMI via MFT (Multi-threaded BLAS/LAPACK)
├── exchange_mft_fast.py     # Fast analytical real-space local MFT limit (t^2 / Delta)
├── exchange_anderson.py     # Anderson superexchange (t^2 / U_eff) with optional ZSA denominator
├── mc_gpu.py                # CUDA Graph classical spin Monte Carlo (Metropolis + Over-relaxation)
├── mc_cpu.py                # Multi-threaded CPU classical spin Monte Carlo (Numba JIT)
├── plot_thermo.py           # 4-panel thermodynamic summary plot (M_stag, U4, Cv, Chi_stag, M_canting)
├── analyze_binder.py        # Neel/Curie temperature extraction from Binder cumulant U4 crossing
├── fit_alpha.py             # Specific heat critical exponent (alpha) power-law scaling fit
├── merge_pdos_origin.py     # Orbital-resolved PDOS aggregator (nspin=2 and SOC j-resolved) for Origin
└── LaCuSbO/                 # Example compound directory
    ├── config.py            # Compound-specific parameters (E_FERMI, MAG_MOMENTS, MC settings)
    ├── soc.win              # Wannier90 input file
    ├── soc_centres.xyz      # Wannier function centers
    ├── soc_hr.dat           # Real-space Wannier tight-binding Hamiltonian H(R)
    └── pdos/                # Quantum ESPRESSO projwfc.x output files (*.pdos_atm#*)
```

---

## ⚙️ Installation & Prerequisites

### 1. Ab Initio Codes (for generating Wannier inputs)
* **Quantum ESPRESSO** (`v7.x+`, compiled with Wannier90 interface)
* **Wannier90** (`v3.1+`)

### 2. Python Environment
Python **3.10+** is recommended. Create a virtual environment and install the required dependencies:

```bash
python3 -m venv venv
source venv/bin/activate

# Core scientific stack (CPU execution)
pip install numpy scipy matplotlib numba

# Optional: GPU acceleration (replace cupy-cuda12x with your installed CUDA version)
pip install cupy-cuda12x
```

---

## 📖 Theoretical Background

### 1. Spin Hamiltonian Convention
All exchange calculators and Monte Carlo engines use a unified classical spin Hamiltonian for normalized unit vectors $|\mathbf{S}_i| = 1$:

$$\mathcal{H} = -\sum_{\langle i, j \rangle} \mathbf{S}_i^{\mathsf{T}} \mathbf{J}_{ij} \mathbf{S}_j - K \sum_i (\mathbf{S}_i \cdot \hat{\mathbf{a}})^2$$

Decomposing the $3 \times 3$ exchange tensor $\mathbf{J}_{ij}$ into its isotropic trace and antisymmetric part yields:

$$\mathcal{H}_{\text{ex}} = -\sum_{\langle i, j \rangle} J_{ij}^{\text{iso}} (\mathbf{S}_i \cdot \mathbf{S}_j) + \sum_{\langle i, j \rangle} \mathbf{D}_{ij} \cdot (\mathbf{S}_i \times \mathbf{S}_j)$$

where:
* $J_{ij}^{\text{iso}} = \frac{1}{3}\operatorname{Tr}(\mathbf{J}_{ij})$ ($J_{ij}^{\text{iso}} > 0$: ferromagnetic; $J_{ij}^{\text{iso}} < 0$: antiferromagnetic),
* $D_{ij}^x = -\frac{1}{2}(J_{ij}^{yz} - J_{ij}^{zy})$, $\quad D_{ij}^y = -\frac{1}{2}(J_{ij}^{zx} - J_{ij}^{xz})$, $\quad D_{ij}^z = -\frac{1}{2}(J_{ij}^{xy} - J_{ij}^{yx})$,
* $K$ is the single-ion uniaxial anisotropy constant along easy axis $\hat{\mathbf{a}}$ (set $K = 0$ for $S = 1/2$ systems such as $\text{Cu}^{2+}$).

### 2. Magnetic Exchange Methods
* **Magnetic Force Theorem (`exchange_gpu.py` / `exchange_cpu.py`)**: Evaluates the full $3 \times 3$ tensor $J_{ij}^{\alpha\beta}$ via Liechtenstein's Green's function formalism integrated along a semicircular Gauss–Legendre contour in the upper complex energy plane:
  $$J_{ij}^{\alpha\beta} = \frac{1}{4\pi} \operatorname{Im} \int_{E_{\min}}^{E_F} \operatorname{Tr}\left[ \mathbf{G}_{ji}(z)\mathbf{V}_i^\alpha \mathbf{G}_{ij}(z)\mathbf{V}_j^\beta \right] dz, \qquad \mathbf{V}_i^\alpha = \Delta_i^{\text{loc}} \otimes \sigma^\alpha$$
* **Fast Local MFT Limit (`exchange_mft_fast.py`)**: Analytical real-space expansion ($\sim t^2 / \Delta$) in the rotated local spin quantization frame for rapid screening.
* **Anderson Superexchange (`exchange_anderson.py`)**: Perturbative $t^2 / U_{\text{eff}}$ evaluation supporting both Mott–Hubbard ($U_{\text{eff}}$) and Zaanen–Sawatzky–Allen charge-transfer ($U_{\text{eff}}\Delta / (U_{\text{eff}} + \Delta)$) denominators.

### 3. Monte Carlo & Criticality Analysis
* **Hybrid Sampling (`mc_gpu.py` / `mc_cpu.py`)**: Combines Marsaglia uniform spin-flip Metropolis updates with microcanonical over-relaxation sweeps over greedy graph-colored independent sublattices.
* **Binder Cumulant (`analyze_binder.py`)**: Locates the critical transition temperature ($T_N$ or $T_C$) free of finite-size shift via the scale-invariant crossing $U_4(L_1) = U_4(L_2)$, where:
  $$U_4 = 1 - \frac{\langle M_{\text{stag}}^4 \rangle}{3 \langle M_{\text{stag}}^2 \rangle^2}$$
* **Critical Specific Heat Exponent (`fit_alpha.py`)**: Fits $C_v(t) = A (t^{-\alpha} - 1)/\alpha + B$ with reduced temperature $t = |T - T_N|/T_N$ inside $0.025 < t < 0.25$ to classify universality (3D Ising: $\alpha = +0.110$, 3D XY: $\alpha = -0.015$, 3D Heisenberg: $\alpha = -0.115$).

---

## 🚀 Step-by-Step Workflow

### Step 1: Generate Relativistic Wannier Hamiltonian (DFT + Wannier90)
Inside your compound directory (e.g., `LaCuSbO/`):
1. Run a non-collinear spin-orbit coupled SCF calculation (`noncolin = .true.`, `lspinorb = .true.`) using `pw.x` and note the Fermi energy (`E_FERMI`) and atomic magnetic moments (`MAG_MOMENTS`).
2. Run a uniform full-BZ NSCF calculation (`nosym = .true.`, `noinv = .true.`).
3. Generate the Wannier90 real-space Hamiltonian and Wannier centers:
   ```bash
   wannier90.x -pp soc
   mpirun -np 8 pw2wannier90.x -in pw2wan.in > pw2wan.out
   wannier90.x soc
   ```
   Ensure `soc.win`, `soc_centres.xyz`, and `soc_hr.dat` are present in `LaCuSbO/`, and update `LaCuSbO/config.py` accordingly.

### Step 2: Run the Full Ab Initio Magnetism Pipeline
Execute the end-to-end workflow (MFT exchange tensor $\rightarrow$ GPU Monte Carlo $\rightarrow$ Thermodynamic plots $\rightarrow$ Binder cumulant crossing) for two supercell sizes ($L = 8$ and $L = 12$):

```bash
python3 main.py LaCuSbO --L 8 12
```
*(Add `--cpu` if running on a machine without an NVIDIA GPU).*

### Step 3: Modular Execution & Post-Processing Commands

* **Calculate exchange interactions only** (choose `mft`, `fast`, or `anderson`):
  ```bash
  python3 main.py LaCuSbO --only-ex --ex-method mft
  python3 main.py LaCuSbO --only-ex --ex-method anderson
  ```
* **Run Monte Carlo simulations only** (using existing `exchange_pairs.json`):
  ```bash
  python3 main.py LaCuSbO --only-mc --L 10 14
  ```
* **Regenerate 4-panel thermodynamic plots**:
  ```bash
  python3 main.py LaCuSbO --only-plot --L 12
  ```
* **Extract critical temperature $T_N$ from Binder cumulant crossing**:
  ```bash
  python3 main.py LaCuSbO --binder 8 12
  ```
* **Fit critical specific heat exponent $\alpha$** (optionally supplying $T_N$ from Binder analysis):
  ```bash
  python3 main.py LaCuSbO --alpha 42.35 --L 12
  ```
* **Aggregate orbital-resolved PDOS into an Origin-ready CSV (`pdos_origin.csv`)**:
  ```bash
  python3 main.py LaCuSbO --pdos
  ```

---

## 📊 Generated Outputs

All outputs are saved directly inside the target compound folder (`LaCuSbO/`):
* `exchange_pairs.json` & `exchange_parameters.csv`: Distance-sorted exchange couplings $J_{ij}^{\text{iso}}$, DMI vectors $\mathbf{D}_{ij}$, and full $3 \times 3$ tensors $J_{ij}^{\alpha\beta}$.
* `<elem>_mc_gpu_<method>_<mode>_L<L>.csv`: Temperature-dependent magnetization ($M_x, M_y, M_z$ in $\mu_B$/atom), susceptibilities ($\chi_\alpha, \chi_{\text{stag}}$), internal energy, specific heat $C_v$, staggered order parameter $M_{\text{stag}}$, and Binder cumulant $U_4$.
* `<elem>_mc_*_L<L>.png`: 4-panel publication-grade thermodynamic overview.
* `<elem>_binder_crossing.png` & `*_alpha_fit.png`: Finite-size scaling and critical exponent plots.
* `pdos_origin.csv`: Fermi-shifted, spin/SOC-resolved density of states formatted for OriginLab.
