#!/usr/bin/env python3
"""
config.py — Compound-specific configuration file placed inside the crystal project directory (e.g., LaCuSbO/).
The root loader automatically prepends the project directory path to all relative filenames below.
"""

# ==============================================================================
# 1. WANNIER90 / PDOS INPUT FILES AND MAGNETIC ELEMENT
# ==============================================================================
WIN_FILE        = "soc.win"             # Wannier90 input file (unit cell & atomic coordinates)
XYZ_FILE        = "soc_centres.xyz"     # Wannier function centers output from Wannier90
HR_FILE         = "soc_hr.dat"          # Real-space Wannier tight-binding Hamiltonian H(R)
PDOS_DIR        = "pdos"                # Subdirectory containing projwfc.x outputs (*.pdos_atm#*)

MAG_ELEMENT     = "Cu"                  # Chemical symbol of the magnetic ion ("Cu", "Ni", "Fe", "Mn", ...)
MAX_WF_DIST     = 1.2                   # Max cutoff radius for assigning Wannier functions to sites (Angstrom)

# ==============================================================================
# 2. ELECTRONIC STRUCTURE AND DFT MAGNETIC MOMENTS (SCF)
# ==============================================================================
E_FERMI         = 10.8096               # Fermi energy from the DFT SCF calculation (eV)

# DFT magnetic moment vectors [Mx, My, Mz] (in uB) strictly ordered as the
# MAG_ELEMENT atoms appear in the 'begin atoms_frac' / 'atoms_cart' block of soc.win:
MAG_MOMENTS = [
    [ 0.663122, -0.000837, -0.008819],
    [-0.651706,  0.000690, -0.008578],
    [-0.647803,  0.000523, -0.008274],
    [ 0.658128, -0.000576, -0.007950],
]

# ==============================================================================
# 3. EXCHANGE TENSOR CALCULATION PARAMETERS (MAGNETIC FORCE THEOREM / MFT)
# ==============================================================================
# Unified spin Hamiltonian convention across all modules (normalized spins |S_i| = 1):
#   H = - sum_{<i,j>} S_i^T * J_ij * S_j - K sum_i (S_i · a)^2
# where J_iso = Tr(J_ij) / 3:
#   J_iso > 0 -> Ferromagnetic (FM) coupling
#   J_iso < 0 -> Antiferromagnetic (AFM) coupling
#   -S_i^T * J_ij^{antisym} * S_j = + D_ij · (S_i × S_j) -> Dzyaloshinskii-Moriya vector (DMI)

R_CUT           = 8.0                   # Max neighbor search cutoff radius (Angstrom; typically 7.5 - 11.0)
NK_GRID         = (10, 10, 10)          # Brillouin zone k-point mesh for G(k, z) integration
N_CONTOUR       = 36                    # Number of Gauss-Legendre quadrature nodes on the complex contour
E_MIN_OFFSET    = 5.0                   # Energy offset below the band bottom for contour lower bound (eV)
J_PRINT_CUTOFF  = 0.01                  # Threshold for printing bonds to console and CSV table (meV)
J_JSON_CUTOFF   = 1e-5                  # Threshold for exporting weak long-range bonds to JSON for MC (meV)

PAIRS_JSON      = "exchange_pairs.json"         # Output JSON with bond list and 3x3 J^{ab} tensors
PAIRS_CSV       = "exchange_parameters.csv"     # Output CSV summary of exchange and DMI parameters

# ==============================================================================
# 3B. ANDERSON SUPEREXCHANGE PARAMETERS (FALLBACK METHOD: t^2 / U_eff)
# ==============================================================================
SPIN_S          = 0.5                   # Nominal ionic spin: 0.5 for Cu2+ (3d9), 1.0 for Ni2+ (3d8)
E_GAP           = 1.7                   # Band gap / charge-transfer energy Delta (eV)
U_EFF           = 7.0                   # Effective on-site Hubbard parameter U_eff from DFT+U (eV)
USE_ZSA_DENOM   = True                  # True: ZSA denominator U*Delta/(U+Delta) (charge-transfer regime, e.g. Cu)
                                        # False: use U_EFF only (Mott-Hubbard regime / d-only basis)

# ==============================================================================
# 4. MONTE CARLO SIMULATION PARAMETERS (GPU / CPU)
# ==============================================================================
MC_L            = 10                    # Supercell size L x L x L (overridden by --L flag in main.py)

# Recommended (MC_SCAN_MODE + MC_INIT_ORDER) combinations:
#   "cooling" + "random"    -> Unbiased cooling from paramagnetic phase (set T_MAX > 2 * T_N)
#   "heating" + "from_json" -> Heating from DFT magnetic ground state (check thermal hysteresis)
MC_SCAN_MODE    = "heating"             # Temperature scan direction: "cooling" or "heating"
MC_INIT_ORDER   = "from_json"           # Initial spin state: "random" or "from_json"

# Single-ion uniaxial anisotropy K (meV/spin):
#   For S = 1/2 (Cu2+), keep strictly 0.0 (anisotropy arises entirely from the 3x3 J^{ab} tensor & DMI).
#   For S >= 1 (Ni2+, Fe2+), typically 0.0 (pure ab initio) or 0.02 - 0.10 meV if needed.
MC_K_ANISO_MEV  = 0.0                   # Single-ion anisotropy constant K (meV/spin)
MC_ANISO_AXIS   = "auto"                # Easy magnetization axis: "auto" (aligned with spin #0) or [x, y, z]

# Temperature grid (tip for uniform step dT: MC_T_STEPS = (MC_T_MAX - MC_T_MIN) / dT + 1):
#   Example for 1.0 K step from 1 to 300 K: MC_T_MIN = 1.0, MC_T_MAX = 300.0, MC_T_STEPS = 300
#   Example for 1.0 K step from 1 to 80 K:  MC_T_MIN = 1.0, MC_T_MAX = 80.0,  MC_T_STEPS = 80
MC_T_MIN        = 1.0                   # Minimum temperature (K)
MC_T_MAX        = 300.0                 # Maximum temperature (K)
MC_T_STEPS      = 300                   # Number of temperature points (or set explicit MC_T_STEP = 1.0)

MC_THERM        = 10000                 # Thermalization sweeps per temperature step
MC_MEAS         = 6000                  # Production measurement sweeps per temperature step
MC_MEAS_STRIDE  = 10                    # Sampling interval in sweeps (6000 / 10 = 600 samples)
MC_OVER_RELAX   = 3                     # Microcanonical over-relaxation sweeps per Metropolis sweep

