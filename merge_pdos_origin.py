#!/usr/bin/env python3
"""
merge_pdos_origin.py — Python replacement for Quantum ESPRESSO's sumpdos.x.
Aggregates orbital-resolved PDOS files from projwfc.x (supporting nspin=2 spin-polarized,
non-collinear SOC j-resolved, and non-magnetic calculations) into an Origin-ready CSV table.
"""

import glob
import os
import re
import numpy as np

try:
    import config as cfg
    E_FERMI = float(getattr(cfg, "E_FERMI", 0.0))
except ImportError:
    E_FERMI = 0.0

FOLDER_PATH = getattr(cfg, "PDOS_DIR", "./pdos")
OUT_CSV = os.path.join(getattr(cfg, "PROJECT_DIR", "."), "pdos_origin.csv")
SHIFT_FERMI = True  # True: shift energy axis so that E - E_F = 0 eV


def get_soc_sign_and_label(elem: str, orb_raw: str) -> tuple[float, str]:
    """
    Assign plotting sign (+1 / -1) and column label for spin-orbit coupled projwfc.x outputs
    (e.g., 'd_j1.5', 'd_j2.5', 'p_j0.5', 'p_j1.5'):
      - High total angular momentum j = l + 1/2 -> +1 (upper half-plane)
      - Low  total angular momentum j = l - 1/2 -> -1 (mirrored lower half-plane)
      - s_j0.5 (l = 0)                           -> +1
    """
    parts = orb_raw.split("_j")
    shell = parts[0]
    if len(parts) < 2:
        return 1.0, f"{elem}_{shell}"

    j_val = float(parts[1])
    l_map = {"s": 0.0, "p": 1.0, "d": 2.0, "f": 3.0}
    l_val = l_map.get(shell.lower(), 0.0)

    if l_val > 0.0 and abs(j_val - (l_val - 0.5)) < 1e-3:
        return -1.0, f"{elem}_{shell}_j{parts[1]}(neg)"
    return 1.0, f"{elem}_{shell}_j{parts[1]}"


def main() -> None:
    i0, i1, i2 = 0, 1, 2
    atm_files = sorted(glob.glob(os.path.join(FOLDER_PATH, "*.pdos_atm#*")))
    tot_files = glob.glob(os.path.join(FOLDER_PATH, "*.pdos_tot"))

    if not atm_files and not tot_files:
        raise FileNotFoundError(
            f"No '*.pdos_atm#*' or '*.pdos_tot' files found in directory '{FOLDER_PATH}'!"
        )

    # Detect calculation type (collinear nspin=2, non-collinear SOC, or non-magnetic) from file header
    sample_file = atm_files[i0] if atm_files else tot_files[i0]
    with open(sample_file, "r", encoding="utf-8") as f:
        first_header = f.readline().lower()
    is_collinear_spin = ("ldosup" in first_header) or ("dosup" in first_header)
    is_soc = ("_j" in os.path.basename(sample_file)) and not is_collinear_spin

    energy = None
    grouped_pdos: dict[str, np.ndarray] = {}

    # 1. Parse total density of states (*.pdos_tot)
    if tot_files:
        tot_data = np.loadtxt(tot_files[i0], comments="#")
        energy = tot_data[:, i0]
        if is_collinear_spin and tot_data.shape[i1] >= 3:
            grouped_pdos["Total_DOS_up"] = tot_data[:, i1].copy()
            grouped_pdos["Total_DOS_dn"] = -tot_data[:, i2].copy()
        else:
            grouped_pdos["Total_DOS"] = tot_data[:, i1].copy()

    # 2. Parse and sum atom/orbital-resolved PDOS files from projwfc.x
    pattern = re.compile(r"pdos_atm#\d+\(([^)]+)\)_wfc#\d+\(([^)]+)\)")

    for filepath in atm_files:
        fname = os.path.basename(filepath)
        match = pattern.search(fname)
        data = np.loadtxt(filepath, comments="#")
        if energy is None:
            energy = data[:, i0]

        if is_collinear_spin and data.shape[i1] >= 3:
            if match:
                elem = match.group(i1)
                shell = match.group(i2).split("_")[i0]
                base_key = f"{elem}_{shell}"
            else:
                base_key = os.path.splitext(fname)[i0]

            key_up = f"{base_key}_up"
            key_dn = f"{base_key}_dn"
            if key_up not in grouped_pdos:
                grouped_pdos[key_up] = np.zeros_like(data[:, i1])
                grouped_pdos[key_dn] = np.zeros_like(data[:, i2])
            grouped_pdos[key_up] += data[:, i1]
            grouped_pdos[key_dn] -= data[:, i2]  # Spin-down channel mirrored to negative values

        elif is_soc and match:
            elem, orb_raw = match.group(i1), match.group(i2)
            sign, key_soc = get_soc_sign_and_label(elem, orb_raw)
            if key_soc not in grouped_pdos:
                grouped_pdos[key_soc] = np.zeros_like(data[:, i1])
            grouped_pdos[key_soc] += sign * data[:, i1]

        else:
            if match:
                elem = match.group(i1)
                shell = match.group(i2).split("_")[i0]
                key_std = f"{elem}_{shell}"
            else:
                key_std = os.path.splitext(fname)[i0]

            if key_std not in grouped_pdos:
                grouped_pdos[key_std] = np.zeros_like(data[:, i1])
            grouped_pdos[key_std] += data[:, i1]

    if SHIFT_FERMI and E_FERMI != 0.0:
        energy_out = energy - E_FERMI
        e_label = "E - E_F"
    else:
        energy_out = energy
        e_label = "Energy"

    # Order columns: Total_DOS first, followed by alphabetically sorted orbital projections
    tot_cols = sorted([k for k in grouped_pdos if k.startswith("Total_DOS")])
    other_cols = sorted([k for k in grouped_pdos if not k.startswith("Total_DOS")])
    col_names = tot_cols + other_cols

    out_matrix = np.column_stack([energy_out] + [grouped_pdos[k] for k in col_names])
    long_names = [e_label] + col_names
    units = ["eV"] + ["states/eV"] * len(col_names)

    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(long_names) + "\n")
        f.write(",".join(units) + "\n")
        np.savetxt(f, out_matrix, delimiter=",", fmt="%.6f")

    mode_str = (
        "nspin=2 (up / -down)"
        if is_collinear_spin
        else ("SOC (+j_high / -j_low)" if is_soc else "non-magnetic")
    )
    print(f"[PDOS] Mode: {mode_str} | Processed files: {len(atm_files)}")
    print(f"[PDOS] Exported columns: {col_names}")
    print(f"[PDOS] Done! Origin-ready CSV saved to: {OUT_CSV}")


if __name__ == "__main__":
    main()

