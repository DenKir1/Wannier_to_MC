#!/usr/bin/env python3
"""
exchange_anderson.py — Calculation of isotropic exchange interactions (J_ij) and
Dzyaloshinskii-Moriya interaction (DMI) vectors via Anderson superexchange theory (t^2 / U_eff).

Spin Hamiltonian convention (normalized spins |e_i| = 1):
    H = -sum_{<i,j>} J_ij (e_i · e_j) + sum_{<i,j>} D_ij · (e_i × e_j)
"""

import csv
import json
import time
import numpy as np
import config as cfg
from wannier_io import parse_structure_and_orbitals, read_wannier_hr, get_magnetic_moments

# Pauli matrices in spin space
SIGMA_0 = np.eye(2, dtype=np.complex128)
SIGMA_X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
SIGMA_Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)


def decompose_hopping_pauli(t_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Decompose a spin-orbit hopping block t_ij into spin-independent and spin-dependent Pauli components:
        t = t_0 * I + i * (t_vec · sigma)
    """
    n_orb = t_mat.shape // 2
    t_spin = t_mat.reshape(n_orb, 2, n_orb, 2).transpose(0, 2, 1, 3)
    t0 = 0.5 * np.einsum("ijab,ba->ij", t_spin, SIGMA_0)
    tx = -0.5j * np.einsum("ijab,ba->ij", t_spin, SIGMA_X)
    ty = -0.5j * np.einsum("ijab,ba->ij", t_spin, SIGMA_Y)
    tz = -0.5j * np.einsum("ijab,ba->ij", t_spin, SIGMA_Z)
    return t0, tx, ty, tz


def get_anderson_denominator() -> tuple[float, str]:
    """
    Determine the effective superexchange denominator in eV:
    either on-site Hubbard U_eff, charge-transfer gap E_GAP, or Zaanen-Sawatzky-Allen (ZSA) combination.
    """
    u_eff = getattr(cfg, "U_EFF", getattr(cfg, "U_HUBBARD", None))
    e_gap = getattr(cfg, "E_GAP", None)
    use_zsa = getattr(cfg, "USE_ZSA_DENOM", False)

    if use_zsa and u_eff and e_gap and u_eff > 0 and e_gap > 0:
        denom = (u_eff * e_gap) / (u_eff + e_gap)
        mode = f"ZSA (U={u_eff:.2f}, GAP={e_gap:.2f})"
    elif u_eff and u_eff > 0:
        denom = float(u_eff)
        mode = f"U_eff={u_eff:.2f}"
    elif e_gap and e_gap > 0:
        denom = float(e_gap)
        mode = f"E_GAP={e_gap:.2f}"
    else:
        raise ValueError("Neither U_EFF (U_HUBBARD) nor E_GAP is defined in config.py!")

    return denom, mode


def main() -> None:
    t0_time = time.time()
    json_cutoff = getattr(cfg, "J_JSON_CUTOFF", 1e-5)

    # Auto-select nominal spin quantum number (S=0.5 for Cu2+, S=1.0 for Ni2+) if SPIN_S is omitted
    default_s = 0.5 if cfg.MAG_ELEMENT.strip().lower() == "cu" else 1.0
    spin_s = float(getattr(cfg, "SPIN_S", default_s))

    # Parse crystal structure, Wannier centers, and real-space Hamiltonian H(R)
    cell, mag_coords, atom_orb_indices = parse_structure_and_orbitals()
    num_wann, unique_r, H_R = read_wannier_hr()
    n_mag = len(mag_coords)
    mom_vecs, spin_mags, mag_dirs = get_magnetic_moments(n_mag)
    R_cart = unique_r @ cell

    denom_ev, denom_mode = get_anderson_denominator()

    # Locate the home unit cell R = [0, 0, 0]
    r0_mask = (unique_r[:, 0] == 0) & (unique_r[:, 1] == 0) & (unique_r[:, 2] == 0)
    r0_idx = int(np.flatnonzero(r0_mask).item())

    print(f"\n[Anderson] Denominator: {denom_ev:.4f} eV [{denom_mode}] | Nominal Spin S = {spin_s}")
    print("[Anderson] Convention: H = -sum J_ij (S_i · S_j) + sum D_ij · (S_i × S_j), |S_i| = 1")
    headers = ["Atom_i", "Atom_j", "R_x", "R_y", "R_z", "Distance(A)", "J_ij(meV)", "D_x(meV)", "D_y(meV)", "D_z(meV)"]
    pairs_out = []

    print(f"{'i':>2} {'j':>2} {'R_vec':>12} {'Dist (A)':>9} {'J_iso (meV)':>12} {'D_x':>8} {'D_y':>8} {'D_z':>8}")
    print("-" * 72)

    with open(cfg.PAIRS_CSV, mode="w", newline="") as csv_f:
        writer = csv.writer(csv_f)
        writer.writerow(headers)

        for ir in range(len(unique_r)):
            rx, ry, rz = int(unique_r[ir, 0]), int(unique_r[ir, 1]), int(unique_r[ir, 2])
            R_vec_cart = R_cart[ir]

            for i in range(n_mag):
                for j in range(n_mag):
                    # Avoid double-counting bonds (enforce canonical pair ordering)
                    if ir == r0_idx and j <= i:
                        continue
                    if ir != r0_idx:
                        if (rx < 0) or (rx == 0 and ry < 0) or (rx == 0 and ry == 0 and rz < 0):
                            continue

                    rij = (mag_coords[j] + R_vec_cart) - mag_coords[i]
                    dist = float(np.linalg.norm(rij))
                    if dist > cfg.R_CUT or dist < 0.1:
                        continue

                    orbs_i = atom_orb_indices[i]
                    orbs_j = atom_orb_indices[j]

                    # Extract inter-site hopping block and decompose into Pauli components
                    t_matrix = H_R[ir][np.ix_(orbs_i, orbs_j)]
                    t_0, t_x, t_y, t_z = decompose_hopping_pauli(t_matrix)

                    t_sq_total = float(
                        np.sum(np.abs(t_0) ** 2)
                        + np.sum(np.abs(t_x) ** 2)
                        + np.sum(np.abs(t_y) ** 2)
                        + np.sum(np.abs(t_z) ** 2)
                    )
                    if t_sq_total < 1e-8:
                        continue

                    # Isotropic exchange J_ij and DMI vector D_ij from Moriya-Anderson perturbation theory
                    J_mag_ev = t_sq_total / denom_ev
                    dot_sign = float(np.dot(mag_dirs[i], mag_dirs[j]))
                    J_ev = J_mag_ev * (1.0 if dot_sign >= 0 else -1.0)

                    dx_ev = float(2.0 * np.real(np.sum(t_0 * t_x.conj())) / denom_ev)
                    dy_ev = float(2.0 * np.real(np.sum(t_0 * t_y.conj())) / denom_ev)
                    dz_ev = float(2.0 * np.real(np.sum(t_0 * t_z.conj())) / denom_ev)

                    J_mev = float(J_ev * 1000.0)
                    dx_mev = float(dx_ev * 1000.0)
                    dy_mev = float(dy_ev * 1000.0)
                    dz_mev = float(dz_ev * 1000.0)
                    d_norm = float(np.sqrt(dx_mev**2 + dy_mev**2 + dz_mev**2))

                    # Store significant couplings in JSON for Monte Carlo simulations
                    if abs(J_mev) > json_cutoff or d_norm > json_cutoff:
                        j_mat = [
                            [J_mev, -dz_mev, dy_mev],
                            [dz_mev, J_mev, -dx_mev],
                            [-dy_mev, dx_mev, J_mev],
                        ]
                        pairs_out.append({
                            "i": int(i),
                            "j": int(j),
                            "R": [rx, ry, rz],
                            "dist": dist,
                            "J_mev": J_mev,
                            "D_mev": [dx_mev, dy_mev, dz_mev],
                            "J_tensor_mev": j_mat,
                        })

                    # Print and export couplings above display threshold
                    if abs(J_mev) > cfg.J_PRINT_CUTOFF or d_norm > cfg.J_PRINT_CUTOFF:
                        r_str = f"[{rx}, {ry}, {rz}]"
                        print(f"{i:>2} {j:>2} {r_str:>12} {dist:9.4f} {J_mev:12.4f} {dx_mev:8.3f} {dy_mev:8.3f} {dz_mev:8.3f}")
                        writer.writerow([
                            i, j, rx, ry, rz, round(dist, 4), round(J_mev, 4),
                            round(dx_mev, 5), round(dy_mev, 5), round(dz_mev, 5),
                        ])

    with open(cfg.PAIRS_JSON, "w") as f:
        json.dump(
            {
                "method": "anderson",
                "denominator_ev": denom_ev,
                "denominator_mode": denom_mode,
                "spin_S": spin_s,
                "mag_element": cfg.MAG_ELEMENT,
                "mag_moments": mom_vecs.tolist(),
                "n_sublattices": n_mag,
                "pairs": pairs_out,
            },
            f,
            indent=2,
        )

    print(
        f"\n[Anderson] Completed in {time.time() - t0_time:.2f} s! "
        f"Saved {len(pairs_out)} bonds to {cfg.PAIRS_JSON} and {cfg.PAIRS_CSV}."
    )


if __name__ == "__main__":
    main()

