#!/usr/bin/env python3
"""
exchange_mft_fast.py — Fast analytical real-space evaluation of isotropic exchange (J_ij)
and Dzyaloshinskii-Moriya interaction (DMI) vectors in the local Liechtenstein limit (t^2 / Delta).

Spin Hamiltonian convention (normalized spins |e_i| = 1):
    H = -sum_{<i,j>} J_ij (e_i · e_j) + sum_{<i,j>} D_ij · (e_i × e_j)
"""

import csv
import json
import time
import numpy as np
import config as cfg
from wannier_io import parse_structure_and_orbitals, read_wannier_hr, extract_onsite_deltas

# Pauli matrices in spin space
SIGMA_0 = np.eye(2, dtype=np.complex128)
SIGMA_X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
SIGMA_Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)


def spin_rotation_matrix(direction: np.ndarray) -> np.ndarray:
    """Construct the SU(2) rotation matrix aligning the global Z-axis with a local spin direction."""
    ex, ey, ez = direction / np.linalg.norm(direction)
    theta = np.arccos(np.clip(ez, -1.0, 1.0))
    phi = np.arctan2(ey, ex)
    c = np.cos(theta / 2.0)
    s = np.sin(theta / 2.0)
    return np.array(
        [
            [c * np.exp(-0.5j * phi), -s * np.exp(-0.5j * phi)],
            [s * np.exp(0.5j * phi), c * np.exp(0.5j * phi)],
        ],
        dtype=np.complex128,
    )


def decompose_hopping_pauli(t_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Decompose a spin-orbit hopping block t_ij into Pauli components:
        t = t_0 * I + i * (t_vec · sigma)
    """
    n_orb = t_mat.shape[0] // 2
    t_spin = t_mat.reshape(n_orb, 2, n_orb, 2).transpose(0, 2, 1, 3)
    t0 = 0.5 * np.einsum("ijab,ba->ij", t_spin, SIGMA_0)
    tx = -0.5j * np.einsum("ijab,ba->ij", t_spin, SIGMA_X)
    ty = -0.5j * np.einsum("ijab,ba->ij", t_spin, SIGMA_Y)
    tz = -0.5j * np.einsum("ijab,ba->ij", t_spin, SIGMA_Z)
    return t0, tx, ty, tz


def main() -> None:
    t0_time = time.time()
    json_cutoff = getattr(cfg, "J_JSON_CUTOFF", 1e-5)

    # Parse crystal structure, real-space Wannier Hamiltonian H(R), and on-site splittings
    cell, mag_coords, atom_orb_indices = parse_structure_and_orbitals()
    num_wann, unique_r, H_R = read_wannier_hr()
    r0_idx, spin_mags, mom_vecs, mag_dirs, deltas_vec, deltas_proj = extract_onsite_deltas(
        unique_r, H_R, atom_orb_indices
    )

    n_mag = len(mag_coords)
    R_cart = unique_r @ cell
    H0 = H_R[r0_idx]

    # Transform on-site blocks into local spin quantization frames
    U_local = []
    Delta_local = []
    delta_scalar = []
    for i in range(n_mag):
        orbs = atom_orb_indices[i]
        n_orb = len(orbs) // 2
        u2 = spin_rotation_matrix(mag_dirs[i])
        u_full = np.kron(np.eye(n_orb), u2)
        U_local.append(u_full)

        H_ii_loc = u_full.conj().T @ H0[np.ix_(orbs, orbs)] @ u_full
        d_loc = H_ii_loc[1::2, 1::2] - H_ii_loc[0::2, 0::2]
        Delta_local.append(d_loc)

        d_val = float(np.abs(np.real(np.trace(d_loc))) / n_orb)
        delta_scalar.append(max(d_val, 0.2))

    print("\n[Fast MFT] Convention: H = -sum J_ij (S_i · S_j) + sum D_ij · (S_i × S_j), |S_i| = 1")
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
                    # Enforce canonical pair ordering to avoid double-counting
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

                    t_global = H_R[ir][np.ix_(orbs_i, orbs_j)]
                    Delta_i = Delta_local[i]
                    Delta_j = Delta_local[j]
                    denom = 0.5 * (delta_scalar[i] + delta_scalar[j])

                    # 1. Isotropic exchange J_ij in the local spin basis
                    t_loc = U_local[i].conj().T @ t_global @ U_local[j]
                    t_uu = t_loc[0::2, 0::2]
                    t_dd = t_loc[1::2, 1::2]
                    t_ud = t_loc[0::2, 1::2]
                    t_du = t_loc[1::2, 0::2]

                    term_same = np.real(np.trace(Delta_i @ t_uu @ Delta_j @ t_dd.conj().T))
                    term_flip = np.real(np.trace(Delta_i @ t_ud @ Delta_j @ t_du.conj().T))
                    J_ev = float((term_flip - term_same) / (4.0 * (denom**3)))

                    # 2. Moriya DMI vector D_ij (consistent with t = t0*I + i*(t_vec · sigma))
                    t_0, t_x, t_y, t_z = decompose_hopping_pauli(t_global)
                    d_scale = 1.0 / (2.0 * (denom**3))

                    dx_ev = float(
                        np.real(
                            np.trace(Delta_i @ t_0 @ Delta_j @ t_x.conj().T + Delta_i @ t_x @ Delta_j @ t_0.conj().T)
                        )
                        * d_scale
                    )
                    dy_ev = float(
                        np.real(
                            np.trace(Delta_i @ t_0 @ Delta_j @ t_y.conj().T + Delta_i @ t_y @ Delta_j @ t_0.conj().T)
                        )
                        * d_scale
                    )
                    dz_ev = float(
                        np.real(
                            np.trace(Delta_i @ t_0 @ Delta_j @ t_z.conj().T + Delta_i @ t_z @ Delta_j @ t_0.conj().T)
                        )
                        * d_scale
                    )

                    J_mev = float(J_ev * 1000.0)
                    dx_mev = float(dx_ev * 1000.0)
                    dy_mev = float(dy_ev * 1000.0)
                    dz_mev = float(dz_ev * 1000.0)
                    d_norm = float(np.sqrt(dx_mev**2 + dy_mev**2 + dz_mev**2))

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
                "method": "fast_mft",
                "mag_element": cfg.MAG_ELEMENT,
                "mag_moments": mom_vecs.tolist(),
                "n_sublattices": n_mag,
                "pairs": pairs_out,
            },
            f,
            indent=2,
        )

    print(
        f"\n[Fast MFT] Completed in {time.time() - t0_time:.2f} s! "
        f"Saved {len(pairs_out)} bonds to {cfg.PAIRS_JSON} and {cfg.PAIRS_CSV}."
    )


if __name__ == "__main__":
    main()

