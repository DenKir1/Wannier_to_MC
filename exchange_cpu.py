#!/usr/bin/env python3
"""
exchange_cpu.py — Vectorized CPU calculation of the full 3x3 exchange tensor J^{ab}
and Dzyaloshinskii-Moriya interaction (DMI) vectors via the Magnetic Force Theorem (MFT)
using multi-threaded BLAS/LAPACK routines.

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
SIGMA_X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
SIGMA_Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
PAULI_MATS = (SIGMA_X, SIGMA_Y, SIGMA_Z)


def compute_greens_and_emin_cpu(
    H_R: np.ndarray,
    R_cart: np.ndarray,
    k_pts: np.ndarray,
    e_fermi: float,
    n_contour: int,
    e_offset: float,
    mag_orb_list: np.ndarray,
    k_batch: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Determine the lower band edge from H(k) and compute real-space Green's functions G_R(z)
    along a semicircular Gauss-Legendre contour in the upper complex energy plane.
    """
    nk_val = len(k_pts)
    nr_val, nw_val, _ = H_R.shape
    nm_val = len(mag_orb_list)

    # 1. Exact lower band-edge search in k-point batches
    e_min_band = float("inf")
    for k0 in range(0, nk_val, k_batch):
        k1 = min(k0 + k_batch, nk_val)
        phase_fwd = np.exp(1j * (k_pts[k0:k1] @ R_cart.T))
        Hk_chunk = np.einsum("kr,rij->kij", phase_fwd, H_R, optimize=True)
        e_chunk = float(np.min(np.linalg.eigvalsh(Hk_chunk)))
        if e_chunk < e_min_band:
            e_min_band = e_chunk

    e_min_auto = e_min_band - e_offset
    print(
        f"[CPU MFT] Band bottom = {e_min_band:.3f} eV -> "
        f"Contour: [{e_min_auto:.2f}, {e_fermi:.4f}] eV ({n_contour} points)"
    )

    # 2. Semicircular Gauss-Legendre quadrature nodes and weights
    x, w = np.polynomial.legendre.leggauss(n_contour)
    theta = 0.5 * np.pi * (x + 1.0)
    dtheta = 0.5 * np.pi * w
    center = 0.5 * (e_fermi + e_min_auto)
    radius = 0.5 * (e_fermi - e_min_auto)
    z_pts = center + radius * np.exp(1j * (np.pi - theta))
    dz_pts = radius * (-1j) * np.exp(1j * (np.pi - theta)) * dtheta

    # 3. Batched matrix inversion G(k, z) = (z*I - H(k))^-1 via multi-threaded LAPACK
    print(f"[CPU MFT] Computing Green's functions on {nk_val} k-points (BLAS k_batch={k_batch})...")
    eye = np.eye(nw_val, dtype=np.complex128)[None, :, :]
    G_R = np.zeros((nr_val, n_contour, nm_val, nm_val), dtype=np.complex128)
    row_idx, col_idx = np.ix_(mag_orb_list, mag_orb_list)

    for k0 in range(0, nk_val, k_batch):
        k1 = min(k0 + k_batch, nk_val)
        kr_chunk = k_pts[k0:k1] @ R_cart.T
        phase_fwd = np.exp(1j * kr_chunk)
        phase_back = np.exp(-1j * kr_chunk).T / nk_val
        Hk_chunk = np.einsum("kr,rij->kij", phase_fwd, H_R, optimize=True)

        for iz in range(n_contour):
            Gk_chunk = np.linalg.inv(z_pts[iz] * eye - Hk_chunk)
            Gk_mag = Gk_chunk[:, row_idx, col_idx]
            G_R[:, iz] += np.einsum("rk,kab->rab", phase_back, Gk_mag, optimize=True)

    return G_R, dz_pts


def build_spin_orbital_deltas(deltas_proj: list[np.ndarray]) -> list[list[np.ndarray]]:
    """Construct spin-orbital exchange splitting operators V_i^alpha = Delta_i^{loc} (x) sigma^alpha."""
    V_ops = []
    for d_mat in deltas_proj:
        atom_ops = [np.kron(d_mat, p_mat) for p_mat in PAULI_MATS]
        V_ops.append(atom_ops)
    return V_ops


def main() -> None:
    t0 = time.time()
    json_cutoff = getattr(cfg, "J_JSON_CUTOFF", 1e-5)

    # Parse crystal structure, Wannier Hamiltonian H(R), and on-site exchange splitting
    cell, mag_coords, atom_orb_indices = parse_structure_and_orbitals()
    num_wann, unique_r, H_R = read_wannier_hr()
    r0_idx, spin_mags, mom_vecs, mag_dirs, deltas_vec, deltas_proj = extract_onsite_deltas(
        unique_r, H_R, atom_orb_indices
    )
    n_mag = len(mag_coords)
    R_cart = unique_r @ cell
    V_ops = build_spin_orbital_deltas(deltas_proj)

    # Collect magnetic orbital indices and sublattice slices
    mag_orb_list, sub_slices = [], []
    cursor = 0
    for orbs in atom_orb_indices:
        mag_orb_list.extend(orbs)
        sub_slices.append((cursor, cursor + len(orbs)))
        cursor += len(orbs)
    mag_orb_list = np.array(mag_orb_list, dtype=np.int32)

    # Generate uniform Monkhorst-Pack k-mesh in reciprocal space
    recip_cell = 2.0 * np.pi * np.linalg.inv(cell).T
    nkx, nky, nkz = cfg.NK_GRID
    gx = np.linspace(0, 1, nkx, endpoint=False)
    gy = np.linspace(0, 1, nky, endpoint=False)
    gz = np.linspace(0, 1, nkz, endpoint=False)
    k_pts = np.array(np.meshgrid(gx, gy, gz, indexing="ij")).reshape(3, -1).T @ recip_cell

    G_R, dz_pts = compute_greens_and_emin_cpu(
        H_R, R_cart, k_pts, cfg.E_FERMI, cfg.N_CONTOUR, cfg.E_MIN_OFFSET, mag_orb_list
    )

    print("\n[CPU MFT] Convention: H = -sum J_ij (S_i · S_j) + sum D_ij · (S_i × S_j), |S_i| = 1")
    headers = [
        "Atom_i", "Atom_j", "R_x", "R_y", "R_z", "Distance(A)",
        "J_ij(meV)", "D_x(meV)", "D_y(meV)", "D_z(meV)",
        "Jxx", "Jyy", "Jzz", "Jxy", "Jxz", "Jyz",
    ]
    pairs_out = []

    print(f"{'i':>2} {'j':>2} {'R_vec':>12} {'Dist (A)':>9} {'J_iso (meV)':>12} {'D_x':>8} {'D_y':>8} {'D_z':>8}")
    print("-" * 72)

    with open(cfg.PAIRS_CSV, mode="w", newline="") as csv_f:
        writer = csv.writer(csv_f)
        writer.writerow(headers)

        for ir in range(len(unique_r)):
            rx, ry, rz = int(unique_r[ir, 0]), int(unique_r[ir, 1]), int(unique_r[ir, 2])
            mr_indices = np.flatnonzero(
                (unique_r[:, 0] == -rx) & (unique_r[:, 1] == -ry) & (unique_r[:, 2] == -rz)
            )
            if len(mr_indices) == 0:
                continue
            imr = int(mr_indices.item())
            R_vec_cart = R_cart[ir]

            for i in range(n_mag):
                for j in range(n_mag):
                    # Enforce canonical pair ordering to avoid double-counting
                    if ir == r0_idx and j <= i:
                        continue
                    if ir != r0_idx and ((rx < 0) or (rx == 0 and ry < 0) or (rx == 0 and ry == 0 and rz < 0)):
                        continue

                    dist = float(np.linalg.norm(mag_coords[j] + R_vec_cart - mag_coords[i]))
                    if dist > cfg.R_CUT or dist < 0.1:
                        continue

                    si0, si1 = sub_slices[i]
                    sj0, sj1 = sub_slices[j]
                    J_tensor_ev = np.zeros((3, 3), dtype=np.float64)

                    # Contour integration of Liechtenstein's formula: J_{ij}^{ab} = (1/4pi) Im \int Tr[G_{ji} V_i^a G_{ij} V_j^b] dz
                    for iz in range(cfg.N_CONTOUR):
                        G_ij = G_R[ir, iz, si0:si1, sj0:sj1]
                        G_ji = G_R[imr, iz, sj0:sj1, si0:si1]
                        dz = dz_pts[iz]

                        Gji_Vi = [G_ji @ v_op for v_op in V_ops[i]]
                        Gij_Vj = [G_ij @ v_op for v_op in V_ops[j]]

                        for a in range(3):
                            for b in range(3):
                                tr_ab = np.sum(Gji_Vi[a] * Gij_Vj[b].T)
                                J_tensor_ev[a, b] += np.imag(tr_ab * dz) / (4.0 * np.pi)

                    # Decompose 3x3 exchange tensor into isotropic trace J_iso and antisymmetric DMI vector D
                    J_mat = J_tensor_ev * 1000.0
                    J_mev = float(np.trace(J_mat) / 3.0)
                    dx_mev = float(-0.5 * (J_mat[1, 2] - J_mat[2, 1]))
                    dy_mev = float(-0.5 * (J_mat[2, 0] - J_mat[0, 2]))
                    dz_mev = float(-0.5 * (J_mat[0, 1] - J_mat[1, 0]))
                    d_norm = float(np.sqrt(dx_mev**2 + dy_mev**2 + dz_mev**2))

                    if abs(J_mev) > json_cutoff or d_norm > json_cutoff:
                        pairs_out.append({
                            "i": int(i),
                            "j": int(j),
                            "R": [rx, ry, rz],
                            "dist": dist,
                            "J_mev": J_mev,
                            "D_mev": [dx_mev, dy_mev, dz_mev],
                            "J_tensor_mev": J_mat.tolist(),
                        })

                    if abs(J_mev) > cfg.J_PRINT_CUTOFF or d_norm > cfg.J_PRINT_CUTOFF:
                        r_str = f"[{rx}, {ry}, {rz}]"
                        print(f"{i:>2} {j:>2} {r_str:>12} {dist:9.4f} {J_mev:12.4f} {dx_mev:8.3f} {dy_mev:8.3f} {dz_mev:8.3f}")
                        writer.writerow([
                            i, j, rx, ry, rz, round(dist, 4), round(J_mev, 4),
                            round(dx_mev, 5), round(dy_mev, 5), round(dz_mev, 5),
                            round(float(J_mat[0, 0]), 4), round(float(J_mat[1, 1]), 4), round(float(J_mat[2, 2]), 4),
                            round(float(J_mat[0, 1]), 4), round(float(J_mat[0, 2]), 4), round(float(J_mat[1, 2]), 4),
                        ])

    with open(cfg.PAIRS_JSON, "w") as f:
        json.dump(
            {
                "method": "full_mft_cpu",
                "mag_element": cfg.MAG_ELEMENT,
                "mag_moments": mom_vecs.tolist(),
                "n_sublattices": n_mag,
                "pairs": pairs_out,
            },
            f,
            indent=2,
        )

    print(
        f"\n[CPU MFT] Completed in {time.time() - t0:.2f} s! "
        f"Saved {len(pairs_out)} bonds to {cfg.PAIRS_JSON} and {cfg.PAIRS_CSV}."
    )


if __name__ == "__main__":
    main()

