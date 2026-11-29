#!/usr/bin/env python3
"""
wannier_io.py — I/O utilities for parsing crystal structures, Wannier90 center coordinates
(soc.win, soc_centres.xyz), real-space tight-binding Hamiltonians H(R) (soc_hr.dat),
and extracting local on-site exchange splitting operators Delta_i.
"""

import numpy as np
import config as cfg

BOHR_TO_ANG = 0.529177210903


def _strip_comment(line: str) -> str:
    """Remove Wannier90 inline comments ('!' or '#') and surrounding whitespace."""
    for sep in ("!", "#"):
        if sep in line:
            line = line.split(sep, 1)
    return line.strip()


def parse_structure_and_orbitals():
    """
    Parse unit cell vectors and atomic positions from soc.win, read Wannier function centers
    from soc_centres.xyz, and map spin-orbitals to magnetic atoms within MAX_WF_DIST.
    """
    with open(cfg.WIN_FILE, "r") as f:
        lines = [_strip_comment(l) for l in f]
        lines = [l for l in lines if l]

    cell, mag_coords = [], []
    mode, unit_factor = None, 1.0
    is_frac = False

    for line in lines:
        low = line.lower()
        if low.startswith("begin unit_cell_cart"):
            mode = "cell"
            unit_factor = 1.0
            continue
        elif low.startswith("end unit_cell_cart"):
            mode = None
            continue
        elif low.startswith("begin atoms_cart"):
            mode = "atoms"
            is_frac = False
            unit_factor = 1.0
            continue
        elif low.startswith("begin atoms_frac"):
            mode = "atoms"
            is_frac = True
            unit_factor = 1.0
            continue
        elif low.startswith("end atoms_cart") or low.startswith("end atoms_frac"):
            mode = None
            continue

        if mode in ("cell", "atoms"):
            if low == "bohr":
                unit_factor = BOHR_TO_ANG
                continue
            elif low == "ang":
                unit_factor = 1.0
                continue
            parts = line.split()
            if mode == "cell" and len(parts) == 3:
                cx, cy, cz = parts
                cell.append([float(cx) * unit_factor, float(cy) * unit_factor, float(cz) * unit_factor])
            elif mode == "atoms" and len(parts) >= 4:
                elem, x, y, z = parts[:4]
                if elem == cfg.MAG_ELEMENT:
                    if is_frac:
                        mag_coords.append([float(x), float(y), float(z)])
                    else:
                        mag_coords.append([float(x) * unit_factor, float(y) * unit_factor, float(z) * unit_factor])

    cell = np.array(cell, dtype=np.float64)
    mag_coords = np.array(mag_coords, dtype=np.float64)
    if is_frac and len(mag_coords) > 0:
        mag_coords = mag_coords @ cell

    n_mag = len(mag_coords)
    if n_mag == 0:
        raise ValueError(f"Magnetic element '{cfg.MAG_ELEMENT}' not found in {cfg.WIN_FILE}!")

    # Read Wannier function centers ('X') from soc_centres.xyz
    wf_centers = []
    with open(cfg.XYZ_FILE, "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 4 and parts == "X":
                wf_centers.append([float(parts), float(parts), float(parts)])
    wf_centers = np.array(wf_centers, dtype=np.float64)

    # Match each Wannier center to its nearest magnetic site across periodic images
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]) @ cell
    atom_orb_indices = [[] for _ in range(n_mag)]

    for wf_idx, w_pos in enumerate(wf_centers):
        best_atom, best_dist = -1, 1e9
        for a_idx, a_pos in enumerate(mag_coords):
            d_min = np.min(np.linalg.norm((a_pos + shifts) - w_pos, axis=1))
            if d_min < best_dist:
                best_dist, best_atom = d_min, a_idx
        if best_dist <= cfg.MAX_WF_DIST:
            atom_orb_indices[best_atom].append(wf_idx)

    for a_idx, orbs in enumerate(atom_orb_indices):
        if len(orbs) == 0 or len(orbs) % 2 != 0:
            raise ValueError(
                f"Atom {cfg.MAG_ELEMENT} #{a_idx + 1}: found {len(orbs)} spin-orbitals. "
                f"Check MAX_WF_DIST in config.py."
            )

    print(f"[IO] Found {n_mag} {cfg.MAG_ELEMENT} atoms; spin-orbitals per atom: {[len(o) for o in atom_orb_indices]}")
    return cell, mag_coords, atom_orb_indices


def read_wannier_hr():
    """
    Fast vectorized reader for the real-space Wannier Hamiltonian H(R) from soc_hr.dat,
    accounting for Wigner-Seitz cell degeneracies.
    """
    print(f"[IO] Reading Hamiltonian from {cfg.HR_FILE}...")
    with open(cfg.HR_FILE, "r") as f:
        f.readline()
        num_wann = int(f.readline().strip())
        nrpts = int(f.readline().strip())
        deg = []
        while len(deg) < nrpts:
            deg.extend([int(x) for x in f.readline().split()])
        deg = np.array(deg, dtype=np.float64)
        raw_vals = np.fromstring(f.read(), sep=" ", dtype=np.float64)

    data = raw_vals.reshape(-1, 7)
    r_vecs = data[:, :3].astype(np.int32)
    m_idx = data[:, 3].astype(np.int32) - 1
    n_idx = data[:, 4].astype(np.int32) - 1
    h_val = data[:, 5] + 1j * data[:, 6]

    r_block_id = np.arange(len(h_val)) // (num_wann * num_wann)
    unique_r, first_idx, inv_idx = np.unique(
        r_vecs, axis=0, return_index=True, return_inverse=True
    )
    deg_sorted = deg[r_block_id[first_idx]]

    H_R = np.zeros((len(unique_r), num_wann, num_wann), dtype=np.complex128)
    H_R[inv_idx, m_idx, n_idx] = h_val / deg_sorted[inv_idx]

    print(f"[IO] Loaded successfully: num_wann = {num_wann}, unique R-vectors = {len(unique_r)}")
    return num_wann, unique_r, H_R


def get_magnetic_moments(n_mag: int):
    """Validate MAG_MOMENTS from config.py and return moment vectors, magnitudes, and unit directions."""
    mom_vecs = np.array(cfg.MAG_MOMENTS, dtype=np.float64)
    if mom_vecs.shape != (n_mag, 3):
        raise ValueError(
            f"Length of MAG_MOMENTS in config.py ({len(mom_vecs)}) != number of {cfg.MAG_ELEMENT} atoms ({n_mag})!"
        )
    spin_mags = np.linalg.norm(mom_vecs, axis=1)
    if np.any(spin_mags < 1e-8):
        raise ValueError("Zero magnetic moment detected in MAG_MOMENTS! Cannot normalize spin direction.")
    mag_dirs = mom_vecs / spin_mags[:, None]
    return mom_vecs, spin_mags, mag_dirs


def extract_onsite_deltas(unique_r: np.ndarray, H_R: np.ndarray, atom_orb_indices: list[list[int]]):
    """
    Extract the local on-site exchange splitting matrix on each magnetic atom at R =:
      - deltas_vec[i] = (Dx, Dy, Dz): full Pauli matrix components for the 3x3 J^{ab} tensor
      - deltas_proj[i] = e_i · Delta_i: spin-quantization-axis projection used as MFT perturbation
    """
    n_mag = len(atom_orb_indices)
    mom_vecs, spin_mags, mag_dirs = get_magnetic_moments(n_mag)

    r0_mask = (unique_r[:, 0] == 0) & (unique_r[:, 1] == 0) & (unique_r[:, 2] == 0)
    r0_idx = int(np.flatnonzero(r0_mask).item())
    H0 = H_R[r0_idx]

    deltas_vec = []
    deltas_proj = []

    print("\n[IO] Inspecting local on-site exchange splitting Delta (in eV) per magnetic site:")
    for i, orbs in enumerate(atom_orb_indices):
        H_ii = H0[np.ix_(orbs, orbs)]
        H_uu, H_dd = H_ii[0::2, 0::2], H_ii[1::2, 1::2]
        H_ud, H_du = H_ii[0::2, 1::2], H_ii[1::2, 0::2]

        Dx = -(H_ud + H_du)
        Dy = -(-1j * H_ud + 1j * H_du)
        Dz = -(H_uu - H_dd)
        deltas_vec.append((Dx, Dy, Dz))

        ex, ey, ez = mag_dirs[i]
        Delta_proj = ex * Dx + ey * Dy + ez * Dz
        deltas_proj.append(Delta_proj)

        n_spatial_orbs = len(orbs) / 2.0
        split_ev = float(np.real(np.trace(Delta_proj)) / n_spatial_orbs)
        warn = " [!] CHECK MOMENT SIGN!" if split_ev < 0 else ""
        print(f"  Atom #{i + 1:2d}: direction = ({ex:5.2f}, {ey:5.2f}, {ez:5.2f}) | avg Delta = {split_ev:+.4f} eV{warn}")

    return r0_idx, spin_mags, mom_vecs, mag_dirs, deltas_vec, deltas_proj


if __name__ == "__main__":
    cell, mag_coords, atom_orb_indices = parse_structure_and_orbitals()
    num_wann, unique_r, H_R = read_wannier_hr()
    extract_onsite_deltas(unique_r, H_R, atom_orb_indices)

