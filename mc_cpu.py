#!/usr/bin/env python3
"""
mc_cpu.py — Multi-threaded classical Monte Carlo spin simulation on CPU (Numba JIT)
supporting the full 3x3 exchange tensor J^{ab}, Dzyaloshinskii-Moriya interaction (DMI),
single-ion uniaxial anisotropy, Metropolis updates, and microcanonical over-relaxation.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import csv
import json
import time
from os.path import join
import numpy as np
from numba import njit, prange
import config as cfg

# Boltzmann constant in meV/K
KB_MEV = 0.08617333262


def build_neighbor_lists(pairs_data: dict, sc_dims: tuple[int, int, int]):
    """
    Build periodic supercell neighbor lists, 3x3 interaction matrices, and a greedy
    graph coloring decomposition into independent sublattices for parallel updates.
    """
    Lx, Ly, Lz = sc_dims
    n_sub = pairs_data["n_sublattices"]
    n_spins = Lx * Ly * Lz * n_sub
    bonds = [[] for _ in range(n_spins)]

    def get_idx(ix: int, iy: int, iz: int, sub: int) -> int:
        return (((ix % Lx) * Ly + (iy % Ly)) * Lz + (iz % Lz)) * n_sub + sub

    for p in pairs_data["pairs"]:
        i_sub, j_sub = p["i"], p["j"]
        rx, ry, rz = p["R"]

        if "J_tensor_mev" in p:
            j_mat = np.array(p["J_tensor_mev"], dtype=np.float64)
        else:
            J_iso = float(p["J_mev"])
            dx, dy, dz = p["D_mev"]
            j_mat = np.array(
                [
                    [J_iso, -dz, dy],
                    [dz, J_iso, -dx],
                    [-dy, dx, J_iso],
                ],
                dtype=np.float64,
            )

        j_mat_T = j_mat.T.copy()

        for ix in range(Lx):
            for iy in range(Ly):
                for iz in range(Lz):
                    u = get_idx(ix, iy, iz, i_sub)
                    v = get_idx(ix + rx, iy + ry, iz + rz, j_sub)
                    bonds[u].append((v, j_mat))
                    bonds[v].append((u, j_mat_T))

    max_deg = max(len(b) for b in bonds)
    nbr_idx = np.full((n_spins, max_deg), -1, dtype=np.int32)
    nbr_Jmat = np.zeros((n_spins, max_deg, 3, 3), dtype=np.float64)
    deg = np.zeros(n_spins, dtype=np.int32)

    for u in range(n_spins):
        deg[u] = len(bonds[u])
        for k, (v, mat) in enumerate(bonds[u]):
            nbr_idx[u, k] = v
            nbr_Jmat[u, k] = mat

    # Greedy graph coloring to group non-interacting spins for lock-free parallel sweeps
    colors = np.full(n_spins, -1, dtype=np.int32)
    for u in range(n_spins):
        used = {colors[v] for (v, _) in bonds[u] if colors[v] != -1}
        c = 0
        while c in used:
            c += 1
        colors[u] = c

    n_colors = int(colors.max()) + 1
    site_groups = [np.flatnonzero(colors == c).astype(np.int32) for c in range(n_colors)]

    return nbr_idx, nbr_Jmat, deg, site_groups


@njit(fastmath=True)
def local_field(u: int, spins: np.ndarray, nbr_idx: np.ndarray, nbr_Jmat: np.ndarray, deg: np.ndarray):
    """Compute the effective local exchange + DMI field h_u = sum_v J_{uv} · S_v at site u."""
    hx, hy, hz = 0.0, 0.0, 0.0
    for k in range(deg[u]):
        v = nbr_idx[u, k]
        vsx, vsy, vsz = spins[v, 0], spins[v, 1], spins[v, 2]

        hx += nbr_Jmat[u, k, 0, 0] * vsx + nbr_Jmat[u, k, 0, 1] * vsy + nbr_Jmat[u, k, 0, 2] * vsz
        hy += nbr_Jmat[u, k, 1, 0] * vsx + nbr_Jmat[u, k, 1, 1] * vsy + nbr_Jmat[u, k, 1, 2] * vsz
        hz += nbr_Jmat[u, k, 2, 0] * vsx + nbr_Jmat[u, k, 2, 1] * vsy + nbr_Jmat[u, k, 2, 2] * vsz
    return hx, hy, hz


@njit(parallel=True, fastmath=True)
def sweep_sublattice(
    sites: np.ndarray,
    spins: np.ndarray,
    spin_lengths: np.ndarray,
    nbr_idx: np.ndarray,
    nbr_Jmat: np.ndarray,
    deg: np.ndarray,
    beta: float,
    k_aniso: float,
    ax: float,
    ay: float,
    az: float,
    do_overrelax: bool,
) -> None:
    """Perform parallel Metropolis or microcanonical over-relaxation updates over an independent site color group."""
    n = len(sites)
    for idx in prange(n):
        u = sites[idx]
        s_len = spin_lengths[u]
        hx, hy, hz = local_field(u, spins, nbr_idx, nbr_Jmat, deg)
        sx, sy, sz = spins[u, 0], spins[u, 1], spins[u, 2]

        if do_overrelax:
            # Reflect spin across the local effective field h_u (conserves exchange energy)
            h2 = hx * hx + hy * hy + sz * 0.0 + hz * hz
            if h2 > 1e-12:
                dot = (sx * hx + sy * hy + sz * hz) / h2
                nx = 2.0 * dot * hx - sx
                ny = 2.0 * dot * hy - sy
                nz = 2.0 * dot * hz - sz

                proj_old = sx * ax + sy * ay + sz * az
                proj_new = nx * ax + ny * ay + nz * az
                de_aniso = -k_aniso * (proj_new * proj_new - proj_old * proj_old)

                if de_aniso <= 0.0 or np.random.random() < np.exp(-beta * de_aniso):
                    spins[u, 0], spins[u, 1], spins[u, 2] = nx, ny, nz
        else:
            # Marsaglia uniform random unit vector sampling on S^2
            while True:
                u1 = 2.0 * np.random.random() - 1.0
                u2 = 2.0 * np.random.random() - 1.0
                s2 = u1 * u1 + u2 * u2
                if s2 < 1.0:
                    factor = 2.0 * np.sqrt(1.0 - s2)
                    nx = u1 * factor * s_len
                    ny = u2 * factor * s_len
                    nz = (1.0 - 2.0 * s2) * s_len
                    break

            proj_old = sx * ax + sy * ay + sz * az
            proj_new = nx * ax + ny * ay + nz * az
            e_old = -(sx * hx + sy * hy + sz * hz) - k_aniso * proj_old * proj_old
            e_new = -(nx * hx + ny * hy + nz * nz) - k_aniso * proj_new * proj_new
            de = e_new - e_old

            if de <= 0.0 or np.random.random() < np.exp(-beta * de):
                spins[u, 0], spins[u, 1], spins[u, 2] = nx, ny, nz


@njit(parallel=True, fastmath=True)
def measure_observables(
    spins: np.ndarray,
    nbr_idx: np.ndarray,
    nbr_Jmat: np.ndarray,
    deg: np.ndarray,
    k_aniso: float,
    ax: float,
    ay: float,
    az: float,
):
    """Compute total energy and net magnetization components in parallel."""
    n = len(spins)
    e_sum = 0.0
    mx_sum, my_sum, mz_sum = 0.0, 0.0, 0.0

    for u in prange(n):
        hx, hy, hz = local_field(u, spins, nbr_idx, nbr_Jmat, deg)
        sx, sy, sz = spins[u, 0], spins[u, 1], spins[u, 2]
        proj = sx * ax + sy * ay + sz * az
        e_sum += -0.5 * (sx * hx + sy * hy + sz * hz) - k_aniso * proj * proj

        mx_sum += sx
        my_sum += sy
        mz_sum += sz

    return e_sum, mx_sum, my_sum, mz_sum


def main() -> None:
    t0 = time.time()
    i0 = 0
    with open(cfg.PAIRS_JSON, "r") as f:
        pairs_data = json.load(f)

    method_tag = pairs_data.get("method", "unknown")
    elem = pairs_data["mag_element"].lower()
    supercell = (cfg.MC_L, cfg.MC_L, cfg.MC_L)
    out_csv = join(cfg.PROJECT_DIR, f"{elem}_mc_cpu_{method_tag}_{cfg.MC_SCAN_MODE}_L{cfg.MC_L}.csv")

    nbr_idx, nbr_Jmat, deg, site_groups = build_neighbor_lists(pairs_data, supercell)
    n_spins = len(deg)
    n_sub = pairs_data["n_sublattices"]

    ref_moms = np.array(pairs_data["mag_moments"], dtype=np.float64)
    sub_mags = np.linalg.norm(ref_moms, axis=1)
    mean_moment_ub = float(np.mean(sub_mags))
    ref_dirs = ref_moms / sub_mags[:, None]

    # Sublattice signs (+1 / -1) relative to sublattice 0 for the staggered Neel order parameter
    signs = np.where(ref_dirs @ ref_dirs[i0] >= 0.0, 1.0, -1.0)
    spin_lengths = np.ones(n_spins, dtype=np.float64)

    # Uniaxial anisotropy axis
    ax_vec = np.array(ref_dirs[i0] if cfg.MC_ANISO_AXIS == "auto" else cfg.MC_ANISO_AXIS, dtype=np.float64)
    ax_vec /= np.linalg.norm(ax_vec)
    ax, ay, az = (float(c) for c in ax_vec)

    # Initialize spin configuration (from DFT magnetic ground state or random paramagnetic state)
    spins = np.zeros((n_spins, 3), dtype=np.float64)
    if cfg.MC_INIT_ORDER == "from_json":
        for u in range(n_spins):
            spins[u] = ref_dirs[u % n_sub]
    else:
        for u in range(n_spins):
            v = np.random.normal(size=3)
            spins[u] = v / np.linalg.norm(v)

    # Construct temperature schedule (heating or cooling)
    t_step = getattr(cfg, "MC_T_STEP", None)
    if t_step is not None and t_step > 0:
        if cfg.MC_SCAN_MODE == "heating":
            temps = np.arange(cfg.MC_T_MIN, cfg.MC_T_MAX + 0.5 * t_step, t_step)
        else:
            temps = np.arange(cfg.MC_T_MAX, cfg.MC_T_MIN - 0.5 * t_step, -t_step)
    else:
        if cfg.MC_SCAN_MODE == "heating":
            temps = np.linspace(cfg.MC_T_MIN, cfg.MC_T_MAX, cfg.MC_T_STEPS)
        else:
            temps = np.linspace(cfg.MC_T_MAX, cfg.MC_T_MIN, cfg.MC_T_STEPS)

    # Low-temperature pre-equilibration when heating from an ordered initial state
    if cfg.MC_SCAN_MODE == "heating" and cfg.MC_INIT_ORDER == "from_json":
        beta_init = 1.0 / (KB_MEV * 0.05)
        for _ in range(1000):
            for grp in site_groups:
                sweep_sublattice(grp, spins, spin_lengths, nbr_idx, nbr_Jmat, deg, beta_init, cfg.MC_K_ANISO_MEV, ax, ay, az, False)
            for _ in range(cfg.MC_OVER_RELAX):
                for grp in site_groups:
                    sweep_sublattice(grp, spins, spin_lengths, nbr_idx, nbr_Jmat, deg, beta_init, cfg.MC_K_ANISO_MEV, ax, ay, az, True)

    print(f"[MC CPU] Exchange method: '{method_tag}' | Element: {pairs_data['mag_element']} (L={cfg.MC_L}, {n_spins} spins, mode: {cfg.MC_SCAN_MODE})")
    print(f"[MC CPU] Mean magnetic moment = {mean_moment_ub:.4f} uB (Mx, My, Mz reported in uB/atom)")
    print(f"{'T(K)':>7} {'Mx(uB)':>8} {'My(uB)':>8} {'Mz(uB)':>8} {'E(meV)':>9} {'Cv':>7} {'M_stag':>8} {'Binder_U4':>10}")
    print("-" * 74)

    headers = [
        "Temperature(K)", "Mx_avg(uB)", "My_avg(uB)", "Mz_avg(uB)",
        "Chi_x", "Chi_y", "Chi_z", "Chi_stag",
        "Energy_avg(meV)", "Cv", "M_staggered", "Binder_U4",
    ]

    with open(out_csv, mode="w", newline="") as csv_f:
        writer = csv.writer(csv_f)
        writer.writerow(headers)

        for T in temps:
            beta = 1.0 / (KB_MEV * T)
            # Thermalization sweeps
            for _ in range(cfg.MC_THERM):
                for grp in site_groups:
                    sweep_sublattice(grp, spins, spin_lengths, nbr_idx, nbr_Jmat, deg, beta, cfg.MC_K_ANISO_MEV, ax, ay, az, False)
                for _ in range(cfg.MC_OVER_RELAX):
                    for grp in site_groups:
                        sweep_sublattice(grp, spins, spin_lengths, nbr_idx, nbr_Jmat, deg, beta, cfg.MC_K_ANISO_MEV, ax, ay, az, True)

            # Production measurement sweeps
            e1 = e2 = mx1 = mx2 = my1 = my2 = mz1 = mz2 = ms1 = ms2 = ms4 = 0.0
            n_samples = 0

            for m_step in range(cfg.MC_MEAS):
                for grp in site_groups:
                    sweep_sublattice(grp, spins, spin_lengths, nbr_idx, nbr_Jmat, deg, beta, cfg.MC_K_ANISO_MEV, ax, ay, az, False)
                for _ in range(cfg.MC_OVER_RELAX):
                    for grp in site_groups:
                        sweep_sublattice(grp, spins, spin_lengths, nbr_idx, nbr_Jmat, deg, beta, cfg.MC_K_ANISO_MEV, ax, ay, az, True)

                if m_step % cfg.MC_MEAS_STRIDE == 0:
                    E, mx_tot, my_tot, mz_tot = measure_observables(
                        spins, nbr_idx, nbr_Jmat, deg, cfg.MC_K_ANISO_MEV, ax, ay, az
                    )
                    mx_s = abs(mx_tot) / n_spins
                    my_s = abs(my_tot) / n_spins
                    mz_s = abs(mz_tot) / n_spins

                    sub_m = spins.reshape(-1, n_sub, 3).mean(axis=0)
                    L_vec = (sub_m * signs[:, None]).mean(axis=0)
                    ms_sq = float(np.dot(L_vec, L_vec))
                    ms_s = np.sqrt(ms_sq)

                    e1 += E; e2 += E * E
                    mx1 += mx_s; mx2 += mx_s * mx_s
                    my1 += my_s; my2 += my_s * my_s
                    mz1 += mz_s; mz2 += mz_s * mz_s
                    ms1 += ms_s; ms2 += ms_sq; ms4 += ms_sq * ms_sq
                    n_samples += 1

            # Ensemble averages and thermodynamic response functions
            inv_m = 1.0 / n_samples
            e_avg, e2_avg = e1 * inv_m, e2 * inv_m
            mx_avg, mx2_avg = mx1 * inv_m, mx2 * inv_m
            my_avg, my2_avg = my1 * inv_m, my2 * inv_m
            mz_avg, mz2_avg = mz1 * inv_m, mz2 * inv_m
            ms_avg, ms2_avg, ms4_avg = ms1 * inv_m, ms2 * inv_m, ms4 * inv_m

            cv = (e2_avg - e_avg**2) / (n_spins * (KB_MEV * T)**2)
            chi_x = n_spins * (mx2_avg - mx_avg**2) / (KB_MEV * T)
            chi_y = n_spins * (my2_avg - my_avg**2) / (KB_MEV * T)
            chi_z = n_spins * (mz2_avg - mz_avg**2) / (KB_MEV * T)
            chi_stag = n_spins * (ms2_avg - ms_avg**2) / (KB_MEV * T)
            binder_u4 = 1.0 - ms4_avg / (3.0 * (ms2_avg**2 + 1e-16))
            e_per_spin = e_avg / n_spins

            mx_ub = mx_avg * mean_moment_ub
            my_ub = my_avg * mean_moment_ub
            mz_ub = mz_avg * mean_moment_ub

            print(f"{T:7.2f} {mx_ub:8.5f} {my_ub:8.5f} {mz_ub:8.5f} {e_per_spin:9.4f} {cv:7.3f} {ms_avg:8.4f} {binder_u4:10.4f}")
            writer.writerow([
                round(T, 3), round(mx_ub, 6), round(my_ub, 6), round(mz_ub, 6),
                round(chi_x, 5), round(chi_y, 5), round(chi_z, 5), round(chi_stag, 5),
                round(e_per_spin, 6), round(cv, 5), round(ms_avg, 6), round(binder_u4, 6),
            ])
            csv_f.flush()

    print(f"\n[MC CPU] Completed in {time.time() - t0:.2f} s! Results saved to {out_csv}.")


if __name__ == "__main__":
    main()

