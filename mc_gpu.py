#!/usr/bin/env python3
"""
mc_gpu.py — CUDA Graph-accelerated classical Monte Carlo spin simulation (float64)
supporting the full 3x3 exchange tensor J^{ab}, Dzyaloshinskii-Moriya interaction (DMI),
single-ion uniaxial anisotropy, Metropolis updates, and microcanonical over-relaxation.

Spin Hamiltonian convention (normalized spins |S_i| = 1):
    H = -sum_{<i,j>} S_i^T * J_ij * S_j - K sum_i (S_i · a)^2
"""

import csv
import json
import time
from os.path import join
import numpy as np
import cupy as cp
import config as cfg

# Boltzmann constant in meV/K
KB_MEV = 0.08617333262

_CUDA_CODE = r'''
extern "C" {

// Fast stateless-style 32-bit PCG hash generator for per-spin RNG streams
__device__ __forceinline__ unsigned int pcg_hash(unsigned int& state) {
    state = state * 747796405u + 2891336453u;
    unsigned int word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

__device__ __forceinline__ double rand_uniform(unsigned int& state) {
    return (double)pcg_hash(state) * 2.3283064365386963e-10;
}

// Parallel sublattice sweep kernel (do_overrelax == 0: Metropolis; == 1: Over-relaxation)
__global__ void sweep_group_kernel(
    const int* __restrict__ group_sites, int n_group,
    double* __restrict__ spins, const double* __restrict__ spin_lengths,
    const int* __restrict__ nbr_idx, const double* __restrict__ nbr_Jmat,
    const int* __restrict__ deg, int max_deg,
    const double* __restrict__ beta_ptr, double k_aniso,
    double ax, double ay, double az, int do_overrelax,
    unsigned int* __restrict__ rng_states
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_group) return;

    int u = group_sites[tid];
    double s_len = spin_lengths[u];
    double sx = spins[u * 3 + 0];
    double sy = spins[u * 3 + 1];
    double sz = spins[u * 3 + 2];

    // Accumulate local effective field h_u = sum_v J_{uv} * S_v
    double hx = 0.0, hy = 0.0, hz = 0.0;
    int d_cnt = deg[u];
    int base = u * max_deg;

    for (int k = 0; k < d_cnt; ++k) {
        int v = nbr_idx[base + k];
        int m_off = (base + k) * 9;
        double vsx = spins[v * 3 + 0];
        double vsy = spins[v * 3 + 1];
        double vsz = spins[v * 3 + 2];

        hx += nbr_Jmat[m_off + 0] * vsx + nbr_Jmat[m_off + 1] * vsy + nbr_Jmat[m_off + 2] * vsz;
        hy += nbr_Jmat[m_off + 3] * vsx + nbr_Jmat[m_off + 4] * vsy + nbr_Jmat[m_off + 5] * vsz;
        hz += nbr_Jmat[m_off + 6] * vsx + nbr_Jmat[m_off + 7] * vsy + nbr_Jmat[m_off + 8] * vsz;
    }

    double beta = beta_ptr[0];
    unsigned int st = rng_states[u];

    if (do_overrelax == 1) {
        // Microcanonical spin reflection across local effective field h_u
        double h2 = hx * hx + hy * hy + hz * hz;
        if (h2 > 1e-12) {
            double dot = (sx * hx + sy * hy + sz * hz) / h2;
            double nx = 2.0 * dot * hx - sx;
            double ny = 2.0 * dot * hy - sy;
            double nz = 2.0 * dot * hz - sz;

            double proj_old = sx * ax + sy * ay + sz * az;
            double proj_new = nx * ax + ny * ay + nz * az;
            double de_aniso = -k_aniso * (proj_new * proj_new - proj_old * proj_old);

            if (de_aniso <= 0.0 || rand_uniform(st) < exp(-beta * de_aniso)) {
                spins[u * 3 + 0] = nx;
                spins[u * 3 + 1] = ny;
                spins[u * 3 + 2] = nz;
            }
        }
    } else {
        // Marsaglia uniform random unit vector sampling on S^2
        double u1, u2, s2;
        while (true) {
            u1 = 2.0 * rand_uniform(st) - 1.0;
            u2 = 2.0 * rand_uniform(st) - 1.0;
            s2 = u1 * u1 + u2 * u2;
            if (s2 < 1.0) break;
        }
        double factor = 2.0 * sqrt(1.0 - s2);
        double nx = u1 * factor * s_len;
        double ny = u2 * factor * s_len;
        double nz = (1.0 - 2.0 * s2) * s_len;

        double proj_old = sx * ax + sy * ay + sz * az;
        double proj_new = nx * ax + ny * ay + nz * az;
        double e_old = -(sx * hx + sy * hy + sz * hz) - k_aniso * proj_old * proj_old;
        double e_new = -(nx * hx + ny * hy + nz * nz) - k_aniso * proj_new * proj_new;
        double de = e_new - e_old;

        if (de <= 0.0 || rand_uniform(st) < exp(-beta * de)) {
            spins[u * 3 + 0] = nx;
            spins[u * 3 + 1] = ny;
            spins[u * 3 + 2] = nz;
        }
    }
    rng_states[u] = st;
}

// Per-site energy and magnetization measurement kernel
__global__ void measure_kernel(
    int n_spins, const double* __restrict__ spins,
    const int* __restrict__ nbr_idx, const double* __restrict__ nbr_Jmat,
    const int* __restrict__ deg, int max_deg,
    double k_aniso, double ax, double ay, double az,
    double* __restrict__ e_out, double* __restrict__ mx_out,
    double* __restrict__ my_out, double* __restrict__ mz_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_spins) return;

    double sx = spins[i * 3 + 0];
    double sy = spins[i * 3 + 1];
    double sz = spins[i * 3 + 2];

    double hx = 0.0, hy = 0.0, hz = 0.0;
    int d_cnt = deg[i];
    int base = i * max_deg;
    for (int k = 0; k < d_cnt; ++k) {
        int v = nbr_idx[base + k];
        int m_off = (base + k) * 9;
        double vsx = spins[v * 3 + 0];
        double vsy = spins[v * 3 + 1];
        double vsz = spins[v * 3 + 2];

        hx += nbr_Jmat[m_off + 0] * vsx + nbr_Jmat[m_off + 1] * vsy + nbr_Jmat[m_off + 2] * vsz;
        hy += nbr_Jmat[m_off + 3] * vsx + nbr_Jmat[m_off + 4] * vsy + nbr_Jmat[m_off + 5] * vsz;
        hz += nbr_Jmat[m_off + 6] * vsx + nbr_Jmat[m_off + 7] * vsy + nbr_Jmat[m_off + 8] * vsz;
    }

    double proj = sx * ax + sy * ay + sz * az;
    e_out[i] = -0.5 * (sx * hx + sy * hy + sz * hz) - k_aniso * proj * proj;
    mx_out[i] = sx;
    my_out[i] = sy;
    mz_out[i] = sz;
}

}
'''

_mod = cp.RawModule(code=_CUDA_CODE)
_sweep_raw = _mod.get_function("sweep_group_kernel")
_measure_raw = _mod.get_function("measure_kernel")


def build_neighbor_lists_gpu(pairs_data: dict, sc_dims: tuple[int, int, int]):
    """
    Construct periodic supercell neighbor tables, flattened 3x3 interaction matrices,
    and greedy graph-colored site groups uploaded to GPU memory.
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
    nbr_Jmat = np.zeros((n_spins, max_deg, 9), dtype=np.float64)
    deg = np.zeros(n_spins, dtype=np.int32)

    for u in range(n_spins):
        deg[u] = len(bonds[u])
        for k, (v, mat) in enumerate(bonds[u]):
            nbr_idx[u, k] = v
            nbr_Jmat[u, k] = mat.ravel()

    # Greedy graph coloring for conflict-free GPU sublattice sweeps
    colors = np.full(n_spins, -1, dtype=np.int32)
    for u in range(n_spins):
        used = {colors[v] for (v, _) in bonds[u] if colors[v] != -1}
        c = 0
        while c in used:
            c += 1
        colors[u] = c

    n_colors = int(colors.max()) + 1
    site_groups = [cp.asarray(np.flatnonzero(colors == c), dtype=cp.int32) for c in range(n_colors)]

    return (
        cp.asarray(nbr_idx),
        cp.asarray(nbr_Jmat),
        cp.asarray(deg),
        max_deg,
        site_groups,
    )


def main() -> None:
    t0 = time.time()
    i0, i1, i2, i3 = 0, 1, 2, 3
    with open(cfg.PAIRS_JSON, "r") as f:
        pairs_data = json.load(f)

    method_tag = pairs_data.get("method", "unknown")
    elem = pairs_data["mag_element"].lower()
    supercell = (cfg.MC_L, cfg.MC_L, cfg.MC_L)
    out_csv = join(cfg.PROJECT_DIR, f"{elem}_mc_gpu_{method_tag}_{cfg.MC_SCAN_MODE}_L{cfg.MC_L}.csv")

    nbr_idx, nbr_Jmat, deg, max_deg, site_groups = build_neighbor_lists_gpu(pairs_data, supercell)
    n_spins = len(deg)
    n_sub = pairs_data["n_sublattices"]
    n_cells = n_spins // n_sub

    ref_moms = np.array(pairs_data["mag_moments"], dtype=np.float64)
    sub_mags = np.linalg.norm(ref_moms, axis=1)
    mean_moment_ub = float(np.mean(sub_mags))
    ref_dirs = ref_moms / sub_mags[:, None]

    # Sublattice signs (+1 / -1) relative to sublattice 0 for the staggered Neel vector
    signs = np.where(ref_dirs @ ref_dirs[i0] >= 0.0, 1.0, -1.0)

    spin_lengths = cp.ones(n_spins, dtype=cp.float64)
    rng_states = cp.asarray(np.random.randint(1, 2**31 - 1, size=n_spins, dtype=np.uint32))
    beta_gpu = cp.ones(1, dtype=cp.float64)

    # Uniaxial anisotropy axis
    ax_vec = np.array(ref_dirs[i0] if cfg.MC_ANISO_AXIS == "auto" else cfg.MC_ANISO_AXIS, dtype=np.float64)
    ax_vec /= np.linalg.norm(ax_vec)
    ax, ay, az = (float(c) for c in ax_vec)

    # Initialize spin configuration (from DFT magnetic order or random paramagnetic state)
    spins_cpu = np.zeros((n_spins, 3), dtype=np.float64)
    if cfg.MC_INIT_ORDER == "from_json":
        for u in range(n_spins):
            spins_cpu[u] = ref_dirs[u % n_sub]
    else:
        for u in range(n_spins):
            v = np.random.normal(size=3)
            spins_cpu[u] = v / np.linalg.norm(v)
    spins = cp.asarray(spins_cpu, dtype=cp.float64)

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

    threads = 256
    blocks_all = (n_spins + threads - 1) // threads
    group_launches = [(grp, len(grp), (len(grp) + threads - 1) // threads) for grp in site_groups]

    e_arr = cp.empty(n_spins, dtype=cp.float64)
    mx_arr = cp.empty(n_spins, dtype=cp.float64)
    my_arr = cp.empty(n_spins, dtype=cp.float64)
    mz_arr = cp.empty(n_spins, dtype=cp.float64)
    obs_buf = cp.empty(4 + 3 * n_sub, dtype=cp.float64)

    # Warm-up kernel launches before CUDA Graph capture
    k_an = np.float64(cfg.MC_K_ANISO_MEV)
    grp0, ng0, blk0 = group_launches[i0]
    _sweep_raw((blk0,), (threads,), (grp0, ng0, spins, spin_lengths, nbr_idx, nbr_Jmat, deg, max_deg, beta_gpu, k_an, ax, ay, az, 0, rng_states))
    _measure_raw((blocks_all,), (threads,), (n_spins, spins, nbr_idx, nbr_Jmat, deg, max_deg, k_an, ax, ay, az, e_arr, mx_arr, my_arr, mz_arr))
    cp.cuda.Device().synchronize()

    # Capture full sweep (Metropolis + over-relaxation) and measurement graphs on GPU
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        stream.begin_capture()
        for grp, n_g, blk in group_launches:
            _sweep_raw((blk,), (threads,), (grp, n_g, spins, spin_lengths, nbr_idx, nbr_Jmat, deg, max_deg, beta_gpu, k_an, ax, ay, az, 0, rng_states))
        for _ in range(cfg.MC_OVER_RELAX):
            for grp, n_g, blk in group_launches:
                _sweep_raw((blk,), (threads,), (grp, n_g, spins, spin_lengths, nbr_idx, nbr_Jmat, deg, max_deg, beta_gpu, k_an, ax, ay, az, 1, rng_states))
        sweep_graph = stream.end_capture()

        stream.begin_capture()
        _measure_raw((blocks_all,), (threads,), (n_spins, spins, nbr_idx, nbr_Jmat, deg, max_deg, k_an, ax, ay, az, e_arr, mx_arr, my_arr, mz_arr))
        obs_buf[i0] = cp.sum(e_arr)
        obs_buf[i1] = cp.sum(mx_arr)
        obs_buf[i2] = cp.sum(my_arr)
        obs_buf[i3] = cp.sum(mz_arr)
        obs_buf[4:] = cp.mean(spins.reshape(n_cells, n_sub, 3), axis=0).ravel()
        measure_graph = stream.end_capture()

    # Low-temperature pre-equilibration when heating from an ordered initial state
    if cfg.MC_SCAN_MODE == "heating" and cfg.MC_INIT_ORDER == "from_json":
        beta_gpu.fill(1.0 / (KB_MEV * 0.05))
        stream.synchronize()
        for _ in range(1000):
            sweep_graph.launch(stream=stream)
        stream.synchronize()

    print(f"[MC GPU] Exchange method: '{method_tag}' | Element: {pairs_data['mag_element']} (L={cfg.MC_L}, {n_spins} spins, mode: {cfg.MC_SCAN_MODE})")
    print(f"[MC GPU] Mean magnetic moment = {mean_moment_ub:.4f} uB (Mx, My, Mz reported in uB/atom)")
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
            beta_gpu.fill(1.0 / (KB_MEV * T))
            stream.synchronize()

            # Thermalization sweeps
            for _ in range(cfg.MC_THERM):
                sweep_graph.launch(stream=stream)

            # Production measurement sweeps
            e1 = e2 = mx1 = mx2 = my1 = my2 = mz1 = mz2 = ms1 = ms2 = ms4 = 0.0
            n_samples = 0

            for m_step in range(cfg.MC_MEAS):
                sweep_graph.launch(stream=stream)
                if m_step % cfg.MC_MEAS_STRIDE == 0:
                    measure_graph.launch(stream=stream)
                    stream.synchronize()

                    obs_cpu = cp.asnumpy(obs_buf)
                    E = float(obs_cpu[i0])
                    mx_s = abs(float(obs_cpu[i1])) / n_spins
                    my_s = abs(float(obs_cpu[i2])) / n_spins
                    mz_s = abs(float(obs_cpu[i3])) / n_spins

                    sub_m = obs_cpu[4:].reshape(n_sub, 3)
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

    print(f"\n[MC GPU] Completed in {time.time() - t0:.2f} s! Results saved to {out_csv}.")


if __name__ == "__main__":
    main()

