#!/usr/bin/env python3
"""
plot_thermo.py — Four-panel thermodynamic visualization and automated critical temperature
(T_N / T_C) estimation from Monte Carlo simulation CSV results.
"""

import glob
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import config as cfg


def find_latest_mc_csv() -> str:
    """Locate the most recent Monte Carlo CSV output file for the active magnetic element."""
    elem = cfg.MAG_ELEMENT.lower()
    pattern = os.path.join(cfg.PROJECT_DIR, f"{elem}_mc_*_L{cfg.MC_L}.csv")
    files = glob.glob(pattern)
    if not files:
        files = glob.glob(os.path.join(cfg.PROJECT_DIR, f"{elem}_mc_*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No Monte Carlo CSV result files found matching '{pattern}'. Run mc_gpu.py or mc_cpu.py first."
        )
    return max(files, key=os.path.getmtime)


def main() -> None:
    i0 = 0
    user_files = [a for a in sys.argv[1:] if os.path.isfile(a)]
    csv_path = user_files[i0] if user_files else find_latest_mc_csv()

    print(f"[Plot] Reading Monte Carlo data from: {csv_path}")

    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    order = np.argsort(data["TemperatureK"])
    data = data[order]

    T = data["TemperatureK"]
    mx = data["Mx_avguB"]
    my = data["My_avguB"]
    mz = data["Mz_avguB"]
    chi_stag = data["Chi_stag"]
    cv = data["Cv"]
    m_stag = data["M_staggered"]
    binder = data["Binder_U4"]

    # Adaptive marker size to prevent overcrowding on dense temperature grids (>80 points)
    ms_main = 3.8 if len(T) <= 80 else 2.0
    ms_sub = 3.2 if len(T) <= 80 else 1.8

    idx_cv = int(np.argmax(cv))
    idx_chi = int(np.argmax(chi_stag))
    t_neel_cv = float(T[idx_cv])
    t_neel_chi = float(T[idx_chi])
    t_neel_avg = 0.5 * (t_neel_cv + t_neel_chi)

    print("\n" + "=" * 62)
    print(f" MAGNETIC PHASE TRANSITION SUMMARY FOR {cfg.MAG_ELEMENT} (L = {cfg.MC_L})")
    print("=" * 62)
    print(f"  Specific heat Cv(T) peak:            T_N = {t_neel_cv:6.2f} K  (Cv_max = {cv[idx_cv]:.3f})")
    print(f"  Staggered susceptibility Chi_stag:   T_N = {t_neel_chi:6.2f} K  (Chi_max = {chi_stag[idx_chi]:.3f})")
    print(f"  Mean transition temperature:         T_N = {t_neel_avg:6.2f} K")
    print(f"  Low-T canting (T={T[i0]:.1f} K):            Mx = {mx[i0]:.5f} uB, My = {my[i0]:.5f} uB, Mz = {mz[i0]:.5f} uB")
    print("=" * 62 + "\n")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    fig.suptitle(
        f"Magnetic Thermodynamics of {cfg.MAG_ELEMENT} (L={cfg.MC_L}, $T_N \\approx {t_neel_avg:.1f}$ K)\n"
        f"[{os.path.basename(csv_path)}]",
        fontsize=12.5,
        fontweight="bold",
    )
    (ax1, ax2), (ax3, ax4) = axes

    # Panel 1: Staggered order parameter M_staggered and Binder cumulant U4
    l1 = ax1.plot(
        T, m_stag, "o-", color="#1f77b4", markersize=ms_main, linewidth=1.5, label="$M_{\\mathrm{stag}}$ (norm.)"
    )
    ax1.axvline(t_neel_avg, color="gray", linestyle="--", alpha=0.7)
    ax1.set_ylabel("Order Parameter $M_{\\mathrm{stag}}$", color="#1f77b4", fontsize=11)
    ax1.set_ylim(-0.05, 1.08)
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(
        T, binder, "s--", color="#2ca02c", markersize=ms_sub, linewidth=1.2, alpha=0.85, label="Binder Cumulant $U_4$"
    )
    ax1_r.set_ylabel("Binder Cumulant $U_4$", color="#2ca02c", fontsize=11)
    ax1_r.set_ylim(-0.1, 0.75)

    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=9.5)
    ax1.set_title("Staggered Order Parameter & Binder Cumulant", fontsize=11)

    # Panel 2: Magnetic specific heat Cv(T)
    ax2.plot(T, cv, "o-", color="#d62728", markersize=ms_main, linewidth=1.5, label="$C_v(T)$")
    ax2.axvline(t_neel_cv, color="#d62728", linestyle="--", alpha=0.7, label=f"$C_v$ Peak: {t_neel_cv:.1f} K")
    ax2.set_ylabel("Specific Heat $C_v$ ($k_B$/spin)", fontsize=11)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=9.5)
    ax2.set_title("Magnetic Specific Heat", fontsize=11)

    # Panel 3: Staggered antiferromagnetic susceptibility Chi_stag(T)
    ax3.plot(T, chi_stag, "o-", color="#9467bd", markersize=ms_main, linewidth=1.5, label="$\\chi_{\\mathrm{stag}}(T)$")
    ax3.axvline(t_neel_chi, color="#9467bd", linestyle="--", alpha=0.7, label=f"$\\chi$ Peak: {t_neel_chi:.1f} K")
    ax3.set_xlabel("Temperature $T$ (K)", fontsize=11)
    ax3.set_ylabel("Susceptibility $\\chi_{\\mathrm{stag}}$", fontsize=11)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="upper right", fontsize=9.5)
    ax3.set_title("Antiferromagnetic Susceptibility", fontsize=11)

    # Panel 4: Weak ferromagnetism / DMI-induced spin canting Mx, My, Mz (uB/atom)
    ax4.plot(T, mx, "o-", markersize=ms_sub, linewidth=1.3, label="$M_x$ ($\\mu_B$)")
    ax4.plot(T, my, "s-", markersize=ms_sub, linewidth=1.3, label="$M_y$ ($\\mu_B$)")
    ax4.plot(T, mz, "^-", markersize=ms_sub, linewidth=1.3, label="$M_z$ ($\\mu_B$)")
    ax4.axvline(t_neel_avg, color="gray", linestyle="--", alpha=0.7)
    ax4.set_xlabel("Temperature $T$ (K)", fontsize=11)
    ax4.set_ylabel("Net Magnetization ($\\mu_B$/atom)", fontsize=11)
    ax4.grid(True, linestyle=":", alpha=0.6)
    ax4.legend(loc="upper right", fontsize=9.5)
    ax4.set_title("Weak Ferromagnetism (DMI Spin Canting)", fontsize=11)

    plt.tight_layout()
    out_png = os.path.splitext(csv_path)[i0] + ".png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"[Plot] Thermodynamic summary plot saved to: {out_png}")
    plt.close(fig)


if __name__ == "__main__":
    main()

