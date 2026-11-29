#!/usr/bin/env python3
"""
analyze_binder.py — Precise determination of the Neel temperature (T_N)
from the fourth-order Binder cumulant crossing U4(L1) = U4(L2).
"""

import glob
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import config as cfg


def find_csv_for_L(L_val: int) -> str:
    """Locate the most recent Monte Carlo CSV output file for a given lattice size L."""
    elem = cfg.MAG_ELEMENT.lower()
    files = glob.glob(os.path.join(cfg.PROJECT_DIR, f"{elem}_mc_*_L{L_val}.csv"))
    if not files:
        files = glob.glob(os.path.join(cfg.PROJECT_DIR, f"*_mc_*_L{L_val}.csv"))
    if not files:
        raise FileNotFoundError(
            f"No Monte Carlo CSV file found in '{cfg.PROJECT_DIR}' for L={L_val}!"
        )
    return max(files, key=os.path.getmtime)


def load_sorted_mc(csv_path: str) -> np.ndarray:
    """Load Monte Carlo CSV data via NumPy, filter out T <= 0.05 K, and sort by ascending temperature."""
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    data = data[data["TemperatureK"] > 0.05]
    order = np.argsort(data["TemperatureK"])
    return data[order]


def main() -> None:
    user_args = [a for a in sys.argv[1:] if not os.path.isdir(a)]
    if len(user_args) >= 2:
        arg1, arg2 = user_args[0], user_args[1]
        file_1 = arg1 if os.path.isfile(arg1) else find_csv_for_L(int(arg1.lstrip("L")))
        file_2 = arg2 if os.path.isfile(arg2) else find_csv_for_L(int(arg2.lstrip("L")))
    else:
        elem = cfg.MAG_ELEMENT.lower()
        all_files = sorted(
            glob.glob(os.path.join(cfg.PROJECT_DIR, f"{elem}_mc_*_L*.csv")),
            key=os.path.getmtime,
        )
        if len(all_files) < 2:
            raise FileNotFoundError(
                "At least 2 MC CSV files with different lattice sizes L are required for Binder analysis.\n"
                "Usage: python main.py LaNiSbO --binder 10 12"
            )
        file_1, file_2 = all_files[-2], all_files[-1]

    print("=== Binder Cumulant U4 Crossing Analysis for Neel Temperature ===")
    print(f"  File 1 (smaller L): {file_1}")
    print(f"  File 2 (larger L):  {file_2}")

    d1 = load_sorted_mc(file_1)
    d2 = load_sorted_mc(file_2)

    T1, U1, Cv1 = d1["TemperatureK"], d1["Binder_U4"], d1["Cv"]
    T2, U2, Cv2 = d2["TemperatureK"], d2["Binder_U4"], d2["Cv"]

    # Reference temperature estimated from the specific heat Cv(T) peak
    t_peak_cv = 0.5 * (float(T1[int(np.argmax(Cv1))]) + float(T2[int(np.argmax(Cv2))]))
    t_min_common = max(float(T1.min()), float(T2.min()))
    t_max_common = min(float(T1.max()), float(T2.max()))

    # Interpolate U4(T) onto a fine uniform temperature grid to locate crossings
    T_grid = np.linspace(t_min_common, t_max_common, 2000)
    U1_interp = np.interp(T_grid, T1, U1)
    U2_interp = np.interp(T_grid, T2, U2)
    diff = U1_interp - U2_interp

    sign_changes = np.where(np.diff(np.sign(diff)) != 0)[0]
    roots = []
    for idx in sign_changes:
        t_a, t_b = T_grid[idx], T_grid[idx + 1]
        d_a, d_b = diff[idx], diff[idx + 1]
        t_root = t_a - d_a * (t_b - t_a) / (d_b - d_a)
        roots.append(float(t_root))

    print("\n" + "=" * 62)
    if len(roots) > 0:
        # Select the crossing closest to the specific heat peak
        T_N = min(roots, key=lambda r: abs(r - t_peak_cv))
        U_crit = float(np.interp(T_N, T_grid, U2_interp))

        print(f"  Specific heat Cv(T) peak guide:    ~ {t_peak_cv:7.2f} K")
        print(f"  [RESULT] Neel temperature:         T_N = {T_N:7.3f} K")
        print(f"  [RESULT] Critical Binder cumulant: U4* = {U_crit:7.4f}")
        print(f"  [REF]    3D Heisenberg: U4* ~ 0.622 | 3D Ising: U4* ~ 0.466")

        # Plot finite-size scaling crossing
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(T1, U1, "o-", markersize=3.5, linewidth=1.4, label=os.path.basename(file_1))
        ax.plot(T2, U2, "s-", markersize=3.5, linewidth=1.4, label=os.path.basename(file_2))
        ax.axvline(
            T_N,
            color="red",
            linestyle="--",
            alpha=0.8,
            label=f"$T_N = {T_N:.2f}$ K ($U_4^* = {U_crit:.3f}$)",
        )
        ax.scatter([T_N], [U_crit], color="red", zorder=5, s=50)
        ax.set_xlabel("Temperature $T$ (K)", fontsize=11)
        ax.set_ylabel("Binder Cumulant $U_4$", fontsize=11)
        ax.set_title(
            f"Finite-Size Scaling of $U_4(T)$ for {cfg.MAG_ELEMENT}",
            fontsize=12,
            fontweight="bold",
        )
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=9.5)
        plt.tight_layout()

        out_png = os.path.join(cfg.PROJECT_DIR, f"{cfg.MAG_ELEMENT.lower()}_binder_crossing.png")
        plt.savefig(out_png, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  Crossing plot saved to:            {out_png}")
    else:
        print(
            f"  [WARNING] No U4 crossing found in the interval [{t_min_common:.1f}, {t_max_common:.1f}] K."
        )
        print(f"  Specific heat Cv peak is located at T ~ {t_peak_cv:.2f} K.")
    print("=" * 62)


if __name__ == "__main__":
    main()

