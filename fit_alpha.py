#!/usr/bin/env python3
"""
fit_alpha.py — Numerical extraction of the critical specific heat exponent alpha
by fitting C_v(t) = A * (t^(-alpha) - 1) / alpha + B around the Neel temperature T_N.
"""

import glob
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import config as cfg


def find_latest_mc_csv() -> str:
    """Locate the most recent Monte Carlo CSV output file for the active magnetic element."""
    elem = cfg.MAG_ELEMENT.lower()
    files = glob.glob(os.path.join(cfg.PROJECT_DIR, f"{elem}_mc_*_L{cfg.MC_L}.csv"))
    if not files:
        files = glob.glob(os.path.join(cfg.PROJECT_DIR, f"{elem}_mc_*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No Monte Carlo CSV result files found in '{cfg.PROJECT_DIR}'."
        )
    return max(files, key=os.path.getmtime)


def critical_cv_model(t: np.ndarray, A: float, alpha: float, B: float) -> np.ndarray:
    """Regularized power-law scaling ansatz for specific heat: C_v(t) = A * (t^(-alpha) - 1) / alpha + B."""
    t_safe = np.maximum(t, 1e-12)
    if abs(alpha) < 1e-6:
        return -A * np.log(t_safe) + B
    return A * (np.power(t_safe, -alpha) - 1.0) / alpha + B


def main() -> None:
    i0, i1 = 0, 1
    csv_path = find_latest_mc_csv()
    user_tn = None

    for arg in sys.argv[1:]:
        if os.path.isdir(arg):
            continue
        if os.path.isfile(arg):
            csv_path = arg
        else:
            try:
                user_tn = float(arg)
            except ValueError:
                pass

    print("=== Critical Specific Heat Exponent Analysis (Fit Alpha) ===")
    print(f"[INFO] Input data file: {csv_path}")

    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    data = data[data["TemperatureK"] > 0.05]
    data = data[np.argsort(data["TemperatureK"])]

    T = data["TemperatureK"]
    Cv = data["Cv"]

    max_idx = int(np.argmax(Cv))
    t_peak_cv = float(T[max_idx])
    T_N = user_tn if user_tn is not None else t_peak_cv

    print(f"[INFO] Specific heat peak Cv = {Cv[max_idx]:.4f} k_B/spin at T = {t_peak_cv:.2f} K")
    if user_tn is not None:
        print(f"[INFO] Using user-supplied critical temperature: T_N = {T_N:.3f} K")
    else:
        print(f"[INFO] Using Cv peak position as critical temperature: T_N = {T_N:.2f} K")

    # Reduced temperature window 0.025 < |T - T_N| / T_N < 0.25 (avoids finite-size rounding near T_N)
    t_all = np.abs(T - T_N) / T_N
    mask_fit = (t_all > 0.025) & (t_all < 0.25)

    T_fit = T[mask_fit]
    Cv_fit = Cv[mask_fit]
    mask_left = T_fit < T_N
    mask_right = T_fit > T_N

    p0 = [0.5, -0.1, float(Cv[max_idx])]
    bounds = ((0.0, -0.5, -20.0), (50.0, 0.5, 50.0))

    print("\n" + "=" * 56)
    print(f"{'Temperature Branch':<22} | {'Exponent alpha':<14} | {'Uncertainty':<12}")
    print("=" * 56)

    fit_results = {}
    for label, mask, sign in [
        ("T < T_N (Low-T)", mask_left, -1),
        ("T > T_N (High-T)", mask_right, 1),
    ]:
        if np.sum(mask) >= 4:
            t_branch = np.abs(T_fit[mask] - T_N) / T_N
            cv_branch = Cv_fit[mask]
            try:
                popt, pcov = curve_fit(
                    critical_cv_model,
                    t_branch,
                    cv_branch,
                    p0=p0,
                    bounds=bounds,
                    maxfev=20000,
                )
                alpha_val = float(popt[i1])
                err_val = float(np.sqrt(np.diag(pcov))[i1])
                fit_results[sign] = (t_branch, popt)
                print(f"{label:<22} | {alpha_val:14.5f} | ± {err_val:.5f}")
            except Exception as exc:
                print(f"{label:<22} | Fit error: {exc}")
        else:
            print(f"{label:<22} | Insufficient data points in window 0.025 < t < 0.25")

    print("=" * 56)
    print("\n[Reference] 3D Magnetic Universality Classes:")
    print(" * 3D Ising model:      alpha = +0.110")
    print(" * 3D XY model:         alpha = -0.015")
    print(" * 3D Heisenberg model: alpha = -0.115")

    if fit_results:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(T, Cv, "o", color="gray", alpha=0.5, markersize=3.5, label="MC Data $C_v(T)$")
        ax.axvline(T_N, color="black", linestyle="--", alpha=0.7, label=f"$T_N = {T_N:.2f}$ K")

        for sign, color, name in [
            (-1, "#1f77b4", "Fit $T < T_N$"),
            (1, "#d62728", "Fit $T > T_N$"),
        ]:
            if sign in fit_results:
                t_br, popt = fit_results[sign]
                t_dense = np.linspace(t_br.min(), t_br.max(), 200)
                T_dense = T_N * (1.0 + sign * t_dense)
                ax.plot(
                    T_dense,
                    critical_cv_model(t_dense, *popt),
                    "-",
                    color=color,
                    linewidth=2.0,
                    label=f"{name} ($\\alpha = {popt[i1]:.3f}$)",
                )

        ax.set_xlim(max(0.0, T_N * 0.65), T_N * 1.35)
        ax.set_xlabel("Temperature $T$ (K)", fontsize=11)
        ax.set_ylabel("Specific Heat $C_v$ ($k_B$/spin)", fontsize=11)
        ax.set_title(
            f"Critical Scaling of $C_v(T)$ for {cfg.MAG_ELEMENT}",
            fontsize=12,
            fontweight="bold",
        )
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=9.5)
        plt.tight_layout()

        out_png = os.path.splitext(csv_path)[i0] + "_alpha_fit.png"
        plt.savefig(out_png, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"\n[Plot] Critical fit plot saved to: {out_png}")


if __name__ == "__main__":
    main()

