#!/usr/bin/env python3
"""
main.py — Unified entry point for the ab initio magnetism pipeline:
Wannier90 -> Exchange interactions (J_ij, DMI) -> Monte Carlo -> Thermodynamics & Criticality.
"""

import argparse
import os
import subprocess
import sys
import time
from os.path import abspath, dirname, isdir, join


def run_step(script_name: str, project_dir: str, extra_args: list[str], log_file, override_L: int | None = None) -> None:
    """Execute a pipeline stage as a subprocess and stream output to both stdout and log file."""
    script_path = join(dirname(abspath(__file__)), script_name)
    cmd = [sys.executable, "-u", script_path, project_dir] + extra_args

    env = os.environ.copy()
    if override_L is not None:
        env["OVERRIDE_MC_L"] = str(override_L)

    l_tag = f" [L={override_L}]" if override_L is not None else ""
    banner = (
        f"\n{'=' * 68}\n"
        f"[MAIN] Running: {script_name}{l_tag} {' '.join(extra_args)} | Directory: {project_dir}\n"
        f"{'=' * 68}\n"
    )
    print(banner, end="")
    log_file.write(banner)
    log_file.flush()

    t0 = time.time()
    process = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="")
        log_file.write(line)
    process.wait()

    if process.returncode != 0:
        raise RuntimeError(f"Stage '{script_name}' failed with exit code {process.returncode}!")

    done_msg = f"[MAIN] Stage '{script_name}'{l_tag} completed in {time.time() - t0:.1f} s.\n"
    print(done_msg, end="")
    log_file.write(done_msg)
    log_file.flush()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified pipeline runner (Wannier -> Exchange -> Monte Carlo -> Post-processing)"
    )
    parser.add_argument(
        "project_dir", nargs="?", default=None, help="Target crystal directory (e.g., LaCuSbO)"
    )
    parser.add_argument(
        "--L", nargs="+", type=int, default=None, help="Monte Carlo supercell sizes (e.g., --L 8 12)"
    )
    parser.add_argument(
        "--cpu", action="store_true", help="Run calculations on CPU instead of GPU"
    )
    parser.add_argument(
        "--ex-method",
        choices=["mft", "fast", "anderson"],
        default="mft",
        help="Exchange interaction calculation method (default: mft)",
    )
    parser.add_argument(
        "--only-ex", action="store_true", help="Run only exchange (J_ij and DMI) calculations"
    )
    parser.add_argument(
        "--only-mc", action="store_true", help="Run only Monte Carlo simulations and thermodynamic plots"
    )
    parser.add_argument(
        "--only-plot", action="store_true", help="Regenerate thermodynamic plots only"
    )
    parser.add_argument(
        "--pdos", action="store_true", help="Merge PDOS files for Origin export (merge_pdos_origin.py)"
    )
    parser.add_argument(
        "--binder", nargs=2, metavar=("L1", "L2"), help="Perform Binder cumulant crossing analysis (--binder 8 12)"
    )
    parser.add_argument(
        "--alpha", nargs="?", const="auto", default=None, help="Fit critical exponent alpha (optionally pass T_N)"
    )
    args = parser.parse_args()

    # Resolve target crystal directory
    if args.project_dir is None:
        from main_config import PROJECT_DIR
        project_dir = abspath(PROJECT_DIR)
    else:
        project_dir = abspath(args.project_dir)

    if not isdir(project_dir):
        raise FileNotFoundError(f"Crystal project directory not found: {project_dir}")

    # Select backend scripts for exchange and Monte Carlo stages
    if args.ex_method == "anderson":
        ex_script = "exchange_anderson.py"
    elif args.ex_method == "fast":
        ex_script = "exchange_mft_fast.py"
    else:
        ex_script = "exchange_cpu.py" if args.cpu else "exchange_gpu.py"

    mc_script = "mc_cpu.py" if args.cpu else "mc_gpu.py"
    l_list = args.L if args.L is not None else [None]

    # Build execution queue
    tasks: list[tuple[str, list[str], int | None]] = []
    if args.only_ex:
        tasks.append((ex_script, [], None))
    elif args.only_mc:
        for l_val in l_list:
            tasks.append((mc_script, [], l_val))
            tasks.append(("plot_thermo.py", [], l_val))
        if args.L is not None and len(args.L) >= 2 and not args.binder:
            l_sorted = sorted(args.L)
            tasks.append(("analyze_binder.py", [str(l_sorted[0]), str(l_sorted[-1])], None))
    elif args.only_plot:
        for l_val in l_list:
            tasks.append(("plot_thermo.py", [], l_val))
    elif args.binder or args.alpha or args.pdos:
        pass
    else:
        # Full default workflow: Exchange -> MC -> Thermodynamics -> Binder analysis
        tasks.append((ex_script, [], None))
        for l_val in l_list:
            tasks.append((mc_script, [], l_val))
            tasks.append(("plot_thermo.py", [], l_val))
        if args.L is not None and len(args.L) >= 2 and not args.binder:
            l_sorted = sorted(args.L)
            tasks.append(("analyze_binder.py", [str(l_sorted[0]), str(l_sorted[-1])], None))

    # Append optional post-processing stages
    if args.pdos:
        tasks.append(("merge_pdos_origin.py", [], None))
    if args.binder:
        tasks.append(("analyze_binder.py", list(args.binder), None))
    if args.alpha is not None:
        extra = [] if args.alpha == "auto" else [args.alpha]
        tasks.append(("fit_alpha.py", extra, l_list[-1]))

    # Execute queued tasks sequentially with logging
    log_path = join(project_dir, "run.log")
    t_total = time.time()
    with open(log_path, "a", encoding="utf-8") as log_f:
        for script_name, extra_args, l_val in tasks:
            run_step(script_name, project_dir, extra_args, log_f, override_L=l_val)
        summary = f"\n[MAIN] All tasks completed in {time.time() - t_total:.1f} s! Log saved to: {log_path}\n"
        print(summary)
        log_f.write(summary)


if __name__ == "__main__":
    main()

