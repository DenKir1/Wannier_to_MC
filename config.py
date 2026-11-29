#!/usr/bin/env python3
"""
config.py — Dynamic project configuration loader with CLI directory resolution
and Monte Carlo lattice size override (--L).
"""

import importlib.util
import os
import sys
from os.path import abspath, isdir, join

# Extract target project directory from CLI arguments while preserving remaining flags
prog_name, *cli_args = sys.argv
_cli_dir = None
_remaining_args = [prog_name]

for _arg in cli_args:
    if _cli_dir is None and isdir(_arg):
        _cli_dir = _arg
    else:
        _remaining_args.append(_arg)

sys.argv = _remaining_args

# Resolve target crystal directory (from CLI or fallback main_config.py)
if _cli_dir is not None:
    PROJECT_DIR = abspath(_cli_dir)
else:
    from main_config import PROJECT_DIR
    PROJECT_DIR = abspath(PROJECT_DIR)

# Dynamically import local config.py from the crystal project directory
_local_cfg_path = join(PROJECT_DIR, "config.py")
_spec = importlib.util.spec_from_file_location("_project_cfg", _local_cfg_path)
if _spec is None or _spec.loader is None:
    raise FileNotFoundError(f"Local 'config.py' not found in directory: '{PROJECT_DIR}'!")

_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

# Export all public configuration attributes to module namespace
for _k, _v in vars(_mod).items():
    if not _k.startswith("__"):
        globals()[_k] = _v

# Support overriding Monte Carlo supercell size MC_L passed by main.py (--L 8 12)
if "OVERRIDE_MC_L" in os.environ:
    MC_L = int(os.environ["OVERRIDE_MC_L"])

# Resolve standard input/output file paths relative to PROJECT_DIR
WIN_FILE   = join(PROJECT_DIR, getattr(_mod, "WIN_FILE", "soc.win"))
XYZ_FILE   = join(PROJECT_DIR, getattr(_mod, "XYZ_FILE", "soc_centres.xyz"))
HR_FILE    = join(PROJECT_DIR, getattr(_mod, "HR_FILE", "soc_hr.dat"))
PDOS_DIR   = join(PROJECT_DIR, getattr(_mod, "PDOS_DIR", "pdos"))
PAIRS_JSON = join(PROJECT_DIR, getattr(_mod, "PAIRS_JSON", "exchange_pairs.json"))
PAIRS_CSV  = join(PROJECT_DIR, getattr(_mod, "PAIRS_CSV", "exchange_parameters.csv"))

