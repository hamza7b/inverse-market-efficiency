"""Shared paths for scripts launched directly, from any working directory."""
import os
import sys
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SIM_DIR.parent
_default = PROJECT_ROOT / "inverse_experimental_markets-main"
_legacy = SIM_DIR / "inverse_experimental_markets-main"
PAPER_REPO = Path(os.environ.get("PAPER_REPO", str(_default if _default.exists() or not _legacy.exists() else _legacy))).expanduser().resolve()
FEATURE_REF = SIM_DIR / "shading_experiments" / "fixed_total" / "feature_ref"

def add_paper_imports():
    """Put the paper's code and the shared simulator on sys.path."""
    if not (PAPER_REPO / "data_helpers" / "comp_equilibrium.py").is_file():
        raise FileNotFoundError(f"Original paper repository not found at {PAPER_REPO}; set PAPER_REPO to its absolute path")
    for path in (PAPER_REPO / "scripts", PAPER_REPO):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    # Use the shared simulator in the reorganized repository.
    shared = str(PROJECT_ROOT / "sim")
    if shared in sys.path:
        sys.path.remove(shared)
    sys.path.insert(0, shared)
