"""Verify grid dependencies, including the documented historical runner rename.

Historical metadata is immutable. Only the exact known output-path rename is
accepted as equivalent; any other source change fails the original SHA-256.
"""
import hashlib
from pathlib import Path

HISTORICAL_RUNNER_SHA256 = "4a9c073b91de44109212e227ac30b90c794c5459bc45140c7376abb73d7b4748"
RENAMED_RUNNER = "shading_experiments/common_value_interaction/run_grid.py"
HISTORICAL_RUNNER = "shading_experiments/common_value_interaction/run_nax_grid.py"


def verify_dependency(sim_dir, key, expected):
    rel = key.replace("\\", "/")
    path = Path(sim_dir) / rel
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        return True
    if rel != HISTORICAL_RUNNER or expected != HISTORICAL_RUNNER_SHA256:
        return False
    # Verify the current runner by reversing exactly one known non-scientific edit.
    path = Path(sim_dir) / RENAMED_RUNNER
    if not path.is_file():
        return False
    current = path.read_bytes()
    new = b"SIM/'robust_data'/'grid'"
    original = b"SIM/'robust_data'/'nax_grid'"
    if current.count(new) != 1:
        return False
    return hashlib.sha256(current.replace(new, original, 1)).hexdigest() == expected
