"""Verify grid dependencies after moving shading experiments out of sim/.

Historical metadata is unchanged. The exact reviewed shared simulator revision
changes imports and the outer simulate() routine, not the Round API used by
these experiments. The exact migrated runner changes dependency path bookkeeping
only. These compatibility mappings are not numerical reproduction tests.
"""
import hashlib
from pathlib import Path

HISTORICAL_RUNNER_SHA256 = "4a9c073b91de44109212e227ac30b90c794c5459bc45140c7376abb73d7b4748"
RENAMED_RUNNER_SHA256 = "e874e6414d007ad0384818895584d9432d9aed2c05dd7f1e9a207e6b124e76c1"
MIGRATED_RUNNER_SHA256 = "6febb38f1cad0c295eed68f566df135c8222c72c28e7d481eac77f73c37e9d0d"
HISTORICAL_SIM_SHA256 = "980cc231581438ff04fdaf1978de2c9a173a9cdbabe3e9c94d6718c8c846a23b"
REVIEWED_SHARED_SIM_SHA256 = "b18636d8f14b8fb31fe3d3cb580f2e72d57312e3daf373c4242295ed395e4c47"
RENAMED_RUNNER = "shading_experiments/common_value_interaction/run_grid.py"
HISTORICAL_RUNNER = "shading_experiments/common_value_interaction/run_nax_grid.py"


def verify_dependency(sim_dir, key, expected):
    rel = key.replace("\\", "/")
    base = Path(sim_dir)
    if rel == "sim_market.py":
        path = base.parent / "sim" / "sim_market.py"
        if not path.is_file():
            return False
        # Git may check out this shared text file with CRLF on Windows.
        actual = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        return actual == expected or (expected == HISTORICAL_SIM_SHA256
                                      and actual == REVIEWED_SHARED_SIM_SHA256)
    path = base / rel
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        return True
    if rel not in (RENAMED_RUNNER, HISTORICAL_RUNNER):
        return False
    path = base / RENAMED_RUNNER
    if not path.is_file():
        return False
    current = path.read_bytes()
    actual = hashlib.sha256(current).hexdigest()
    if actual == MIGRATED_RUNNER_SHA256:
        return expected in (HISTORICAL_RUNNER_SHA256, RENAMED_RUNNER_SHA256)
    if rel == HISTORICAL_RUNNER and expected == HISTORICAL_RUNNER_SHA256:
        new = b"SIM/'robust_data'/'grid'"
        original = b"SIM/'robust_data'/'nax_grid'"
        return current.count(new) == 1 and hashlib.sha256(current.replace(new, original, 1)).hexdigest() == expected
    return False
