"""Reproduce experimental results without modifying reference artifacts."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

ROOT = Path(__file__).resolve().parents[1]

EXPERIMENTS = {
    "omie_zero_shot": {
        "script": "shading/robust_learning/evaluate_omie_transfer.py",
        "reference": "electricity/results/sim_transfer",
        "args": [],
    },
    "omie_adaptive": {
        "script": "electricity/scripts/omie_adaptive.py",
        "reference": "electricity/results/adaptive",
        "args": [
            "--input",
            "electricity/results/followup/checkpoints.csv",
        ],
    },
    "feature_diagnostics": {
        "script": "shading/robust_learning/compare_features.py",
        "reference": "shading/robust_data/feature_diagnostics",
        "args": [],
    },
    "report_evidence": {
        "script": "report_evidence/rebuild_evidence.py",
        "reference": "report_evidence",
        "args": [],
    },
    "omie_followup": {
        "script": "electricity/scripts/omie_followup.py",
        "reference": "electricity/results/followup",
        "args": [],
    },
}


# Columns that differ slightly with the pinned library versions, because the saved results
# were produced with a newer stack (docs/requirements-electricity-shading-environment.txt).
# The tolerance is about one contract in 97 for win_fraction, and 0.001 for a rank correlation.
# Every other column is compared exactly.
TOLERANCES = {
    "omie_zero_shot": {"win_fraction": 0.011},
    "omie_adaptive": {"spearman_rho": 0.001},
}


def csv_files(directory):
    """Names of the CSV files in a folder."""
    return {
        p.name
        for p in directory.iterdir()
        if p.is_file()
        and p.name.endswith((".csv", ".csv.gz"))
    }


def verify(experiment):
    """Rerun one experiment and compare every table with the saved one."""
    config = EXPERIMENTS[experiment]
    reference = ROOT / config["reference"]

    expected = csv_files(reference)
    assert expected, f"No reference CSV files in {reference}"

    with tempfile.TemporaryDirectory(
        prefix=f"{experiment}_"
    ) as tmp:
        output = Path(tmp) / "results"

        command = [
            sys.executable,
            str(ROOT / config["script"]),
            *config["args"],
            "--out",
            str(output),
        ]

        subprocess.run(command, cwd=ROOT, check=True)

        actual = csv_files(output)

        assert expected == actual, (
            f"Missing files: {expected - actual}\n"
            f"Unexpected files: {actual - expected}"
        )

        loose = TOLERANCES.get(experiment, {})

        for name in sorted(expected):
            saved = pd.read_csv(reference / name)
            rerun = pd.read_csv(output / name)
            assert list(saved.columns) == list(rerun.columns), name
            columns = [c for c in saved.columns if c in loose]

            assert_frame_equal(
                saved.drop(columns=columns),
                rerun.drop(columns=columns),
                check_dtype=False,
                rtol=1e-7,
                atol=1e-8,
            )
            for column in columns:
                assert_series_equal(
                    saved[column],
                    rerun[column],
                    check_dtype=False,
                    check_exact=False,
                    rtol=0,
                    atol=loose[column],
                )
                largest = (saved[column] - rerun[column]).abs().max()
                if largest > 1e-8:
                    print(
                        f"NOTE: {name}: {column} differs by up to "
                        f"{largest:.4f} (allowed {loose[column]})",
                        flush=True,
                    )
            print(f"PASS: {name}", flush=True)

        print(
            f"PASS: {experiment} "
            f"({len(expected)} CSV files reproduced)",
            flush=True,
        )


def main():
    """Run the chosen experiment or all of them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment",
        choices=[*EXPERIMENTS, "all"],
    )
    args = parser.parse_args()

    experiments = (
        EXPERIMENTS
        if args.experiment == "all"
        else [args.experiment]
    )

    for experiment in experiments:
        verify(experiment)

    print("ALL NUMERICAL CHECKS PASSED")


if __name__ == "__main__":
    main()