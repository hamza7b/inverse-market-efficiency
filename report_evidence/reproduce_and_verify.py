"""Reproduce experimental results without modifying reference artifacts."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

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
    "chema_report_evidence": {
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


def csv_files(directory):
    return {
        p.name
        for p in directory.iterdir()
        if p.is_file()
        and p.name.endswith((".csv", ".csv.gz"))
    }


def verify(experiment):
    config = EXPERIMENTS[experiment]
    reference = ROOT / config["reference"]

    expected = csv_files(reference)
    assert expected, f"No reference CSV files in {reference}"

    with tempfile.TemporaryDirectory(
        prefix=f"chema_{experiment}_"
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

        for name in sorted(expected):
            assert_frame_equal(
                pd.read_csv(reference / name),
                pd.read_csv(output / name),
                check_dtype=False,
                rtol=1e-7,
                atol=1e-8,
            )
            print(f"PASS: {name}", flush=True)

        print(
            f"PASS: {experiment} "
            f"({len(expected)} CSV files reproduced)",
            flush=True,
        )


def main():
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