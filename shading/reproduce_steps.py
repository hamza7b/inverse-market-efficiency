"""Reproduction steps for controlled simulations and robust learning."""

BASE = "shading/robust_data"
LEARNING = "shading/robust_learning"
GRID = f"{BASE}/grid_repro"

STEPS = [
    dict(
        name="chema_integrity",
        report="Integrity of electricity and shading artifacts",
        script="report_evidence/check_submission.py",
        args=[],
        needs=[f"{BASE}/grid/design.json"],
        makes=[],
    ),
    dict(
        name="feature_diagnostics",
        report="Section VI-A: enriched feature diagnostics",
        script=f"{LEARNING}/compare_features.py",
        args=["--out", f"{BASE}/feature_diagnostics_repro"],
        needs=[
            f"{BASE}/learning_v1/test_predictions.csv.gz",
            f"{BASE}/learning_v2_rich/test_predictions.csv.gz",
        ],
        makes=[f"{BASE}/feature_diagnostics_repro/feature_contrasts.csv"],
    ),
    dict(
        name="chema_report_evidence",
        report="Electricity, shading and robust learning tables",
        script="report_evidence/rebuild_evidence.py",
        args=["--out", "report_evidence_repro"],
        needs=["report_evidence/README.md"],
        makes=["report_evidence_repro"],
    ),
    dict(
        name="shading_frozen_validation",
        report="Section III-D: frozen-model validation",
        script=f"{LEARNING}/validate_frozen.py",
        args=["--out", f"{BASE}/frozen_validation_repro"],
        needs=[
            "inverse_experimental_markets-main/data/preprocessed",
            f"{BASE}/learning_v1/models",
            f"{BASE}/learning_v2_rich/models",
        ],
        makes=[f"{BASE}/frozen_validation_repro/scores.csv"],
        slow=True,
    ),
    dict(
        name="shading_grid",
        report="Controlled shading grid: 25,000 markets",
        script=(
            "shading/shading_experiments/"
            "common_value_interaction/run_grid.py"
        ),
        args=["--out", GRID],
        needs=["inverse_experimental_markets-main/data/preprocessed"],
        makes=[f"{GRID}/robustness_grid.csv"],
        slow=True,
    ),
    dict(
        name="shading_train_canonical",
        report="Section III-D: canonical GBT training",
        script=f"{LEARNING}/train_robust.py",
        args=[
            "--grid", GRID,
            "--out", f"{BASE}/learning_v1_repro",
        ],
        needs=[f"{GRID}/robustness_grid.csv"],
        makes=[f"{BASE}/learning_v1_repro/scores.csv"],
        slow=True,
    ),
    dict(
        name="shading_train_rich",
        report="Section III-D: enriched GBT training",
        script=f"{LEARNING}/train_robust.py",
        args=[
            "--grid", GRID,
            "--features", "rich",
            "--out", f"{BASE}/learning_v2_rich_repro",
        ],
        needs=[f"{GRID}/robustness_grid.csv"],
        makes=[f"{BASE}/learning_v2_rich_repro/scores.csv"],
        slow=True,
    ),
    dict(
        name="shading_ablation",
        report="Section VI-A: feature-block ablation",
        script=f"{LEARNING}/ablate_features.py",
        args=[
            "--grid", GRID,
            "--canonical-run", f"{BASE}/learning_v1_repro",
            "--rich-run", f"{BASE}/learning_v2_rich_repro",
            "--out", f"{BASE}/feature_ablation_repro",
        ],
        needs=[
            f"{GRID}/robustness_grid.csv",
            f"{BASE}/learning_v1_repro/scores.csv",
            f"{BASE}/learning_v2_rich_repro/scores.csv",
        ],
        makes=[f"{BASE}/feature_ablation_repro/ablation_scores.csv"],
        slow=True,
    ),
]
# Verify numerical outputs in fresh temporary directories.
for step in STEPS:
    if step["name"] in {
        "feature_diagnostics",
        "chema_report_evidence",
    }:
        step["script"] = "report_evidence/reproduce_and_verify.py"
        step["args"] = [step["name"]]
        step["makes"] = []