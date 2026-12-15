"""Reproduction steps for the electricity experiments."""

STEPS = [
    dict(
        name="omie_zero_shot",
        report="Section III-D: simulation-to-OMIE transfer",
        script="shading/robust_learning/evaluate_omie_transfer.py",
        args=["--out", "electricity/results/sim_transfer_repro"],
        needs=[
            "electricity/results/followup/checkpoints.csv",
            "shading/robust_data/learning_v1/models",
        ],
        makes=[
            "electricity/results/sim_transfer_repro/scores.csv",
            "electricity/results/sim_transfer_repro/predictions.csv",
        ],
        slow=False,
    ),
    dict(
        name="omie_adaptive",
        report="OMIE adaptive correction experiments",
        script="electricity/scripts/omie_adaptive.py",
        args=[
            "--input", "electricity/results/followup/checkpoints.csv",
            "--out", "electricity/results/adaptive_repro",
        ],
        needs=["electricity/results/followup/checkpoints.csv"],
        makes=["electricity/results/adaptive_repro/scores.csv"],
        slow=False,
    ),
    dict(
        name="omie_followup",
        report="Sections II-B to II-E and Appendix: OMIE",
        script="electricity/scripts/omie_followup.py",
        args=["--out", "electricity/results/followup_repro"],
        needs=[
            "electricity/data/orders_202312.zip",
            "electricity/data/trades_202312.zip",
            "electricity/results/omie_stageaware_all_snapshots.csv",
            "electricity/models/original_full_lab_baseline.cbm",
        ],
        makes=[
            "electricity/results/followup_repro/robustness.csv",
            "electricity/results/followup_repro/learning_scores.csv",
        ],
        slow=True,
    ),
]
# Verify numerical outputs in fresh temporary directories.
for step in STEPS:
    if step["name"] in {
        "omie_zero_shot",
        "omie_adaptive",
        "omie_followup",
    }:
        step["script"] = "report_evidence/reproduce_and_verify.py"
        step["args"] = [step["name"]]
        step["makes"] = []