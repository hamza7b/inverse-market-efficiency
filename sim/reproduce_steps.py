"""Steps of the simulated double auction (report Section III). Read by reproduce.py.

sim_seeds.py, sim_masks.py, and sim_common_value_dial.py resume from the per-seed results
saved in sim/results/ (seeds.json, masks_all.csv, common_value_dial.json), so with
those files present they only rebuild the summaries.
Delete those files to rerun every simulation from scratch (hours).
"""
P = "inverse_experimental_markets-main/data/preprocessed/"
MODELS = ["model_cache/ikica_full_models.pkl", "model_cache/ikica_live_models.pkl"]

STEPS = [
    dict(name="train_models", report="lab models used everywhere", script="sim/train_models.py",
         needs=[P + "original_df.ft", P + "time_aggregate_dataset.ft"], makes=MODELS,
         note="fits the paper's models on Ikica et al. (paper and waiting-only features); skips existing files"),
    dict(name="sim_eval", report="Section III, seed 0", script="sim/sim_eval.py", needs=MODELS,
         makes=["sim/results/scenarios.json", "sim/results/scenarios_table.csv"], slow=True),
    dict(name="sim_seeds", report="Tables VIII, IX", script="sim/sim_seeds.py", args=["19"],
         needs=MODELS + ["sim/results/scenarios.json"],
         makes=["sim/results/seeds_summary.csv", "sim/results/seeds_all.csv"],
         note="seed 0 from sim_eval plus 19 extra seeds = 20 seeds"),
    dict(name="sim_masks", report="Table X, Figure 3", script="sim/sim_masks.py", args=["20"], needs=MODELS,
         makes=["sim/results/masks_summary.csv", "sim/results/fig_masks.png"]),
    dict(name="sim_common_value_dial", report="Section III-D (empirical common-value dial)",
         script="sim/sim_common_value_dial.py", args=["20"], needs=MODELS,
         makes=["sim/results/common_value_dial_summary.csv", "sim/results/common_value_dial.png"],
         note="resumes from sim/results/common_value_dial.json (20 seeds); delete json to rerun from scratch"),
]
