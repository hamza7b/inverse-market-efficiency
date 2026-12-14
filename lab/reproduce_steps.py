"""Steps on the laboratory data (report Sections II-B, II-C, VI-B, Appendix C). Read by reproduce.py."""
P = "inverse_experimental_markets-main/data/preprocessed/"
LIN = "inverse_experimental_markets-main/new_data/Experimental-double-auctions-main/Data/Lin_orderBook_processed.csv"
LAB = [P + "original_df.ft", P + "time_aggregate_dataset.ft"]

STEPS = [
    dict(name="retrain_eval", report="held-out lab predictions", script="lab/retrain_eval.py", needs=LAB,
         makes=["lab/results/summary.json"], slow=True,
         note="5-fold split by market; also writes lab/results/cv_pred_*.ft used by lab_cutoffs_gaps"),
    dict(name="retrain_blocks", report="II-C (Lin et al.), VI-A", script="lab/retrain_blocks.py", needs=LAB + [LIN],
         makes=["lab/results/blocks_table.csv", "lab/results/blocks_summary.json"], slow=True,
         note="also writes lab/results/blocks_cache/ (not committed, 75 MB)"),
    dict(name="cep_intervals", report="VI-B", script="lab/cep_intervals.py", needs=LAB + [LIN],
         makes=["lab/results/intervals/summary.csv", "lab/results/intervals/by_treatment.csv"], slow=True),
    dict(name="lab_cutoffs_gaps", report="Tables I, XX", script="lab/lab_cutoffs_gaps.py",
         needs=LAB + ["lab/results/cv_pred_running.ft", "lab/results/cv_pred_live.ft",
                      "lab/results/blocks_cache/lin_blocks.ft", "kalshi/results/models_eval/panel_features.parquet"],
         makes=["lab/results/cutoffs_deals.csv", "lab/results/reference_gaps.csv"]),
]
