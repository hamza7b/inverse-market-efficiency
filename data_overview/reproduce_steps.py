"""Descriptive statistics of the four real markets (report appendix). Read by reproduce.py."""
P = "inverse_experimental_markets-main/data/preprocessed/"

STEPS = [
    dict(name="data_overview", report="appendix: data overview", script="data_overview/data_overview.py",
         needs=[P + "time_aggregate_dataset.ft",
                "inverse_experimental_markets-main/new_data/Experimental-double-auctions-main/Data/Lin_orderBook_processed.csv",
                "electricity/results/followup/checkpoints.csv",
                "kalshi/results/models_eval/panel_features.parquet", "kalshi/calib/markets.json"],
         makes=["data_overview/results/markets.csv", "data_overview/results/feature_profiles.csv",
                "data_overview/results/lab_targets.csv", "data_overview/results/lab_feature_correlation.csv",
                "data_overview/results/kalshi_outcomes.csv", "data_overview/results/fig_feature_profiles.png"]),
]
