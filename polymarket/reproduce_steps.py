"""Polymarket exploration (not in the report, see polymarket/README.md). Read by reproduce.py.

The book data come from Telonex, a paid service (an API key in TELONEX_API_KEY), so these steps
are skipped unless polymarket_features/ exists.
"""
STEPS = [
    dict(name="apply_models", report="not in the report", script="polymarket/task5_apply_models.py",
         needs=["polymarket_features", "model_cache/ikica_full_models.pkl"], makes=["polymarket/results/summary.json"]),
]
