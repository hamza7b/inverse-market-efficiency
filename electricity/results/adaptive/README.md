# Exploratory adaptive OMIE correction

After running `python electricity/scripts/omie_followup.py`, run from the repository root:

```bash
python -m pip install matplotlib
python electricity/scripts/omie_adaptive.py
```

Inputs: `electricity/results/followup/checkpoints.csv`. No existing results are overwritten. Outputs: `predictions.csv` (including available-history audit), `scores.csv` (common-subset comparisons and paired day-bootstrap intervals), `daily_residuals.csv`, `associations.csv`, `daily_residual.png`, `adaptive_scores.png`, `metadata.json`.

Target: last 30-minute Spain-involved VWAP. Three checkpoints: legacy opening 5 min, exact opening 5 min, 30 min before closure. Initial training uses December 1–15 delivery dates; evaluation December 16–31. Sequential methods may use earlier test targets only when their gate closure is strictly before the current prediction timestamp. Assumes target trades are available immediately after gate closure and day-ahead prices are available at prediction time; actual publication delays not verified. The 3-day windows refer to the most recent three sampled delivery days with available contracts, not calendar days; the decay half-life is four calendar days. Same-hour baseline uses three most recent closed contracts at that delivery hour. All settings fixed for exploratory analysis; no automated holdout tuning. Ridge uses seven observable context features with training-history-only standardization, alpha=20. No raw book reconstruction or simulator required.

At legacy early checkpoint, median midpoint MedAE/MAE 7.500/7.552; decayed median 6.208/7.610, recent-three-day median 6.292/7.960, half recent median 6.820/7.516. No robust advantage: all three paired day-bootstrap intervals include zero; the median paired advantages are negative. Best bid/ask midpoint 5.964/7.494. Expanding context Ridge late MedAE 5.239 versus midpoint 6.692, but MAE 7.480 versus 7.407. Late last trade should also be compared. Only eight held-out delivery days. This is follow-up exploration of the same December sample after seeing the original test results, not independent confirmation. Correlations are descriptive and cannot identify shading or prove concept drift.
