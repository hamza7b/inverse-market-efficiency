# OMIE follow-up — December feedback of the supervisor

Run from the repository root:

```bash
python -m pip install numpy pandas scipy scikit-learn catboost
python electricity/scripts/omie_followup.py
```

Requires the existing December archives, three trained lab checkpoints, `market_audit.csv`, `omie_day_ahead_matched.csv`, `omie_late_intraday_matched.csv` and `omie_stageaware_all_snapshots.csv` from the merged electricity folder. No paper repository or retraining of the lab models is required. `--out PATH` selects a different output directory. Existing pre-follow-up files are not overwritten.

## Outputs

- `checkpoints.csv`: exact opening and closing checkpoints, quote quantiles, baselines, lab predictions and six reference prices. `legacy_open_5m` reproduces the earlier clock-grid checkpoint. `pretrade_last` is retrospective only.
- `robustness.csv`: one row per cutoff, target and comparison scope; `core` excludes trade-based estimators from eligibility, `all_including_trade` uses a common subset including last trade and running VWAP. Non-prospective windows are excluded; n_matched=0 is not an error value. `median_mid_advantage` is the median paired reduction in absolute error, not the difference of medians. Win flags compare the two MedAEs.
- `learning_scores.csv`: test performance for each checkpoint and estimator, with exploratory paired delivery-day bootstrap intervals on median paired improvement. All learning is on delivery dates December 1–15; test is December 16–31. Each checkpoint uses one row per contract, and models are independently trained per checkpoint. No test-set tuning. The `spread` model uses median ask minus median bid; `paper_scale_correction` instead uses the combined 22-quantile vector's Q65–Q35 as the nonnegative scale. Both are fitted by L1 loss, as is the constant correction. Direct/residual GBT have identical fixed capacity. Ridge is fixed alpha=10 with training-only feature standardization.
- `learning_predictions.csv`: predictions on the held-out contracts, including trade baselines when available.
- `learning_coefficients.csv`: training/test coverage, fitted coefficients and signed midpoint gaps.
- `contract_audit.csv`, `metadata.json`: dataset and verification details.

## Main results (legacy five-minute checkpoint, final 30-minute VWAP)

Full sample: 100 contracts across 18 delivery days; 52 first-half / 48 second-half. The median midpoint's MedAE is 7.679 vs 9.091 for the lab GBT; the median signed reference-minus-midpoint gap is -0.413 EUR/MWh, and the median per-contract percentage gap is -0.445% (denominator absolute reference price). The gap switches from -4.615 in training to +3.480 in test. A constant correction worsens test MedAE from 7.500 to 9.082. The Q65–Q35 proportional correction worsens it to 10.034. A signed median ask-minus-bid correction produces a small reduction in MedAE to 7.197, but increases mean absolute error from 7.552 to 8.488 and has a negative median paired improvement (-0.749). Residual GBT gives 9.499 and direct GBT 10.003. These are exploratory fixed-capacity models, not optimized models.

## Caveats

The input quote distributions are unweighted cumulative submissions, not a live book. Targets are future transaction-price proxies, not latent CEP. A pre-trade diagnostic cannot be used prospectively. For strictly forward-looking evaluation we exclude windows that begin before the checkpoint and windows with a target transaction at the checkpoint. Early last-trade comparisons require a smaller matched subset. The held-out sample spans only eight delivery days; bootstrap intervals are exploratory, and contract-level Wilcoxon p-values are descriptive (no cluster or multiplicity adjustment). The first/second-half gap reversal is descriptive, not proof of a particular economic mechanism. No second-month archive was supplied. Model settings were chosen as simple fixed baselines, not tuned on the test period. The original model normalization was independently checked against all 33,254 saved predictions, and new raw-data features were checked against stored legacy-grid features. All six target columns were recalculated from raw trades and checked against saved labels.
