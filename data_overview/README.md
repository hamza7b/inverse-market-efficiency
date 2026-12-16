# Data overview (`data_overview/`)

Descriptive statistics of the four real markets; no model is fitted. Run with `python reproduce.py --run --only data_overview` (a few seconds).

Inputs: the paper's Ikica snapshots (`scripts/lin_eval.load_ikica`: static treatments, rounds 1-5, first 120 s) and Lin snapshots, the 100 OMIE contracts at the primary checkpoint `legacy_open_5m`, and the 179 recorded Kalshi markets (best 10 levels). Normalisation is the paper's: subtract the median of the 22 quantiles and divide by their 35-65% range. Shape statistics use two-sided snapshots only.

| file | contents |
|---|---|
| `results/markets.csv` | markets, snapshots, share with no trade yet, share with one side empty, normalised gap between the median seller and median buyer quote (quartiles, share negative), share of snapshots with the single most common normalised book |
| `results/feature_profiles.csv`, `fig_feature_profiles.png` | median and quartiles of each of the 22 normalised inputs, per market |
| `results/lab_targets.csv` | efficiency per round (Ikica, Lin) and the share of Ikica snapshots in each evaluation bucket (rounds 1-4, fewer than 6 deals) |
| `results/lab_feature_correlation.csv` | correlation of the 22 normalised Ikica inputs and the variance share of the first three principal components |
| `results/kalshi_outcomes.csv` | share of Kalshi markets that settled YES |

Units differ: a lab market is one round of one game, an OMIE market is one contract, a Kalshi market is one 15-minute contract. Kalshi trades are counted from the market's opening, so no snapshot is before the first trade.
