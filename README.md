# Lab-trained market-efficiency models in other markets: Hamza's part

Code and results behind Hamza's parts of the team report *Does a Lab-Trained Market-Efficiency Model Transfer?* (CS-433, December 2026): the simulated double auction, the laboratory checks and the Kalshi application. The models are those of Asikis and Nax (arXiv:2604.18130), trained on the laboratory data of Ikica et al. (2023). The electricity (OMIE) part is on branch `Chema-electricity`, the enriched features and the GRU on `Alfin-Enriched`.

**Start with [`report_tables.ipynb`](report_tables.ipynb)**: it shows every table and figure below from the saved results, and reruns the scripts if you set `RERUN = True`.

## Layout

| folder | contents |
|---|---|
| `sim/` | simulated double auction with a known answer key; `sim/results/` |
| `lab/` | waiting vs executed orders, Lin et al. transfer, deal cutoffs, price intervals; `lab/results/` |
| `kalshi/` | recording, scoring by minute, models on recorded books, robustness, costs; `kalshi/results/`, `kalshi/calib/` |
| `polymarket/` | first look at Polymarket books (not in the report); `polymarket/results/` |
| `docs/` | working notes up to 10 December (superseded by the report) |
| `model_cache/` | model files, built by `sim/train_models.py` (not committed) |

## Report tables

| report | script | result file |
|---|---|---|
| Table I (lab, Lin, Kalshi rows) | `lab/lab_cutoffs_gaps.py` | `lab/results/reference_gaps.csv` |
| II-C, Lin et al. transfer | `lab/retrain_blocks.py` | `lab/results/blocks_table.csv` |
| II-C, cost of the lab constant | `kalshi/kalshi_robust.py`, `kalshi/kalshi_shift_cost.py` | `kalshi/results/robust/option_and_bias.csv` |
| II-C, Yes share by day | `kalshi/kalshi_day_resample.py` | `kalshi/results/robust/yes_share_by_day.csv` |
| Table VII (scenarios) | `sim/sim_market.py` (`SCENARIOS`) | |
| Tables VIII, IX | `sim/sim_seeds.py 20` | `sim/results/seeds_summary.csv` |
| Table X, Figure 3 | `sim/sim_masks.py 20` | `sim/results/masks_summary.csv`, `fig_masks.png` |
| Table XIII, V-F calibration | `kalshi/kalshi_minute_eval.py analyze` | `kalshi/results/minute_eval/` |
| Tables XIV, XV | `kalshi/kalshi_models_eval.py all` | `kalshi/results/models_eval/scores_*.csv` |
| Table XVI | `kalshi/kalshi_costs.py` | `kalshi/results/models_eval/costs_*.csv` |
| Table XVII | `kalshi/kalshi_depth.py`, `kalshi/kalshi_robust.py`, `kalshi/kalshi_day_resample.py` | `kalshi/results/depth/`, `kalshi/results/robust/` |
| Table XX | `lab/lab_cutoffs_gaps.py` | `lab/results/cutoffs_deals.csv` |
| VI-B, price intervals | `lab/cep_intervals.py` | `lab/results/intervals/summary.csv` |

The fee coefficient in `kalshi/kalshi_costs.py` (0.07) comes from secondary sources and still has to be checked against Kalshi's official fee schedule.

## Running

1. Clone the paper's repository here as `inverse_experimental_markets-main/` (with its `data/`).
2. `pip install -r requirements.txt` (Python 3.10 was used).
3. `./run.sh sim/train_models.py` once, to build `model_cache/`.
4. `./run.sh <folder>/<script>.py` from the repository root; `PY=/path/to/python ./run.sh ...` picks an interpreter.

Not in the repository: recorded Kalshi books and trades (`kalshi_books/`, `kalshi_trades/`, from `kalshi/kalshi_recorder.py` and `kalshi/kalshi_trades.py`; they exist only for the days they were recorded), the cached Kalshi history in `kalshi/calib/` (from `kalshi/kalshi_minute_eval.py fetch`), feature caches and model files. Without them, the notebook still shows all saved results.
