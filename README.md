# Inverse market efficiency on prediction markets

Applying the models of Asikis and Nax (arXiv:2604.18130) to prediction markets. The models read the order book and guess the allocative efficiency and the fair price.

## Folders

| folder | what is in it |
|---|---|
| `sim/` | simulated double auction with a known answer key (see `sim/README.md`) |
| `lab/` | retraining on lab data: waiting vs executed orders, Lin et al. transfer, price intervals |
| `kalshi/` | recording books and trades, minute-by-minute scoring, models on recorded books |
| `polymarket/` | Telonex download and conversion, applying the lab models |
| `docs/` | `PROJECT_SUMMARY.md` (all findings and caveats), report section, results page |
| `sim_results/`, `retrain_results/`, `kalshi_results/`, `kalshi_calib/`, `task5_results/` | saved tables and figures |

`docs/PROJECT_SUMMARY.md` was written when all scripts sat in one folder; prefix script names with their folder.

## Running

1. Clone the paper's repo here as `inverse_experimental_markets-main/`.
2. `pip install -r requirements.txt`
3. `./run.sh sim/train_models.py` (once, builds `model_cache/`)
4. `./run.sh <folder>/<script>.py` from the repo root. Set `PY=/path/to/python` to pick an interpreter.

## Data not in the repo

Recorded order books, trades, raw downloads, per-row predictions and model files are left out for size. The Kalshi scripts can download public data again, but order books exist only from when they were recorded. Telonex data needs `TELONEX_API_KEY` in the environment.
