# Does a Lab-Trained Market-Efficiency Model Transfer?

Code and data of the CS-433 Machine Learning project (EPFL, Fall 2026, ML4Science).

Asikis and Nax ([arXiv:2604.18130](https://arxiv.org/abs/2604.18130)) train models on order-book snapshots of laboratory double auctions (Ikica et al., 2023) to estimate the competitive equilibrium price and allocative efficiency. We ask what the lab-trained price model learns and whether it transfers: to a second laboratory dataset (Lin et al., 2020), to a simulated double auction where the true values are known, to the Spanish intraday electricity market (OMIE) and to Kalshi prediction markets.

**Section and table numbers.** The numbers in this README (sections, tables, appendices) refer to the extended version of the report. The submitted 4-page report covers the same results under other numbers:

| extended report | submitted report |
|---|---|
| II-A (what the model is), Figure 1 | III, Figure 1 |
| II-B (sign of the correction), Tables I, II | IV, Tables I, II |
| II-C (failure to transfer) | V |
| II-D, II-E (what transfers, when a correction helps), Tables III, IV, VI | VI, Table III (and Appendix F, Table XVI) |
| III-A to III-C (simulator), Tables VII to IX | Appendix C, Tables VI to VIII |
| III-D, VI-A (heterogeneous training, enriched features) | VIII (and Appendix F, Table XV) |
| IV (limits of the efficiency target) | VIII (Limits) |
| V (Kalshi), Table XV | VII, Table IV |
| VI-C (GRU) | VIII (and Appendix F, Table XV, Figure 3) |
| data overview (`data_overview/`) | Appendix B, Table V, Figure 2 |
| App. A-A to A-C (robustness), Tables XVII to XX | Appendix E, Tables XI to XIV |
| App. A-D (shading grid and dial), Tables XXI, XXII | Appendix D, Tables IX, X |
| App. A-E (cross-validation design) | Appendix G, Table XVII |

Parts of the extended report that are not in the submitted one (for example Kalshi Tables XIII, XIV, XVI, the hidden-book Table X and the interval results of VI-B) are still produced by the steps listed below.

## Reproducing the results

```bash
python reproduce.py                 # lists every step, the report table it produces, and whether it can run
python reproduce.py --run           # runs every step whose inputs are present (fast steps only, about 6 minutes)
python reproduce.py --run --slow    # also model fitting and simulations (much longer, not timed as a whole)
```

**Expected runtime.** Measured on an Apple M1 laptop (8 cores): `python reproduce.py --run` about 6 minutes; the GBT/GRU model step of `enriched/` alone (slow) about 6 minutes.

Each step writes into the `results/` folder of its part, and `reproduce.py` reports whether the new output is identical to the committed one. Logs are written to `logs/`. Every part lists its steps in `<folder>/reproduce_steps.py`.

**Simulator steps reuse saved runs.** `sim_seeds`, `sim_masks` and `sim_common_value_dial` resume from the runs already saved in `sim/results/` (`seeds.json`, `masks_all.csv`, `common_value_dial.json`), so they finish in seconds and only rebuild the summaries. To recompute from scratch, delete those three files first and run the steps again (much longer). Recomputing one seed of every scenario with `sim_seeds.py 1` takes about two minutes and reproduced the saved scores exactly.

**One fast step needs a slow one first.** `lab/lab_cutoffs_gaps` reads `lab/results/blocks_cache/lin_blocks.ft`, which the slow step `lab/retrain_blocks` writes (not committed, about 10 minutes). Without it the step is skipped: run `python reproduce.py --run --slow --only retrain_blocks lab_cutoffs_gaps`.

To browse the results without running anything, open [`report_tables.ipynb`](report_tables.ipynb) (simulator, laboratory and Kalshi parts): it reads the committed result files and explains every table.

## Setup

1. Python 3.10 and the packages in `requirements.txt` (`pip install -r requirements.txt`). Jupyter is needed only for the notebook.

   **Environment.** `requirements.txt` is the single environment for the whole repository (exact versions); the paper's models and the `sim/`, `lab/` and `kalshi/` steps reproduce the committed results with it. The two OMIE steps of `electricity/` (`omie_zero_shot`, `omie_adaptive`) were produced with a newer stack (Python 3.14, listed in `docs/requirements-electricity-shading-environment.txt`); with `requirements.txt` two columns differ slightly (`win_fraction` by about one contract, for example 0.47 against 0.48, and `spearman_rho` by less than 0.001). The check allows exactly these two and prints a note; every other column must match. PyTorch is needed only for the GRU in `enriched/`.
2. The code and data of the paper, at the commit we used, in `inverse_experimental_markets-main/`:
   ```bash
   git clone https://github.com/asikist/inverse_experimental_markets.git inverse_experimental_markets-main
   git -C inverse_experimental_markets-main checkout e0eb05779abf52efcbfe95bf85b5c1bd32efcf69
   ```
   It provides the laboratory data of Ikica et al. (`data/Data.csv`, `data/preprocessed/*.ft`; follow its README to build them) and the data of Lin et al. (`new_data/Experimental-double-auctions-main/Data/`).
3. The lab models: `python reproduce.py --run --only train_models` writes `model_cache/` (two files of 93 MB, not committed).
4. Optional, for the Kalshi steps that rebuild the per-minute panel from the raw books: `python kalshi/download_recordings.py`.

## Repository layout

| folder | report | contents |
|---|---|---|
| `sim/` | Section III | simulated double auction with a known answer key; scenarios, seeds, hidden-book experiment |
| `lab/` | Sections II-B, II-C, VI-B, App. C | waiting vs executed orders, Lin et al. transfer, deal cutoffs, price intervals |
| `kalshi/` | Section V, App. A | recorder, minute-by-minute scoring, option value, models on recorded books, robustness, costs |
| `electricity/` | Sections II-B to II-E, App. B | OMIE intraday electricity: stage transfer of the lab models, evaluation against late transaction prices, chronological tests, robustness checks; see `electricity/README.md` |
| `shading/` | Sections II-B, II-E, III-D, App. D | controlled shading experiments, training on heterogeneous simulated markets, feature ablation, frozen-model validation; see `shading/README.md` |
| `enriched/` | Sections II-A, VI-A, VI-C, VIII | baseline reproduction, Figure 1 collapse check, 70-feature GBT & Causal GRU, paired 89-game Wilcoxon tests, LOBO ablation |
| `polymarket/` | not in the report | first exploration of Polymarket books; see `polymarket/README.md` for why it was dropped |
| `report_evidence/` | App. D, III-D, VI-A, OMIE tables | result tables of the electricity and shading parts, with scripts that rebuild and verify them |
| `data_overview/` | appendix (data) | descriptive statistics of the four markets: sizes, phases, empty sides, normalised inputs, lab targets, Kalshi outcomes; see `data_overview/README.md` |
| `docs/` | | `NOTES.md`: decisions, things tried and dropped, known limitations; `REPRODUCE_ELECTRICITY_SHADING.md`: setup and data for the electricity and shading parts |

## Report tables

| report | step in `reproduce.py` | result file |
|---|---|---|
| Table I (lab, Lin, Kalshi rows), Table XX | `lab/lab_cutoffs_gaps` | `lab/results/reference_gaps.csv`, `cutoffs_deals.csv` |
| II-C, Lin et al. transfer | `lab/retrain_blocks` | `lab/results/blocks_table.csv` |
| II-C, cost of the lab constant | `kalshi/robust`, `kalshi/shift_cost` | `kalshi/results/robust/option_and_bias.csv` |
| Tables VIII, IX | `sim/sim_seeds` | `sim/results/seeds_summary.csv` |
| Table X, Figure 3 | `sim/sim_masks` | `sim/results/masks_summary.csv`, `fig_masks.png` |
| Section III-D, empirical common-value dial | `sim/sim_common_value_dial` | `sim/results/common_value_dial_summary.csv`, `common_value_dial.png` |
| Table XIII, Section V-F | `kalshi/minute_eval` | `kalshi/results/minute_eval/` |
| Tables XIV, XV | `kalshi/models_fit`, `kalshi/models_score` | `kalshi/results/models_eval/` |
| Table XVI | `kalshi/costs` | `kalshi/results/models_eval/costs_*.csv` |
| Table XVII | `kalshi/depth`, `kalshi/robust`, `kalshi/day_resample` | `kalshi/results/depth/`, `kalshi/results/robust/` |
| Section VI-B | `lab/cep_intervals` | `lab/results/intervals/` |
| Section II-A (Figure 1) | `enriched/paper_gbt_collapse` | `enriched/results/fig_paper_gbt_collapse.png`, `paper_gbt_collapse.json` |
| Sections VI-A, VI-C | `enriched/baselines` | `enriched/results/baselines_{cep,ae}.csv` |
| Sections VI-A, VI-C, VIII | `enriched/models_and_ablation` | `enriched/results/models_{cep,ae}.csv`, `significance_{cep,ae}.csv`, `lobo_ablation.csv`, `fig0..4*.png` |
| Appendix, data overview | `data_overview/data_overview` | `data_overview/results/markets.csv`, `lab_targets.csv`, `fig_feature_profiles.png` |

## Data

| data | where | size |
|---|---|---|
| Ikica et al. (2023), Lin et al. (2020) | paper repository (Setup, step 2) | about 300 MB |
| Kalshi, 1,328 settled markets: market list, strikes, Coinbase candles, Kalshi one-minute candles | committed in `kalshi/calib/` (`raw.zip` is unpacked by `reproduce.py`) | 3 MB |
| Kalshi, 179 recorded markets: per-minute panel | committed in `kalshi/results/models_eval/` | 2 MB |
| Kalshi, raw recorded books and trades (7-9 Dec, 28 Nov 2026) | release `data-2026-12` of this repository, fetched by `kalshi/download_recordings.py` (SHA-256 checked) | 359 MB zip |
| OMIE, December 2023 | official OMIE archive, see `electricity/` | |

The Kalshi data were collected from Kalshi's public API (no account needed) and the spot prices from Coinbase's public API. The Kalshi recordings cannot be downloaded again from Kalshi, which is why they are hosted separately.

## External code and libraries

The models, preprocessing and equilibrium computation are those of Asikis and Nax, used unchanged from their repository (MIT licence, see its `LICENSE.txt`). Libraries: NumPy, pandas, scikit-learn, CatBoost, statsmodels, SciPy, Matplotlib and PyArrow (see `requirements.txt`).
