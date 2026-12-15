# Enriched Features, Causal GRU, and Baseline Reproduction (`enriched/`)

Report sections: **II-A (Figure 1), VI-A, VI-C, and VIII (laboratory follow-up)**.

## What this module does
1. **`preprocess_ikica.py`** (`preprocess`, fast): Reconstructs the cleaned event table (`86,381` rows), snapshot dataset (`54,607` rows), and the teammate's portable **70-column orderbook blocks** (`canonical` 22 + `waiting` 22 + `executed` 22 + 4 side-presence flags; `max_abs_diff < 1e-9` parity) from `inverse_experimental_markets-main/data/Data.csv`, writing untracked caches under `enriched/cache/` and verification stats to `enriched/results/preprocess_check.json`.
2. **`plot_paper_gbt_collapse.py`** (`paper_gbt_collapse`, fast): Generates Figure 1 (`enriched/results/fig_paper_gbt_collapse.png`) showing how the paper's 3-tree `learning_rate=0.01` GBT collapses to $\hat{p}_{\mathrm{GBT}} \approx X_{\mathrm{median}} + c_0 \cdot X_{\mathrm{iqr}}$ across the 50 out-of-sample splits (`paper_gbt_collapse.json`).
3. **`run_baselines.py`** (`baselines`, fast): Reproduces all four Ikica et al. baselines (`EMH`, `CEMH`, `OB-RLM`, `GBT`) in pure `scikit-learn` across the 50 canonical splits (`baselines_cep.csv`, `baselines_ae.csv`).
4. **`run_enriched_models.py`** (`models_and_ablation`, slow, requires `torch`): Runs leakage-free 2-stage 5-fold `GroupKFold` CV inside Split 0's training games, evaluates 7 models spanning three families (`Linear-Ridge`, `L1 GBT`, and PyTorch `Residual Causal GRU`) across all 50 splits, computes paired **89-game clustered & 50-split Wilcoxon signed-rank + 95% bootstrap tests**, and runs 50-split Leave-One-Block-Out (LOBO) ablations (`cv_selected_params.json`, `models_{cep,ae}.csv`, `significance_{cep,ae}.csv`, `block_importance.csv`, `lobo_ablation.csv`, and `fig0..fig4*.png`).

## Usage (from repository root)
```bash
python reproduce.py --run --part enriched         # fast steps: preprocess, Fig. 1, baselines (~2.5 min)
python reproduce.py --run --slow --part enriched  # also runs CV + 50-split Ridge/GBT/GRU + LOBO (~12 min; needs torch)
python enriched/run_enriched_models.py --smoke --out-dir enriched/cache/smoke_test  # fast 2-split smoke check (<1 min)
```

`enriched/notebooks/` keeps the original exploratory/reporting notebooks (`eda.ipynb`, `baselines.ipynb`, `ml.ipynb`) for reference.
