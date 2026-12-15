# Path migration and feature export

Run commands from the project root. These changes assume the original paper repository is a sibling of `sim/` and `electricity/`, as in the electricity script. The legacy location inside `sim/` is supported if the sibling does not exist. To override, set `PAPER_REPO` to its absolute path (for PowerShell: `$env:PAPER_REPO = 'C:\path\to\inverse_experimental_markets-main'`). No second copy is required.

## Path changes

- `sim_paths.py`: central paper repository, simulator and feature-helper paths; adds the paper root and `scripts/` to Python's import path.
- `sim_market.py`, `sim_support.py`: absolute source-data paths, independent of working directory.
- `sim_eval.py`, `sim_seeds.py`, `sim_check_new.py`, `train_models.py`: replace `Simulation.*` imports with sibling imports for direct script execution; use absolute cache/output paths where needed. Run with `python sim/<script>.py`, not `python -m sim.<script>`.
- `initial/run_shading.py`, `fixed_total/run_fixed_total.py`: locate `sim/` via `parents[1]`; use shared `feature_ref/` for the Feather reader; no `chdir`.
- `common_value_interaction/common_value_shading_package/run_common_shading.py`: locate `sim/` via `parents[2]`.
- `fixed_total/feature_ref/run_visibility_curves.py`: locate `sim/` via `parents[2]`; use the shared paper repository.

## Generate source profiles and run a smoke test

```bash
python -m pip install -r sim/requirements.txt
python shading/shading_experiments/common_value_interaction/common_value_shading_package/extract_source_profiles.py inverse_experimental_markets-main/data/Data.csv
python shading/shading_experiments/common_value_interaction/common_value_shading_package/run_common_shading.py --markets 2 --offers 12 --total-shading 0.40 --export-features --out shading/robust_data/smoke
```

The source extraction expects the actual authors' `data/Data.csv`. For the two legacy shading runners, the paper's preprocessed Feather files are also required; for the original Lin analysis, its additional Lin source and preprocessed files are required.

## Generate the paired datasets

The 24-market, 36-offer settings below are from the original package README. Use the same seed and number of offers in both commands so the base market draws are paired. Output directories are separate from historical results.

```bash
python shading/shading_experiments/common_value_interaction/common_value_shading_package/run_common_shading.py --markets 24 --offers 36 --total-shading 0.40 --seed 283041 --export-features --out shading/robust_data/shading_40
python shading/shading_experiments/common_value_interaction/common_value_shading_package/run_common_shading.py --markets 24 --offers 36 --total-shading 0.04 --seed 283041 --export-features --out shading/robust_data/shading_04
```

Optional fixed-total experiment, which retrains the source-lab controls:

```bash
python shading/shading_experiments/fixed_total/run_fixed_total.py --seeds 6 --games 8 --offers 45 --export-features --out shading/robust_data/fixed_total
```

## Feature schema

Each `features.csv.gz` contains one row per original snapshot, all snapshot metadata and saved predictions, the exact 70 normalized model inputs, `feature_median`, `feature_scale`, `target_residual = ce - revealed_mid`, and `target_residual_normalized = target_residual / feature_scale`. The first 22 inputs of the 70-vector are exactly the canonical inputs; they are not stored twice. Import `CANONICAL_COLUMNS` and `RICH_COLUMNS` from `feature_export.py` for the input order. Canonical, waiting and executed blocks each contain buyer then seller quantiles q00, q01, ..., q10 (0%, 10%, ..., 100%). The last four fields indicate side availability. Normalization and masks are exactly as used by the original runners; the no-feedback branch of the common-value runner has zero/masked waiting and executed blocks, unlike the fixed-total runner. Start ML training with `feedback == True`; do not mix these representations silently.

To predict normalized residual `r_hat` in price units, use `revealed_mid + feature_scale * r_hat`. For a direct model trained on `(ce - feature_median)/feature_scale`, use `feature_median + feature_scale * y_hat`.

Do not use `ce`, equilibrium quantity/interval width, shading parameters, common-value weight, scenario/profile IDs, future information, or error metrics as model inputs. For a fair direct-vs-residual comparison use the same observable inputs (include the normalized midpoint for both if desired). Treat zero-equilibrium-quantity markets separately: their CEP label is the midpoint of a non-unique no-trade interval. Split by source profile (`source_treatment`, `source_game`) or at minimum `base_market_id` across the paired shading files, not by individual snapshot. For the fixed-total runner `source_profile_index` identifies draws from the ordered `lab_inputs()` list; it is not directly comparable to common-value source IDs. When testing on real lab markets, avoid reusing those markets' private valuations in training or pretraining if claiming strict held-out generalization.

## Verification

The updated code was syntax-checked. A smoke run used two artificial profiles, the real simulator Round class and the three actual saved CatBoost models; it exported 1,100 rows and all saved predictions were reproduced from the exported features to numerical precision. The paper repository itself was unavailable in the uploaded archives, so the test used an isolated stub for its unused equilibrium import (the common-value runner has its own equilibrium function). The full real-data experiments, legacy model training and real source-repo imports have not been rerun. No stub or artificial input data is included in this update.
