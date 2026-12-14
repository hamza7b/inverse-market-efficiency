# Reproduce the electricity and controlled-simulation experiments

This is a component guide for the team repository. Run commands from its root. Original scientific protocol and limitations are documented under `electricity/`, `sim/shading_experiments/`, `sim/robust_learning/`, and `report_evidence/`. The base simulator is a team contribution; the shading/robust learning experiments extend it. The real-market target is a late transaction-price proxy, not observed CEP.

## Setup

Create a Python virtual environment and install the dependencies listed in the team's `requirements.txt`. The dependencies specific to the electricity and controlled-simulation experiments are listed in `requirements-chemas-part.txt`, and the original working environment is recorded in `requirements-chema-environment.txt`.

The experiments use the original authors' repository, which must be cloned at the root of this repository, alongside `electricity/` and `sim/`:

```bash
git clone https://github.com/asikist/inverse_experimental_markets.git inverse_experimental_markets-main
git -C inverse_experimental_markets-main checkout e0eb05779abf52efcbfe95bf85b5c1bd32efcf69
```

This is the exact upstream commit recorded in the original working environment. No local modifications were made to the upstream repository at the time of verification.

Follow the upstream repository's instructions to obtain or generate the following files:

- `data/Data.csv`
- `data/preprocessed/time_aggregate_dataset.ft`
- `data/preprocessed/original_df.ft`

Review the upstream dependencies and license. The nested repository is an external dependency and is not tracked in this repository.

The final simulation-learning and evaluation environment uses Python 3.14.3, with installed dependencies recorded in `requirements-chema-environment.txt`. Earlier laboratory models were trained in a different environment: the embedded CatBoost checkpoint metadata identifies version 1.2.8, whereas the newer robust-learning models use CatBoost 1.2.10. Original checkpoints are preserved to allow evaluation without retraining these models.

OMIEData, Jupyter and nbconvert are additional dependencies for raw day-ahead data retrieval and notebook execution. They are not installed in the final simulation-learning environment, and their original versions have not been recovered.

### OMIE electricity data

The electricity experiments use historical continuous intraday market data published by OMIE for December 2023.

**Official sources:**

- Historical market data: https://www.omie.es/en/file-access-list
- Legal notice and data usage conditions: https://www.omie.es/en/legal-warning

The required raw data archives must be placed in `electricity/data/`:

| Archive | Contents |
|---|---|
| `orders_202312.zip` | 31 daily continuous intraday order reports |
| `trades_202312.zip` | 31 daily continuous intraday transaction reports |

The SHA-256 checksums of the original archives are:

- `orders_202312.zip`: `b522d5819c47683a28ef146f4ddee929103c3907432893d9ab0a14a57f22b11e`
- `trades_202312.zip`: `bbd4dd8e9893bbae3cbfbafa0677d765041d3bcb7cb7af05753de3c3be5ed05d`

The raw archives are not tracked in Git because redistribution permissions have not been confirmed. They can be obtained from the official OMIE historical data repository, subject to its data-access conditions.

Day-ahead price sources and associated metadata are documented in `electricity/results/omie_day_ahead_matched.csv`. The OMIEData Python library (https://pypi.org/project/OMIEData/) is used for historical day-ahead data retrieval.

Processed evaluation datasets, experimental predictions, model checkpoints, figures and result tables are included to support verification of the reported results without requiring the complete raw-data preparation pipeline.

## Quick verification (saved outputs, no fitting)

```bash
python report_evidence/check_submission.py
python report_evidence/rebuild_evidence.py --out report_evidence_repro
python sim/robust_learning/compare_features.py --out sim/robust_data/feature_diagnostics_repro
python sim/robust_learning/evaluate_omie_transfer.py --out electricity/results/sim_transfer_repro
```

`check_submission.py --with-raw --with-batches` also checks the local raw archives and presence of all 100 feature batches if downloaded. Results from the original run are stored separately. The two latter commands use saved predictions and checkpoints, respectively. Compare numeric CSVs to saved outputs with tolerances rather than requiring bitwise equality for new floating-point runs.

## Electricity pipeline

Stage-transfer inference and fitting of the two early specialists (uses the preserved full-lab baseline):

```bash
python electricity/scripts/run_stage_transfer.py --repo inverse_experimental_markets-main --out electricity/results/stage_repro
```

For an end-to-end rebuild of the legacy evaluation, work in a disposable clone. Run stage transfer with `--out electricity/results` (writes new specialists to `results/`; copy them into `electricity/models/` only for a deliberate regenerated-model run). Then:

```bash
python electricity/scripts/fetch_omie_day_ahead.py
python electricity/scripts/compute_late_intraday.py
python electricity/scripts/build_eval_dataset.py
python electricity/scripts/make_figures.py
```

Open and run all cells of `electricity/omie_validation.ipynb` (or execute with nbconvert from the electricity directory). The notebook writes original benchmark figures and tables. The day-ahead script fetches historical source files; the saved metadata also describes additional cross-checks not all automated by that script. For the final December analysis, use the saved stage snapshots, three saved lab checkpoints, raw archives and matched benchmark tables:

```bash
python electricity/scripts/omie_followup.py --out electricity/results/followup_repro
python electricity/scripts/omie_adaptive.py --input electricity/results/followup_repro/checkpoints.csv --out electricity/results/adaptive_repro
python sim/robust_learning/evaluate_omie_transfer.py --checkpoints electricity/results/followup_repro/checkpoints.csv --out electricity/results/sim_transfer_repro
```

### Original laboratory baseline reconstruction

The original full-lab CatBoost checkpoint was trained using CatBoost 1.2.8. A reconstruction script is provided to reproduce its recovered training configuration:

```bash
python electricity/scripts/rebuild_lab_baseline.py
```

The reconstruction uses 21,966 laboratory snapshots and the original 22-dimensional feature representation. Using CatBoost 1.2.10, the reconstructed model achieves a mean absolute prediction difference of 0.03014 price units relative to the archived checkpoint on the laboratory inputs. The maximum absolute difference is 8.57465 price units.

The reconstructed model is therefore not numerically identical to the archived model. Differences may arise from library versions or unrecovered details of the historical training procedure. Exact historical training equivalence has not been established.

The original checkpoint is preserved and used for all reported experiments. The reconstruction script writes its outputs to a separate directory and does not overwrite the original model.

## Controlled simulations and learning

Earlier mechanism experiments (run in a disposable clone; their scripts may overwrite existing outputs):

```bash
python sim/shading_experiments/initial/run_shading.py --seeds 6 --games 8 --offers 45
python sim/shading_experiments/fixed_total/run_fixed_total.py --seeds 6 --games 8 --offers 45
python sim/shading_experiments/common_value_interaction/common_value_shading_package/run_common_shading.py --markets 24 --offers 36 --total-shading 0.40
python sim/shading_experiments/common_value_interaction/common_value_shading_package/run_common_shading.py --markets 24 --offers 36 --total-shading 0.04
python sim/shading_experiments/common_value_interaction/analyze_interaction.py
```

The fixed-total runner fits the two flexible 100-tree source-lab models; the common-weight runner consumes their preserved copies under `prior/`. The source profiles are extracted with `python sim/shading_experiments/common_value_interaction/common_value_shading_package/extract_source_profiles.py inverse_experimental_markets-main/data/Data.csv`. The saved CSV is hash-checked and has CRLF bytes: do not overwrite the original when testing on another OS; the generated numeric contents can be compared separately.

The main grid has 20 seeds, five draws each, five total shading levels, five asymmetries, five common-reference weights and two feedback modes. For a fresh run (new directory, not the archived Windows design):

```bash
python sim/shading_experiments/common_value_interaction/run_grid.py --out sim/robust_data/grid_repro
python sim/robust_learning/train_robust.py --grid sim/robust_data/grid_repro --out sim/robust_data/learning_v1_repro
python sim/robust_learning/train_robust.py --grid sim/robust_data/grid_repro --features rich --out sim/robust_data/learning_v2_rich_repro
python sim/robust_learning/compare_features.py --canonical sim/robust_data/learning_v1_repro/test_predictions.csv.gz --rich sim/robust_data/learning_v2_rich_repro/test_predictions.csv.gz --out sim/robust_data/feature_diagnostics_repro
python sim/robust_learning/ablate_features.py --grid sim/robust_data/grid_repro --canonical-run sim/robust_data/learning_v1_repro --rich-run sim/robust_data/learning_v2_rich_repro --out sim/robust_data/feature_ablation_repro
```

The grid can take considerable CPU time. Preserve all original model files. If the original 100 feature batches are provided via an archive, use `--grid sim/robust_data/grid` instead to skip simulation and regenerate models from the exact exported features. Grid metadata contains paths with OS-specific separators; do not resume a Windows design on Linux by editing the original metadata. Use a fresh `--out`. For final validation of the actual frozen models, use the archived `learning_v1` and `learning_v2_rich` directories and original source files:

```bash
python sim/robust_learning/validate_frozen.py --smoke --out sim/robust_data/frozen_validation_smoke_repro
python sim/robust_learning/validate_frozen.py --out sim/robust_data/frozen_validation_repro
```

This last step loads saved models, uses new simulation profiles, and performs no fitting. The historical source hashes are enforced. All fresh runs must use empty output directories where required.

## Saved artifacts

Keep source code, the 3 OMIE checkpoints, 12 canonical/enriched GBT checkpoints, 4 additional ablation checkpoints, all lab baselines, final result CSVs/figures, configuration JSONs, profile splits and test predictions. Keep the archived simulation grid summaries. Large per-batch generated artifacts may be distributed separately (give graders a stable accessible link, checksum, extraction instructions), or regenerated with the runner. Keep original outputs and scripts in version control, not smoke outputs, caches, log files or the venv. No need to change scientific model choices for submission.

## Before submission

The upstream repository commit, historical source hashes, frozen model hashes and experimental configurations are recorded for reproducibility. The original Python environment is provided alongside the component requirements.

To verify the submission, clone the repository into a clean working directory, install the dependencies, obtain the required external datasets and run the quick verification commands described above. Where computational resources permit, reproduce the complete pipeline using separate output directories.

### Historical naming and integrity

The archived experiment JSON files retain the paths and SHA-256 hashes recorded when the runs were performed. The runner was subsequently renamed to `run_grid.py` and its default output path changed to `sim/robust_data/grid`. `grid_provenance.py` verifies the original SHA-256 after reversing exactly that single path-string edit; every other historical dependency must match byte-for-byte. Do not edit historical JSON files or disable hash checks. Rename the original output directory to `grid` without changing its contents. Do not resume the archived grid using the renamed runner; generate a separate `grid_repro` directory. Preserve archived model checkpoints and scores.

The upstream commit and original dependency environment have been recorded. The original baseline fitting recipe, external data redistribution permissions and clean-clone end-to-end verification must be documented separately.
