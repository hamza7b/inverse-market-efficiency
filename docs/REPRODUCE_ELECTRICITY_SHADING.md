# Reproduce the electricity and controlled-simulation experiments

This is a component guide for the team repository. Run commands from its root. Original scientific protocol and limitations are documented under `electricity/`, `shading/shading_experiments/`, `shading/robust_learning/`, and `report_evidence/`. The base simulator is a team contribution; the shading/robust learning experiments extend it. The real-market target is a late transaction-price proxy, not observed CEP.

## Setup

The team's dependencies are listed in the root
`requirements.txt`.

Optional dependencies for historical data retrieval
and notebook execution include OMIEData, Jupyter
and nbconvert.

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

The final simulation-learning and evaluation environment uses Python 3.14.3, with installed dependencies recorded in `docs/requirements-electricity-shading-environment.txt`. Earlier laboratory models were trained in a different environment: the embedded CatBoost checkpoint metadata identifies version 1.2.8, whereas the newer robust-learning models use CatBoost 1.2.10. Original checkpoints are preserved to allow evaluation without retraining these models.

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

## Quick numerical verification (no full model retraining)

From the repository root:

```bash
python reproduce.py --part electricity shading
python reproduce.py --run --part electricity shading
```

The first command lists available reproduction steps and their required inputs. The second executes the fast steps, without retraining models or regenerating the full simulation grid.

The verification wrapper (`report_evidence/reproduce_and_verify.py`) runs each evaluation in a fresh temporary directory and compares every generated CSV against its archived counterpart using relative tolerance `1e-7` and absolute tolerance `1e-8`. Reference artifacts are never overwritten. Numerical discrepancies cause a nonzero exit status.

The fast pipeline verifies:

- OMIE zero-shot transfer: 2 CSV files.
- OMIE adaptive learning: 4 CSV files.
- Enriched-feature diagnostics: 4 CSV files.
- Report evidence reconstruction: 18 CSV files.

All 28 comparisons passed in two consecutive executions in the verified Python environment.

With the raw OMIE archives available, an additional six CSV files can be verified:

```bash
python reproduce.py --run --slow --only omie_followup
```
All six additional OMIE follow-up CSV comparisons passed
through the unified reproduction framework in the verified
environment, bringing the total number of successful
numerical comparisons to 34.

The complete artifact integrity check, including external data, is:

```bash
python report_evidence/check_submission.py --with-raw --with-batches
```

The quick verification commands can be executed repeatedly without manually deleting previous outputs.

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
python shading/robust_learning/evaluate_omie_transfer.py --checkpoints electricity/results/followup_repro/checkpoints.csv --out electricity/results/sim_transfer_repro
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
python shading/shading_experiments/initial/run_shading.py --seeds 6 --games 8 --offers 45
python shading/shading_experiments/fixed_total/run_fixed_total.py --seeds 6 --games 8 --offers 45
python shading/shading_experiments/common_value_interaction/common_value_shading_package/run_common_shading.py --markets 24 --offers 36 --total-shading 0.40
python shading/shading_experiments/common_value_interaction/common_value_shading_package/run_common_shading.py --markets 24 --offers 36 --total-shading 0.04
python shading/shading_experiments/common_value_interaction/analyze_interaction.py
```

The fixed-total runner fits the two flexible 100-tree source-lab models; the common-weight runner consumes their preserved copies under `prior/`. The source profiles are extracted with `python shading/shading_experiments/common_value_interaction/common_value_shading_package/extract_source_profiles.py inverse_experimental_markets-main/data/Data.csv`. The saved CSV is hash-checked and has CRLF bytes: do not overwrite the original when testing on another OS; the generated numeric contents can be compared separately.

The main grid has 20 seeds, five draws each, five total shading levels, five asymmetries, five common-reference weights and two feedback modes. For a fresh run (new directory, not the archived Windows design):

```bash
python shading/shading_experiments/common_value_interaction/run_grid.py --out shading/robust_data/grid_repro
python shading/robust_learning/train_robust.py --grid shading/robust_data/grid_repro --out shading/robust_data/learning_v1_repro
python shading/robust_learning/train_robust.py --grid shading/robust_data/grid_repro --features rich --out shading/robust_data/learning_v2_rich_repro
python shading/robust_learning/compare_features.py --canonical shading/robust_data/learning_v1_repro/test_predictions.csv.gz --rich shading/robust_data/learning_v2_rich_repro/test_predictions.csv.gz --out shading/robust_data/feature_diagnostics_repro
python shading/robust_learning/ablate_features.py --grid shading/robust_data/grid_repro --canonical-run shading/robust_data/learning_v1_repro --rich-run shading/robust_data/learning_v2_rich_repro --out shading/robust_data/feature_ablation_repro
```

The grid can take considerable CPU time. Preserve all original model files. If the original 100 feature batches are provided via an archive, use `--grid shading/robust_data/grid` instead to skip simulation and regenerate models from the exact exported features. Grid metadata contains paths with OS-specific separators; do not resume a Windows design on Linux by editing the original metadata. Use a fresh `--out`. For final validation of the actual frozen models, use the archived `learning_v1` and `learning_v2_rich` directories and original source files:

```bash
python shading/robust_learning/validate_frozen.py --smoke --out shading/robust_data/frozen_validation_smoke_repro
python shading/robust_learning/validate_frozen.py --out shading/robust_data/frozen_validation_repro
```

This last step loads saved models, uses new simulation profiles, and performs no fitting. The historical source hashes are enforced. All fresh runs must use empty output directories where required.

### Retraining from archived simulation features

The full controlled grid contains 25,000 simulated markets. Its 100 exported feature batches can be regenerated using the grid runner or obtained separately through authorized artifact storage.

The original archive is named `simulation_grid_batches.tar.gz`.

- Size: 216,036,691 bytes.
- SHA-256: `28D181063F6B77315B9358740D3FFADDA5662206C70DCD4265FBEB40A01CA15C`

Extract the archive from the repository root:

```bash
tar -xzf simulation_grid_batches.tar.gz -C shading/robust_data/grid
```

The resulting `batches/` directory must be located under `shading/robust_data/grid/`.

Retrain using the exact exported feature batches:

```bash
python shading/robust_learning/train_robust.py --grid shading/robust_data/grid --out shading/robust_data/learning_v1_repro

python shading/robust_learning/train_robust.py --grid shading/robust_data/grid --features rich --out shading/robust_data/learning_v2_rich_repro

python shading/robust_learning/ablate_features.py --grid shading/robust_data/grid --canonical-run shading/robust_data/learning_v1_repro --rich-run shading/robust_data/learning_v2_rich_repro --out shading/robust_data/feature_ablation_repro
```

Use fresh output directories for retraining. The original archived models and results should not be overwritten.

The simulation archive is not required for quick numerical verification. Its redistribution is subject to the applicable permissions for the underlying source data.

## Saved artifacts

Keep source code, the 3 OMIE checkpoints, 12 canonical/enriched GBT checkpoints, 4 additional ablation checkpoints, all lab baselines, final result CSVs/figures, configuration JSONs, profile splits and test predictions. Keep the archived simulation grid summaries. Large per-batch generated artifacts may be distributed separately (give graders a stable accessible link, checksum, extraction instructions), or regenerated with the runner. Keep original outputs and scripts in version control, not smoke outputs, caches, log files or the venv. No need to change scientific model choices for submission.

## Before submission

The upstream repository commit, historical source hashes, frozen model hashes and experimental configurations are recorded for reproducibility. The verified Python environment is recorded in
`docs/requirements-electricity-shading-environment.txt`, alongside the
team's shared root `requirements.txt`.

To verify the submission, clone the repository into a clean working directory, install the dependencies, obtain the required external datasets and run the quick verification commands described above. Where computational resources permit, reproduce the complete pipeline using separate output directories.

### Historical provenance and repository integration

The controlled simulation experiments were originally developed under `sim/` and subsequently migrated to `shading/` for the final team repository. Historical JSON metadata retain the original paths and SHA-256 hashes recorded during the experiments.

The provenance checker accounts for the documented runner rename, directory relocation and reviewed compatibility of the shared simulator implementation. The historical metadata and model checkpoints have been preserved.

The controlled shading experiments use the shared simulator in `sim/sim_market.py`. The reviewed simulator update changes the import setup and the outer simulation routine; the lower-level simulation operations used by these experiments remain unchanged.

Following migration, all 28 fast numerical comparisons and six OMIE follow-up comparisons passed. Fresh grid-generation and frozen-model smoke tests also completed successfully using the shared simulator.

Full regeneration of the 25,000-market grid and complete model retraining have not been repeated after migration. The original experimental artifacts remain the references for the reported results.

The archived full-laboratory baseline is preserved because exact historical retraining equivalence has not been established.
