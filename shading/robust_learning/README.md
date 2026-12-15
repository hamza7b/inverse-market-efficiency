# Robust equilibrium-price learning: first experiment

Run from repository root. No simulator rerun needed. Requires Python with numpy, pandas, catboost.

```powershell
python shading/robust_learning/train_robust.py --smoke-file shading/robust_data/grid/batches/seed_283041/total_0.400000/features.csv.gz --iterations 5 --threads 2 --out shading/robust_data/learning_smoke_repro
python shading/robust_learning/train_robust.py --out shading/robust_data/learning_v1_repro
```

The default input is `shading/robust_data/grid/` (design.json and the 100 batches). Output: `shading/robust_data/learning_v1/`. Choose a fresh `--out` for every rerun. `--threads` controls CPU use. `--features rich` is an optional later experiment; use a separate output. The smoke test exercises the pipeline on a single batch, not the full held-out total-shading test. Do not report smoke scores as scientific findings.

## Design

- Keep trading-feedback-enabled snapshots with positive equilibrium quantity. Reconstruct the median-quantile midpoint from canonical q05 features, not the saved best-quote residual. Canonical inputs are the 22 normalized quantiles; optional rich inputs include the extra 48 features. No hidden market parameters, true valuations, CEP, or pretrained predictions enter the new models as features.
- Split original source `(treatment, game)` profiles deterministically (seed 433): 75% train, 25% test, rounding up the number of test profiles. Entire base draws and all interventions for a profile belong to the same split. No test-set hyperparameter selection. The test profiles are new to the newly trained simulator models, not necessarily to the historical lab-trained baselines.
- Exclude 20% total shading and 75% common-reference weight entirely from training for all new models. Test separately on otherwise seen diverse regimes, unseen total, unseen common weight, both unseen, and the narrow training regime. These are exploratory interpolation/combination holdouts inside the simulated parameter range, not extrapolation beyond the grid. Regime choices were made after inspecting existing baseline heatmaps.
- Narrow training uses 40% total shading, zero common-reference weight, buyer-heavy relative asymmetries +37.5% and +75%. This is an experimentally defined proxy for favorable lab-like conditions, not a measured reproduction of actual lab shading. Diverse training uses every allowed configuration. Size-matched diverse training randomly samples rows per base draw to match the narrow row count. Full diverse training uses all eligible training rows. The size-matched comparison controls row count and base-draw composition, not every aspect of within-trajectory correlation or effective sample size.
- For each training set train direct and residual models. Targets: `(ce-feature_median)/feature_scale` and `(ce-median_mid)/feature_scale`. Reconstruct prices using corresponding offsets. Weight normalized-space absolute error by feature scale so the loss corresponds to absolute error in price units, up to a global constant. Models all use 150 trees, depth 5, learning rate 0.05, MAE loss; fixed exploratory settings. The direct predictor already has a normalization-center offset, so this is a test of midpoint-specific residualization, not an unnormalized prediction comparison.
- Compare with median midpoint, revealed best midpoint, paper 3-tree GBT and the existing two 100-tree GBTs. Per snapshot APE denominator `max(abs(ce), 1)`, as in the existing grid. Compute MdAPE per scenario, then median across scenarios; mean MAE across scenarios. Paired advantage is median of within-scenario MdAPE differences, not difference of marginal medians. Pointwise bootstrap intervals resample held-out original profiles with replacement and retain their scenarios; these intervals are conditional on the trained models and do not measure variation across training splits. Multiple comparisons are exploratory.

## Outputs

- `scores.csv`: baseline comparisons by held-out regime, errors, paired advantage, win fraction, profile bootstrap intervals.
- `contrasts.csv`: direct vs residual, matched diverse vs narrow, full vs matched; positive means challenger better.
- `training_sets.csv`: actual training sample counts and regime coverage.
- `profile_split.csv`: leakage-free assignment of original profiles for new models.
- `grid_scores.csv`, `market_scores.csv`: detailed scenario results.
- `test_predictions.csv.gz`, `models/`: predictions and trained checkpoints.
- `metadata.json`: configuration and design.

The first analysis needs scores, contrasts, training_sets, profile_split, grid_scores and metadata. Keep the reference models, experimental metadata,
test predictions and final result tables in version
control. Exclude large generated feature batches,
temporary reproduction directories and smoke-test outputs. Keep `shading/robust_data/` in .gitignore. Real-market transfer and neural architectures are separate subsequent experiments; these results alone cannot establish real-market generalization.
