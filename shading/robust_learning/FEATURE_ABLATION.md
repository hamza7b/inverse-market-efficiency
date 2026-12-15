# Feature block ablation

Run from repository root after `train_robust.py` canonical and rich runs:

```powershell
python shading/robust_learning/ablate_features.py
```

The script uses the same source-profile split, held-out regime levels, full diverse training set, direct normalized CEP target, scale-weighted MAE and 150-tree depth-5 CatBoost configuration. It reuses the canonical and rich predictions from `learning_v1` and `learning_v2_rich` after checking the test keys and settings. Four additional models are trained: canonical plus presence flags, trade count, waiting quotes and their flags, executed quotes and their flags. None uses simulation regime parameters. With `--retrain-baselines` the canonical and rich models are also trained again. Use a fresh `--out` for reruns. Outputs go to `shading/robust_data/feature_ablation/`.

Results: `ablation_scores.csv`, `ablation_contrasts.csv`, `ablation_coverage.csv`, `metadata.json`, saved predictions and new models. Contrasts are paired median market-level MdAPE differences; positive favors the challenger. Pointwise intervals resample held-out source profiles. The stages are all, zero completed trades, any completed trades, exactly one, exactly two, and three or more trades. The samples differ across stages. Exploratory only: this reuses the development test split and is not a causal estimate of the effect of trading. No last transaction price is available in this exported feature grid.

Optional smoke test (trains all six feature sets on one batch):

```powershell
python shading/robust_learning/ablate_features.py --smoke-file shading/robust_data/grid/batches/seed_283041/total_0.400000/features.csv.gz --iterations 5 --threads 2 --bootstrap 100 --out shading/robust_data/ablation_smoke
```
