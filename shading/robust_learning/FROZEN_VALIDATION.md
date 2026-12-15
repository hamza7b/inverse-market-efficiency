# Final frozen-model validation

Run from repository root. Do not retrain or tune after looking at the new validation results. The existing models are selected on exploratory results: canonical narrow direct, canonical matched diverse direct, canonical full diverse direct, enriched full diverse direct, and the original paper GBT. Baselines: median midpoint, best-quote midpoint, and last transaction price when observable. The main comparison is full_70 vs median_mid across all eligible scenarios; secondary comparisons include full_70 vs full_22, matched_22 vs narrow_22, and post-trade full_70 vs last_trade on the same snapshots. No architecture changes.

Prerequisites: existing `shading/robust_data/learning_v1` and `learning_v2_rich` model files, metadata and profile splits; original source_lab_data.csv and simulator dependencies as used to generate the original grid. The script checks original grid dependency hashes, feature schemas, profile split equality, and distinct seeds. It refuses to overwrite a nonempty output directory. If a dependency changed, inspect the change rather than bypass the hash check.

```powershell
python shading/robust_learning/validate_frozen.py --smoke --out shading/robust_data/frozen_validation_smoke_repro
python shading/robust_learning/validate_frozen.py --out shading/robust_data/frozen_validation_repro
```

The smoke test uses previously examined profiles and a single shading total, so it does not consume fresh validation profiles. The full run samples up to 20 unused lab source profile IDs, excluding exact buyer/seller valuation multisets already present in any of the original 68 profiles and deduplicating exact multisets among candidates. Two fresh random draws per selected profile across all 125 feedback-enabled regimes (up to 5,000 scenarios). The script reports actual eligible and selected profile counts. Positive equilibrium quantity required; percentage-error denominator max(abs(CEP),1). Pointwise bootstrap resamples profile IDs (3,000 resamples); only one validation run, conditional on frozen models. Fresh profile IDs are not necessarily independent of original empirical laboratory treatment designs; the paper baseline may have trained on them. This is validation within the same simulator family, not real-world external confirmation.

If no sufficient distinct unused profile multisets exist, do not claim fresh-profile validation. A weaker alternative, restricted to previously held-out IDs with no exact training valuation multiset match, is:

```powershell
python shading/robust_learning/validate_frozen.py --seed-only --out shading/robust_data/frozen_validation_seed_only
```

This only tests stability to new simulation randomness and cannot independently confirm model-selection choices. If even that fails, report the limitation instead of relaxing the separation silently. The seed-only results must not be pooled with the fresh-profile results.

The outputs include `scores.csv`, `contrasts.csv`, `coverage.csv`, `metadata.json` in the selected full output directory. `market_scores.csv` stores scenario-level results for auditing. No raw feature exports needed. `last_trade` is the most recent transaction price already observed by that snapshot (never a future price); after trades, all compared models use identical snapshots. Stage subsets are conditional, not causal. The script uses the original runner's event loop with one additional output and checks equivalence to the original on the first scenario. A local smoke test was executed with artificial valuation profiles, an unused import stub, and the existing paper/enriched model checkpoints as stand-ins for the locally trained checkpoints. It is not a scientific run; actual source profiles and trained new checkpoints were not supplied to the consolidation environment.

Historical grid metadata retains its original paths and hashes. The compatibility verifier accepts only the exact documented runner rename and output-directory edit; all other dependencies must match their recorded hashes.
