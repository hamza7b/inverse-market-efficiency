# Evidence consolidation — OMIE and simulation learning

This is a report evidence pack, not a new scientific run. The CSV files are derived from the supplied December OMIE and simulator outputs. Preserve the complete original output tables in their experiment directories. The original exploratory results and the subsequent frozen validation are identified separately.

## Suggested report narrative

1. **What the model learns.** With the paper's settings, its price estimator is approximately a median quote plus a spread-scaled correction. Distinguish the paper's normalization center/scale from the two-sided median-quantile midpoint.
2. **Why the correction changes.** The sign reversal in the laboratory data motivates the controlled shading experiment. In the expanded simulation, at 40% total shading the CEP-minus-median-midpoint residual rises in all 500 paired comparisons when moving from seller-heavy to buyer-heavy shading. This is a simulation mechanism, not identification of shading in real markets.
3. **Why it does not always transfer.** On the 100 OMIE contracts, the original early-checkpoint MedAE is 9.091 EUR/MWh for the lab GBT versus 7.679 for the two-sided median midpoint. The median signed reference-minus-midpoint gap is -0.413 EUR/MWh (-0.445%, median of per-contract gaps divided by absolute reference prices, excluding zero references for the percentage). The lab and Kalshi rows of the cross-market table must be computed by their owners using an explicitly compatible convention; a binary outcome equal to zero cannot be used as a percentage denominator.
4. **What remains useful.** Across all six admissible early reference definitions at each of six early checkpoints, the best-quote midpoint beats the lab GBT in 36/36 comparisons by aggregate MedAE; the median midpoint wins 27/36. Across the twelve admissible late cutoff/target combinations, the median midpoint beats the best-quote midpoint in 12/12, and the last trade beats both in all twelve common-sample comparisons. These are descriptive counts, not independent significance tests. The last pre-trade snapshot is retrospective. Both OMIE midpoints use cumulative, unweighted submissions rather than a reconstructed live book.
5. **Can learning improve transfer?** In December 1–15 vs 16–31 chronological fitting, the midpoint residual changes from -4.615 to +3.480 EUR/MWh. On 48 test contracts, midpoint MedAE = 7.500; constant correction = 9.082; paper-scale proportional correction = 10.034; residual GBT = 9.499; direct GBT = 10.003. The signed median-spread correction improves aggregate MedAE to 7.197 but worsens MAE (7.552 to 8.488) and the median paired error difference (-0.749). Adaptive corrections do not establish a robust improvement. This is descriptive temporal instability, not proof of changed shading.

## Additional ML results

The grid uses 20 random seeds, five base draws per seed, five totals, five common-reference weights, five asymmetries and two feedback modes: 25,000 scenarios, 848,500 snapshots, 68 source-profile IDs. The ML experiment restricts to feedback enabled and positive equilibrium quantity. It holds out 17 source-profile IDs plus 20% total shading and 75% common-reference weight from training. 2,500 market scenarios, 85,000 snapshots form the exploratory test set. The other 51 profiles furnish 5,428 narrow and matched-diverse rows, or 217,120 full-diverse rows; training settings are fixed (150 trees, depth 5, learning rate .05, MAE weighted by the price normalization scale). Diversity is matched by row count, not by distinct trajectory count.

| Estimator | 22 features | 70 features |
|---|---:|---:|
| Median midpoint | 5.150 | 5.150 |
| Paper GBT | 5.665 | 5.665 |
| Narrow direct | 9.072 | 10.982 |
| Matched diverse direct | 5.414 | 4.732 |
| Full diverse direct | 5.433 | 4.547 |
| Full diverse residual | 5.399 | 4.598 |

Metric: median across markets of the market's median absolute percentage error, using max(abs(CEP),1) as denominator. The full diverse 70-feature direct model's median paired advantage over midpoint = 0.390 pp, 95% profile bootstrap interval [0.111,0.725] (learning-run table). Direct vs residual and full vs matched training comparisons do not establish consistent advantages. The same test split informed the later choices: exploratory, not confirmatory. The lab models may have been trained on source profiles used for simulation evaluation; profile-disjoint training refers to the new models.

Feature-block ablation: against canonical, waiting quotes + flags contribute +0.162 pp [0.086,0.261]; executed quotes + flags +0.085 [0.035,0.155]; trade count alone -0.017 [-0.043,0.003]; all blocks +0.178 [0.097,0.307]. The full rich model does better than either partial representation in the paired comparisons, but these comparisons do not uniquely separate the effects of the flags from the distributions. At 3+ trades, median market MdAPE is 3.926% vs 4.846% midpoint, with +0.636 pp paired advantage [0.139,1.232]. Before trading, enrichment does not improve canonical performance. Different trading stages have different eligible scenarios; do not interpret this as a causal effect.

Zero-shot OMIE: matched diverse training reduces median error from 14.953 to 7.870 (direct) and 14.651 to 7.965 (residual), compared with equally sized narrow datasets. Full diverse direct = 7.709 vs paper GBT 9.091 and midpoint 7.679. Day-clustered paired advantage vs paper = 1.037 [0.519,1.451] EUR/MWh; vs midpoint = -0.038 [-1.089,0.484]. No target-market fitting, but the December sample has been examined repeatedly; simulator latest quote per trader and OMIE cumulative submissions differ. Rich features are not equivalent on OMIE and were not transferred. The target is a late VWAP proxy, not the true CEP. At late checkpoints last transaction price is a much stronger benchmark than the transferred models.

## Simulation shading threshold nuance

`shading_threshold.csv` distinguishes the median across all markets from the median of seed-level medians. The bootstrap interval in the original grid applies to the latter, not the former. Under private valuations and strongly buyer-heavy shading the market-level advantage becomes positive at 10% total shading; the seed-level interval excludes zero from 20% onward. This is not a universal threshold. The 95% common-reference/high-shading cases can have no trades despite positive equilibrium quantity; the common-reference construction retains private offsets and is not an exact common-value market. At identical valuations and zero maximum surplus, AE is undefined. Do not interpret CEP accuracy as evidence of allocation efficiency.

## Source map

- `omie_robustness_appendix.csv`, `omie_cutoff_summary.csv`, `omie_local_learning.csv`, `omie_local_coefficients.csv`: from `electricity/results/followup/`; original files `robustness.csv`, `learning_scores.csv`, `learning_coefficients.csv`.
- `omie_adaptive_learning.csv`: `electricity/results/adaptive/scores.csv`.
- `shading_threshold.csv`: `shading/robust_data/grid/robustness_grid.csv` (supplied original grid); paired bias check from `market_metrics_all.csv`.
- `learning_22.csv`, `learning_contrasts_22.csv`: `shading/robust_data/learning_v1/{scores,contrasts}.csv`.
- `learning_70.csv`, `learning_contrasts_70.csv`: `shading/robust_data/learning_v2_rich/{scores,contrasts}.csv`.
- `feature_pairwise.csv`: `shading/robust_data/feature_diagnostics/feature_contrasts.csv`.
- `ablation_by_phase.csv`, `ablation_pairwise.csv`: `shading/robust_data/feature_ablation/{ablation_scores,ablation_contrasts}.csv`.
- `omie_zero_shot_primary.csv`: `electricity/results/sim_transfer/scores.csv`.
- `omie_transfer_pairwise.csv`: recomputed from `electricity/results/sim_transfer/predictions.csv` at the original early checkpoint, 10,000 resamples of delivery days with replacement, seed 433. Paired advantage is median of baseline absolute error minus challenger absolute error. Positive favors challenger.

All output intervals are pointwise, conditional on fitted models, not simultaneous across models or conditions. OMIE has 18 delivery dates (8 in test); contract-level Wilcoxon p-values do not account for day clustering. The strict target-window checks reject overlapping windows (blank error cells / zero matched count mean inadmissible, not zero error). Second month absent from supplied inputs. Confirm source and dependency hashes locally; no full raw-data regeneration was performed in the consolidation turn.

## Outstanding shared report tasks

- Lab two-/three-deal sensitivity and game-clustered significance tests; visibility discrepancy must be resolved from source values, not by guessing from the plot. The lab and Kalshi rows in the signed-gap table need agreed normalization and checkpoint. Nax confirmed that inner CV should be grouped by game; held-out game results still stand.
- Kalshi details, depth and temporal sensitivity, settlement/spot alignment and fees remain the responsibility of the relevant teammate (coordinate). This pack does not validate those datasets.


## Completed frozen-model validation

The archived run in `shading/robust_data/frozen_validation/` evaluates 20 previously unused source valuation profiles, two draws per profile and 125 regimes (5,000 market scenarios). The frozen enriched GBT has median market MdAPE 5.03% versus 5.75% for the median midpoint; the paired advantage is 0.475 pp [0.097, 0.993]. On matched post-trade observations it beats the last transaction price by a median paired 0.870 pp [0.544, 1.207]. These are within-simulator results, not independent real-market evidence. The original paper baseline may have seen these profiles during laboratory training. See `frozen_scores.csv`, `frozen_contrasts.csv`, `frozen_coverage.csv` and `frozen_metadata.json`. Regenerate the evidence tables with `python report_evidence/rebuild_evidence.py --out report_evidence_repro`.
