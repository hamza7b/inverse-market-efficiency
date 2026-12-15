# Nax–Asikis stage-aware CEP transfer to 100 OMIE intraday electricity contracts

## Unified reproduction

From the repository root:

```bash
python reproduce.py --run --part electricity
```

This numerically verifies the archived zero-shot transfer and adaptive correction evaluations without requiring the original OMIE archives.

With the raw December 2023 OMIE data available:

```bash
python reproduce.py --run --slow --only omie_followup
```

The verification wrapper compares regenerated numerical results against the saved reference artifacts without overwriting them.

See the [complete reproduction guide](../docs/REPRODUCE_ELECTRICITY_SHADING.md) for external data acquisition, dependency versions, full reconstruction commands and limitations.


**Run:** 2 December 2026. **Status:** completed real-market inference and diagnostics. **Not an accuracy test:** the field data contain no hidden private valuations / true competitive equilibrium prices.

## Scope

This README documents the original stage-aware transfer
experiment. Subsequent experiments extend the evaluation
to late transaction-price benchmarks, observation-window
sensitivity, chronological local learning, adaptive
correction and zero-shot transfer from simulated markets.

Their results are documented in:

- `results/followup/README.md`
- `results/adaptive/README.md`
- `../shading/robust_learning/OMIE_TRANSFER.md`
- `../report_evidence/README.md`

The real-market benchmark is a transaction-price proxy,
not observed competitive equilibrium price ground truth.

## Scientific question

Does a *stage-aware* predictor trained on early laboratory double-auction observations behave differently from the original all-stage CEP predictor when transferred to real continuous-intraday electricity order histories? Does order representation and market observation cadence affect when stage specialization is applicable?

This experiment complements earlier user-directed laboratory evaluation (89 sessions; 4-fold session-disjoint CV plus leave-one-treatment-out). The laboratory tests found improved early-stage CEP error from stage specialization; **there is no labeled field evaluation** establishing that the improvement transfers to electricity markets.

## Models

1. **Original:** authors' full-data orderbook-only CatBoost CEP model fitted with the hyperparameter search settings in `scripts/lin_eval.py`, from the previous author-matched transfer. Original trained checkpoint is included in `models/original_full_lab_baseline.cbm`.
2. **Early clean specialist:** same CatBoost architecture and fixed selected hyperparameters (`iterations=3`, `depth=3`, `learning_rate=0.01`, `max_leaves=10`, `Quantile`, `Lossguide`) trained on *only* 2,625 canonical lab snapshots where `n_unique_deals_round == 0`.
3. **Early augmented specialist:** fitted on the same early lab snapshots plus four participant-masked training views (25% masking with seeds 191, 193; 50% masking with seeds 197, 199). Participant masking removes an entire lab participant's bid/ask history within the round, not feature columns. All 22 bid/ask quantiles are recomputed. The target CEP remains unchanged.

For both specialists, the original baseline is used immediately **after the first observed trade involving Spain** in that delivery contract. The stage gate relies on observability of trade history, not an inferred price. The original full-data model is the author-matched checkpoint; the new specialist training procedure is an independent extension.

## Field data and sampling

- Source: historical OMIE `orders_202312.zip` and
  `trades_202312.zip` for December 2023 continuous
  intraday markets, Spain area (`10YES-REE------0`).
  The raw archives are not tracked in Git and must
  be obtained separately and placed in `electricity/data/`.
  See the complete reproduction guide for official
  sources, checksums and redistribution considerations.
- Sample: **100** individual hourly-delivery products. The prespecified day/hour grid comprises December 1, 3, …, 31 and delivery starting at 02:00, 06:00, 10:00, 14:00, 18:00, 22:00, plus the four previous pilot contracts (Dec 1 16:00, Dec 4 16:00, Dec 7 16:00, Dec 10 20:00). This spans **18 unique delivery dates**. It is not the entire month of all delivery contracts.
- Two representations: **all submissions to date** and **latest submission per (participant, trading unit, side)**. Both are *proxies*: public OMIE records do not provide a complete active order lifecycle with order IDs, cancellations, and executions.
- The original 22 price-quantile features are calculated at each snapshot. Trade prices are **not inputs**; trade count only controls the gate.
- **Regular snapshots:** 5-minute cadence from first order to final observed order, with no pre-first-order observations. 15,738 unique (contract, time) observations.
- **Additional diagnostic snapshots:** up to 30 distinct **order-event timestamps before the first recorded Spain-involved trade** per contract, subsampled uniformly if more. 889 extra snapshot times; unioned and deduplicated with regular snapshots. They are deliberately selected *retrospectively* using the first-trade time to study a regime that fixed-cadence sampling rarely catches; this is **not a deployable event-triggering rule**. Each time uses only submissions up to that time for model inputs.
- **Total:** 16,627 distinct (contract, time) snapshots, evaluated under two input representations (33,254 rows). The first-trade gate is the earliest trade in the public reports in which the buyer or seller zone is Spain. This is not verified to be the complete global market trade tape.

## Key findings (descriptive, NOT field errors)

### Stage timing

- The median time from the first reported submitted order to the first reported Spain-involved trade is **0.70 minutes (42 seconds)**.
- 62/100 delivery contracts start trading within one minute of the first submitted order; 84/100 within five minutes.
- 15,532 of 15,738 regular five-minute snapshots (**98.69%**) occur **after** the first recorded trade; only 206 regular snapshots, in 16 contracts, are early enough to invoke the specialist.
- The 889 additional event-timed pretrade snapshots cover 99 contracts. These are enriched diagnostics, not an unbiased routine-sampling distribution.

### Early specialist versus original model

For 889 *event-timed pretrade* snapshots using the **all submissions** representation:

| Absolute difference in CEP prediction (€/MWh) | Median | 90th percentile |
|---|---:|---:|
| Early clean specialist vs original | 0.778 | 5.000 |
| Early augmented specialist vs original | 0.459 | 1.526 |

- In **every one** of these 889 event-timed pretrade snapshots, the clean specialist predicted a lower CEP than the original model (systematic directional shift; **not** evidence of improved accuracy).
- For the same pretrade snapshots, the clean-specialist median absolute difference is **0.657 €/MWh** when both buyers and sellers are observed (703 snapshots), versus **4.888 €/MWh** when one side is absent (186 snapshots). With only one side observed, other-side price quantiles are represented as zero and normalization can become unstable.
- Large outlier: at the start of one contract, the original proxy predicts approximately **€1,270/MWh**, and the early-clean specialist about **€1,001/MWh**. This is a warning about one-sided, extreme, or out-of-domain inputs, not an economically validated CEP estimate.
- By construction, **post-first-trade specialist outputs are identical to the original baseline**. This is not an independently learned post-trade gain.

### Limited observability and distribution shift

- 32.3% of all-submissions event-timed early snapshots have at least one normalized feature outside the canonical laboratory training 1st–99th percentile band. For post-trade five-minute snapshots, the corresponding fraction is 39.5%. This is a descriptive shift diagnostic, not a test of field predictive accuracy.
- The original model's median difference between the two order representations is **0.535 €/MWh on early event-timed snapshots**, versus **1.414 €/MWh on post-trade five-minute snapshots**. Snapshots within the same delivery market are correlated; treat market-level variation separately.
- Importantly, missing sides, extreme bids/asks, market microstructure, and participant retrading make the real order distributions fundamentally different from laboratory participant-value data.

### Reproducibility check

For the four prior pilot contracts, **860** regular five-minute timestamps match the previous experiment's timestamps per representation. The maximum absolute discrepancy in **original-model predictions** is < `1e-12` €/MWh for both representations. `results/pilot_reproducibility_check.json` records this check.

## Main limitations and interpretation

1. **No field CEP ground truth**, so predicted-price differences are not prediction-error reductions.
2. Stage selection is conditioned on an observed trade, and the historical trade feed may be incomplete (cross-border visibility/zone semantics). Real first-trade timing is not guaranteed to be exhaustive.
3. The two order-history inputs do **not** reconstruct active market orders. The latest-per-unit proxy may incorrectly remove simultaneously active orders; all-submissions includes orders no longer active.
4. The early-event diagnostic deliberately oversamples snapshots before trades, and gives more weight to markets with longer early periods. Do not treat its medians as random observations from continuous trading.
5. The full-data original model was obtained with the author's grid search. Specialists use its selected hyperparameters fixed, not an independent grid search. Their lab held-out results were obtained in the separate validation study.
6. Session-level markets are the relevant independent units: over 16,000 temporally adjacent snapshots should not be treated as independent research replications.

## Package

- `scripts/run_stage_transfer.py`: full data preparation, lab specialist fitting and OMIE inference. Uses `feather_readonly.py` as an adapter for the authors' unchanged canonical `.ft` cache.
- `scripts/make_figures.py`: produce PNG plots from results CSVs.
- `models/original_full_lab_baseline.cbm`: pretrained baseline saved from the previous author-matched full-data fit.
- `models/early_clean_lab.cbm` and `models/early_augmented_lab.cbm`: new lab early-stage specialists.
- `results/omie_stageaware_all_snapshots.csv`: per-snapshot predictions and 22 features for both representations.
- `results/market_audit.csv`, `stratified_summary.csv`, `per_market_summary.csv`, `matched_representation_gaps.csv`: audits and aggregated diagnostics.
- `results/pilot_reproducibility_check.json`: match to earlier four-market model predictions.
- `results/*.png`: figures.
- `results/metadata.json`: detailed experiment settings and caveats.

## Reproduce the original stage-aware experiment

Run the following commands from the repository root after installing the shared dependencies and preparing the original authors' repository and OMIE archives as described in the [complete reproduction guide](../docs/REPRODUCE_ELECTRICITY_SHADING.md).

```bash
python electricity/scripts/run_stage_transfer.py \
  --repo inverse_experimental_markets-main \
  --orders electricity/data/orders_202312.zip \
  --trades electricity/data/trades_202312.zip \
  --baseline electricity/models/original_full_lab_baseline.cbm \
  --out electricity/results/stage_repro
```

This reconstructs the stage-aware experiment in a separate output directory, preserving the original models and results.

The original figure-generation and preprocessing scripts may write directly to the historical results directory. Execute them in a disposable clone when reconstructing the legacy evaluation.

The previous four-contract agreement check can be reproduced by merging output snapshots on parsed timestamps with the earlier OMIE-transfer results. This package includes the computed check but not all artifacts from the preceding pilot experiments.

For the final electricity benchmark, local learning, adaptive correction and simulation-to-OMIE transfer experiments, use the unified reproduction commands and the complete reproduction guide.

## Implication for the team's decision

This field experiment supports a cautious conclusion: stage specialization improves held-out **lab** early CEP error in prior controlled studies, but the real electricity-market **first-trade transition occurs too quickly** for a five-minute sampling strategy to exercise that specialization often. At event-level sampling, the specialist changes predictions—sometimes dramatically when inputs are incomplete or outside the laboratory range. We have no evidence that those changes are *more accurate* in the field. More informative next work is either a controlled market simulator with real-like trading and known reservation values, or a reproducible field-data quality/domain-shift benchmark with a more realistic observable orderbook.
