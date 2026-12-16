# Total shading and common-reference robustness

## Setup
Run from the repository root. Use the upstream paper repository as a sibling of `sim/` and `electricity/`, or set `PAPER_REPO`. See `shading/FEATURE_EXPORT.md` and `docs/REPRODUCE_ELECTRICITY_SHADING.md`. The saved source profile CSV is historically hash-verified; preserve it when reproducing the original results.

```bash
python -m pip install -r sim/requirements.txt
python shading/shading_experiments/common_value_interaction/common_value_shading_package/extract_source_profiles.py inverse_experimental_markets-main/data/Data.csv
```

Smoke test (real lab data on your machine):

```bash
python shading/shading_experiments/common_value_interaction/run_grid.py --seeds 2 --markets-per-seed 2 --offers 12 --totals 0.04 0.20 --out shading/robust_data/grid_smoke_repro
```

Full experiment (run only after smoke succeeds):

```bash
python shading/shading_experiments/common_value_interaction/run_grid.py --out shading/robust_data/grid_repro
```

Default: 20 distinct RNG seeds (283041–283060), 5 randomly drawn base valuation profiles/market plans per seed, 36 planned quote opportunities, 5 total shading levels (4,10,20,30,40%), 5 buyer fractions (12.5,31.25,50,68.75,87.5% of total), 5 common-reference weights (0,25,50,75,95%), matching on/off. 100 base-market draws, up to 25,000 market-scenario cells across both feedback modes. All interventions share the same plans within each seed/market. Source profiles may repeat across different seeds. For 24 draws per seed as in the original joint study, use `--markets-per-seed 24 --out shading/robust_data/grid_24`. This is a heavier run. The default 5 draws per seed is an explicit new design, not the previous design with 24 draws per seed. Do not confuse 20 seeds with 20 snapshot rows or 20 distinct source profiles.

The historical grid is stored in `shading/robust_data/grid/`; use a separate output directory for a fresh run because the runner filename and default path have changed since the original run. Each completed batch can resume after interruption using the exact same command. Changed arguments/input/code hashes require a new output directory. Detailed subprocess logs are in `batches/seed_*/total_*/run.log`. The original results remain untouched. Output may be large; keep feature data locally or use agreed storage rather than committing it blindly.

## Outputs
- `robustness_grid.csv`: per-condition market-level median errors, median paired advantage (midpoint MdAPE minus GBT MdAPE in percentage points), number of seed medians with positive advantage, 95% seed-batch bootstrap intervals for the median of seed-level medians, market/trade coverage. The pooled market median and seed-level median are different estimands and labeled separately.
- `market_metrics_all.csv`: per-base-market paired metrics, source IDs, seed, conditions and equilibrium quantities.
- `seed_metrics.csv`: one median per seed and condition.
- `gbt_paper3_vs_median_quantile_mid.png`: paper model against the median quote midpoint, most directly aligned with the OMIE discussion.
- `gbt_canonical100_vs_revealed_mid.png`: reproduces the estimator pair in the earlier heatmaps, across all five totals.
- Additional heatmaps for both model/baseline combinations, shared scale across panels; `trade_frequency.png` for symmetric shading.
- `batches/*/*/features.csv.gz`: exact normalized 22/70-feature inputs, targets and identifiers for ML. Do not train on true conditions, IDs, target, error or future data. The existing residual target is relative to the **best bid/ask** midpoint of cumulative latest quotes (`revealed_mid`). For a residual relative to the median midpoint, compute `median_quantile_mid = feature_median + feature_scale * (canonical_buy_q05 + canonical_sell_q05)/2` and `target = (ce - median_quantile_mid)/feature_scale`. Split by original source profile across all batches.

## Interpretation
The old `revealed_mid` is (max revealed bid + min revealed ask)/2, not the median of each side. The new grid reports both definitions and the frozen 3-tree and 100-tree paper-derived models separately. Positive paired advantage means GBT wins. Scoring is conditional on both quote sides having appeared; compare only common rows. Price errors exclude zero-equilibrium-quantity markets with a conventional nonunique CEP. `n_markets` and `n_price_markets` expose availability. Trade fraction is conditional on represented markets; `expected_markets` gives the intended draw count. Seed bootstrap intervals characterize randomness conditional on this simulator and source pool, not independent real markets. Report `feedback=True` as the main experiment; fixed-stream mode is a secondary control. The common-reference dial retains independent offsets `u_i ~ N(0,5)`, including at lambda=1 if extrapolated; it is not an exactly identical-value experiment. If every buyer and seller has exactly the same value, maximum surplus is zero and allocative efficiency is undefined (0/0), regardless of the number of trades. Do not call the 95% experiment truly common value or infer real-market causal shading.

## Test scope
A two-seed smoke run with 2 artificial profiles drawn per seed, 12 offers and totals 4%/20% generated 3,200 snapshots and 400 market-scenario rows (100 grid cells including both feedback modes). All paired IDs matched. The test used the actual simulator and existing frozen models but an isolated stub for an unused paper import. The full real-data run needs the actual paper repo and `Data.csv`, which were not in the supplied archives. No artificial profiles or stub are included. No numerical scientific conclusions are asserted from that test.
