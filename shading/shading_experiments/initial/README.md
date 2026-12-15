# Controlled buyer–seller shading experiment using the shared simulator

**Status:** exploratory controlled experiment, 2026-12-07. This package is an add-on to the shared simulator in `sim/`. Results are synthetic and do not establish how real humans would alter trading strategies.

## Main finding

Shading asymmetry changes the sign and magnitude of the difference between the true competitive equilibrium price (CEP) and the midpoint of the *cumulatively revealed* best quotes. Holding valuations, planned quote times, trader selections, and per-offer noise fixed, the buyer-heavy case (35% buyers, 5% sellers) has a higher CEP-minus-midpoint residual than the seller-heavy case (5% buyers, 35% sellers) for **all 48 paired markets**. Mean paired difference: **30.88 Ikica price units** without execution feedback, **31.45** with matching and trader exit.

In the trading-feedback version, the original Ikica-trained CatBoost model has lower market-median absolute percentage error (APE) than the revealed midpoint under buyer-heavy shading (median 14.0% vs 20.6%), but **higher error** under seller-heavy shading (19.6% vs 12.7%). Those aggregated medians are across the same 48 market draws, not independent snapshots. Compare `results/shading_market_metrics.csv` for paired inference.

## Design

Six shading treatments: `sym_low` (10%,10%), `sym_high` (30%,30%), `buyer_more` (35%,5%), `seller_more` (5%,35%), `buyer_mod` (25%,10%), and `seller_mod` (10%,25%). A buyer's posted price is `round(v * (1 - s_B * m))`; a seller's is `round(c * (1 + s_S * m))`, with a presampled shared multiplier `m ~ Uniform(0.8, 1.2)` per planned submission.

Each of six seeds generates eight Ikica-sourced buyer/seller valuation profiles and a schedule of 45 possible order submissions (time and trader) per game. That is **48 matched markets per shading scenario**, each evaluated in two modes:

* `feedback=False` — every planned submission is revealed regardless of matching, providing a direct quotation-only counterfactual.
* `feedback=True` — use the simulator's `Round.post()` matching rule, withdrawal and trader exit. Planned quote opportunities are still common across scenarios, but some never become orders because the trader has already executed. This introduces real interaction between shading and execution.

The target CEP is computed from **all underlying traders' values**, held constant for each paired market across scenarios. This differs intentionally from the simulator's `answer_key()`, which calculates CEP from only traders who actually submit an order; the latter target could change when shading changes trading participation. No private valuations enter model input.

The revealed midpoint uses highest cumulative observed buyer quote and lowest cumulative observed seller quote, including quotes that may have executed. This is **not the resting-book midpoint**. The model receives the original 22 quantiles (11 per side), with the same per-snapshot median/IQR normalization used in the original paper. Scores are only defined for snapshots with at least one revealed buyer and seller quote.

## Reproduce

Requires Python, numpy, pandas, scipy, matplotlib, catboost, and lz4 (for the bundled fallback Feather reader). The test was run on Python 3.13 / pandas 2.2 / CatBoost 1.2.8.

1. The experiment uses the shared simulator `sim/sim_market.py`.
2. Put the original authors' `data/preprocessed/original_df.ft` and `data_helpers/comp_equilibrium.py` at `ML_sim-main/inverse_experimental_markets-main/` in their original paths. (The original repository ZIP is **not** redistributed here.)
3. Put the author's original-lab CatBoost checkpoint at `original_full_lab_baseline.cbm` (included in this archive).
4. Run `python run_shading.py --seeds 6 --games 8 --offers 45`. The script includes compatibility patches for the local environment's Feather/pandas versions.

The simulator's native `simulate(Config(n_games=2, n_rounds=1, seed=7))` was also smoke-tested successfully before modification: 178 order records, 123 snapshots, maximum six trades, with a valid CEP target.

## Outputs

* `results/shading_summary.csv` — aggregate results, 48 paired markets per scenario and mode.
* `results/shading_market_metrics.csv` — per-seed/game/scenario errors (unit of comparison).
* `results/shading_snapshots.csv` — underlying per-snapshot data; repeated observations within markets are correlated.
* `results/by_phase_summary.csv` — descriptive pre/post-first-trade comparison; **some scenarios have very few pre-trade two-sided snapshots**.
* `results/shading_fixed_quotes.png` and `results/shading_with_trades.png` — response of midpoint residual to shading differences.
* `results/run_log.txt` — exact run stdout.

## Interpretation and limitations

This is an intervention on the **simulation's bid-generation rule**, not an experimentally established explanation of human behavior in Ikica or Lin. The artificial bidding rule is a controlled constant-fraction shade, unlike the baseline simulator where price ratios are sampled from the empirical Ikica order distribution. Only 48 valuation/schedule draws were used; more seeds and evaluation on fixed timestamp grids would strengthen the evidence. Game repetitions reuse valuation profiles drawn from the same Ikica source. Error aggregates need paired market or seed clustering rather than treating snapshots as independent. No cancellation model is included in the cumulative revealed quote input. The source-trained CatBoost was evaluated without retraining under these new shading scenarios.

**Next:** extend to a grid of shading asymmetry at fixed total shading; compare true resting midpoint, cumulative midpoint, and the richer waiting/executed model; evaluate a set of stage-specific snapshots and market-level confidence intervals.
