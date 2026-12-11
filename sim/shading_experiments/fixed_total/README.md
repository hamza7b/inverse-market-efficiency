# Fixed-total buyer/seller shading experiment — 8 December 2026

Companion to Hamza's original `ML_sim-main` simulator (unchanged). The aim is to test whether **buyer–seller shading asymmetry**, rather than the *total amount of shading*, explains the reversed sign of `CEP − revealed midpoint` observed between the Ikica and Lin lab data. The second experiment compares original CatBoost, a same-capacity 100-tree control, a separated waiting/executed feature model, the revealed midpoint, and the *true* simulator-resting midpoint.

## Design

- **48 paired synthetic markets**, from six independent RNG seeds × eight market draws per seed; 45 planned quote opportunities per market.
- Seven fixed-total shading combinations: `(buyer, seller)` fractions `(0.05,0.35)`, `(0.10,0.30)`, `(0.15,0.25)`, `(0.20,0.20)`, `(0.25,0.15)`, `(0.30,0.10)`, `(0.35,0.05)`. Thus buyer + seller shading is **40% throughout**. Within each quote, a pre-drawn multiplier `Uniform(0.8,1.2)` is unchanged across treatments.
- The **underlying buyer values, seller costs, quote times, potential trader IDs and per-offer random multipliers are paired across scenarios**. These determine a fixed true CEP for each market. No scenarios change market fundamentals or re-fit predictors.
- `feedback=False`: observe the full fixed planned stream, no executions (pure change in prices).
- `feedback=True`: pass orders through Hamza's `Round.post`, matching and trader exit; quote opportunities remain fixed but some become ineligible after a trade. This mode allows market activity to respond endogenously to shading.
- Evaluate at every *planned* quote time after each side has submitted at least once. This makes the observation times comparable across treatments, but early pre-trade snapshots are rare in some scenarios.
- The revealed midpoint is `(highest last-ever buyer bid + lowest last-ever seller ask)/2`; it includes submitted orders that already executed. The true resting midpoint comes directly from simulator `Round.book` and is missing when either side of the live book is empty.

## Models

| Label | Inputs | Training |
|---|---|---|
| `gbt_paper3` | 22 cumulative revealed quote quantiles | Original saved full-Ikica, 3-tree CatBoost |
| `gbt_canonical100` | Same 22 quote quantiles | Full Ikica, fixed 100-tree configuration |
| `gbt_combined100` | Cumulative 22 + waiting-proxy 22 + executed 22 + four presence bits (70 features) | Full Ikica, **same 100-tree configuration** |
| `revealed_mid` | Best cumulatively revealed bid and ask | No fitting |
| `resting_mid` | Best *actually resting* bid and ask in simulator | No fitting; not always available |

Training recreates the original Ikica 22 quantiles to max error **8.73e-11** versus authors' cache, and uses the exact `run_blocks.py` 70-column training representation from the earlier cross-lab experiment. Both 100-tree models use fixed depth 4, learning rate .04, CatBoost quantile median regression, 100 iterations. **No simulation-target labels are used for training.** However, the simulation draws valuation profiles from Ikica itself, which was used in training; this is a controlled intervention on bidding behavior, *not* an independent out-of-sample valuation test.

The waiting and executed blocks use only quote events already observed at the snapshot: a quote enters the executed block when `match_time <= t`. The waiting proxy retains last submitted quotes not known to have executed, as in the earlier lab feature study. Because replaced/canceled submissions are not fully represented, this is not identical to the simulator's exact resting book. That difference is intentional; it mirrors incomplete field observability.

## Main results

All price-bias values below are mean *market-level median* `(true CEP − cumulative revealed midpoint)`, in Ikica price units. Error figures are medians of **per-market median absolute percentage errors**, so each of the 48 simulated markets has equal weight. Do not treat repeated snapshots as independent.

### Matching / trader-exit enabled

| Buyer shading | Seller shading | Mean CEP − revealed midpoint | Revealed midpoint MdAPE | True resting midpoint MdAPE* | Original 3-tree GBT MdAPE | Canonical 100-tree MdAPE | Combined 100-tree MdAPE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5% | 35% | −12.43 | 12.67% | 14.87% | 18.93% | 17.60% | 18.29% |
| 10% | 30% | −7.19 | 7.58% | 9.05% | 12.91% | 12.98% | 12.51% |
| 15% | 25% | −1.92 | 6.70% | 5.21% | 9.64% | 9.06% | 7.76% |
| 20% | 20% | +3.37 | 9.51% | 4.33% | 7.13% | 6.21% | 6.35% |
| 25% | 15% | +8.53 | 12.55% | 7.92% | 8.11% | 8.38% | 6.29% |
| 30% | 10% | +13.58 | 16.34% | 12.18% | 11.27% | 10.63% | 7.99% |
| 35% | 5% | +18.60 | 20.59% | 16.86% | 13.87% | 15.47% | 13.63% |

*Resting midpoint error is conditional on this midpoint being defined, and is therefore **not directly comparable** with the unconditional errors in the other columns. `scenario_summary.csv` includes availability fractions (about 61–79% across feedback scenarios). For fair comparisons, filter `snapshot_predictions.csv.gz` to rows where `resting_mid` is present and recalculate all models' errors on exactly those rows.

### Fixed quote stream without matching

The mean CEP-minus-revealed midpoint moves from **−12.49** (5% buyers/35% sellers) to **+18.39** (35% buyers/5% sellers), confirming that the directional effect does not require feedback from completed trades.

### Paired endpoint contrast

- **Without matching:** Mean within-market midpoint-bias shift **+30.88 price units** (bootstrap 95% descriptive interval 29.78–31.81).
- **With matching:** Mean within-market midpoint-bias shift **+31.04 price units** (bootstrap 95% descriptive interval 29.85–32.11).
- The difference is positive in **48/48 paired markets** in each mode. Bootstrap uses market draws, not snapshots. Market pairs can draw valuation configurations from the same Ikica corpus; intervals are descriptive and cannot establish real-human causal behavior.

### Model comparison

The combined 70-feature model **does not universally dominate**. With execution feedback its median market MdAPE is 6.29% at 25% buyer / 15% seller shading versus 8.38% for the same-capacity canonical GBT; at 5% buyer / 35% seller shading it is 18.29% versus 17.60%, respectively. In the no-trade fixed-quote stream, its performance is often worse because the executed block is always empty and the trained feature distribution is mismatched. This is a useful transfer warning, not an algorithmic superiority claim.

## Files

- `run_fixed_total.py`: implementation (Hamza's simulator code **not modified**).
- `feature_ref/run_blocks.py`, `feature_ref/run_visibility_curves.py`, `feature_ref/feather_readonly.py`: source-lab reconstruction, feature definitions, Feather compatibility.
- `previous/original_full_lab_baseline.cbm`: previously reproduced author-style 3-tree checkpoint.
- `results/ikica_flexible100_{canonical,combined_plus_blocks}.cbm`: freshly trained comparison checkpoints.
- `results/snapshot_predictions.csv.gz`: individual snapshots and the five predictions/errors.
- `results/market_metrics.csv`: per-market metrics across both feedback modes and all seven treatments.
- `results/market_phase_metrics.csv`: split into before/after first trade.
- `results/scenario_summary.csv`, `results/paired_endpoint_effects.csv`, `results/checks.json`.
- Figures: `shading_feedback.png`, `shading_fixed_quotes.png`, `errors_feedback.png`, `errors_fixed_quotes.png`.

## Reproduction

1. Extract Hamza's original private repository to `ML_sim-main/` alongside `run_fixed_total.py`; do not modify Hamza's source files.
2. Extract the authors' original `inverse_experimental_markets-main.zip` to **both** `ML_sim-main/inverse_experimental_markets-main/` and `feature_ref/repo/inverse_experimental_markets-main/`. The experiment requires in particular the authors' original `data/Data.csv`, `data/preprocessed/original_df.ft`, `data/preprocessed/time_aggregate_dataset.ft`, and `data_helpers/comp_equilibrium.py`. This package does not redistribute the original paper's data or Hamza's private simulator.
3. Install `numpy pandas scipy catboost matplotlib lz4` (the Feather helper works for the exact author cache files tested here; it is not a general Feather implementation).
4. Run `python run_fixed_total.py --seeds 6 --games 8 --offers 45` from the package directory. It reads the source lab, trains two 100-tree models, runs paired shading scenarios, writes metrics and figures to `results/`.

The default script arguments are 12 seeds × eight games, but the **supplied results are from six seeds × eight games**, used after a longer 12-seed run exceeded the execution time limit before writing output. All numbers above come from the **completed six-seed run**. Runtime depends on hardware.

## Limitations / scientific interpretation

- The mechanistic relationship between shading asymmetry and the midpoint is demonstrated **within the simulator**, not proven as the unique explanation of Ikica-versus-Lin behavioral differences.
- Buyer/seller shading uses synthetic fractions of valuation, unlike learned, adaptive human strategies. Total shading is held constant *in expectation*, but the actual realized absolute price markup/markdown changes with underlying valuations and independently pre-drawn noise. Because trading can change participation, post-trade sample composition differs between treatments.
- No snapshot is labeled by future trades. Snapshot scores are conditional on both sides having *ever* submitted at least once, but snapshots may have a crossed cumulative book.
- The true resting midpoint is accessible in simulation only; it would be more difficult to reconstruct from OMIE's public records.
- This is not a fully independent simulator validation because valuation profiles are sourced from the training lab. No new model tuning was undertaken using the simulation outcomes.
