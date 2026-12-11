# Joint common-value concentration and shading asymmetry experiment

**Date:** 8 December 2026. Companion add-on for Hamza's unchanged double-auction simulator, with three frozen Ikica-trained CatBoost models from the previous fixed-total shading experiment. Nothing is fitted on these synthetic outcomes.

## Question

Can buyer/seller shading asymmetry reverse the relationship between a visible quote midpoint and the underlying competitive-equilibrium price (CEP), even when private valuations become concentrated around a common reference value? How do the revealed midpoint, source-lab-trained 100-tree GBT, and the same-capacity waiting/executed-feature GBT respond?

## Two-factor paired design

- 24 base markets drawn with seed `283041` from Ikica **round-one** valuation profiles (including dynamic-treatment first-round profiles). Each profile's original equilibrium-price midpoint gives a fixed common reference `V`.
- For each base market, a *fixed*, independent `u_i ~ Normal(0,5)` is drawn once per participant. At common weight `lambda`, the private buyer valuation or seller cost is

  `value_i(lambda) = max(1, round(V + (1-lambda)*(value_i_original-V) + lambda*u_i))`.

  The reference component is shared, the small `u_i` offsets are private, and all random values are held paired across scenarios. This is a **common-reference concentration experiment**, not a dynamic information-learning common-value market; higher `lambda` changes true private values and CEP.
- Common weights: 0%, 25%, 50%, 75%, and 95%. Five shading-asymmetry levels for each total shading level (4% and 40%). Buyer fractions of the total: 12.5%, 31.25%, 50%, 68.75%, and 87.5%; sellers get the remainder.
- Posted quote `b_i = round(value_i*(1 - s_B*m_j))` for buyers, `a_i = round(cost_i*(1+s_S*m_j))` for sellers, with a fixed `m_j ~ Uniform(.8,1.2)` per pre-planned quote. Times, candidate quote participants, valuations and noise are paired across shading scenarios.
- Two modes: Hamza's `Round.post` matching and trader exit (`feedback=True`), and fixed quote stream with no executions (`False`). Snapshot times are the planned quote opportunities *after both sides have been revealed*, so comparisons are conditional on that availability.
- CEP and its equilibrium-price range are **recomputed for each lambda** from the resultant buyer valuations and seller costs. If no mutually profitable trades exist, a conventional midpoint of the no-trade equilibrium interval is used; the interval width is saved and should be reported. In the supplied 24-market runs the recorded equilibrium quantity is positive for all scenarios, although the simulated trading mechanism often executes no trades under 40% shading and high common weights.
- Estimators: cumulatively revealed quote midpoint (includes executed orders); **true resting** midpoint from Hamza's active book when both sides are present; frozen Ikica 3-tree model (`gbt_paper3`); frozen Ikica canonical 100-tree GBT (`gbt_canonical100`); and frozen same-capacity cumulative+waiting+executed 70-feature GBT (`gbt_combined100`). All model inputs use simulated observed bids and asks only, never private values.
- Under no-feedback mode, the 70-feature model's executed block is always empty. That is a distribution shift, not evidence that the block is intrinsically worse.

## Results from COMPLETED runs

Both runs use the **same 24 paired base markets, 36 potential quote opportunities per market**, 5 common weights, 5 shading levels and both feedback modes. This is a pilot, not a comprehensive simulation validation.

With trade matching enabled, paired change in mean market-level median `CEP - revealed_midpoint` when moving from seller-heavy to buyer-heavy shading:

| Common weight | Total shading 40% | Total shading 4% |
|---:|---:|---:|
| 0% | +28.90 | +3.05 |
| 25% | +29.30 | +3.14 |
| 50% | +29.80 | +3.19 |
| 75% | +30.53 | +3.17 |
| 95% | +30.69 | +3.12 |

All **24 of 24** matched markets have a positive endpoint bias change at every common weight and both shading totals. The shift scales with total shading, as expected.

**Endogenous trading matters enormously.** Under 40% total shading and *symmetric* buyer/seller shading, fraction of markets with at least one executed trade is 100%, 100%, 42%, 12%, and **0%** as `lambda` moves from 0% to 95%. With 4% total shading, this is **100% at all five lambda settings**. Therefore it would be misleading to attribute disappearance of transactions to common values *alone*; strong shading generates a failure for bids/asks to cross.

At symmetric 40%-total shading, midpoint vs canonical GBT vs richer GBT median market MdAPE (%, matching enabled):

| Common weight | Revealed midpoint | Canonical 100-tree | Combined 100-tree |
|---:|---:|---:|---:|
| 0% | 9.80 | 4.96 | 5.18 |
| 25% | 8.94 | 4.33 | 3.23 |
| 50% | 5.46 | 3.57 | 3.06 |
| 75% | 3.32 | 5.22 | 4.11 |
| 95% | 2.29 | 8.80 | 7.15 |

Thus, in the high-common **high-shading** setting, the midpoint becomes far better than the lab-trained GBTs, while the models' reliability depends on the changed price formation. The models' 100-tree capacity is matched; the 3-tree author model is also saved for comparison. Error measurements are medians of per-market snapshot MdAPE, rather than pooled snapshot errors.

When total shading is reduced to 4%, markets trade at every common weight and neither the same error pattern nor missing-executed-block mechanism should be assumed. See the two full `scenario_summary.csv` files for details. Crucially, *trading frequency is an outcome, not a fixed quantity*.

## Outputs

- `results/`: total shading 40%. `results_total_0.040/`: total shading 4%.
- `scenario_summary.csv`: by feedback, common value and shading mix, including errors, trading rates, CEP interval widths and resting midpoint availability.
- `market_metrics.csv`: per-base-market metrics with paired `market_id`.
- `snapshots.csv.gz`: predictions at each snapshot with phase and orderbook metrics.
- `bias_2d_1.png` and `errors_2d_1.png`: matching enabled; analogous `_0` figures show no feedback.
- `checks.json`: exact settings and provenance.

## Reproduce

Place this add-on under `ML_sim/sim/common_value_shading/`, with Hamza's `sim_market.py` in the parent `ML_sim/sim/` directory. The code also supports a standalone layout with Hamza's repository at `sim/ML_sim-main/`. It **does not modify Hamza's simulator**.

The three source-trained `.cbm` checkpoint files are supplied under `prior/` in this package. They are trained exclusively on the original Ikica dataset. Extract the authors' `Data.csv` from their original repository, and run:

```bash
python extract_source_profiles.py /path/to/inverse_experimental_markets-main/data/Data.csv
python run_common_shading.py --markets 24 --offers 36 --total-shading 0.40
python run_common_shading.py --markets 24 --offers 36 --total-shading 0.04
```

Dependencies: `numpy`, `pandas`, `catboost`, `matplotlib` and `scipy` if required by Hamza's simulator. Hamza's simulator imports `data_helpers.comp_equilibrium` from the original authors' repository, so have the original repository importable on `PYTHONPATH` (or copy its `data_helpers` alongside Hamza's simulator). **Do not put proprietary or private data or Git credentials in the committed outputs.**

## Limitations

1. The shared reference `V` does not imply truly identical realized payoffs, informed beliefs or resale; participants retain private offsets and do not learn an underlying stochastic state. It therefore approximates Nax's `v=V+u` dial but is **not** a faithful Kalshi/crypto simulator.
2. The total shading is a fraction of each participant's private value/cost, not a fixed absolute price distance. Feedback changes which trader orders appear in the observed stream.
3. 24 paired draws reuse profiles from the authors' laboratory training distribution. Results are controlled mechanism tests, **not independent generalization**.
4. The exact resting midpoint is only available where both sides of the active book exist and should be scored on the *same matched subset* as ML estimates; `resting_mid` column is `NaN` otherwise.
5. The interval midpoint chosen as CEP can conceal multiplicity of market-clearing prices. Report `ce_interval_width` and equilibrium quantity alongside price metrics.
6. There is an intentional difference between `waiting` (last quote not known executed) and truly resting orders because replaced orders are not removed from the quote proxy.
7. A private-value game with concentrated private offsets is conceptually different from the common-value markets Nax discusses. This is an isolated sensitivity test, not direct causal evidence about cryptocurrency price formation.
