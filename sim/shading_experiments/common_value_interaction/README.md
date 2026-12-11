# Follow-up: common-value × shading interaction, using saved Hamza simulator outputs

**8 December 2026**. Reanalysis of completed, previously generated simulations; **no new synthetic markets were generated and no models were retrained**. Original source data and code are included in `nax_common_value_shading_joint_study_20261208.zip` (a separate existing artifact). Run `python analyze_interaction.py` after extracting that archive to produce the `common_value_shading_package/` directory next to this script.

## Key finding

The held-fixed Ikica-trained 100-tree CatBoost predictor has a strongly different relationship to the revealed-order midpoint depending on the amount of bid/ask shading, *even when common-value weight is 0%*: under symmetric 40% total shading, median market-level errors are 4.96% (GBT) vs 9.80% (midpoint); under symmetric 4% total shading they are 18.63% (GBT) vs 4.80% (midpoint). Both use the same 24 base valuation profiles and source-trained model. This is a within-simulator shift in the observation-generating process, not evidence about real-world market accuracy.

At increasing common-value weights and high 40% total shading, the midpoint overtakes the GBT around 75% common weight. At low 4% shading, the midpoint is better throughout the five tested weights in the median-market summary. This shows a substantial **interaction** of value structure and bidding aggressiveness.

## Paired shading-asymmetry intervention

Within each of 24 paired base markets, at every common weight, moving from seller-heavy (buyer/seller shade fractions 5%/35% under 40% total or 0.5%/3.5% under 4%) to buyer-heavy (35%/5% or 3.5%/0.5%) increases `CEP - revealed midpoint`. All 24 differences are positive at each common weight and shade total. See `analysis/paired_asymmetry_contrast.csv` for mean paired differences and descriptive market-level bootstrap intervals. This is an intervention inside the simulator, not a causal proof about the Ikica/Lin lab difference.

## Liquidity confound

At 40% symmetric shading, fractions of markets with any trade across 0/25/50/75/95% common weights are 100/100/41.7/12.5/0%. At 4% symmetric shading, all 24 markets trade across all five settings. Consequently, do **not** claim that higher common-value weight itself prevents trading. It is the common-value × relative shading interaction in this model.

## Figures

- `analysis/gbt_advantage_heatmap_04pct.png` and `_40pct.png`: median paired market MdAPE differences, midpoint minus GBT (positive implies GBT better). Each cell has 24 base markets.
- `analysis/trade_rate_interaction.png`: trading incidence versus common-value weight at symmetric shading.

The plots are generated from the `market_metrics.csv` files already produced by the earlier completed simulator runs. Each reported scenario is 24 markets with 36 quote opportunities. Source preprocessed Ikica valuations are reused; Lin is *not* used here.

## Caveats

1. The original experiment's `lambda_common` interpolates toward a shared static reference with private perturbations, **not** a full dynamically learned common-value game or a prediction market with resale.
2. The revealed midpoint uses cumulative quotes and may include executed orders; the true resting midpoint is sometimes unavailable.
3. At a fixed percentage, quote shading is proportional to individual valuation/cost; low and high total shading change both bid aggressiveness and whether trades occur.
4. Different markets produce correlated observations; the bootstrap in `paired_asymmetry_contrast.csv` resamples 24 markets, not individual snapshots, and is descriptive conditional on the simulator.
5. Median of per-market MdAPEs is not the same as pooled MdAPE. The heatmap's paired per-market **difference of errors** also differs from subtraction of the two group medians. These are deliberately kept separate.
6. This analysis is a research mechanism demonstration, not field validation. The quantitative magnitude is simulator-specific.

## Report-ready phrasing

> In a paired synthetic double-auction experiment holding valuation draws fixed, asymmetric bid/ask shading systematically shifts the revealed-book midpoint relative to the competitive equilibrium price (24/24 paired markets in each scenario). Moreover, at zero common-value weight, reducing total bid/ask shading from 40% to 4% reverses the relative performance of the Ikica-trained 100-tree GBT and the midpoint: errors change from 4.96% vs 9.80% to 18.63% vs 4.80%. This suggests that shifts in bidding behavior alone can defeat the lab-trained correction, independently of a transition toward common values. Trading activity is also highly sensitive to the interaction of total shading and common-value concentration.
