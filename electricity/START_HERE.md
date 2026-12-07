# Electricity validation handoff (CS-433, 7 December 2026)

## Goal
Evaluate whether early predictions of competitive-equilibrium price (CEP) from Ikica-trained models provide useful information about subsequent *observable* electricity prices in OMIE continuous intraday trading. The real CEP is unknown: **day-ahead auction prices and late intraday prices are proxies/reference benchmarks, NOT ground-truth CEP.**

## What's inside
- `omie_stage_transfer_20261202/run_stage_transfer.py`: reproducible pipeline for 100 Spanish December 2023 hourly delivery contracts. Relies on the original Nax/Asikis repository to refit early lab specialists.
- `omie_stage_transfer_20261202/feather_readonly.py`: compatibility reader for author's cached Feather data.
- `omie_stage_transfer_20261202/results/omie_stageaware_all_snapshots.csv`: ready-to-analyze **33,254 rows = 16,627 snapshots x 2 order representations** with contract ID, timestamp, feature vectors, phase, trade count, original and two gated model predictions.
- `omie_stage_transfer_20261202/results/{market_audit,per_market_summary,stratified_summary,matched_representation_gaps}.csv`: summaries and diagnostics.
- `omie_stage_transfer_20261202/results/*.cbm`: trained CatBoost checkpoints, including the original full-lab model and two early specialists.
- `omie_stage_transfer_20261202/README.md`: complete scientific protocol, script usage, sample selection and caveats.
- `raw_data/orders_202312.zip` and `raw_data/trades_202312.zip`: original OMIE December 2023 continuous-intraday archives. Check OMIE redistribution conditions before uploading to a public repository.

## Quick start (no retraining required)
```python
import pandas as pd
p='omie_stage_transfer_20261202/results/omie_stageaware_all_snapshots.csv'
df=pd.read_csv(p,parse_dates=['timestamp'])
print(df[['contract_id','timestamp','mode','snapshot_type','phase',
          'cep_original_eur_per_mwh','cep_early_clean_gated_eur_per_mwh']].head())
# Avoid double counting: select a single input representation
sub=df.query("mode == 'all_submissions' and snapshot_type == 'regular_5min'").copy()
```
`contract_id` looks like `10YES-REE------0|20231201 02:00-20231201 03:00` (local Spanish delivery-hour contract identifier). **Verify timezone conventions and daylight-saving conversion** against OMIE documentation before matching auction series. The `timestamp` field represents an order observation time, not the electricity delivery time.

## Your task: real-world electricity validation
1. Retrieve matching OMIE *day-ahead auction* Spanish hourly clearing prices for the same delivery contracts. Retain source URL, edition, timezone and published timestamp.
2. Independently compute a *late intraday* reference from the raw transaction archive: e.g., median or VWAP of prices in the final 15/30/60 minutes of the trading window, with a minimum trade-count requirement. Document whether cross-border trades involving Spain are included; do not silently restrict to Spain-to-Spain trades.
3. Select early prediction timestamps with a **prospectively definable rule** (e.g., the first time both sides have appeared, fixed elapsed time after first submission, or a fixed period before gate closure). The separately sampled `early_order_event` rows were *selected retrospectively* based on first-trade time for diagnostics; don't treat them as a fair production sampling distribution.
4. Compare on exactly the same contract/time observations: known day-ahead price; early observable midpoint (when both sides exist); original trained GBT; stage-aware GBT; any eligible early transaction-price benchmark. Report number of contracts where each baseline is available.
5. Evaluate absolute errors to each *observable* reference and paired improvement over simple baselines by **contract**, not by treating thousands of within-contract snapshots as independent observations. Plot error vs time-to-delivery / time remaining in the continuous trading window, and stratify by pre/post first trade.
6. Share a notebook/script, matched CSV, 2-3 plots and a table with honest limitations. Do not call a small difference from an auction price 'CEP accuracy'; day-ahead may carry a premium to intraday.

## Key prior facts
- 100 Spanish delivery contracts, selected (not the entire month); 16,627 unique snapshot times, two representation modes.
- `mode=all_submissions` uses all submitted orders to date; `mode=latest_participant_unit` keeps last per (side, participant, trading unit). Neither reconstructs the active resting book due to incomplete cancellations/order IDs/execution linkage.
- Original model fitted on 21,966 Ikica lab snapshots, 22 bid/ask quantiles. Early specialists switch back to original after first Spain-involved reported trade. **No ground-truth OMIE CEP labels.**
- For most contracts, first reported trade follows the first order quickly (median 42 seconds); under 5-minute sampling stage-aware predictions mostly equal the original.
- Matched 860 regular pilot timestamps reproduced the prior original-model predictions within 1e-12 EUR/MWh.

## Other supporting experiments (not needed for electricity task)
Original-lab baseline, Lin external-transfer experiments, wait/executed feature ablations, and midpoint studies live in separate experiment archives. Ask for those only if a specific comparison needs them.

## Source and provenance
Data: OMIE December 2023 continuous intraday order and transaction archives. Model: Nax/Asikis original repository `inverse_experimental_markets` with author's lab feature normalization. Our pipeline extends it; consult the full embedded README. No license grant is implied by including public-download archives in this private handoff.
