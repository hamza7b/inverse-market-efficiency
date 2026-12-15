# Notes: decisions, things tried and dropped, known limitations (simulator, laboratory and Kalshi parts)

Working notes kept for the record. The report is the reference for results.

## Decisions

- **Prediction markets first, then two field cases.** The project started by applying the lab models to Polymarket and Kalshi. Real prediction markets do not reveal traders' values, so neither the equilibrium price nor efficiency can be checked there. After feedback from the supervisor the report focuses on two field cases where something can be scored: Kalshi (the outcome is revealed) and OMIE electricity (a later transaction price as reference). Calibration on other crypto markets was stopped.
- **On Kalshi only the price is predicted.** A contract paying 0 or 1 is worth the same to everyone and can be resold, unlike the laboratory goods, so the efficiency target has no clear meaning there. Prices are scored against the outcome, minute by minute, and the calibration of the midpoint is reported separately from the fall of the Brier score (which only reflects uncertainty resolving).
- **A simulator as test bench.** Because field data have no answer key, `sim/` builds markets with known values and breaks one laboratory rule at a time.

## Findings that shaped the work

- **The paper's "order book" is not a book.** Its features keep every trader's latest quote after they trade: 90.2% of laboratory snapshots are crossed, against 3.5% with waiting orders only. This led to the waiting/executed feature blocks (`lab/`).
- **The lab model is almost constant.** With the paper's settings it is close to the median quote plus about 0.45 times the 35-65% spread of the quotes. On Kalshi this shows as a constant shift above the midpoint whose size depends on how many book levels are kept (`kalshi/kalshi_depth.py`).

## Tried and dropped

- **Polymarket** (`polymarket/`): one day of order-book data from Telonex (a paid service). No outcome-based scoring was possible on that sample, the lab model stayed close to the midpoint, and the supervisor asked to focus on Kalshi and OMIE. See `polymarket/README.md`.
- **The lab models on the full Kalshi book**: tens of cents away from the midpoint, because hundreds of levels at 0.1-cent steps near 0 and 1 count as much as the best prices. The report keeps the best 10 levels and shows 5, 20 and all as robustness.
- **Kalshi models with a larger penalty grid**: the grid of the main Kalshi-trained model was extended after a first run (the top value was chosen in most fits), and its constant is now penalised too. Before the change it was 0.0043 worse than the midpoint.

## Data notes

- **Kalshi recording** (`kalshi/kalshi_recorder.py`): books polled about once per second from Kalshi's public API, 7 to 9 December 2026, plus a first recording on 28 November. Four partly recorded markets are dropped, and the nine 28 November markets have no recorded result. During one short drive disconnection (9 December, about 11:33 UTC) one market has a gap. Two recorders ran in parallel for three minutes on 7 December; the damaged files are kept as `*.damaged` and not used.
- **Settled history**: 1,328 markets from 19 November to 3 December. The first and last days are partial (44 markets each, against 96 on full days) and have the lowest share of Yes outcomes.
- **Coinbase as a stand-in for the settlement index**: its last-minute average gives the actual result in 97.4% of the settled markets.
- **Lin et al.**: cancelled orders have no cancellation time, so the waiting book is approximate (a cancelled order leaves when the same player posts again).

## Known limitations

- Simulator settings (margins, learning rates, maker spreads and capacity) are design choices, not fitted to data; simulated efficiency is not compared with the laboratory's.
- Kalshi: three recorded days, markets split at random rather than by time; only errors of several cents in the midpoint would be detectable.
- Kalshi taker fee: M * 0.07 * p * (1 - p) per contract with M = 1 for KXBTC15M (fee schedule and public API); the per-order rounding up to the next cent is not modelled, so the cost of a single contract is slightly understated.
