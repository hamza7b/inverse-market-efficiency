# Inverse market efficiency on prediction markets

Applying the models of Asikis and Nax (arXiv:2604.18130) to prediction markets. The models read the order book and guess the allocative efficiency (AE) and the competitive equilibrium price (CEP, the fair price). They are trained on the Ikica lab data.

Findings as of 10 December 2026. Errors are median absolute percentage errors unless said otherwise.

## In short

1. The models read real signal when traders have private values (lab-like markets). The efficiency model fails with resale and shared values, which is what prediction markets look like.
2. Real prediction markets do not reveal traders' values, so AE and CEP cannot be checked there. On Kalshi the price can be scored against the outcome.
3. The Kalshi midpoint is well calibrated and beats the option value. On a small sample, the shape of the order book does not beat the midpoint.
4. The paper's order book keeps traders after they have traded. Separating waiting orders helps on a second lab dataset.
5. The paper's price model barely uses the shape of the order book.

## 1. The paper's models

- **The order book is crossed.** The features keep each trader's latest quote after they trade: 90.2% of lab snapshots have crossed books, against 3.5% with waiting orders only. What is called the order book is the demand and supply revealed so far.
- **The price model is almost constant.** With the paper's settings (1 to 3 trees), its output after row rescaling barely changes from one book to another (standard deviation 0.007, against 5.5 for the target). The price is close to the median of the features plus a fixed multiple of their spread. Checked on the lab data with the paper features.

## 2. Waiting and executed orders (`lab/`)

Running = the paper's features. Waiting = orders still open. Executed = latest quotes of traders who have traded. GBT = gradient-boosted trees.

| features | lab AE | lab price | Lin AE | Lin price |
|---|---|---|---|---|
| paper (running) | 9.6 | 5.2 | 7.9 | 17.9 |
| waiting | 8.5 | 6.2 | 7.3 | 15.4 |
| waiting + running | 9.2 | 5.1 | 8.2 | 15.2 |
| waiting + executed | 8.4 | 5.8 | 8.0 | 16.8 |

- The price benchmark without an order book (CEMH) gives 7.0 in the lab and 17.8 on Lin et al. (2020).
- On Lin, most of the price gain is before the first trade (round 1: 71% to 48-55%).
- Waiting + executed is weak before any deal (lab round 1: 78%), probably because the empty executed block distorts the rescaling (unverified).
- Lin has no cancel times, so its waiting book is approximate. The price result holds under both rules tried; efficiency is more sensitive.
- Lab = 5-fold split by market. Differences under about 1 point are not tested.

## 3. Price intervals, 10th to 90th percentile

Target coverage is 80%. Left-out = train on all lab treatments but one. Width = median width as a share of the true price.

| model, features | left-out coverage | width | Lin coverage | width |
|---|---|---|---|---|
| paper settings, paper | 80% | 30% | 81% | 81% |
| paper settings, waiting | 80% | 28% | 60% | 42% |
| paper settings, waiting + running | 80% | 25% | 70% | 51% |
| bigger model, paper | 72% | 19% | 52% | 35% |
| bigger model, waiting | 76% | 23% | 56% | 33% |
| bigger model, waiting + running | 73% | 17% | 53% | 36% |

- With the paper's settings, coverage on single treatments runs from about 57% to 99%.
- On Lin only the paper features keep 80%, with a very wide interval. The others mostly sit too high.
- The bigger model (500 trees, fixed in advance, not tuned) is narrower but overconfident.

## 4. Simulated markets (`sim/`)

Robot traders with values we choose, so the true AE and CEP are known. 20 seeds per scenario. Details in `sim/README.md`.

| scenario | true AE | AE model | "AE = 1" | paper price model | book mid | last trade |
|---|---|---|---|---|---|---|
| lab (nothing broken) | 0.96 | 5.7 | 4.8 | 9.0 | 10.9 | 9.4 |
| fewer offers | 0.84 | 10.0 | 19.3 | 11.0 | 12.6 | 13.5 |
| news shock | 0.96 | 5.6 | 4.8 | 13.0 | 13.9 | 13.4 |
| speculators | 0.49 | 67.9 | 89.4 | 12.3 | 12.8 | 13.7 |
| big crowd | 0.97 | 5.9 | 3.5 | 6.3 | 6.6 | 5.9 |
| near common value | 0.46 | 59.0 | 88.2 | 8.6 | 3.9 | 6.0 |
| learning traders | 0.90 | 6.7 | 11.6 | 7.2 | 5.7 | 7.6 |
| market makers | 0.74 | 18.8 | 24.6 | 7.8 | 10.2 | 10.2 |
| 40% of traders visible | 0.96 | 5.2 | 4.8 | 12.4 | 13.3 | 9.4 |
| 40% of orders visible | 0.96 | 5.8 | 4.8 | 11.3 | 11.0 | 9.4 |

The last two rows hide part of the book in the lab case. The book mid only exists when both sides are visible, so in those rows it is scored on fewer snapshots than the model.

- The AE model (trained on waiting orders) beats "AE = 1" when efficiency varies. It loses when efficiency is about 0.96.
- With speculators and near-common values the AE error is very large (59 to 68%).
- The paper's price model beats the book mid in the lab case, with fewer offers and with market makers. It loses with near-common values and learning traders.
- The retrained (waiting-only) price model never beats the book mid.
- Robot settings are design choices, not fitted to data.

### Missing information (20 seeds, lab case)

- Hiding whole traders hurts the price estimate more than deleting single orders: with 20% visible, 16.8% against 14.2% after the first trade.
- On the same snapshots, the paper model beats the visible mid at every level after the first trade (18 to 20 of 20 seeds).
- Its edge over the last trade price is gone at 80% visible, and it is behind at 60% and below.
- Before the first trade all methods are within noise of each other. The AE model barely moves and still loses to "AE = 1".

![Error against the share of the book that is visible](sim_results/fig_masks.png)

## 5. Kalshi, 15-minute Bitcoin contracts (`kalshi/`)

### Lab models applied to 7 recorded markets

- The lab price model gives the book mid plus a constant (2.6 cents with paper features, 1.3 with waiting-only), and AE stays almost constant. No forward signal.
- The constant depends on keeping 10 price levels. On the full book the output is far from the mid (about 28 and 14 cents).

### Calibration by minute (1,328 settled markets, 19 November to 3 December)

- The Brier score of the mid falls from 0.23 to 0.035 because resolution rises while uncertainty stays at 0.25. That is uncertainty resolving.
- Miscalibration stays near zero at every minute, about what binning noise alone would give.
- Calibration slope $b$ in $\mathrm{logit}\,P(\text{yes}) = a + b\,\mathrm{logit}(\text{mid})$: 0.85 to 0.89 at minutes 2 to 5, 0.95 to 1.05 at minutes 6 to 13, 1.19 at minute 14 (sensitive to clipping).
- Early on, no upward correction like the paper's 1.02 to 1.08 is needed. Later the data cannot tell. The comparison is loose (price scaling against log-odds scaling).

![Brier decomposition and calibration slope](kalshi_results/minute_eval/fig_calibration_by_minute.png)

### Option value

- $P = N(d)$ with $d = \ln(S/K) / (\sigma\sqrt{\tau})$: spot $S$, strike $K$, volatility $\sigma$ of the last 60 one-minute returns, time left $\tau$ adjusted for the 60-second settlement average.
- The mid beats it at every minute (Brier gap 0.002 to 0.004, clearly above zero from minute 5). A 240-minute volatility window does not help.
- Spot comes from Coinbase, a stand-in for the settlement index; it gives the actual result in 97.4% of markets.
- Adding the lab model's constant to the mid makes the Brier score 0.5 to 1% worse (2% at minute 14). The constant was measured on 7 markets only.

### Models on recorded books (first look, 179 markets, 7 to 9 December)

Negative difference = better than the mid.

| predictor | Brier | difference from mid [95%] |
|---|---|---|
| mid | 0.1758 | 0 |
| option value (170 markets) | 0.1779 | +0.0033 [-0.0001, +0.0064] |
| lab model, paper | 0.1758 | +0.0000 [-0.0028, +0.0027] |
| lab model, waiting only | 0.1757 | -0.0001 [-0.0015, +0.0012] |
| Kalshi logistic: mid + book shape (main test) | 0.1762 | +0.0004 [+0.0002, +0.0006] |
| Kalshi trees: mid + book shape | 0.1798 | +0.0040 [+0.0015, +0.0066] |
| Kalshi logistic: book only | 0.1813 | +0.0056 [+0.0038, +0.0074] |
| Kalshi trees: book only | 0.1835 | +0.0077 [+0.0035, +0.0121] |

- The book shape does not beat the mid out of sample (split by market).
- This does not show the book holds no information: corrections of about 1 cent, the usual spread, are too small to detect with this sample.
- Models often differ from the mid by more than the spread, but trading on it never earns clearly more than zero, even before fees.
- Markets were split at random, not by time. The penalty grid of the main model was extended after a first run.

## 6. Polymarket (`polymarket/`)

Lab models applied to one day of Telonex book data (20 January 2026). There is no ground truth.

- The price model stays close to the mid: median 0.5 to 2.1 cents above it, depending on the book conversion and the features.
- Its gap to the mid says little about where the mid goes next (correlation at most 0.15 over 10 minutes, 0.07 over 60).
- The efficiency models give values with no way to check them (GBT medians about 0.75 to 0.91).

## Folders

| folder | what is in it |
|---|---|
| `sim/` | simulated double auction with a known answer key |
| `lab/` | waiting vs executed orders, Lin transfer, price intervals |
| `kalshi/` | recording, minute-by-minute scoring, models on recorded books |
| `polymarket/` | Telonex download and conversion, applying the lab models |
| `docs/` | `PROJECT_SUMMARY.md` (longer notes), report section, results page |
| `*_results/`, `kalshi_calib/` | saved tables and figures |

## Running

1. Clone the paper's repo here as `inverse_experimental_markets-main/`.
2. `pip install -r requirements.txt`
3. `./run.sh sim/train_models.py` (once, builds `model_cache/`)
4. `./run.sh <folder>/<script>.py` from the repo root. Set `PY=/path/to/python` to pick an interpreter.

Recorded order books, trades, raw downloads, per-row predictions and model files are not in the repo. Order books exist only from when they were recorded. Telonex data needs `TELONEX_API_KEY` in the environment.
