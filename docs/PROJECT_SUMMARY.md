# Project summary: inverse market efficiency on prediction markets

Read this first in a new session instead of the old history. Last updated 2026-12-10.

## Who and what
- Hamza (EPFL MSc Data Science), team with Alfin and Chema, supervisor Prof. Heinrich Nax.
- Hamza's part: apply the inverse market-efficiency framework (Asikis and Nax, arXiv:2604.18130) to prediction markets.
- The paper's models read the order book and guess the allocative efficiency (AE) and the competitive equilibrium price (CEP, fair price). Trained on the Ikica lab data.
- Prof. Nax replied (full text in `prof_feedback_2026-12-06.md`). Report = two field cases, Kalshi and electricity (OMIE); simulation is the test bench; stop crypto calibration.
- Kalshi asks: drop the AE target; score price predictions against the outcome minute by minute (Kalshi mid, lab model, digital-option value from spot/strike/time/vol, a model trained on Kalshi with outcome as label, split by market). Report calibration slope by minute separately from resolution (Brier fall is uncertainty resolving). (His question on how "deals so far" and round index were set: already answered by Hamza.)

## Findings so far
1. **No answer key on real markets.** Polymarket and Kalshi do not reveal values, so guesses cannot be checked.
2. **Kalshi (KXBTC15M, 7 markets of 15 min, 421k trades).** Paper models give CEP = book mid + a constant shift, AE constant. No forward signal.
3. **Overlap flaw.** Paper features keep traders after they trade (90.2% of lab snapshots have crossed books, 3.5% with waiting-only features). Retraining on waiting-only ("live") features, held-out lab error: AE GBT 9.6% to 8.5%, CEP GBT 5.2% to 6.2%.
4. **Simulated market** (robots with known values, answer key from the paper's code). 8 scenarios, 20 seeds each since 2026-12-08 (was 5; same conclusions), `sim_results/seeds_summary.csv`:
   - **Lab (nothing broken):** true efficiency 0.96. AE GBT 5.7% vs "always 1" 4.8% (model wins 1/20). Paper CEP GBT 9.0% beats book mid 10.9% (20/20) and last trade 9.4% (15/20).
   - AE model beats "always 1" whenever efficiency varies (fewer offers, learning traders, market makers, speculators, shared values: 20/20 seeds). Loses when efficiency is about 0.96 (lab 1/20, news shock 1/20, big crowd 0/20).
   - With speculators (resale) and shared values, AE is still very wrong (59 to 68% error).
   - Paper CEP model beats last trade and book mid with fewer offers and market makers (19 to 20/20), and mostly with speculators (16/20 vs mid). Loses to book mid with shared values and learning traders (0/20). Big crowd: toss-up (12/20 vs mid, 5/20 vs last).
   - Retrained (live) CEP model never beats the book mid (0/20 in every scenario).
   - `sim_market.py` now skips a round where only one side posted (no fair price; crashed the paper's code once in `fewer_offers` seed 14). Not yet in the `ML_sim` repo.
5. **One sentence:** the models read real signal when traders have private values (lab-like), and fail with resale and shared values, which is what prediction markets look like.

## Kalshi minute-by-minute scoring (2026-12-08, `kalshi_minute_eval.py`)
- Data: 1,328 settled KXBTC15M markets, 2026-11-19 to 12-03 (cache `kalshi_calib/`), strikes from the Kalshi API (`kalshi_calib/strikes.json`), Coinbase BTC-USD 1-min candles (`kalshi_calib/coinbase_btcusd_1m.csv`). Results in `kalshi_results/minute_eval/` (CSV tables, 2 figures, `proxy_check.json`). Run: `fetch`, then `analyze`. 95% CIs = 1,000 bootstrap draws over markets.
- Kalshi mid at minute k = last 1-min candle ending at open + k min; used if spread ≤ 0.10 (never binding: all 1,328 kept at minutes 1 to 14; no mid at minute 0).
- **Calibration (Murphy split).** Brier falls 0.23 → 0.035 because resolution rises 0.02 → 0.21 against a fixed uncertainty of 0.25. Reliability (miscalibration) stays at 0.0003 to 0.0027 every minute, about what a perfectly calibrated forecaster shows from binning noise alone (its 95th percentile is ≈ 0.0024).
- **Calibration slope** $b$ in $\operatorname{logit} P(\text{yes}) = a + b\,\operatorname{logit}(\text{mid})$: about 0.85 to 0.89 at minutes 2 to 5 (CIs reach about 1.00), 0.95 to 1.05 at minutes 6 to 13 (CIs about ±0.1), 1.19 at minute 14 (sensitive to the logit clip: 1.07 to 1.28). Early, Kalshi needs no upward correction like the paper's 1.02 to 1.08; if anything slight shrinkage toward 0.5. Later, the data cannot tell 1 from 1.02 to 1.08. Caveat: the paper's factor scales the price, the slope scales the logit, so the match is loose.
- **Option value** $P = N(d)$, $d = \ln(S/K) / (\sigma\sqrt{\tau_{\text{eff}}})$, $S$ = Coinbase close, $K$ = `floor_strike`, $\sigma$ = std of the trailing 60 one-minute log returns (no look-ahead), $\tau_{\text{eff}} = \tau - 2/3$ minutes because settlement is the 60-s average before close.
  - Kalshi mid beats it at every minute; the paired Brier gap (option − mid) is 0.002 to 0.004 and its CI excludes 0 from minute 5 on. Correlation mid vs option 0.96 to 0.99. The option is overconfident early (slope 0.75 to 0.80 at minutes 2 to 5). A 240-min vol window does not help (`kalshi_results/minute_eval_vol240/`).
- **Coinbase as BRTI proxy:** Coinbase last-minute average vs strike gives the actual result in 97.4% of markets (95.2% with the last close); median gap to Kalshi's `expiration_value` $5.6. Some of the option's loss is this proxy noise near the strike (unverified how much).
- **Cost of the lab model's constant** (`kalshi_shift_cost.py`, `shift_cost_by_minute.csv`, `fig_shift_cost.png`). On the 7 recorded markets the lab CEP GBT was mid + 2.6¢ (retrained live model: + 1.29¢), slightly less near 0 and 100. Adding that constant to the mid of the 1,328 markets costs +0.0006 to +0.0015 Brier, i.e. 0.5 to 1% worse (2% at minute 14); the live model's constant costs about a third of that. CIs exclude 0 at only some minutes. Exact: $\Delta\text{Brier} = c^2 + 2c\,\overline{(\text{mid} - y)}$; the mid already sits about 1¢ above the win rate at minutes 1 to 7, so an upward shift hurts most there. In plain terms: the shift is small in score, but it is 2.6× the usual 1¢ spread, so the lab model's price always sits outside the quotes. Caveat: the constant was measured on 7 markets only and is applied here as exactly constant (unverified it holds on other days).
- Lab model, Kalshi-trained model and second-level spot: see the next section.

## Lab model and Kalshi-trained model on recorded books (2026-12-09, `kalshi_models_eval.py`)
- **First look, small sample.** 179 settled KXBTC15M markets recorded Dec 7 to 9 (partial and no-result markets dropped), minutes 1 to 14, state at the end of each minute. Median spread 1¢. Rows need a two-sided book with spread ≤ 0.10, so minute 14 keeps only 104 markets (the undecided ones). Results in `kalshi_results/models_eval/` (`scores_by_minute.csv`, `scores_all_minutes.csv`, `gap_vs_spread.csv`, `fig_models_vs_mid.png`). Run: `kalshi_models_eval.py all` (same venv and `PYTHONPATH`).
- **Predictors.** Mid; option value $N(d)$ (per-second Coinbase spot, trailing 60 one-minute returns; 170 markets, spot starts Dec 7 18:11 UTC); lab CEP GBT (paper and waiting-only) on the best 10 levels per side; models trained on Kalshi with the outcome as label, 10-fold split **by market**, 5 repeats. Their 44 features: 22 quantiles of the waiting book and 22 of trade prices since open split by taker side (my analogue of "executed orders"; the paper does not define one for Kalshi).
- **All minutes together** (one average per market; $\Delta$ = Brier minus Brier of the mid, negative beats the mid; 95% bootstrap by market):

| predictor | Brier | $\Delta$ vs mid [95%] |
|---|---|---|
| mid | 0.1758 | 0 |
| option value (170 markets) | 0.1779 | +0.0033 [−0.0001, +0.0064] |
| lab, paper | 0.1758 | +0.0000 [−0.0028, +0.0027] |
| lab, waiting only | 0.1757 | −0.0001 [−0.0015, +0.0012] |
| mid recalibrated, no book (control) | 0.1785 | +0.0027 [+0.0011, +0.0041] |
| Kalshi logistic: mid + book shape (main test) | 0.1762 | +0.0004 [+0.0002, +0.0006] |
| Kalshi trees: mid + book shape | 0.1798 | +0.0040 [+0.0015, +0.0066] |
| Kalshi logistic: book only | 0.1813 | +0.0056 [+0.0038, +0.0074] |
| Kalshi trees: book only | 0.1835 | +0.0077 [+0.0035, +0.0121] |

- **Answer for Prof. Nax: on this sample the book shape does not beat the mid out of sample.** The main test keeps $\operatorname{logit}(\text{mid})$ fixed and adds a penalised correction from the shape (quantiles minus mid): $\operatorname{logit} p = \operatorname{logit}(\text{mid}) + w_0 + w^\top x_{\text{shape}}$. Cross-validation inside the training markets chose "no correction" ($w \approx 0$) in 48 of 50 fits. Size-weighted quantiles over the whole book give the same picture (+0.0006).
- **Per minute:** no model beats the mid clearly. The one exception: both lab models have a slightly better Brier at minute 14 (−0.0013 to −0.0026, interval just below 0; log loss does not confirm it); with this many comparisons and only the undecided markets, treat it as noise (unverified). Calibration slopes of the mid are about 0.5 to 0.8 in minutes 1 to 5 with very wide intervals that mostly include 1, so nothing is established.
- **Gap compared with the spread.** Models often disagree with the mid by more than the 1¢ spread (median gap 1.3¢ lab waiting-only, 2.6¢ lab paper, 2 to 5¢ for the Kalshi-trained trees and book-only models; the main model almost never leaves the mid), but the disagreement shows no skill. Buying at the ask or selling at the bid when a model is outside the quotes earns, before fees: lab +0.6¢ per contract [−4.7, +6.3] (it always buys Yes, so this is only the Yes base rate), other models between about −22¢ (main model, on the 149 rows where it left the quotes) and +0.1¢, never clearly positive.
- **Lab model on the full book** (all levels, not 10) is far off: mid + 29¢ (paper) and + 14¢ (waiting only). The earlier "constant shift" depends on keeping 10 levels.
- **What cannot be concluded.** Not that the book carries no information. A model that knew the true probability and sat typically $\delta$ away from a mid would lower Brier by about $\mathbb E[\delta^2]$, which is 0.0001 for $\delta$ = 1¢. The intervals here are about ±0.001 to ±0.006 (and do not include the randomness of training), so a correction the size of the spread is far too small to detect; only errors of several cents in the mid would show. Fitting itself costs about 0.003 on 179 markets (see the recalibrated-mid row), so trained models start behind. Three days in one period; markets were split at random, not by time; each outcome is used by 14 rows but counts once.
- **Choices made after seeing a first run:** the main model's penalty grid was extended (top was 3000, chosen in 39 of 50 fits) and its constant is now penalised too, so it can fall back to the plain mid. Before the change it was +0.0043 vs mid. Tree settings were fixed in advance and not tuned.
- Not tested: what the executed block adds on its own, order-level queues, time-ordered train/test split.

## Waiting vs executed orders as separate blocks (2026-12-08, `retrain_blocks.py`)
- Nax's ask #1. Blocks of 22 features each: **running** (paper: latest quote of every trader, kept after trading), **live** (waiting orders only), **executed** (latest quotes of traders who already traded = running minus live). Sets with two blocks use 44 features; the paper's row normalization is taken over all 44.
- Checks: rebuilt running = shipped paper features exactly (max diff 0) on Ikica and on Lin. So "paper" and "running only" are the same thing and give the same numbers. Paper and live rows reproduce `retrain_results/summary.json`.
- Results in `retrain_results/blocks_summary.json` (per-bucket), `blocks_table.csv`, log `blocks_run.log`, cache `blocks_cache/`. Median absolute % error:

| features | lab AE RLM | lab AE GBT | lab CEP GBT | Lin AE RLM | Lin AE GBT | Lin CEP GBT |
|---|---|---|---|---|---|---|
| paper = running | 13.2 | 9.6 | 5.2 | 16.8 | 7.9 | 17.9 |
| live | 11.7 | 8.5 | 6.2 | 12.6 | 7.3 | 15.4 |
| live + running | 12.5 | 9.2 | 5.1 | 13.0 | 8.2 | 15.2 |
| live + executed | 12.1 | 8.4 | 5.8 | 13.6 | 8.0 | 16.8 |

  CEMH CEP (no order book) is the same for all: lab 7.0, Lin 17.8.
- **Plain reading.** In the lab, adding the waiting block to the paper's features keeps the paper's CEP accuracy (5.1 vs 5.2) and makes AE a bit better (9.2 vs 9.6). Live alone is still best for AE, paper/running for CEP. On Lin (transfer), every set with the live block beats the paper's features: CEP GBT 17.9 → 15.2 to 15.4 with live or live+running, and it now beats CEMH (17.8). Most of the CEP gain on Lin is in snapshots before any deal (round 1, no deals: 71% → 48 to 55%).
- **Live + executed** is weaker for CEP when there are no deals (lab round 1 no deals 78%, vs 11 to 17% for the others). Likely cause: before any deal the executed block is all zeros, which distorts the row normalization the CEP target is scaled by (unverified; a per-block normalization would test it).
- **Lin's waiting book is approximate** (unverified): filled orders leave at match time (exact), but cancelled orders have no cancel time. Main rule: a cancelled order leaves when the same player posts their next order. Sensitivity, cancelled orders never leave ("fill" rule): CEP GBT live 15.3, live+running 15.6, live+executed 17.3, so the CEP result holds under both rules. AE is more sensitive (live AE RLM 12.6 → 14.8, GBT 7.3 → 9.8).
- Differences of under about 1 point come from one 5-fold split and are not tested for significance (unverified).

## Price intervals, 10th to 90th percentile (2026-12-10, `cep_intervals.py`)
- Nax's reliability ask. Same CatBoost quantile loss and row normalization as the paper's CEP GBT. `paper grid` = paper's grid (1 to 3 trees); `bigger` = 500 trees, depth 4, lr 0.03, fixed, not tuned. Held out = leave one treatment out (16 treatments). Lin = fit on all Ikica. Results in `retrain_results/intervals/` (`summary.csv`, `by_treatment.csv`). Nominal coverage 80%. Width = median (hi - lo) / CEP.

| model, features | held out: coverage | width | worst / best treatment | Lin: coverage | width |
|---|---|---|---|---|---|
| paper grid, paper | 80% | 30% | 57 / 99% | 81% | 81% |
| paper grid, live | 80% | 28% | 62 / 98% | 60% | 42% |
| paper grid, live+running | 80% | 25% | 57 / 97% | 70% | 51% |
| bigger, paper | 72% | 19% | 49 / 95% | 52% | 35% |
| bigger, live | 76% | 23% | 58 / 96% | 56% | 33% |
| bigger, live+running | 73% | 17% | 51 / 92% | 53% | 36% |

- Reading: on average the paper-grid interval is honest in the lab, but not in every treatment. Bigger models are narrower and overconfident. On Lin only paper grid + paper features keeps 80%, by being very wide (and 340% wide before the first deal); the others miss mostly with the truth below the interval (the interval sits too high).
- **The paper-grid model is almost constant** (checked on all Ikica, paper features): on the row-normalized scale its predictions vary with sd 0.007 (median) and 0.06 (10th/90th) against a target sd of 5.5. So it is close to `row median of the features + fixed number x row spread` and barely uses the book shape. The same grid is behind the paper's CEP GBT. Worth telling Nax.
- Not tested: tuned larger models, conformal widening of the interval. Not yet sent to Nax.

## Missing-information masks in the simulator (2026-12-08, `sim_masks.py`)
- Base: simulated `lab` market (nothing broken), 5 seeds. Two masks at 80/60/40/20% visible: **hide traders** (all orders of a hidden trader vanish) and **delete orders** (each order vanishes at random). Only the book is masked; trade tape and answer key stay complete. Baseline: midpoint of the visible book under the same mask, compared on the same rows (rows with both sides visible). Results `sim_results/masks_summary.csv`, `masks_all.csv`, `fig_masks.png`.
- **After the first trade** (median abs % error of the fair price, rows with a visible mid): paper GBT 6.5% with the full book, best of all, and beats the visible mid in 5/5 seeds down to 40% visible. Error grows as less is visible; **hiding traders hurts more than deleting orders** at the same visible share (20% visible: paper GBT 13.0% vs 10.9%; visible mid 14.4% vs 11.3%), which is Prof. Nax's point. Below about 40% visible the paper model loses to the last trade price (8.7%, not masked).
- **Before the first trade:** all methods 16 to 20% and within seed noise of each other; masks change little.
- **Efficiency:** the AE GBT barely moves with masks (5.3 to 5.8%) and still loses to "always 1" (4.5 to 5.1%) in this lab-like market, so masks say nothing new about AE here.
- Weak: 5 seeds, lab base only; per-seed medians averaged.

## Unverified or weak
- Robot settings (ZIP learning rates, maker spread 2 to 6%, cap 2 units, dump at 100 s) are design choices, not fitted to data.
- Simulated lab efficiency (0.96) not compared with the real lab's level.
- 20 seeds show stability, not a formal test.

## Kalshi recording (started 2026-12-07)
- `kalshi_recorder.py` now also saves the Coinbase BTC-USD ticker each second (`spot_<day>.jsonl.gz`, proxy for the BRTI index Kalshi settles on) and each market's result (`results.jsonl`, about 3 min after close).
- **Status 2026-12-09 19:25 UTC: recorder stopped, all downloaded.** 192 KXBTC15M markets with books since Dec 7 (Nov 28 markets included); 183 results in `results.jsonl` (the 10 Nov 28 markets have none, see `kalshi_calib/`), trades for all 192 in `kalshi_trades/KXBTC15M/` (about 11.7 M trades; `kalshi_trades.py --workers 3`, rerun for new markets). Partial markets to drop in analysis: KXBTC15M-26DEC090730-30 (343 polls), KXBTC15M-26DEC090815-15 (209 polls, still plain `.jsonl`), KXBTC15M-26DEC071315-15, KXBTC15M-26DEC071045-45, and the 2 from Nov 28 with under 800 polls. About 175 full markets. Target was about 290 (3 days) to 670 (a week): restart if more are wanted.
- The drive disconnected for under a minute on Dec 9 about 11:33 UTC (recorder restarted by the wrapper, short gap in market KXBTC15M-26DEC090645-45). Do not unplug while recording or downloading.
- Run it with `kalshi_keepalive.sh` (restarts the recorder 10 s after any crash, waits while the drive is unplugged): `nohup caffeinate -is zsh kalshi_keepalive.sh >/dev/null 2>&1 &`. Stop: `kill $(cat kalshi_record_long.pid)` (clean, ends the wrapper too). Log `kalshi_record_long.log`.
- Crash-safe since 2026-12-07 18:12 UTC: open markets are plain `.jsonl` (gzipped on close), every line written at once, lock in /tmp stops a second recorder. `kalshi_load.read_polls` reads both forms.
- Damage: two recorders ran 18:09 to 18:12 UTC on Dec 7 (kill -INT was ignored). Set aside as `*.gz.damaged`: market KXBTC15M-26DEC071315-15 (first 595 polls readable) and spot_20261207 (first 9420 s readable).
- Closing the lid on battery still sleeps the Mac (recording pauses, resumes on wake).
- Trades: run `kalshi_trades.py` afterwards (reads `markets.jsonl`).

## Key files
- Kalshi: `kalshi_recorder.py`, `kalshi_load.py`, `kalshi_trades.py`, `kalshi_converter.py`, `kalshi_apply_models.py`. Data in `kalshi_books/`, `kalshi_trades/`, `kalshi_features/`, results in `kalshi_results/`.
- Features and retraining: `live_features.py` (running vs live), `retrain_eval.py` (results `retrain_results/summary.json`), `retrain_blocks.py` (blocks and Lin transfer, `retrain_results/blocks_summary.json`), `apply_live_models.py`.
- Simulation: `sim_market.py` (robots and scenarios), `sim_eval.py [names]`, `sim_seeds.py [n]`, `sim_check_new.py`. Results: `sim_results/scenarios_table.csv`, `seeds_summary.csv`, `seeds_all.csv`.
- Model cache: `model_cache/ikica_full_models.pkl` (paper), `model_cache/ikica_live_models.pkl` (live).
- Results page (artifact): https://claude.ai/artifact/DekxRLgV1WsnNkBL9BYvLs (source `inverse_flow.html`). Does not yet show learning traders, market makers or the seed ranges.

## Split with teammates
- Hamza: Kalshi analysis, more Kalshi data, his simulator.
- Alfin: the common-value dial in the simulator (v = V + u, weight of V from 0 = lab to about 1 = Kalshi/crypto; plot both models' error against it). Starts from `common_sd` in `sim_market.py`.
- Not yet assigned: missing-information masks as sim scenarios, electricity (OMIE). (Lin et al. transfer test: first version done by Hamza in `retrain_blocks.py`.)

## Next steps for Hamza (from Prof. Nax's reply)
1. Done 2026-12-08 (see "Waiting vs executed orders as separate blocks"): two blocks, lab and Lin transfer. Not yet sent to Nax.
2. Kalshi: mid and option value scored by minute (done 2026-12-08, `kalshi_minute_eval.py`). Lab model and Kalshi-trained model on recorded books: first look done 2026-12-09 (179 markets, `kalshi_models_eval.py`). More recorded days would be needed to see cent-sized effects.
3. Done 2026-12-08: calibration slope by minute (see "Kalshi minute-by-minute scoring").
4. Done 2026-12-08: cost of the constant shift (`kalshi_shift_cost.py`).
5. Simulator: show the `lab` (nothing broken) row in the report, more seeds, masks as scenarios (with whoever owns masks).
6. Done 2026-12-10: 10th/90th percentile price intervals (see "Price intervals").
7. Document: lead with calibration, not the Brier drop; drop crypto from the Kalshi story.
- Caveat to raise with him: Lin et al. waiting book cannot be rebuilt exactly (CANCELLED orders have no cancel time, see `live_features.py`).
