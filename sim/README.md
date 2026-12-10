# Simulated double auction

This is the simulated market I built for the prediction-market part of the project. It is the test bench we can use for the other parts too.

## Why 

On Kalshi and Polymarket nobody tells us the traders' values, so we can run the paper's models (Asikis and Nax) but never check if they are right. Here I make the markets myself. The robot traders have values I choose, so I know the true fair price (CEP) and the true allocative efficiency (AE), and I can score the models against them.

The rules copy the Ikica lab, then I break one lab rule at a time to see when the models stop working.

## What the simulator does (`sim_market.py`)

- The base market, called `lab`, reuses the real buyer values and seller costs of the Ikica games. A round lasts 120 s, each trader trades at most one unit, and the matching rule is the lab's "First" price rule.
- Robots are zero-intelligence with a budget (Gode and Sunder): a buyer never bids above its value and a seller never asks below its cost. Offers arrive at random times, with more of them early in the round, like in the lab.
- The true CEP and AE come from the paper's own code (`data_helpers.comp_equilibrium`), applied to the real traders' values.

The other scenarios each change one thing:

| scenario | what changes | lab rule it breaks |
|---|---|---|
| `fewer_offers` | 30 offers per round instead of 80 | some good trades never happen |
| `news_shock` | at 60 s every value moves by the same amount | stable values |
| `speculators` | robots with no value that buy to resell | no resale |
| `big_crowd` | every trader copied 5 times | few traders |
| `near_common_value` | all values close to one shared value | private values |
| `learning_traders` | simplified ZIP robots that adjust their margin | traders do not learn |
| `market_makers` | 2 robots that quote a bid and an ask around the price | no market makers |

The settings of the learning traders and the market makers are my own choices, they are not fitted to real data (details in the docstring of `sim_market.py`).

## What I ran on it

I scored two versions of the models, both trained on the lab data:
- **paper features**: the original features, where a trader stays in the book after trading
- **live features**: waiting orders only, which is what a real order book shows

They are compared with simple guesses: "efficiency = 1", the last trade price, and the midpoint of the book. Errors are median absolute percentage errors, 20 seeds per scenario (`sim_results/seeds_summary.csv` has the ranges).

| scenario | true AE | AE error, GBT live | AE error, "always 1" | CEP error, GBT paper | CEP error, book midpoint |
|---|---|---|---|---|---|
| lab | 0.96 | 5.7% | 4.8% | 9.0% | 10.9% |
| fewer_offers | 0.84 | 10.0% | 19.3% | 11.0% | 12.6% |
| news_shock | 0.96 | 5.6% | 4.8% | 13.0% | 13.9% |
| speculators | 0.49 | 67.9% | 89.4% | 12.3% | 12.8% |
| big_crowd | 0.97 | 5.9% | 3.5% | 6.3% | 6.6% |
| near_common_value | 0.46 | 59.0% | 88.2% | 8.6% | 3.9% |
| learning_traders | 0.90 | 6.7% | 11.6% | 7.2% | 5.7% |
| market_makers | 0.74 | 18.8% | 24.6% | 7.8% | 10.2% |

What I take from it:
- The efficiency model only helps when efficiency actually varies. In the lab-like cases it does not beat "always 1".
- With resale or near-common values the efficiency model is badly wrong (59-68% error).
- The paper's price model beats the book midpoint in lab-like markets and with market makers, but loses to it with near-common values and with learning traders.

`sim_masks.py` hides part of the order book (5 seeds, lab base): hiding whole traders hurts the price estimate more than deleting single orders.

## Not done yet

- Robots are not matched to the real lab yet.
- 20 seeds show stability, it is not a formal test.
- The masks are not yet scenarios of their own, and the common-value dial is not in this branch.

## Files

- `sim_market.py`: the simulator (robots, scenarios, answer key)
- `sim_eval.py`: simulate each scenario and score the models
- `sim_seeds.py`: repeat over several seeds
- `sim_check_new.py`: quick check that learning traders and market makers behave
- `sim_support.py`: small helpers (features with and without finished traders, predict, error)
- `train_models.py`: fits the lab models once and saves them in `model_cache/`
- `sim_results/`: my saved results

- `sim_masks.py`: hide traders or delete orders from the book

## Running it

See the top-level README. In short: `./run.sh sim/train_models.py` once, then `./run.sh sim/sim_eval.py`.
