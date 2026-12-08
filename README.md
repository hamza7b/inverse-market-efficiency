# Simulated double auction

This is the simulated market I built for the prediction-market part of the project. It is the test bench we can use for the other parts too.

## Why 

On Kalshi and Polymarket nobody tells us the traders' values, so we can run the paper's models (Asikis and Nax) but never check if they are right. Here I make the markets myself. The robot traders have values I choose, so I know the true fair price (CEP) and the true allocative efficiency (AE), and I can score the models against them.

The rules copy the Ikica lab, then I break one lab rule at a time to see when the models stop working.

## What the simulator does (`sim_market.py`)

- The base market, called `lab`, reuses the real buyer values and seller costs of the Ikica games. A round lasts 120 s, each trader trades at most one unit, and the matching rule is the lab's "First" price rule.
- Robots are zero-intelligence with a budget (Gode and Sunder): a buyer never bids above its value and a seller never asks below its cost. Offers arrive at random times, with more of them early in the round, like in the lab.
- The true CEP and AE come from the paper's own code (`data_helpers.comp_equilibrium`), applied to the real traders' values.
- When a common-value weight $w \in [0, 1)$ is specified (`common_weight`), each trader's private offset $u_i^{\text{lab}} = v_i^{\text{lab}} - V$ from the game's equilibrium price $V$ is shrunk toward $V$: $v_i(w) = V + (1 - w)\,u_i^{\text{lab}}$ ($w = 0$ is the original lab; $w \to 1$ approaches a pure common value).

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

They are compared with simple guesses: "efficiency = 1", the last trade price, and the midpoint of the book. Errors are median absolute percentage errors, 5 seeds per scenario (`sim_results/seeds_summary.csv` has the ranges).

| scenario | true AE | AE error, GBT live | AE error, "always 1" | CEP error, GBT paper | CEP error, book midpoint |
|---|---|---|---|---|---|
| lab | 0.96 | 5.7% | 4.5% | 8.8% | 10.8% |
| fewer_offers | 0.83 | 10.4% | 19.8% | 11.3% | 12.7% |
| news_shock | 0.96 | 5.7% | 4.7% | 12.8% | 13.7% |
| speculators | 0.49 | 65.7% | 86.1% | 12.6% | 13.0% |
| big_crowd | 0.97 | 6.0% | 3.6% | 6.3% | 6.7% |
| near_common_value | 0.46 | 58.0% | 87.7% | 8.6% | 3.9% |
| learning_traders | 0.90 | 6.5% | 11.4% | 6.8% | 5.5% |
| market_makers | 0.78 | 16.9% | 18.8% | 7.8% | 10.1% |

What I take from it:
- The efficiency model only helps when efficiency actually varies (fewer offers, learning traders, market makers). In the lab-like cases it does not beat "always 1".
- With resale or near-common values, which is what prediction markets look like, the efficiency model is badly wrong (58-66% error).
- The paper's price model beats the book midpoint in lab-like markets and with market makers, but loses to it with near-common values and with learning traders.

In addition, the same models are runned with specified (`common_weight`) to see how setting common weights affects the two targets allocative efficiency and competitive equilibrium price and the models' predictions of them. In particular the following results are observed:

| w | true AE | trades / round | 0-trade rounds | AE APE, GBT live | AE APE, "always 1" | AE MAE, GBT live | CEP APE, GBT paper | CEP APE, GBT live | CEP APE, book midpoint | CEP APE, last trade (1+ deals) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.96 | 6.0 | 0.0% | 5.7% | 4.4% | 0.056 | 8.6% | 17.1% | 10.9% | 8.9% |
| 0.20 | 0.95 | 6.0 | 0.0% | 5.8% | 5.9% | 0.057 | 7.3% | 13.5% | 9.5% | 7.1% |
| 0.40 | 0.93 | 6.0 | 0.0% | 5.8% | 7.7% | 0.058 | 6.8% | 11.8% | 8.3% | 6.2% |
| 0.60 | 0.86 | 5.0 | 0.4% | 8.9% | 17.1% | 0.078 | 5.3% | 8.0% | 6.9% | 4.3% |
| 0.75 | 0.68 | 4.0 | 0.6% | 27.4% | 48.5% | 0.192 | 4.4% | 5.8% | 5.3% | 3.0% |
| 0.85 | 0.50 | 3.0 | 3.6% | 69.2% | 100.0% | 0.341 | 5.4% | 5.2% | 4.2% | 1.9% |
| 0.92 | 0.28 | 1.5 | 16.4% | 106.5% | 146.4% | 0.544 | 7.4% | 4.7% | 3.2% | 1.1% |
| 0.98 | 0.00 | 0.0 | 64.3% | 100.0% | 100.0% | 0.772 | 9.7% | 4.7% | 2.3% | 0.4% |

![results_with_weight](sim_results/common_value_dial.png)

## Not done yet

- Robots are not matched to the real lab yet (simulated lab efficiency is 0.96, I did not compare it with the real one).
- 5 seeds only. It shows the results are stable, it is not a formal test.
- Ideas from Prof. Nax's reply that this repo could take: a run with nothing broken as a baseline, more seeds, our missing-information masks as extra scenarios

## Files

- `sim_market.py`: the simulator (robots, scenarios, answer key)
- `sim_eval.py`: simulate each scenario and score the models
- `sim_seeds.py`: repeat over several seeds
- `sim_check_new.py`: quick check that learning traders and market makers behave
- `sim_support.py`: small helpers (features with and without finished traders, predict, error)
- `train_models.py`: fits the lab models once and saves them in `model_cache/`
- `sim_results/`: my saved results

## Running it

1. Clone the paper's repo here as `inverse_experimental_markets-main/` (the simulator uses its code and lab data).
2. `pip install -r requirements.txt`
3. `python train_models.py` (a few minutes, once)
4. From this folder:

```
PYTHONPATH=inverse_experimental_markets-main:inverse_experimental_markets-main/scripts:. python sim_eval.py
```

Give scenario names after `sim_eval.py` to run only those.
