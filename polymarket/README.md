# Polymarket (exploratory, not in the report)

First look at the lab models on a prediction market, before the project moved to Kalshi and OMIE.

**What was done.** One day of Polymarket order books (20 January 2026) from Telonex, converted to the paper's 22 features (`polymarket_converter.py`) and fed to the lab models (`task5_apply_models.py`); results in `results/`.

**What it showed.** The lab price model stayed close to the midpoint (0.5 to 2.1 cents above it, depending on the conversion), its gap to the midpoint said little about where the midpoint went next (correlation at most 0.15 over 10 minutes), and the efficiency models gave values that cannot be checked.

**Why it was dropped.**
- No answer key: Polymarket does not reveal traders' values, and the one-day sample was not scored against outcomes.
- The data come from a paid service, so others could not reproduce the results.
- The supervisor asked to focus on two field cases where something can be scored: Kalshi (outcomes are revealed) and OMIE.

**Still used.** `polymarket_converter.py` holds the conversion from a book to the 22 features (quantiles, column names), which the Kalshi and laboratory code import.

**Rerunning.** `telonex_download.py` needs a Telonex API key in the environment variable `TELONEX_API_KEY`; `reproduce.py` skips these steps when the data are absent.
