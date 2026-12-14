"""Steps of the Kalshi application (report Section V, Appendix A). Read by reproduce.py.

Three kinds of input:
  * committed in the repository: the 1,328 settled markets (kalshi/calib/: market list, strikes,
    Coinbase candles, and raw.zip with the one-minute Kalshi candles, unpacked by setup below),
    and the per-minute panel of the 179 recorded markets (kalshi/results/models_eval/panel_features.parquet);
  * recorded order books and trades (kalshi_books/, kalshi_trades/): download them with
    `python kalshi/download_recordings.py` (see the README); needed only for the steps that rebuild
    the panel from the books;
  * public APIs (Kalshi, Coinbase): steps marked network re-download the settled history.
"""
import zipfile
from pathlib import Path

CAL = "kalshi/calib/"
SETTLED = [CAL + "markets.json", CAL + "strikes.json", CAL + "coinbase_btcusd_1m.csv", CAL + "raw"]
BOOKS = ["kalshi_books/KXBTC15M/markets.jsonl", "kalshi_books/KXBTC15M/results.jsonl", "kalshi_trades/KXBTC15M"]
PANEL = "kalshi/results/models_eval/panel_features.parquet"
MODELS = ["model_cache/ikica_full_models.pkl", "model_cache/ikica_live_models.pkl"]
ME = "kalshi/results/minute_eval/"
EV = "kalshi/results/models_eval/"


def setup(root):
    """Unpack the committed one-minute candles of the settled markets."""
    z, out = Path(root) / CAL / "raw.zip", Path(root) / CAL
    if z.exists() and not (out / "raw").exists():
        with zipfile.ZipFile(z) as f:
            f.extractall(out)
        print(f"unpacked {z.relative_to(root)}")


STEPS = [
    # settled history: 1,328 markets
    dict(name="calibration_download", report="settled market list", script="kalshi/kalshi_calibration.py",
         args=["download"], network=True, makes=[CAL + "markets.json"]),
    dict(name="minute_eval_fetch", report="strikes and Coinbase candles", script="kalshi/kalshi_minute_eval.py",
         args=["fetch"], network=True, needs=[CAL + "markets.json"],
         makes=[CAL + "strikes.json", CAL + "coinbase_btcusd_1m.csv"]),
    dict(name="minute_eval", report="Table XIII, V-F", script="kalshi/kalshi_minute_eval.py", args=["analyze"],
         needs=SETTLED, makes=[ME + "calibration_by_minute.csv", ME + "option_vs_mid_by_minute.csv"]),
    dict(name="minute_eval_vol240", report="Table XVII (volatility)", script="kalshi/kalshi_minute_eval.py",
         args=["analyze"], env={"VOL_WINDOW": "240", "OUT_SUFFIX": "_vol240"}, needs=SETTLED,
         makes=["kalshi/results/minute_eval_vol240/option_vs_mid_by_minute.csv"]),
    dict(name="shift_cost", report="II-C (cost of the constant)", script="kalshi/kalshi_shift_cost.py",
         needs=[ME + "panel_minutes.csv", "kalshi/results/summary.json"], makes=[ME + "shift_cost_by_minute.csv"]),
    dict(name="robust", report="Table XVII, V-F", script="kalshi/kalshi_robust.py", needs=SETTLED,
         makes=["kalshi/results/robust/calibration_slope.csv", "kalshi/results/robust/option_and_bias.csv"]),
    dict(name="day_resample", report="Table XVII, II-C", script="kalshi/kalshi_day_resample.py", needs=SETTLED,
         makes=["kalshi/results/robust/day_resampling.csv", "kalshi/results/robust/yes_share_by_day.csv"]),
    # first recording: 7 markets on 28 November
    dict(name="convert_k10", report="lab constant (+2.6 c)", script="kalshi/kalshi_converter.py",
         args=["--max-levels", "10"], needs=BOOKS, network=True, makes=[],
         note="network: looks up results from the Kalshi API"),
    dict(name="convert_all", report="lab model on the full book", script="kalshi/kalshi_converter.py",
         needs=BOOKS, network=True, makes=[]),
    dict(name="apply_models", report="lab constant (+2.6 c)", script="kalshi/kalshi_apply_models.py",
         needs=["kalshi_features"] + MODELS, makes=["kalshi/results/summary.json"]),
    # recorded books: 179 markets
    dict(name="models_panel", report="per-minute panel", script="kalshi/kalshi_models_eval.py", args=["panel"],
         needs=BOOKS, makes=[PANEL, EV + "panel_info.json"]),
    dict(name="models_fit", report="Tables XIV, XV", script="kalshi/kalshi_models_eval.py", args=["fit"],
         needs=[PANEL] + MODELS, makes=[EV + "panel_minutes.csv"], slow=True),
    dict(name="models_score", report="Tables XIV, XV", script="kalshi/kalshi_models_eval.py", args=["score"],
         needs=[EV + "panel_minutes.csv", EV + "panel_info.json"],
         makes=[EV + "scores_by_minute.csv", EV + "scores_all_minutes.csv", EV + "gap_vs_spread.csv"]),
    dict(name="depth", report="Table XVII (book depth)", script="kalshi/kalshi_depth.py",
         needs=BOOKS + [PANEL, EV + "panel_minutes.csv"] + MODELS,
         makes=["kalshi/results/depth/scores_all_minutes.csv"]),
    dict(name="costs", report="Table XVI", script="kalshi/kalshi_costs.py",
         needs=[EV + "panel_minutes.csv", ME + "shift_cost_by_minute.csv"],
         makes=[EV + "costs_by_minute.csv", EV + "costs_trading.csv"]),
]
