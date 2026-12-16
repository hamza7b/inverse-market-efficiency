"""What does the lab model's constant shift cost? Score Kalshi mid + c against the outcome, by minute.

On the 7 recorded KXBTC15M markets the lab CEP GBT model was the mid plus a constant
(kalshi/results/summary.json, k10 book): +2.6 cents (paper model), +1.29 cents (retrained live model).
Here we add that constant to the mid of the 1,328 settled markets (kalshi/results/minute_eval/panel_minutes.csv,
built by kalshi_minute_eval.py) and compare Brier and log loss with the plain mid.
Exact for Brier: Brier(mid + c) - Brier(mid) = c^2 + 2c * mean(mid - y).
"""
import os
import numpy as np, pandas as pd
from kalshi_minute_eval import scores, ci

OUT = "kalshi/results/minute_eval"
SHIFTS = {"paper_gbt": 0.026, "live_gbt": 0.0129}
B, SEED = 1000, 0


def main():
    """Brier and log loss cost of adding the lab model's constant to the mid, by minute."""
    df = pd.read_csv(os.path.join(OUT, "panel_minutes.csv"))
    df = df[df.mid.notna()]
    rng = np.random.default_rng(SEED)
    rows = []
    for k in sorted(df.minute.unique()):
        d = df[df.minute == k]
        p, y = d.mid.values, d.y.values
        row = dict(minute=k, n=len(d), bias_mid_minus_y=np.mean(p - y))
        base = scores(p, y)
        for name, c in SHIFTS.items():
            q = np.clip(p + c, 0, 1)
            s = scores(q, y)
            db, dl = [], []
            for _ in range(B):
                i = rng.integers(0, len(y), len(y))
                a, b = scores(p[i], y[i]), scores(q[i], y[i])
                db.append(b["brier"] - a["brier"]); dl.append(b["logloss"] - a["logloss"])
            row.update({f"{name}_dbrier": s["brier"] - base["brier"],
                        f"{name}_dbrier_lo": ci(db)[0], f"{name}_dbrier_hi": ci(db)[1],
                        f"{name}_dbrier_pct": 100 * (s["brier"] - base["brier"]) / base["brier"],
                        f"{name}_dlogloss": s["logloss"] - base["logloss"],
                        f"{name}_dlogloss_lo": ci(dl)[0], f"{name}_dlogloss_hi": ci(dl)[1]})
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "shift_cost_by_minute.csv"), index=False)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, lab in (("paper_gbt", "mid + 2.6c (paper lab model)"), ("live_gbt", "mid + 1.29c (retrained live model)")):
        for a, key in zip(ax, ("dbrier", "dlogloss")):
            v = t[f"{name}_{key}"]
            a.errorbar(t.minute, v, yerr=[v - t[f"{name}_{key}_lo"], t[f"{name}_{key}_hi"] - v],
                       marker="o", ms=4, capsize=2, label=lab)
    for a, title in zip(ax, ("extra Brier vs plain mid", "extra log loss vs plain mid")):
        a.axhline(0, color="k", lw=1); a.set_title(title); a.set_xlabel("minute since open")
        a.grid(alpha=.3); a.legend(fontsize=8)
    fig.suptitle("Cost of the lab model's constant shift (KXBTC15M, 1,328 markets, 95% bootstrap CI)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_shift_cost.png"), dpi=130); plt.close(fig)
    print(t[["minute", "bias_mid_minus_y", "paper_gbt_dbrier", "paper_gbt_dbrier_lo", "paper_gbt_dbrier_hi",
             "paper_gbt_dbrier_pct", "paper_gbt_dlogloss", "live_gbt_dbrier", "live_gbt_dbrier_pct"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
