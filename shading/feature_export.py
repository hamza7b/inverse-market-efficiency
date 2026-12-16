"""Save the exact normalized model inputs, alongside labels and grouping metadata."""
import numpy as np
import pandas as pd

CANONICAL_COLUMNS = [f"canonical_{side}_q{q:02d}" for side in ("buy", "sell") for q in range(11)]
RICH_COLUMNS = CANONICAL_COLUMNS + [f"{block}_{side}_q{q:02d}" for block in ("waiting", "executed") for side in ("buy", "sell") for q in range(11)] + ["has_waiting_buy", "has_waiting_sell", "has_executed_buy", "has_executed_sell"]

def export_features(df, canonical, rich, med, scale, out):
    """Check the feature blocks and write them with their targets to a gzipped CSV."""
    n = len(df)
    assert canonical.shape == (n, 22) and rich.shape == (n, 70)
    np.testing.assert_allclose(canonical, rich[:, :22], rtol=1e-10, atol=1e-10)
    assert np.isfinite(rich).all() and np.isfinite(med).all() and np.isfinite(scale).all() and (scale > 0).all()
    meta = df.reset_index(drop=True).copy()
    meta["feature_median"] = med
    meta["feature_scale"] = scale
    meta["target_residual"] = meta["ce"] - meta["revealed_mid"]
    meta["target_residual_normalized"] = meta["target_residual"] / scale
    result = pd.concat([meta, pd.DataFrame(rich, columns=RICH_COLUMNS)], axis=1)
    result.to_csv(out, index=False, compression="gzip")
    print(f"Exported {n} feature rows to {out}", flush=True)
