"""Fit the paper's models on the Ikica lab data and cache them (a few minutes each).
Creates model_cache/ikica_full_models.pkl (paper features) and
model_cache/ikica_live_models.pkl (waiting-only features). sim_eval.py loads both."""
import pickle
from pathlib import Path

import numpy as np

from sim_paths import SIM_DIR, add_paper_imports

add_paper_imports()
import lin_eval as le
from sim_support import build, prep

OUT = SIM_DIR / "model_cache"
OUT.mkdir(exist_ok=True)
for kind, name in (("running", "ikica_full_models.pkl"), ("live", "ikica_live_models.pkl")):
    path = OUT / name
    if path.exists():
        print("exists:", path)
        continue
    d = prep(build(kind)) if kind == "live" else le.load_ikica()
    feats = le.feature_cols(d)
    np.random.seed(1)
    print(f"Fitting {kind} models on {len(d):,} rows ...", flush=True)
    with open(path, "wb") as f:
        pickle.dump(le.fit_full_ikica_models(d, feats), f)
    print("saved", path)
