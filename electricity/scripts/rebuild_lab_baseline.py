"""Reconstruct the preserved full-lab baseline using its recorded settings.

This is a post-hoc reconstruction, not the original grid-search training log.
Compare predictions against the archived checkpoint before claiming equivalence.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    """Refit the lab baseline and compare it with the archived model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=ROOT / 'inverse_experimental_markets-main')
    parser.add_argument('--out', type=Path, default=ROOT / 'electricity/results/baseline_repro')
    args = parser.parse_args()
    repo = args.repo.resolve()
    out = args.out.resolve()
    reference = ROOT / 'electricity/models/original_full_lab_baseline.cbm'
    candidate = out / 'reconstructed_full_lab_baseline.cbm'
    report = out / 'comparison.json'
    if candidate.exists() or report.exists():
        parser.error('Use a new --out directory; existing results will not be overwritten.')
    import numpy as np
    import pandas as pd
    import catboost as cb
    from feather_readonly import read_feather
    pd.read_feather = read_feather
    original_query = pd.DataFrame.query

    def query_compat(self, expr, *a, **kw):
        """DataFrame.query with the python engine, for the paper's loading code."""
        kw.setdefault('engine', 'python')
        kw['level'] = kw.get('level', 0) + 1
        return original_query(self, expr, *a, **kw)

    pd.DataFrame.query = query_compat
    sys.path.insert(0, str(repo))
    from scripts import lin_eval as author
    from data_helpers.preprocessors.scalers import normalize_feats, normalize_other, denormalize_feats

    lab = author.load_ikica()
    features = author.feature_cols(lab)
    if len(lab) != 21966 or len(features) != 22:
        raise ValueError(f'Unexpected lab data shape: {len(lab)} rows, {len(features)} features')
    x = lab[features].to_numpy(float)
    y = lab.ce_round.to_numpy(float)
    xn, center, scale = normalize_feats(x, author.MIN_Q, author.MAX_Q)
    yn = normalize_other(y[:, None], center, scale).ravel()
    archived = cb.CatBoostRegressor()
    archived.load_model(str(reference))
    params = dict(archived.get_params())
    params.update(random_seed=0, thread_count=4, allow_writing_files=False)
    model = cb.CatBoostRegressor(**params)
    model.fit(xn, yn, verbose=False)
    a = archived.predict(xn)
    b = model.predict(xn)
    pa = denormalize_feats(np.asarray(a).reshape(-1, 1), center, scale).ravel()
    pb = denormalize_feats(np.asarray(b).reshape(-1, 1), center, scale).ravel()
    info = {
        'scope': 'Post-hoc full-lab reconstruction, compared on lab inputs; not proof of exact historical training or out-of-sample equivalence.',
        'rows': len(lab), 'feature_columns': list(features), 'catboost_version': cb.__version__,
        'archived_model_sha256': hashlib.sha256(reference.read_bytes()).hexdigest(),
        'archived_catboost_build': dict(archived.get_metadata()).get('catboost_version_info'),
        'fit_parameters': params,
        'max_abs_normalized_prediction_difference': float(np.max(np.abs(a-b))),
        'max_abs_price_prediction_difference': float(np.max(np.abs(pa-pb))),
        'mean_abs_price_prediction_difference': float(np.mean(np.abs(pa-pb))),
        'normalized_predictions_match_atol_1e_8': bool(np.allclose(a,b,rtol=0,atol=1e-8)),
    }
    out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(candidate))
    report.write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
