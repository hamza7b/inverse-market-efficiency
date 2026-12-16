#!/usr/bin/env python3
"""Zero-shot transfer of simulator-trained canonical GBTs to OMIE price proxies."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parents[2]
CAN = [f'canonical_{side}_q{i:02d}' for side in ('buy','sell') for i in range(11)]
OMIE = [f'running_{side}_bid_quant_{i:02d}' for side in ('buyer','seller') for i in range(11)]
MODELS = [f'{r}_{k}' for r in ('narrow','diverse_matched','diverse_full') for k in ('direct','residual')]
TARGET = 'late_30m_spain_involved_vwap'
BASE = ['median_mid','best_mid','lab_gbt','day_ahead']
CHECKPOINTS = ['legacy_open_5m','open_1m','open_5m','open_15m','open_60m','rem_60m','rem_30m','pretrade_last']


def load_predict(path, x):
    """Load a 22-feature CatBoost model and predict."""
    m = CatBoostRegressor(); m.load_model(str(path))
    if len(m.feature_names_) != 22:
        raise ValueError(f'{path}: expected 22 features, not {len(m.feature_names_)}')
    return m.predict(x, thread_count=4)


def interval(diff, days, seed=433):
    """95% bootstrap interval of the median difference, resampling delivery days."""
    groups = [diff[days == day] for day in np.unique(days)]
    if len(groups) < 2: return np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = [np.median(np.concatenate([groups[i] for i in ix])) for ix in rng.integers(len(groups), size=(2000,len(groups)))]
    return np.quantile(vals,[.025,.975])


def main():
    """Apply lab and simulation-trained models to OMIE without fitting on it."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoints',type=Path,default=ROOT/'electricity/results/followup/checkpoints.csv')
    p.add_argument('--learning',type=Path,default=ROOT/'shading/robust_data/learning_v1')
    p.add_argument('--lab-model',type=Path,default=ROOT/'electricity/models/original_full_lab_baseline.cbm')
    p.add_argument('--out',type=Path,default=ROOT/'electricity/results/sim_transfer')
    a=p.parse_args()
    meta=json.loads((a.learning/'metadata.json').read_text())
    if meta.get('smoke') or meta.get('feature_columns')!=CAN: raise ValueError('Use the full canonical (22-feature) training run, not rich or smoke.')
    if a.out.exists() and any(a.out.iterdir()): p.error('Choose an empty output directory with --out.')
    d=pd.read_csv(a.checkpoints)
    if d.duplicated(['contract_id','checkpoint']).any(): raise ValueError('Duplicate checkpoints')
    d=d[d.both_sides & d.future_30m & d.checkpoint.isin(CHECKPOINTS)].dropna(subset=OMIE+[TARGET]+BASE).copy()
    x=d[OMIE].to_numpy(dtype=float); center=np.median(x,axis=1)
    scale=np.quantile(x,.65,axis=1)-np.quantile(x,.35,axis=1); scale=np.where(scale>1e-10,scale,1.)
    mid=(x[:,5]+x[:,16])/2
    if not np.allclose(mid,d.median_mid,atol=1e-8): raise ValueError('Median midpoint reconstruction mismatch')
    norm=(x-center[:,None])/scale[:,None]
    err=float(np.max(np.abs(center+scale*load_predict(a.lab_model,norm)-d.lab_gbt)))
    if err>1e-7: raise ValueError(f'Original lab prediction reconstruction mismatch: {err}')
    for name in MODELS:
        offset=mid if name.endswith('_residual') else center
        d['sim_'+name]=offset+scale*load_predict(a.learning/'models'/f'{name}.cbm',norm.astype(np.float32))
    models=BASE+['sim_'+n for n in MODELS]; rows=[]
    for period,z in [('all_december',d),('second_half',d[d.day>=20231216])]:
        for checkpoint,g in z.groupby('checkpoint'):
            for scope,h,estimators in [('core',g,models),('last_trade_matched',g.dropna(subset=['last_trade']),models+['last_trade'])]:
                if h.empty: continue
                y=h[TARGET].to_numpy(); baseline=np.abs(h.median_mid.to_numpy()-y); days=h.day.to_numpy()
                for model in estimators:
                    e=np.abs(h[model].to_numpy()-y); diff=baseline-e; lo,hi=interval(diff,days)
                    rows.append(dict(period=period,checkpoint=checkpoint,scope=scope,model=model,contracts=len(h),days=len(np.unique(days)),medae=np.median(e),mae=np.mean(e),paired_advantage_eur=np.median(diff),win_fraction=np.mean(diff>0),day_bootstrap_lo=lo,day_bootstrap_hi=hi))
    a.out.mkdir(parents=True,exist_ok=True)
    scores=pd.DataFrame(rows); scores.to_csv(a.out/'scores.csv',index=False)
    d[['contract_id','day','checkpoint','timestamp','n_trades',TARGET,'last_trade']+models].to_csv(a.out/'predictions.csv',index=False)
    (a.out/'metadata.json').write_text(json.dumps(dict(lab_reconstruction_max_error=err,training_metadata=meta,target=TARGET,scope='Zero-shot proxy transfer; canonical inputs only. OMIE cumulative submissions differ from simulator latest quote per participant. No OMIE fitting or selection. Pretrade_last is retrospective. Day bootstrap pointwise, conditional on models; previously inspected December sample.'),indent=2))
    print(scores[(scores.period=='second_half') & scores.checkpoint.isin(['legacy_open_5m','rem_30m']) & (scores.scope=='core')].to_string(index=False))
    print('Saved',a.out)

if __name__=='__main__': main()
