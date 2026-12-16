"""Paired canonical/rich feature comparison on saved, identical test snapshots."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

SIM = Path(__file__).resolve().parents[1]
MARKET = ['simulation_seed','base_market_id','total_shading','lambda_common','asymmetry','feedback']
KEY = MARKET + ['event']
MODELS = ['narrow_direct','narrow_residual','diverse_matched_direct','diverse_matched_residual','diverse_full_direct','diverse_full_residual']
BASE = ['median_mid','revealed_mid','gbt_paper3','gbt_canonical100','gbt_combined100']

def compare(a,b):
    """Join the 22 and 70 feature runs on the same snapshots and compute their errors."""
    for name,d in [('canonical',a),('rich',b)]:
        if d.duplicated(KEY).any(): raise ValueError(f'Duplicate snapshot keys: {name}')
    d=a.merge(b,on=KEY,suffixes=('_22','_70'),validate='one_to_one',how='outer',indicator=True)
    if not d['_merge'].eq('both').all(): raise ValueError('Runs have different test snapshots')
    for col in ['profile','phase','regime']:
        if not d[col+'_22'].eq(d[col+'_70']).all(): raise ValueError(f'Inconsistent {col}')
        d[col]=d[col+'_22']
    for col in ['ce','feature_median','feature_scale']+BASE:
        if not np.allclose(d[col+'_22'],d[col+'_70'],rtol=1e-9,atol=1e-8): raise ValueError(f'Inconsistent {col}')
    if not d.phase.isin(['pre','post']).all(): raise ValueError('Unexpected phase labels')
    keep=MARKET+['profile','phase','regime']
    result=d[keep].copy()
    ce=d.ce_22.to_numpy(); denom=np.maximum(np.abs(ce),1)
    for col in ['median_mid_22','gbt_paper3_22']+[f'{m}_{f}' for m in MODELS for f in [22,70]]:
        ae=np.abs(d[col].to_numpy()-ce)
        result['ape_'+col]=100*ae/denom; result['ae_'+col]=ae
    return result

def aggregate(d):
    """Summarise errors per market."""
    metrics=[c for c in d if c.startswith(('ae_','ape_'))]
    spec={c:(c,'median' if c.startswith('ape_') else 'mean') for c in metrics}
    return d.groupby(MARKET+['profile','regime'],as_index=False).agg(snapshots=('phase','size'),**spec)

def ci(diff,profiles,seed,nboot):
    """95% bootstrap interval of the median difference, resampling source profiles."""
    groups=[diff.loc[idx].to_numpy() for idx in profiles.groupby(profiles).groups.values()]
    if len(groups)<2: return (np.nan,np.nan)
    rng=np.random.default_rng(seed); n=len(groups)
    vals=[np.median(np.concatenate([groups[i] for i in ids])) for ids in rng.integers(n,size=(nboot,n))]
    return np.quantile(vals,[.025,.975])

def main():
    """Paired comparison of the two feature sets; writes tables and metadata."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--canonical',type=Path,default=SIM/'robust_data'/'learning_v1'/'test_predictions.csv.gz')
    p.add_argument('--rich',type=Path,default=SIM/'robust_data'/'learning_v2_rich'/'test_predictions.csv.gz')
    p.add_argument('--out',type=Path,default=SIM/'robust_data'/'feature_diagnostics')
    p.add_argument('--bootstrap',type=int,default=2000)
    a=p.parse_args()
    if a.bootstrap<1: p.error('Positive bootstrap count required')
    if a.out.exists() and any(a.out.iterdir()): p.error('Choose a fresh output directory')
    d=compare(pd.read_csv(a.canonical),pd.read_csv(a.rich)); a.out.mkdir(parents=True,exist_ok=True)
    score_rows=[]; contrast_rows=[]; coverage=[]; markets=[]
    for phase,sub in [('all',d),('pre',d[d.phase.eq('pre')]),('post',d[d.phase.eq('post')])]:
        if sub.empty: continue
        m=aggregate(sub); m['phase']=phase; markets.append(m)
        coverage.append(dict(phase=phase,snapshots=len(sub),markets=len(m),profiles=m.profile.nunique()))
        for regime,g in [('all',m)]+list(m.groupby('regime')):
            g=g.reset_index(drop=True)
            for model in ['median_mid_22','gbt_paper3_22']+[f'{v}_{f}' for v in MODELS for f in [22,70]]:
                e=g['ape_'+model]; diff=g.ape_median_mid_22-e
                lo,hi=ci(diff,g.profile,433,a.bootstrap)
                score_rows.append(dict(phase=phase,regime=regime,model=model,markets=len(g),profiles=g.profile.nunique(),snapshots=g.snapshots.sum(),median_market_mdape=e.median(),mean_market_mae=g['ae_'+model].mean(),paired_advantage_pp=diff.median(),win_fraction=(diff>0).mean(),bootstrap_lo=lo,bootstrap_hi=hi))
            for model in MODELS:
                diff=g['ape_'+model+'_22']-g['ape_'+model+'_70']; lo,hi=ci(diff,g.profile,433,a.bootstrap)
                contrast_rows.append(dict(phase=phase,regime=regime,model=model,markets=len(g),profiles=g.profile.nunique(),median_mdape_22=g['ape_'+model+'_22'].median(),median_mdape_70=g['ape_'+model+'_70'].median(),paired_feature_advantage_pp=diff.median(),win_fraction=(diff>0).mean(),bootstrap_lo=lo,bootstrap_hi=hi))
    pd.DataFrame(score_rows).to_csv(a.out/'phase_scores.csv',index=False)
    pd.DataFrame(contrast_rows).to_csv(a.out/'feature_contrasts.csv',index=False)
    pd.DataFrame(coverage).to_csv(a.out/'phase_coverage.csv',index=False)
    pd.concat(markets,ignore_index=True).to_csv(a.out/'phase_market_scores.csv.gz',index=False,compression='gzip')
    (a.out/'metadata.json').write_text(json.dumps(dict(canonical=str(a.canonical),rich=str(a.rich),bootstrap=a.bootstrap,scope='Exploratory paired comparison on same held-out profiles. Post-trade subset is conditional on trading; no causal pre/post comparison.'),indent=2))
    print(pd.DataFrame(contrast_rows).query('regime == "all"').to_string(index=False))
    print('Saved',a.out)

if __name__=='__main__': main()
