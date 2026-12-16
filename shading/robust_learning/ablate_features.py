#!/usr/bin/env python3
"""Feature-block ablation on the existing simulation grid, full-diverse direct GBT."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
import train_robust as tr

WAIT = [c for c in tr.RICH if c.startswith(('waiting_', 'has_waiting_'))]
EXEC = [c for c in tr.RICH if c.startswith(('executed_', 'has_executed_'))]
FLAGS = [c for c in tr.RICH if c.startswith('has_')]
FEATURES = {'canonical': tr.CAN, 'flags_only': tr.CAN + FLAGS,
            'trade_count': tr.CAN + ['n_trades'], 'waiting': tr.CAN + WAIT,
            'executed': tr.CAN + EXEC, 'rich': tr.RICH}
KEY = tr.MARKET + ['event']

def reference_predictions(test, folder, name, cols, args):
    """Reuse existing predictions, checking exact matching and the experiment settings."""
    meta = json.loads((folder/'metadata.json').read_text())
    for field,expected in [('split_seed',args.split_seed),('heldout_total',args.hold_total),('heldout_common',args.hold_common),('feature_columns',cols)]:
        if meta[field]!=expected: raise ValueError(f'{folder}: inconsistent {field}')
    if meta['model_parameters']['iterations']!=args.iterations or meta['smoke']:
        raise ValueError(f'{folder}: incompatible training run')
    keys = KEY+['profile','phase','regime','ce','feature_median','feature_scale']
    old=pd.read_csv(folder/'test_predictions.csv.gz',usecols=keys+['diverse_full_direct'])
    if len(old)!=len(test): raise ValueError(f'{folder}: test size mismatch')
    merged=test[keys].merge(old,on=KEY,how='left',suffixes=('','_old'),validate='one_to_one',sort=False,indicator=True)
    if not merged['_merge'].eq('both').all(): raise ValueError(f'{folder}: missing prediction keys')
    for c in ['profile','phase','regime']:
        if not merged[c].eq(merged[c+'_old']).all(): raise ValueError(f'{folder}: inconsistent {c}')
    for c in ['ce','feature_median','feature_scale']:
        if not np.allclose(merged[c],merged[c+'_old']): raise ValueError(f'{folder}: inconsistent {c}')
    return merged.diverse_full_direct.to_numpy()

def interval(diff,profiles,seed,nboot):
    """95% bootstrap interval of the median difference, resampling source profiles."""
    groups=[diff.loc[idx].to_numpy() for idx in profiles.groupby(profiles).groups.values()]
    n=len(groups)
    if n<2: return np.nan,np.nan
    rng=np.random.default_rng(seed)
    vals=[np.median(np.concatenate([groups[i] for i in ids])) for ids in rng.integers(n,size=(nboot,n))]
    return np.quantile(vals,[.025,.975])

def main():
    """Retrain without one feature block at a time and compare errors on held-out profiles."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--grid',type=Path,default=tr.SIM/'robust_data'/'grid'); p.add_argument('--out',type=Path,default=tr.SIM/'robust_data'/'feature_ablation')
    p.add_argument('--canonical-run',type=Path,default=tr.SIM/'robust_data'/'learning_v1'); p.add_argument('--rich-run',type=Path,default=tr.SIM/'robust_data'/'learning_v2_rich')
    p.add_argument('--iterations',type=int,default=150); p.add_argument('--threads',type=int,default=4); p.add_argument('--split-seed',type=int,default=433)
    p.add_argument('--hold-total',type=float,default=.20); p.add_argument('--hold-common',type=float,default=.75)
    p.add_argument('--bootstrap',type=int,default=2000); p.add_argument('--smoke-file',type=Path); p.add_argument('--retrain-baselines',action='store_true')
    a=p.parse_args(); a.features='rich'
    if min(a.iterations,a.threads,a.bootstrap)<1: p.error('positive iterations, threads and bootstrap required')
    if a.out.exists() and any(a.out.iterdir()): p.error('Choose a fresh output directory')
    if a.smoke_file and a.out==tr.SIM/'robust_data'/'feature_ablation': p.error('Use a separate smoke output')
    # read_grid uses this explicit metadata list; trade count is observable at snapshot time.
    if 'n_trades' not in tr.META: tr.META.append('n_trades')
    d,_,n_raw,n_batches,design=tr.read_grid(a)
    if not np.isfinite(d.n_trades).all() or not d.n_trades.ge(0).all() or not d.n_trades.eq(d.n_trades.round()).all(): raise ValueError('Invalid trade counts')
    if not d.phase.eq(np.where(d.n_trades.eq(0),'pre','post')).all(): raise ValueError('Trade count/phase mismatch')
    trainsets,test,held=tr.split_data(d,a); train=trainsets['diverse_full']; del d,trainsets
    a.out.mkdir(parents=True,exist_ok=True); (a.out/'models').mkdir()
    params=dict(iterations=a.iterations,depth=5,learning_rate=.05,loss_function='MAE',random_seed=a.split_seed,thread_count=a.threads,verbose=False,allow_writing_files=False)
    w=train.feature_scale.to_numpy(); w=w/w.mean()
    for name,cols in FEATURES.items():
        if name in ('canonical','rich') and not (a.smoke_file or a.retrain_baselines):
            test[name]=reference_predictions(test,a.canonical_run if name=='canonical' else a.rich_run,name,cols,a)
            print('Reused',name,flush=True); continue
        print('Training',name,len(cols),'features;',len(train),'rows',flush=True)
        model=CatBoostRegressor(**params)
        model.fit(train[cols].to_numpy(np.float32),train.direct_y.to_numpy(),sample_weight=w)
        test[name]=test.feature_median+test.feature_scale*model.predict(test[cols].to_numpy(np.float32),thread_count=a.threads)
        model.save_model(str(a.out/'models'/f'{name}.cbm'))
    models=['median_mid','gbt_paper3']+list(FEATURES)
    test['trade_stage']=np.select([test.n_trades.eq(0),test.n_trades.eq(1),test.n_trades.eq(2)],['0','1','2'],default='3+')
    score=[]; contrasts=[]; coverage=[]
    subsets=[('all',test),('pre',test[test.n_trades.eq(0)]),('post',test[test.n_trades.gt(0)])]+[(f'deals_{k}',test[test.trade_stage.eq(k)]) for k in ['1','2','3+']]
    for phase,sub in subsets:
        if sub.empty: continue
        ce=sub.ce.to_numpy(); denom=np.maximum(np.abs(ce),1)
        errors={}
        for name in models:
            ae=np.abs(sub[name].to_numpy()-ce); errors['ape_'+name]=100*ae/denom; errors['ae_'+name]=ae
        ids=tr.MARKET+['profile','regime']; e=pd.concat([sub[ids].reset_index(drop=True),pd.DataFrame(errors)],axis=1)
        spec={k:(k,'median' if k.startswith('ape_') else 'mean') for k in errors}
        m=e.groupby(ids,as_index=False).agg(**spec)
        coverage.append(dict(phase=phase,snapshots=len(sub),markets=len(m),profiles=m.profile.nunique()))
        for regime,g in [('all',m)]+list(m.groupby('regime')):
            g=g.reset_index(drop=True)
            for name in models:
                diff=g.ape_median_mid-g['ape_'+name]; lo,hi=interval(diff,g.profile,a.split_seed,a.bootstrap)
                score.append(dict(phase=phase,regime=regime,model=name,markets=len(g),profiles=g.profile.nunique(),median_market_mdape=g['ape_'+name].median(),mean_market_mae=g['ae_'+name].mean(),paired_advantage_pp=diff.median(),win_fraction=(diff>0).mean(),bootstrap_lo=lo,bootstrap_hi=hi))
            for name in FEATURES:
                for baseline in ['canonical','rich']:
                    if name==baseline: continue
                    diff=g['ape_'+baseline]-g['ape_'+name]; lo,hi=interval(diff,g.profile,a.split_seed,a.bootstrap)
                    contrasts.append(dict(phase=phase,regime=regime,baseline=baseline,challenger=name,markets=len(g),profiles=g.profile.nunique(),paired_advantage_pp=diff.median(),win_fraction=(diff>0).mean(),bootstrap_lo=lo,bootstrap_hi=hi))
    s=pd.DataFrame(score); s.to_csv(a.out/'ablation_scores.csv',index=False); pd.DataFrame(contrasts).to_csv(a.out/'ablation_contrasts.csv',index=False); pd.DataFrame(coverage).to_csv(a.out/'ablation_coverage.csv',index=False)
    test[KEY+['profile','regime','phase','n_trades','ce']+models].to_csv(a.out/'test_predictions.csv.gz',index=False,compression='gzip')
    (a.out/'metadata.json').write_text(json.dumps(dict(smoke=bool(a.smoke_file),n_raw=n_raw,n_batches=n_batches,train_rows=len(train),train_profiles=train.profile.nunique(),test_rows=len(test),test_profiles=len(held),split_seed=a.split_seed,heldout_total=a.hold_total,heldout_common=a.hold_common,model_parameters=params,features=FEATURES,scope='Exploratory, reused test split; phase subsets conditional on trading. Not a causal comparison.'),indent=2))
    print(s.query('regime == "all"')[['phase','model','median_market_mdape','paired_advantage_pp']].to_string(index=False),flush=True)
    print('Saved',a.out,flush=True)

if __name__=='__main__': main()
