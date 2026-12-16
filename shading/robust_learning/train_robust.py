#!/usr/bin/env python3
"""Profile-disjoint direct/residual CatBoost experiment on the controlled simulator grid."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

SIM = Path(__file__).resolve().parents[1]
CAN = [f'canonical_{side}_q{i:02d}' for side in ('buy', 'sell') for i in range(11)]
RICH = CAN + [f'{block}_{side}_q{i:02d}' for block in ('waiting','executed') for side in ('buy','sell') for i in range(11)] + [f'has_{block}_{side}' for block in ('waiting','executed') for side in ('buy','sell')]
META = ['source_treatment','source_game','base_market_id','simulation_seed','total_shading','lambda_common','delta_shade','feedback','event','phase','ce','equilibrium_quantity','feature_median','feature_scale','revealed_mid','target_residual','gbt_paper3','gbt_canonical100','gbt_combined100']
MARKET = ['simulation_seed','base_market_id','total_shading','lambda_common','asymmetry','feedback']
BASELINES = ['median_mid','revealed_mid','gbt_paper3','gbt_canonical100','gbt_combined100']

def read_grid(args):
    """Load the simulated feature batches and build the two targets."""
    cols = CAN if args.features == 'canonical' else RICH
    if args.smoke_file:
        paths=[args.smoke_file]; design=None
    else:
        design=json.loads((args.grid/'design.json').read_text())
        paths=[args.grid/'batches'/f'seed_{seed}'/f'total_{total:.6f}'/'features.csv.gz' for seed in range(design['first_seed'],design['first_seed']+design['seeds']) for total in design['totals']]
        missing=[str(p) for p in paths if not p.is_file()]
        if missing: raise FileNotFoundError(f'{len(missing)} missing batches; first: {missing[0]}')
    frames=[]; n_raw=0
    for p in paths:
        d=pd.read_csv(p,usecols=META+cols)
        n_raw+=len(d)
        if not args.smoke_file:
            expected_seed=int(p.parent.parent.name.split('_')[1]); expected_total=float(p.parent.name.split('_')[1])
            if not d.simulation_seed.eq(expected_seed).all() or not np.isclose(d.total_shading,expected_total).all(): raise ValueError(f'Wrong seed or total in {p}')
        if not d.feedback.isin([True,False]).all(): raise ValueError(f'Invalid feedback column in {p}')
        frames.append(d.loc[d.feedback.eq(True)&d.equilibrium_quantity.gt(0)].copy())
    d=pd.concat(frames,ignore_index=True); del frames
    if d.empty: raise ValueError('No eligible snapshots')
    d['asymmetry']=(d.delta_shade/d.total_shading).round(6)
    if d.duplicated(MARKET+['event']).any(): raise ValueError('Duplicate scenario-event identifiers')
    if d[['source_treatment','source_game','base_market_id']].isna().any().any(): raise ValueError('Missing grouping identifiers')
    if (d.groupby('base_market_id')[['source_treatment','source_game']].nunique()>1).any().any(): raise ValueError('Base draw has inconsistent source profile')
    d['profile']=d.source_treatment.astype(str)+'::'+d.source_game.astype(str)
    numeric=cols+['ce','feature_median','feature_scale','revealed_mid','target_residual']+BASELINES[2:]
    if not np.isfinite(d[numeric].to_numpy()).all() or not d.feature_scale.gt(0).all(): raise ValueError('Nonfinite input/target or nonpositive scale')
    d['median_mid']=d.feature_median+d.feature_scale*(d.canonical_buy_q05+d.canonical_sell_q05)/2
    best=d.feature_median+d.feature_scale*(d.canonical_buy_q10+d.canonical_sell_q00)/2
    if not np.allclose(best,d.revealed_mid,rtol=1e-9,atol=1e-8) or not np.allclose(d.target_residual,d.ce-d.revealed_mid): raise ValueError('Unexpected midpoint/target schema')
    d['direct_y']=(d.ce-d.feature_median)/d.feature_scale
    d['residual_y']=(d.ce-d.median_mid)/d.feature_scale
    return d, cols, n_raw, len(paths), design

def split_data(d,args):
    """Split by source profile and build the narrow, matched and diverse training sets."""
    groups=np.sort(d.profile.unique()); rng=np.random.default_rng(args.split_seed)
    if len(groups)<4: raise ValueError('Need at least four source profiles')
    n_test=max(2,int(np.ceil(len(groups)*.25))); held=set(rng.permutation(groups)[:n_test]); train=d[~d.profile.isin(held)].copy(); test=d[d.profile.isin(held)].copy()
    assert set(train.profile).isdisjoint(test.profile) and set(train.base_market_id).isdisjoint(test.base_market_id)
    # Fixed, exploratory held-out regimes: total shading 20% and common reference 75%.
    total=np.isclose(train.total_shading,args.hold_total); common=np.isclose(train.lambda_common,args.hold_common)
    broad=train.loc[~(total|common)].copy()
    narrow=broad.loc[np.isclose(broad.total_shading,.40)&np.isclose(broad.lambda_common,0)&broad.asymmetry.isin([.375,.75])].copy()
    if narrow.empty or broad.empty: raise ValueError('Missing narrow or diverse training regimes')
    if set(narrow.profile)!=set(broad.profile): raise ValueError('Narrow/diverse training profiles differ')
    # Match the row count for each underlying base draw, not merely the global count.
    sample=[]
    for draw,g in broad.groupby('base_market_id',sort=True):
        n=int((narrow.base_market_id==draw).sum())
        if n: sample.append(rng.choice(g.index.to_numpy(),n,replace=False))
    matched=broad.loc[np.concatenate(sample)].copy()
    assert len(matched)==len(narrow)
    t=np.isclose(test.total_shading,args.hold_total); c=np.isclose(test.lambda_common,args.hold_common)
    test['regime']=np.select([t&c,t,c],['unseen_both','unseen_total','unseen_common'],default='seen_diverse_regime')
    test['narrow_regime']=np.isclose(test.total_shading,.40)&np.isclose(test.lambda_common,0)&test.asymmetry.isin([.375,.75])
    return {'narrow':narrow,'diverse_matched':matched,'diverse_full':broad}, test, held

def fit_models(trainsets,test,cols,args):
    """Fit direct and residual models on each training set and predict the test rows."""
    names=[]; meta=[]; modeldir=args.out/'models'; modeldir.mkdir(exist_ok=True)
    params=dict(iterations=args.iterations,depth=5,learning_rate=.05,loss_function='MAE',random_seed=args.split_seed,thread_count=args.threads,verbose=False,allow_writing_files=False)
    xt=test[cols].to_numpy(dtype=np.float32)
    for regime,tr in trainsets.items():
        x=tr[cols].to_numpy(dtype=np.float32)
        # MAE in normalized space weighted by scale equals price-unit MAE up to a constant.
        w=tr.feature_scale.to_numpy(); w=w/w.mean()
        meta.append(dict(training=regime,rows=len(tr),profiles=tr.profile.nunique(),base_draws=tr.base_market_id.nunique(),scenarios=tr.groupby(MARKET).ngroups,regimes=tr.groupby(['total_shading','lambda_common','asymmetry']).ngroups))
        for kind in ['direct','residual']:
            name=f'{regime}_{kind}'; print('Training',name,len(tr),flush=True)
            model=CatBoostRegressor(**params); model.fit(x,tr[kind+'_y'].to_numpy(),sample_weight=w)
            offset=test.feature_median if kind=='direct' else test.median_mid
            test[name]=offset+test.feature_scale*model.predict(xt,thread_count=args.threads)
            model.save_model(str(modeldir/(name+'.cbm'))); names.append(name)
    return names,meta,params

def market_scores(test,names):
    """Errors of every model per market."""
    ids=MARKET+['profile','regime','narrow_regime']; ce=test.ce.to_numpy(); denom=np.maximum(np.abs(ce),1)
    errors={}
    for name in names:
        e=np.abs(test[name].to_numpy()-ce); errors['ape_'+name]=100*e/denom; errors['ae_'+name]=e
    e=pd.concat([test[ids].reset_index(drop=True),pd.DataFrame(errors)],axis=1)
    agg={**{'mdape_'+name:('ape_'+name,'median') for name in names},**{'mae_'+name:('ae_'+name,'mean') for name in names}}
    return e.groupby(ids,as_index=False).agg(**agg)

def summarize(m,names,seed):
    """Median errors and advantage over the median midpoint, with bootstrap intervals."""
    rows=[]; rng=np.random.default_rng(seed+17)
    subsets=[('all',m),('narrow_regime',m[m.narrow_regime])]+list(m.groupby('regime'))
    for label,g in subsets:
        if g.empty: continue
        for name in names:
            a=g['mdape_median_mid']-g['mdape_'+name]
            # Resample held-out source profiles; preserve all scenarios in each draw.
            by=[a.loc[idx].to_numpy() for idx in g.groupby('profile').groups.values()]; n=len(by)
            if n>1:
                boot=[np.median(np.concatenate([by[i] for i in ids])) for ids in rng.integers(n,size=(1000,n))]; lo,hi=np.quantile(boot,[.025,.975])
            else: lo=hi=np.nan
            rows.append(dict(test_subset=label,model=name,markets=len(g),profiles=n,median_market_mdape=g['mdape_'+name].median(),mean_market_mae=g['mae_'+name].mean(),paired_advantage_pp=a.median(),win_fraction=(a>0).mean(),profile_bootstrap_lo=lo,profile_bootstrap_hi=hi))
    return pd.DataFrame(rows)

def factorial_contrasts(m,seed):
    """Paired comparisons between training sets and target types."""
    rows=[]; rng=np.random.default_rng(seed+91)
    pairs=[(f'{s}_direct',f'{s}_residual','residual_vs_direct_'+s) for s in ['narrow','diverse_matched','diverse_full']]+[(f'narrow_{k}',f'diverse_matched_{k}','diversity_size_matched_'+k) for k in ['direct','residual']]+[(f'diverse_matched_{k}',f'diverse_full_{k}','more_data_'+k) for k in ['direct','residual']]
    subsets=[('all',m),('narrow_regime',m[m.narrow_regime])]+list(m.groupby('regime'))
    for label,g in subsets:
        if g.empty: continue
        for a,b,contrast in pairs:
            diff=g['mdape_'+a]-g['mdape_'+b]; by=[diff.loc[idx].to_numpy() for idx in g.groupby('profile').groups.values()]; n=len(by)
            if n>1:
                boot=[np.median(np.concatenate([by[i] for i in ids])) for ids in rng.integers(n,size=(1000,n))]; lo,hi=np.quantile(boot,[.025,.975])
            else: lo=hi=np.nan
            rows.append(dict(test_subset=label,contrast=contrast,baseline=a,challenger=b,markets=len(g),profiles=n,paired_advantage_pp=diff.median(),win_fraction=(diff>0).mean(),profile_bootstrap_lo=lo,profile_bootstrap_hi=hi))
    return pd.DataFrame(rows)

def main():
    """Train and evaluate the heterogeneous-simulation models."""
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--grid',type=Path,default=SIM/'robust_data'/'grid'); p.add_argument('--out',type=Path,default=SIM/'robust_data'/'learning_v1'); p.add_argument('--features',choices=['canonical','rich'],default='canonical'); p.add_argument('--iterations',type=int,default=150); p.add_argument('--threads',type=int,default=4); p.add_argument('--split-seed',type=int,default=433); p.add_argument('--hold-total',type=float,default=.20); p.add_argument('--hold-common',type=float,default=.75); p.add_argument('--smoke-file',type=Path); a=p.parse_args()
    if a.smoke_file and a.out==SIM/'robust_data'/'learning_v1': p.error('Smoke test requires a separate --out directory')
    if a.iterations<1 or a.threads<1: p.error('Positive iterations and threads required')
    if a.out.exists() and any(a.out.iterdir()): p.error('Output directory is not empty; choose a fresh --out')
    a.out.mkdir(parents=True,exist_ok=True)
    d,cols,n_raw,n_batches,design=read_grid(a); print('Loaded',n_raw,'rows;',len(d),'eligible;',d.profile.nunique(),'source profiles',flush=True)
    trainsets,test,held=split_data(d,a); del d
    names,trainmeta,params=fit_models(trainsets,test,cols,a); names=BASELINES+names
    m=market_scores(test,names); s=summarize(m,names,a.split_seed); contrasts=factorial_contrasts(m,a.split_seed)
    s.to_csv(a.out/'scores.csv',index=False); contrasts.to_csv(a.out/'contrasts.csv',index=False); m.to_csv(a.out/'market_scores.csv',index=False)
    grid=m.groupby(['total_shading','lambda_common','asymmetry'],as_index=False).agg(**{f'mdape_{n}':(f'mdape_{n}','median') for n in names},n_markets=('profile','size'))
    grid.to_csv(a.out/'grid_scores.csv',index=False)
    test[MARKET+['profile','event','phase','regime','ce','feature_median','feature_scale']+names].to_csv(a.out/'test_predictions.csv.gz',index=False,compression='gzip')
    pd.DataFrame(trainmeta).to_csv(a.out/'training_sets.csv',index=False)
    profiles=sorted(set(trainsets['diverse_full'].profile)|held); pd.DataFrame({'profile':profiles,'split':['test' if g in held else 'train' for g in profiles]}).to_csv(a.out/'profile_split.csv',index=False)
    meta=dict(smoke=bool(a.smoke_file),n_raw=n_raw,n_batches=n_batches,test_snapshots=len(test),test_markets=len(m),test_profiles=len(held),test_regimes=test.regime.value_counts().to_dict(),feature_columns=cols,split_seed=a.split_seed,heldout_total=a.hold_total,heldout_common=a.hold_common,model_parameters=params,training_sets=trainmeta,design=design,scope='simulator only; feedback enabled; positive equilibrium quantity; profile disjoint; fixed hyperparameters; exploratory')
    (a.out/'metadata.json').write_text(json.dumps(meta,indent=2)); print(s.loc[s.test_subset.eq('all'),['model','median_market_mdape','paired_advantage_pp']].to_string(index=False),flush=True); print('Saved',a.out,flush=True)
if __name__=='__main__': main()
