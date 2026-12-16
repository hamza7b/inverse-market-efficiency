#!/usr/bin/env python3
"""Frozen-model validation on unused source profiles and fresh simulation seeds."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from train_robust import CAN, RICH
from grid_provenance import verify_dependency
SIM=Path(__file__).resolve().parents[1]
PKG=SIM/'shading_experiments/common_value_interaction/common_value_shading_package'
sys.path.insert(0,str(PKG))
from run_common_shading import equilibrium, frow, Round, Config, offer_times, market_rows

# Same event loop as run_common_shading.market_rows, with one additional output.
def market_rows_with_last(bv,sv,events,noise,shade,common_weight,market_id,total_shade,feedback=True):
    """Simulate one market and return its snapshot rows, including the last trade."""
    nb=len(bv);v=np.r_[bv,sv];ce,width,q=equilibrium(bv,sv)
    market=Round(np.random.default_rng(33333+market_id),bv,sv,Config(),np.array([1.]),np.array([1.]))
    lb={};ls={};rows=[]
    for j,(t,i) in enumerate(events):
        t=int(t);i=int(i)
        if not feedback or market.active[i]:
            p=float(max(1,round(v[i]*(1-shade*noise[j] if i<nb else 1+(total_shade-shade)*noise[j]))))
            if feedback:market.post(t,i,i,'Buyer' if i<nb else 'Seller',p,float(v[i]))
            (lb if i<nb else ls)[i]=p
        if not(lb and ls):continue
        mid=(max(lb.values())+min(ls.values()))/2
        if feedback:
            buy=[o['price'] for o in market.book.values() if o['side']=='Buyer']
            sell=[o['price'] for o in market.book.values() if o['side']=='Seller']
            rest=(max(buy)+min(sell))/2 if buy and sell else np.nan
            nc=len(market.deals)
            x,r,med,sc=frow(lb,ls,market,t)
        else:
            rest=mid;nc=0
            class Dummy:
                """Stand-in for a market without feedback: no rows."""
                rows=[]
            x,r,med,sc=frow(lb,ls,Dummy(),t)
        rows.append({'market_id':market_id,'lambda_common':common_weight,'buyer_shade':shade,'seller_shade':total_shade-shade,
                     'delta_shade':2*shade-total_shade,'feedback':feedback,'event':j,'time':t,'phase':'post' if nc else 'pre',
                     'ce':ce,'ce_interval_width':width,'equilibrium_quantity':q,'n_trades':nc,'revealed_mid':mid,'resting_mid':rest,'last_trade':float(market.deals[-1][1]) if feedback and nc else np.nan,
                     '_x':x,'_r':r,'_m':med,'_s':sc})
    return rows


def digest(p):
 """SHA-256 of a file."""
 return hashlib.sha256(p.read_bytes()).hexdigest()
def fingerprint(b,s):
 """Order-independent identity of a value profile."""
 return (tuple(sorted(b.tolist())),tuple(sorted(s.tolist())))
def boot(diff, profiles, seed=951):
    """95% bootstrap interval of the median difference, resampling profiles."""
    a=pd.DataFrame({'d':diff,'p':profiles}).groupby('p').d.apply(lambda x:x.to_numpy()).tolist()
    if len(a)<2: return np.nan,np.nan
    rng=np.random.default_rng(seed)
    return np.quantile([np.median(np.concatenate([a[i] for i in ix])) for ix in rng.integers(len(a),size=(3000,len(a)))],[.025,.975])

def aggregate(d,models):
    """Errors by trading phase and scope."""
    rows=[]
    phases={'all':np.ones(len(d),bool),'pre':d.n_trades.eq(0),'post':d.n_trades.gt(0),'deals_1':d.n_trades.eq(1),'deals_2':d.n_trades.eq(2),'deals_3+':d.n_trades.ge(3)}
    for phase,mask in phases.items():
        for scope in ['core','last_trade_matched']:
            if scope=='last_trade_matched' and phase in ['all','pre']:continue
            v=d.loc[mask & d.equilibrium_quantity.gt(0)].copy()
            names=models if scope=='core' else models+['last_trade']
            v=v.dropna(subset=names)
            if v.empty:continue
            row=dict(phase=phase,scope=scope,snapshots=len(v))
            for n in names:
                ae=(v[n]-v.ce).abs(); row['mdape_'+n]=(100*ae/v.ce.abs().clip(lower=1)).median();row['mae_'+n]=ae.mean()
            rows.append(row)
    return rows

def main():
    """Score the frozen models on freshly simulated markets."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profiles',type=int,default=20); p.add_argument('--draws',type=int,default=2)
    p.add_argument('--first-seed',type=int,default=913433); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seed-only',action='store_true',help='Explicit fallback: reuse original held-out profile IDs with fresh random draws; not fresh-profile validation.')
    p.add_argument('--smoke',action='store_true');p.add_argument('--out',type=Path,default=SIM/'robust_data/frozen_validation')
    a=p.parse_args();out=a.out.resolve();
    if a.smoke and out==SIM/'robust_data/frozen_validation':p.error('Use separate --out for smoke test')
    if min(a.profiles,a.draws,a.threads)<1:p.error('positive counts required')
    if out.exists() and any(out.iterdir()):p.error('Output directory not empty; choose fresh --out')
    canroot=SIM/'robust_data/learning_v1'; richroot=SIM/'robust_data/learning_v2_rich'
    old=pd.read_csv(canroot/'profile_split.csv',dtype=str); other=pd.read_csv(richroot/'profile_split.csv',dtype=str)
    assert old.sort_values('profile').reset_index(drop=True).equals(other.sort_values('profile').reset_index(drop=True))
    assert old.profile.is_unique
    oldmeta=json.loads((canroot/'metadata.json').read_text()); richmeta=json.loads((richroot/'metadata.json').read_text())
    assert oldmeta['feature_columns']==CAN and richmeta['feature_columns']==RICH
    assert oldmeta['design']==richmeta['design']
    assert not oldmeta['smoke'] and not richmeta['smoke']
    old_seeds=set(range(oldmeta['design']['first_seed'],oldmeta['design']['first_seed']+oldmeta['design']['seeds']))
    source=PKG/'source_lab_data.csv'; hashes=oldmeta['design']['sha256']; source_key=next(k for k in hashes if k.replace('\\','/').endswith('/source_lab_data.csv'))
    if digest(source)!=hashes[source_key]:raise ValueError('Source valuation file differs from original grid; verify before validation')
    for key,expected in hashes.items():
        if not verify_dependency(SIM,key,expected):raise ValueError(f'Original grid dependency changed: {key}')
    lab=pd.read_csv(source); profiles={}
    for (tr,g),v in lab.groupby(['treatment','game']):
        b=v[v.side.eq('Buyer')].valuation.to_numpy(float);s=v[v.side.eq('Seller')].valuation.to_numpy(float)
        if len(b)>=2 and len(s)>=2:profiles[f'{tr}::{g}']=(b,s)
    missing=set(old.profile)-set(profiles)
    if missing:raise ValueError(f'Original profile IDs missing in source: {sorted(missing)[:3]}')
    used={fingerprint(*profiles[k]) for k in old.profile}
    train_fingerprints={fingerprint(*profiles[k]) for k in old.loc[old.split.eq('train'),'profile']}
    if a.smoke:
        # Smoke tests deliberately avoid the fresh evaluation profiles.
        eligible=list(old.loc[old.split.eq('test'),'profile'])
    elif a.seed_only:
        # Exclude exact train valuation duplicates even in the seed-only fallback.
        eligible=[k for k in old.loc[old.split.eq('test'),'profile'] if fingerprint(*profiles[k]) not in train_fingerprints]
    else:eligible=[k for k in sorted(profiles) if k not in set(old.profile) and fingerprint(*profiles[k]) not in used]
    unique={}
    for k in eligible:unique.setdefault(fingerprint(*profiles[k]),k)
    eligible=sorted(unique.values()); rng=np.random.default_rng(a.first_seed)
    if len(eligible)<2:raise ValueError(f'Only {len(eligible)} distinct eligible profiles. No independent profile test possible. Consider explicit --seed-only or report the limitation.')
    chosen=list(rng.permutation(eligible)[:min(a.profiles,len(eligible))]);
    if a.smoke:chosen=chosen[:2];a.draws=1
    if old_seeds.intersection(range(a.first_seed,a.first_seed+len(chosen)*a.draws)):raise ValueError('Seeds overlap original grid')
    specs={
      'paper_gbt':(PKG/'prior/previous/original_full_lab_baseline.cbm',CAN),
      'narrow_22':(canroot/'models/narrow_direct.cbm',CAN),
      'matched_22':(canroot/'models/diverse_matched_direct.cbm',CAN),
      'full_22':(canroot/'models/diverse_full_direct.cbm',CAN),
      'full_70':(richroot/'models/diverse_full_direct.cbm',RICH),
    }
    models={}
    for n,(path,cols) in specs.items():
        m=CatBoostRegressor();m.load_model(str(path));models[n]=m
        if len(m.feature_names_)!=len(cols):raise ValueError(f'Wrong feature count in {path}')
    out.mkdir(parents=True,exist_ok=True)
    plan={'scope':'smoke on previously examined profiles; not evaluation' if a.smoke else 'seed-only, previously examined profile IDs' if a.seed_only else 'fresh source profile IDs and exact valuation multisets, never used in original simulation grid','smoke':a.smoke,'eligible_unique_profiles':len(eligible),'selected_profiles':chosen,'draws':a.draws,'first_seed':a.first_seed,'models':{n:digest(path) for n,(path,_) in specs.items()},'totals':[.2] if a.smoke else [.04,.10,.20,.30,.40],'common':[0,.25,.50,.75,.95],'buyer_shares':[.125,.3125,.5,.6875,.875],'offers':36,'feedback':True,'metric':'median market MdAPE, absolute CEP denominator floored at 1; positive paired advantage favors challenger','primary':'full_70 versus median_mid across all eligible scenarios','secondary':'full_70 versus last_trade on identical post-trade snapshots; full_70 versus full_22; matched_22 versus narrow_22; pre/1/2/3+ trade subsets','no_fitting':True,'caveat':'Original lab baseline may have been trained on these source profiles. New-model validation is fresh within simulator, not a new real-market dataset.'}
    (out/'metadata.json').write_text(json.dumps(plan,indent=2));print('Eligible distinct profiles:',len(eligible),'selected:',len(chosen),flush=True)
    results=[]; coverage=[]; count=0; names=['median_mid','best_mid']+list(specs)
    totals=[.04,.10,.20,.30,.40] if not a.smoke else [.2]
    for profile in chosen:
      b0,s0=profiles[profile];n=len(b0)+len(s0); center,_,_=equilibrium(b0,s0)
      for j in range(a.draws):
        seed=a.first_seed+count;count+=1; r=np.random.default_rng(seed); u=r.normal(0,5,n);events=list(zip(offer_times(r,36),r.integers(n,size=36)));noise=r.uniform(.8,1.2,size=36)
        for total in totals:
          for lam in [0,.25,.5,.75,.95]:
            v=np.maximum(1,np.round(center+(1-lam)*(np.r_[b0,s0]-center)+lam*u));bv,sv=v[:len(b0)],v[len(b0):]
            for share in [.125,.3125,.5,.6875,.875]:
              raw=market_rows_with_last(bv,sv,events,noise,total*share,lam,seed,total,True)
              if not raw:continue
              d=pd.DataFrame(raw);X=np.stack(d.pop('_x'));R=np.stack(d.pop('_r'));c=d.pop('_m').to_numpy();s=d.pop('_s').to_numpy()
              if count==1 and total==totals[0] and lam==0 and share==.125:
                  orig=market_rows(bv,sv,events,noise,total*share,lam,seed,total,True)
                  assert len(orig)==len(raw)
                  for u0,u1 in zip(orig,raw):
                      for k in u0:np.testing.assert_equal(u0[k],u1[k])
              assert np.allclose(X,R[:,:22]) and (s>0).all() and np.isfinite(R).all()
              assert d.last_trade.notna().equals(d.n_trades.gt(0))
              d['median_mid']=c+s*(X[:,5]+X[:,16])/2;d['best_mid']=d.revealed_mid
              for name,(_,cols) in specs.items():
                  arr=X if cols==CAN else R
                  d[name]=c+s*models[name].predict(arr.astype(np.float32),thread_count=a.threads)
              key=dict(profile=profile,seed=seed,total_shading=total,lambda_common=lam,buyer_share=share)
              coverage.append(dict(**key,snapshots=len(d),eq_quantity=int(d.equilibrium_quantity.iloc[0]),max_trades=int(d.n_trades.max())))
              for row in aggregate(d,names):results.append(dict(**key,**row))
        print('Completed profile',profile,'draw',j+1,'seed',seed,flush=True)
    m=pd.DataFrame(results);m.to_csv(out/'market_scores.csv',index=False);pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
    scores=[];contrasts=[]
    for (phase,scope),g in m.groupby(['phase','scope']):
      ns=names+(['last_trade'] if scope=='last_trade_matched' else [])
      for n in ns:scores.append(dict(phase=phase,scope=scope,model=n,markets=len(g),profiles=g.profile.nunique(),snapshots=g.snapshots.sum(),median_market_mdape=g['mdape_'+n].median(),mean_market_mae=g['mae_'+n].mean()))
      pairs=[('median_mid','full_70'),('full_22','full_70'),('narrow_22','matched_22'),('paper_gbt','full_22')]
      if scope=='last_trade_matched':pairs.append(('last_trade','full_70'))
      for baseline,challenger in pairs:
        diff=g['mdape_'+baseline]-g['mdape_'+challenger];lo,hi=boot(diff,g.profile)
        contrasts.append(dict(phase=phase,scope=scope,baseline=baseline,challenger=challenger,markets=len(g),profiles=g.profile.nunique(),paired_advantage_pp=diff.median(),win_fraction=(diff>0).mean(),bootstrap_lo=lo,bootstrap_hi=hi))
    pd.DataFrame(scores).to_csv(out/'scores.csv',index=False);pd.DataFrame(contrasts).to_csv(out/'contrasts.csv',index=False)
    print(pd.DataFrame(contrasts).to_string(index=False))
if __name__=='__main__': main()
