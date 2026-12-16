#!/usr/bin/env python3
"""Separate revealed, not-yet-executed and executed quote blocks, no Lin target leakage.

- Waiting: most recently submitted quote per participant-unit, if no known execution yet.
  No cancellation timestamps: thus only an execution-filtered proxy.
- Executed: most recent (by execution time) already executed quote per participant-unit.
- Cumulative: most recent submitted quote per participant-unit, regardless of execution.

Labels only used for Ikica training and external Lin evaluation.
"""
import time,json,sys
from pathlib import Path
import numpy as np,pandas as pd
import catboost as cb
from feather_readonly import read_feather
from run_visibility_curves import load_lab,load_lin,by_round,normalize,features,FEATURE_PARAMS,first_execution
B=Path(__file__).resolve().parent; O=B/'results';O.mkdir(exist_ok=True)
QS=np.linspace(0,1,11)
start=time.monotonic()

def blocks(frame,raw,groups=None,rawgroups=None):
    """Rebuild the revealed, waiting and executed quantile blocks for every snapshot."""
    groups, rawgroups=(by_round(frame,raw,'') if groups is None else (groups,rawgroups))
    n=len(frame);revealed=np.zeros((n,22),np.float64);waiting=np.zeros_like(revealed);executed=np.zeros_like(revealed)
    flags=np.zeros((n,4),np.float64)
    mid=np.full(n,np.nan);waiting_mid=np.full(n,np.nan)
    tick=0;invalid_matches=0
    for key,ixs in groups.items():
        g=rawgroups[key]
        # Time-sorted submission and execution streams. match_time is read only
        # when <= snapshot time, avoiding lookahead into future executions.
        times=g.t_sec.to_numpy(float);match=g.matched_sec.to_numpy(float)
        p=g.bid.to_numpy(float);buys=g.buy.to_numpy(bool)
        qkeys=g.quote_key.astype(str).to_numpy()
        sub_idx=np.argsort(times,kind='stable')
        valid=np.flatnonzero(np.isfinite(match)&(match>=times));invalid_matches+=int(np.sum(np.isfinite(match)&(match<times)))
        match_idx=valid[np.argsort(match[valid],kind='stable')]
        # Dictionary entries: key -> (submission row index, price, match time)
        latest_buy,latest_sell={},{}
        done_buy,done_sell={},{},
        si=mi=0
        for i in ixs:
            t=int(frame.time.iat[i])
            while si<len(sub_idx) and times[sub_idx[si]]<=t:
                j=int(sub_idx[si]);(latest_buy if buys[j] else latest_sell)[qkeys[j]]=(j,p[j],match[j]);si+=1
            while mi<len(match_idx) and match[match_idx[mi]]<=t:
                j=int(match_idx[mi]);(done_buy if buys[j] else done_sell)[qkeys[j]]=(match[j],p[j]);mi+=1
            latestb=list(latest_buy.values());latests=list(latest_sell.values())
            bb=[r[1] for r in latestb];ss=[r[1] for r in latests]
            # For the waiting proxy, no other cancellations/replacements known.
            wb=[r[1] for r in latestb if not (np.isfinite(r[2]) and r[2]<=t)]
            ws=[r[1] for r in latests if not (np.isfinite(r[2]) and r[2]<=t)]
            eb=[r[1] for r in done_buy.values()];es=[r[1] for r in done_sell.values()]
            for out,a,b in ((revealed,bb,ss),(waiting,wb,ws),(executed,eb,es)):
                if a:out[i,:11]=np.quantile(a,QS)
                if b:out[i,11:]=np.quantile(b,QS)
            flags[i,:]=[bool(wb),bool(ws),bool(eb),bool(es)]
            if bb and ss:mid[i]=(max(bb)+min(ss))/2.
            if wb and ws:waiting_mid[i]=(max(wb)+min(ws))/2.
        tick+=1
        if tick%250==0:print('reconstructed',tick,'/',len(groups),'rounds',f'{time.monotonic()-start:.1f}s',flush=True)
    return dict(revealed=revealed,waiting=waiting,executed=executed,flags=flags,
                midpoint=mid,waiting_midpoint=waiting_mid,invalid_matches=invalid_matches)

def get_features(block):
    """Normalise the blocks and assemble the named feature sets."""
    xb,mu,scale=normalize(block['revealed'])
    # Missing blocks are encoded with a neutral 0 vector in normalized space,
    # plus explicit observed-side presence flags. This differs intentionally
    # from canonical absent-side zero *price* prior to normalization.
    out=[]
    for k,flag_a,flag_b in [('waiting',0,1),('executed',2,3)]:
        z=(block[k]-mu[:,None])/scale[:,None]
        z[:,0:11]*=block['flags'][:,flag_a,None]
        z[:,11:22]*=block['flags'][:,flag_b,None]
        out.append(z)
    w,e=out
    return {'canonical':xb,
            'waiting_only':np.concatenate([w,block['flags'][:,:2]],axis=1),
            'separate_blocks':np.concatenate([w,e,block['flags']],axis=1),
            'combined_plus_blocks':np.concatenate([xb,w,e,block['flags']],axis=1)},mu,scale

PARAMS={'original3':FEATURE_PARAMS.copy(),
        'flexible100':dict(iterations=100,depth=4,learning_rate=.04,
             loss_function='Quantile:alpha=0.5',grow_policy='SymmetricTree',l2_leaf_reg=3,
             task_type='CPU',verbose=False,thread_count=2,random_seed=90210)}

def train_predict(xtr,yt,xte,mu_tr,s_tr,mu_te,s_te,param):
    """Fit CatBoost on the normalised target and return price predictions."""
    m=cb.CatBoostRegressor(**param)
    m.fit(xtr,(yt-mu_tr)/s_tr,verbose=False)
    return m.predict(xte)*s_te+mu_te

def score(x,y):
    """Median absolute percentage error."""
    return float(np.median(np.abs(x-y)/np.maximum(1,np.abs(y))*100))

def main():
    """Compare feature sets on Ikica and Lin data."""
    results=[]; checks=[]
    lin_bundle={}
    for data_name in ['Ikica','Lin']:
        df,raw=load_lab() if data_name=='Ikica' else load_lin(450)
        gd,rg=by_round(df,raw,'');print(data_name,'rows',len(df),'groups',len(gd),'raw',len(raw),flush=True)
        bl=blocks(df,raw,gd,rg)
        xcanon=df[features].to_numpy(float)
        err=float(np.max(np.abs(bl['revealed']-xcanon)))
        print('Canonical max difference',err,'invalid matches',bl['invalid_matches'],flush=True)
        if err>1e-6:raise ValueError(f'{data_name}: feature mismatch {err}')
        x,m,s=get_features(bl)
        stage=first_execution(df,raw,data_name)
        y=df.ce_round.to_numpy(float)
        meta=df[['treatment','game','round','time']].copy()
        meta['true_cep']=y;meta['phase']=np.where(stage,'pre','post');meta['both_revealed']=(bl['flags'][:,0]>0) | (bl['flags'][:,2]>0)
        meta['both_revealed'] &=(bl['flags'][:,1]>0) | (bl['flags'][:,3]>0)
        meta['both_waiting']=(bl['flags'][:,0]==1)&(bl['flags'][:,1]==1)
        meta['both_executed']=(bl['flags'][:,2]==1)&(bl['flags'][:,3]==1)
        meta['midpoint']=bl['midpoint'];meta['waiting_midpoint']=bl['waiting_midpoint']
        meta['market_id']=df.treatment.astype(str)+'::'+df.game.astype(str) if data_name=='Ikica' else df.treatment.astype(str)
        checks.append({'dataset':data_name,'rows':len(df),'rounds':len(gd),'max_canonical_feature_abs_diff':err,
                       'invalid_execution_before_submission':bl['invalid_matches'],
                       'stage_pre':int(stage.sum()),'fraction_both_waiting':float(meta.both_waiting.mean()),
                       'fraction_both_executed':float(meta.both_executed.mean())})
        # On Lin: models fit on full Ikica only. No Lin labels used until scoring.
        if data_name=='Ikica':
            source=dict(x=x,mu=m,scale=s,y=y,meta=meta,bl=bl)
            fullmodels={}
            for pname,params in PARAMS.items():
                for name,X in x.items():
                    model=cb.CatBoostRegressor(**params)
                    model.fit(X,(y-m)/s,verbose=False)
                    fullmodels[(pname,name)]=model
            # treatment-exclusive cross evaluation on source lab
            for tnum,treatment in enumerate(np.unique(df.treatment.to_numpy())):
                test=np.flatnonzero(df.treatment.to_numpy()==treatment)
                train=np.flatnonzero(df.treatment.to_numpy()!=treatment)
                for pname,params in PARAMS.items():
                    for name,X in x.items():
                        pred=train_predict(X[train],y[train],X[test],m[train],s[train],m[test],s[test],params)
                        d=meta.iloc[test].copy();d['model']=name;d['capacity']=pname;d['pred']=pred;d['dataset']='Ikica'
                        results.append(d)
                print('Ikica LOTO',tnum+1,'/',len(np.unique(df.treatment)),'treatment',treatment,'elapsed',round(time.monotonic()-start,1),flush=True)
        else:
            for (pname,name),model in fullmodels.items():
                pred=model.predict(x[name])*s+m
                d=meta.copy();d['model']=name;d['capacity']=pname;d['pred']=pred;d['dataset']='Lin'
                results.append(d)
        print(data_name,'prediction bundles',len(results),'elapsed',round(time.monotonic()-start,1),flush=True)
    preds=pd.concat(results,ignore_index=True)
    # benchmark needs same-row conditional comparisons, not midpoint available substituted for zeros.
    preds['ape_pct']=100*np.abs(preds.pred-preds.true_cep)/np.maximum(1,np.abs(preds.true_cep))
    preds.to_csv(O/'heldout_predictions.csv.gz',index=False,compression='gzip')
    summary=[]
    for (ds,capacity,model,phase),g in preds.groupby(['dataset','capacity','model','phase'],sort=False):
        x=g.dropna(subset=['ape_pct'])
        md=x.groupby('market_id').ape_pct.median()
        summary.append(dict(dataset=ds,capacity=capacity,model=model,phase=phase,subset='all',rows=len(x),markets=x.market_id.nunique(),
           pooled_mdape_pct=x.ape_pct.median(),mean_market_mdape_pct=md.mean(),median_market_mdape_pct=md.median(),
           midpoint_availability=float(np.isfinite(x.midpoint).mean()),waiting_midpoint_availability=float(np.isfinite(x.waiting_midpoint).mean())))
        for subset,col in [('same_revealed_midpoint','midpoint'),('same_execution_filtered_midpoint','waiting_midpoint')]:
            x=g[np.isfinite(g[col])].copy()
            if x.empty:continue
            md=x.groupby('market_id').ape_pct.median()
            summary.append(dict(dataset=ds,capacity=capacity,model=model,phase=phase,subset=subset,rows=len(x),markets=x.market_id.nunique(),
               pooled_mdape_pct=x.ape_pct.median(),mean_market_mdape_pct=md.mean(),median_market_mdape_pct=md.median(),
               midpoint_availability=float(np.isfinite(x.midpoint).mean()),waiting_midpoint_availability=float(np.isfinite(x.waiting_midpoint).mean())))
    summ=pd.DataFrame(summary)
    summ.to_csv(O/'model_summary.csv',index=False)
    # One identical method for midpoint itself, write baseline rows once per dataset/phase/subset.
    mids=[]
    for (ds,phase),grp in preds[(preds.model=='canonical') & (preds.capacity=='original3')].groupby(['dataset','phase']):
        for col,name in [('midpoint','revealed_midpoint'),('waiting_midpoint','execution_filtered_midpoint')]:
            take=grp[np.isfinite(grp[col])]
            e=np.abs(take[col]-take.true_cep)*100/np.maximum(1,abs(take.true_cep))
            by=e.groupby(take.market_id).median()
            mids.append(dict(dataset=ds,phase=phase,model=name,rows=len(take),markets=take.market_id.nunique(),
               pooled_mdape_pct=e.median(),mean_market_mdape_pct=by.mean(),median_market_mdape_pct=by.median()))
    pd.DataFrame(mids).to_csv(O/'midpoint_summary.csv',index=False)
    # Matched comparison full row metrics including midpoint for model comparison.
    matches=[]
    for (ds,pname,mdl,phase),g in preds.groupby(['dataset','capacity','model','phase']):
        x=g[np.isfinite(g.midpoint)]
        e=100*np.abs(x.midpoint-x.true_cep)/np.maximum(1,abs(x.true_cep))
        matches.append(dict(dataset=ds,capacity=pname,model=mdl,phase=phase,n=len(x),
              model_mdape_pct=x.ape_pct.median(),midpoint_mdape_pct=e.median(),
              model_wins_snapshot_pct=float((x.ape_pct<e).mean()*100)))
    pd.DataFrame(matches).to_csv(O/'matched_vs_midpoint.csv',index=False)
    (O/'checks.json').write_text(json.dumps({'checks':checks,'training':'Ikica only; LOTO by experimental treatment; Lin not used for fit or parameter selection',
      'models':list(x.keys()),'hyperparameters':PARAMS,'block_construction':'waiting=last submitted per unit excluding known executions at t; executed=latest executed by unit; cancellation times unavailable',
      'normalization':'canonical row median and IQR 35..65, same scale for all blocks; empty blocks standardized to 0 plus 4 presence bits',
      'lin_sample':'450 randomly sampled markets seed 4024 to align earlier visibility experiment',
      'elapsed_seconds':time.monotonic()-start},indent=2))
    print('\nEND metrics\n',summ.to_string(index=False,max_rows=60,float_format=lambda v:f'{v:.3f}'),flush=True)
    print('Elapsed',time.monotonic()-start,flush=True)
if __name__=='__main__':main()
