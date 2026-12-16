#!/usr/bin/env python3
"""Visibility curves on Ikica / Lin, using original data and original-lab training only.

Bids are deleted at *event* or *trader* level, never feature-vector cell level.
Lin uses trader + unit quote identity, but trader masks remove all units.
All midpoint candidates on the exact same masked observations.
No Lin labels used for fitting. No test-treatment labels used for Ikica fitting.
"""
from __future__ import annotations
import os,sys,time,json
from pathlib import Path
import pandas as pd,numpy as np,catboost as cb
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
from feather_readonly import read_feather
sys.path.insert(0,str(BASE.parents[2]))
from sim_paths import PAPER_REPO
REPO=PAPER_REPO
OUT=BASE/'results';OUT.mkdir(exist_ok=True)
START=time.monotonic()
QS=np.linspace(0,1,11)
SEED=20261206
RATES=(0.,.10,.25,.50,.75)
SEEDS=(41,83)
FEATURE_PARAMS=dict(iterations=3,depth=3,learning_rate=.01,max_leaves=10,boost_from_average=True,
                   loss_function='Quantile',grow_policy='Lossguide',task_type='CPU',verbose=False)
features=[f'running_{s}_bid_quant_{n:02d}' for s in ['buyer','seller'] for n in range(11)]

def normalize(a):
    """Centre each row by its median and scale by the 35 to 65 percent spread."""
    m=np.median(a,axis=1)
    q=np.quantile(a,[.35,.65],axis=1)
    s=q[1]-q[0];s[s==0]=1.
    return (a-m[:,None])/s[:,None],m,s

def fit(data,target):
    """Fit CatBoost on normalised features and target."""
    xx,mm,ss=normalize(data)
    mdl=cb.CatBoostRegressor(**FEATURE_PARAMS)
    mdl.fit(xx,(target-mm)/ss,verbose=False)
    return mdl

def predict(model,data):
    """Predict and undo the normalisation."""
    xx,mm,ss=normalize(data)
    return model.predict(xx)*ss+mm

def load_lab():
    """Ikica snapshots and raw orders."""
    df=read_feather(REPO/'data/preprocessed/time_aggregate_dataset.ft')
    df=df.loc[~df.treatment.isin(['FullSShift','FullFromBtoS','FullFromStoB']) &
          df['round'].le(5)&df.time.le(120)].reset_index(drop=True)
    raw=pd.read_csv(REPO/'data/Data.csv').drop_duplicates()
    maxi=df.groupby(['treatment','game','round'],as_index=False).time.max().rename(columns={'time':'max_t'})
    raw=raw.merge(maxi,on=['treatment','game','round'],validate='many_to_one')
    raw=raw[raw.time.le(raw.max_t)].copy()
    raw['quote_key']=raw['id'].astype(str)
    raw['buy']=raw.side.eq('Buyer')
    raw['t_sec']=raw.time.astype(int)
    raw['matched_sec']=raw.match_time
    return df,raw

def load_lin(sample_size=450):
    """A fixed random sample of Lin markets, snapshots and raw orders."""
    df=read_feather(REPO/'data/results/lin_eval/lin_features.ft')
    mids=np.sort(df.treatment.unique())
    rng=np.random.default_rng(4024)
    ids=np.sort(rng.choice(mids,size=min(sample_size,len(mids)),replace=False))
    df=df[df.treatment.isin(ids)].reset_index(drop=True)
    raw=pd.read_csv(REPO/'new_data/Experimental-double-auctions-main/Data/Lin_orderBook_processed.csv')
    raw=raw.loc[raw.treatment.isin(ids)&raw.bid.notna()].copy()
    raw['game']=raw.treatment
    raw['quote_key']=(raw.id.astype(int).astype(str)+'_'+raw.unit.astype(int).astype(str))
    raw['buy']=raw.side.str.lower().eq('buyer')
    raw['t_sec']=(raw.time//1000).astype(int)
    raw['matched_sec']=np.floor(raw.match_time/1000)
    raw=raw[raw.t_sec.le(120)].copy()
    return df,raw

def by_round(df,raw,which):
    # feature snapshot indices per market/round. In both data sets "game" matches group.
    """Snapshot indices and time-sorted orders per round."""
    groups=df.groupby(['treatment','game','round'],sort=False).indices
    raw_groups={k:d.sort_values('t_sec',kind='mergesort') for k,d in raw.groupby(['treatment','game','round'],sort=False)}
    return groups,raw_groups

def make_features(df,raw,mode,rate,seed,groups=None,r_groups=None):
    """Quantile features with a given share of orders or traders hidden."""
    if groups is None: groups,r_groups=by_round(df,raw,'')
    x=np.zeros((len(df),22),dtype=float)
    mid=np.full(len(df),np.nan)
    unexecuted_mid=np.full(len(df),np.nan)
    vis_traders=np.zeros(len(df),dtype=np.int16)
    submitted_traders=np.zeros(len(df),dtype=np.int16)
    round_share=np.zeros(len(df),dtype=float)
    sides=np.zeros(len(df),dtype=np.int8)
    # Is the round-visible denominator from the entire raw round; used only as retrospective diagnostic.
    # Stable group-specific RNG prevents other sampled groups from changing that group's mask.
    for key,idxs in groups.items():
        gd=r_groups[key]
        ids=gd.id.to_numpy(int);qkeys=gd.quote_key.to_numpy(); times=gd.t_sec.to_numpy(int)
        price=gd.bid.to_numpy(float);bs=gd.buy.to_numpy(bool);mm=gd.matched_sec.to_numpy(float)
        all_traders=np.unique(ids); n_total=len(all_traders)
        # Deterministic rate via Bernoulli per trader, or Bernoulli per event (not per feature).
        import hashlib
        h=int.from_bytes(hashlib.blake2b(str(key).encode(),digest_size=4).digest(),'little')
        rng=np.random.default_rng(np.random.SeedSequence([seed,h]))
        if rate==0:visible=np.ones(len(gd),bool)
        elif mode=='trader':
            absent=all_traders[rng.random(len(all_traders))<rate]
            visible=~np.isin(ids,absent)
        elif mode=='event':visible=(rng.random(len(gd))>=rate)
        else:raise ValueError(mode)
        bi={};si={};all_seen=set();visible_seen=set();cursor=0
        for ix in idxs:
            tt=int(df.time.iat[ix]);
            while cursor<len(times) and times[cursor]<=tt:
                tr=int(ids[cursor]);all_seen.add(tr)
                if visible[cursor]:
                    visible_seen.add(tr)
                    item=(float(price[cursor]),float(mm[cursor]))
                    if bs[cursor]:bi[qkeys[cursor]]=item
                    else:si[qkeys[cursor]]=item
                cursor+=1
            vb=[v[0] for v in bi.values()];vs=[v[0] for v in si.values()]
            if vb:x[ix,:11]=np.quantile(vb,QS)
            if vs:x[ix,11:]=np.quantile(vs,QS)
            if vb and vs:mid[ix]=(max(vb)+min(vs))/2.
            # Not exact resting book: strips explicitly executed orders but cannot strip past cancellations.
            wb=[v[0] for v in bi.values() if not (np.isfinite(v[1]) and v[1]<=tt)]
            ws=[v[0] for v in si.values() if not (np.isfinite(v[1]) and v[1]<=tt)]
            if wb and ws:unexecuted_mid[ix]=(max(wb)+min(ws))/2.
            vis_traders[ix]=len(visible_seen);submitted_traders[ix]=len(all_seen)
            round_share[ix]=len(visible_seen)/n_total if n_total else 0.
            sides[ix]=int(bool(vb))+int(bool(vs))
    arr={'X':x,'midpoint':mid,'execution_filtered_midpoint':unexecuted_mid,
         'visible_trader_count':vis_traders,'submitted_trader_count':submitted_traders,
         'visible_round_share':round_share,
         'visible_of_submitted_share':vis_traders/np.maximum(1,submitted_traders),
         'observed_sides':sides}
    return arr

def first_execution(df,raw,which):
    """Flag snapshots taken before the first execution of their round."""
    first=raw.loc[raw.matched_sec.notna()].groupby(['treatment','game','round'],as_index=False).matched_sec.min().rename(columns={'matched_sec':'first_exec'})
    d=df[['treatment','game','round','time']].merge(first,on=['treatment','game','round'],how='left',validate='many_to_one')
    actual_pre=(d.first_exec.isna() | (df.time.to_numpy()<d.first_exec.to_numpy()))
    return actual_pre.to_numpy() if hasattr(actual_pre,'to_numpy') else actual_pre

def summarized(df):
    # Means of market-level median errors; also pooled median, same-row comparisons on two-sided books.
    """Market-level and pooled errors by mask and phase."""
    groupcols=['dataset','missing_mode','mask_rate','phase','visible_share_bin','model']
    ans=[]
    for k,g in df.groupby(groupcols,observed=True,sort=False):
        if not len(g):continue
        per_market=g.groupby('market_id').ape.median()
        ans.append(dict(zip(groupcols,k))|{'rows':len(g),'markets':g.market_id.nunique(),
           'pooled_mdape_pct':float(g.ape.median()),'market_mean_mdape_pct':float(per_market.mean()),
           'midpoint_available_pct':float(g.midpoint_available.mean()*100)})
    return pd.DataFrame(ans)

def run():
    """Run all masking curves and save tables."""
    out_chunks=[];checks=[];meta={}
    for which in ('Ikica','Lin'):
        df,raw=load_lab() if which=='Ikica' else load_lin()
        gr,rg=by_round(df,raw,which)
        print(f'{which}: {len(df)} snapshots / {df.treatment.nunique()} treatments / {len(gr)} rounds; start {time.monotonic()-START:.1f}s',flush=True)
        # We only evaluate Ikica held-out test treatment, Lin entirely external.
        Y=df.ce_round.to_numpy(float);Xcanon=df[features].to_numpy(float)
        actual_pre=first_execution(df,raw,which)
        original_pre=df.n_unique_deals_round.to_numpy()==0
        n_stage_mismatch=int(np.sum(original_pre!=actual_pre))
        print(f'{which} stage audit: repository early {original_pre.sum()}, actual early {actual_pre.sum()}, mismatch {n_stage_mismatch}',flush=True)
        chk=make_features(df,raw,'trader',0,SEEDS[0],gr,rg)
        maxerr=float(np.max(abs(chk['X']-Xcanon)))
        checks.append({'dataset':which,'max_canonical_feature_diff':maxerr,'snapshots':len(df),
                       'first_trade_stage_disagreements':n_stage_mismatch,'sampled_markets':df.treatment.nunique()})
        if maxerr>1e-6:
            print('WARNING canonical feature mismatch:',which,maxerr,'rows matching',np.mean(np.max(abs(chk['X']-Xcanon),axis=1)<1e-6),flush=True)
            # check mismatch before proceeding, as results not equivalent.
            raise ValueError(f'Canonical feature reconstruction failed for {which}: {maxerr}')
        mask_specs=[('trader',0.,SEEDS[0])]+[(mode,rt,seed) for mode in ('trader','event') for rt in RATES[1:] for seed in SEEDS]
        if which=='Lin':
            original=cb.CatBoostRegressor();original.load_model(str(BASE/'resources/models/original_full_ikica.cbm'))
            clean=cb.CatBoostRegressor();clean.load_model(str(BASE/'resources/models/early_specialist_clean.cbm'))
            aug=cb.CatBoostRegressor();aug.load_model(str(BASE/'resources/models/early_specialist_augmented.cbm'))
            models={None:(original,clean,aug)}
        else:
            models={}
            treatment=df.treatment.to_numpy()
            # independently hold out each experiment treatment; never use its labels for training.
            for tr in np.unique(treatment):
                train=treatment!=tr
                earlytrain=train & (df.n_unique_deals_round.to_numpy()==0)
                o=fit(Xcanon[train],Y[train]);c=fit(Xcanon[earlytrain],Y[earlytrain]);
                models[tr]=(o,c,None)
            print('Ikica 16 treatment-exclusive original/clean models trained',round(time.monotonic()-START,1),flush=True)
        for k,(mode,rate,seed) in enumerate(mask_specs):
            data=chk if rate==0 else make_features(df,raw,mode,rate,seed,gr,rg)
            # Check canonical input at zero loss before all downstream calculations.
            mid=data['midpoint'];rest=data['execution_filtered_midpoint']
            original_pred=np.empty(len(df));special_pred=np.empty(len(df));aug_pred=np.empty(len(df))
            if which=='Lin':
                o,c,a=models[None]
                original_pred=predict(o,data['X']);special_pred=predict(c,data['X']);aug_pred=predict(a,data['X'])
            else:
                for tr,(o,c,a) in models.items():
                    ix=np.flatnonzero(treatment==tr)
                    original_pred[ix]=predict(o,data['X'][ix]);special_pred[ix]=predict(c,data['X'][ix]);aug_pred[ix]=special_pred[ix]
            phase=np.where(actual_pre,'pre','post')
            # The clean stage specialist is only applied while no execution has occurred.
            stage_pred=np.where(actual_pre,special_pred,original_pred)
            cov_pred=np.where(actual_pre,np.where(data['observed_sides']==2,special_pred,aug_pred),original_pred)
            keys=['original','stage_aware','revealed_midpoint','execution_filtered_midpoint']
            preds=[original_pred,stage_pred,mid,rest]
            if which=='Lin':
                keys.insert(2,'coverage_aware');preds.insert(2,cov_pred)
            base=pd.DataFrame({'dataset':which,'market_id':(df.treatment.astype(str)+'::'+df.game.astype(str)).to_numpy() if which=='Ikica' else df.treatment.to_numpy(),
                   'round':df['round'].to_numpy(),'time':df.time.to_numpy(),
                   'missing_mode':mode,'mask_rate':rate,'mask_seed':seed,'phase':phase,
                   'true_cep':Y,'visible_traders':data['visible_trader_count'],
                   'submitted_traders':data['submitted_trader_count'],
                   'visible_round_share':data['visible_round_share'],
                   'visible_of_submitted_share':data['visible_of_submitted_share'],
                   'observed_sides':data['observed_sides'],
                   'midpoint_available':np.isfinite(mid)})
            # Shared-quote denominators: missing midpoint cases are omitted from *all* matched comparisons.
            # Use 0-.2,... .8-1.0 with special zero .
            base['visible_share_bin']=pd.cut(base.visible_round_share,
                bins=[-1e-8,.2,.4,.6,.8,1.001],labels=['0–20%','20–40%','40–60%','60–80%','80–100%'],include_lowest=True)
            for key,pr in zip(keys,preds):
                dfp=base.copy();dfp['model']=key;dfp['predicted_cep']=pr
                dfp['ape']=np.abs(pr-Y)*100/np.maximum(abs(Y),1e-12)
                out_chunks.append(dfp)
            print(f'  {which} {mode:6s} {rate:.2f} seed={seed}: median vis round {np.median(data["visible_round_share"]):.3f} midpoint available {np.mean(np.isfinite(mid)):.3f}, elapsed={time.monotonic()-START:.1f}s',flush=True)
            # save after each so partial work is recoverable
        meta[which]={'records':len(df),'n_markets':df.treatment.nunique(),'n_rounds':len(gr),
                     'canonical_reconstruction_error':maxerr,'stage_mismatches':n_stage_mismatch}
    print('Combining results...',time.monotonic()-START,flush=True)
    allres=pd.concat(out_chunks,ignore_index=True)
    allres.to_csv(OUT/'masked_predictions.csv.gz',index=False,compression='gzip')
    matched=allres.loc[allres.midpoint_available].copy()
    matched.to_csv(OUT/'two_sided_matched_predictions.csv.gz',index=False,compression='gzip')
    print('summarizing...',time.monotonic()-START,flush=True)
    summaries=summarized(allres);summaries.to_csv(OUT/'error_by_visible_share.csv',index=False)
    same=summarized(matched);same.to_csv(OUT/'matched_error_by_visible_share.csv',index=False)
    level=[]
    for (dataset,mode,rate,phase,mdl),d in allres.groupby(['dataset','missing_mode','mask_rate','phase','model']):
        c=d.dropna(subset=['ape'])
        b=c.groupby('market_id').ape.median()
        level.append({'dataset':dataset,'missing_mode':mode,'mask_rate':rate,'phase':phase,
                      'model':mdl,'snapshot_count':len(c),'market_count':len(b),'market_balanced_error':b.mean(),
                      'pooled_mdape':c.ape.median(),'median_visible_share_round':d.visible_round_share.median(),
                      'midpoint_availability':d.midpoint_available.mean()})
    pd.DataFrame(level).to_csv(OUT/'error_by_mask_rate.csv',index=False)
    (OUT/'checks.json').write_text(json.dumps({'checks':checks,'meta':meta,'mask_rates':RATES,'seeds':SEEDS,
             'lin_market_sample_seed':4024,'lin_sample_size':450,'feature_columns':features,
             'lab_validation':'leave-one-treatment-out; no heldout treatment labels in training',
             'lin_validation':'external transfer, no Lin labels used for fit',
             'visible_round_share_denominator':'all distinct traders with any submission in that market/round (retrospective ground-truth diagnostic, not a usable inference-time feature)',
             'visible_of_submitted_share_denominator':'distinct traders with any submission up to snapshot before masking (retrospective diagnostic)',
             'quote_identity':'Lin: individual trader and unit; Ikica: trader (single unit)',
             'midpoint':'max latest revealed bid and min latest revealed ask / 2; cumulative revealed order price schedules, NOT standing book',
             'execution_filtered_midpoint':'remove most recent trader-unit orders when match_time <= snapshot. Cancellation timestamps absent; not actual resting quotes.',
             'phase':'from raw match_time, not repository Lin n_unique_deals_round',
             'hours':(time.monotonic()-START)/3600},indent=2))
    print('DONE',round(time.monotonic()-START,1),'seconds',flush=True)

if __name__=='__main__':run()
