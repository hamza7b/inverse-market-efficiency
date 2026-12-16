#!/usr/bin/env python3
"""Fixed-total shading intervention; cumulative/resting midpoint and paper vs separated quote features.

Use the unmodified shared sim_market.py and the original authors' Ikica corpus.
The original 22-feature GBT checkpoint is loaded; 100-tree controls are fitted on
Ikica *only* with identical capacity, using run_blocks.py feature definitions.
All shade treatments reuse each market's valuations, planned events and offer noise.
"""
from __future__ import annotations
import argparse, os, sys, pathlib, json, time
import numpy as np, pandas as pd
import catboost as cb
HERE=pathlib.Path(__file__).resolve().parent
SIM=HERE.parents[1]
sys.path.insert(0,str(SIM))
from sim_paths import FEATURE_REF, add_paper_imports
from feature_export import export_features
add_paper_imports()
sys.path.insert(0,str(FEATURE_REF))
from feather_readonly import read_feather
pd.read_feather=read_feather
_orig_query=pd.DataFrame.query
def _query_compat(self, expr, *args, **kwargs):
    """DataFrame.query with the python engine, for the paper's loading code."""
    kwargs.setdefault('engine','python');kwargs['level']=kwargs.get('level',0)+1
    return _orig_query(self,expr,*args,**kwargs)
pd.DataFrame.query=_query_compat
from sim_market import lab_inputs, Round, Config, game_values, offer_times
from data_helpers.comp_equilibrium import get_equilibrium
from run_blocks import load_lab, blocks, get_features, PARAMS

Q=np.linspace(0.,1.,11)
SHADES=np.array([.05,.10,.15,.20,.25,.30,.35])
TOTAL=.40

def model_train(out):
    """Fit the block models on Ikica and load the archived paper model."""
    df,raw=load_lab()
    bl=blocks(df,raw)
    err=np.max(np.abs(bl['revealed']-df[[f'running_{side}_bid_quant_{q:02d}' for side in ['buyer','seller'] for q in range(11)]].to_numpy(float)))
    assert err<1e-6,err
    xx,med,scale=get_features(bl)
    y=df.ce_round.to_numpy(float)
    fitted={}
    for name in ('canonical','combined_plus_blocks'):
        m=cb.CatBoostRegressor(**PARAMS['flexible100'])
        m.fit(xx[name],(y-med)/scale,verbose=False)
        m.save_model(str(out/f'ikica_flexible100_{name}.cbm'))
        fitted[name]=m
    paper=cb.CatBoostRegressor();paper.load_model(str(HERE/'previous/original_full_lab_baseline.cbm'))
    return paper,fitted,{'source_train_rows':len(df),'source_max_reconstruction_error':float(err),'source_models':['canonical','combined_plus_blocks'],'training_labels':'Ikica only'}

def qvec(buy,sell):
    """Eleven buyer and eleven seller quote quantiles; zeros for an empty side."""
    return np.r_[np.quantile(buy,Q) if len(buy) else np.zeros(11),np.quantile(sell,Q) if len(sell) else np.zeros(11)]

def row_features(cumb,cums,waitingb,waitings,doneb,dones):
    """Canonical, waiting and executed features of one snapshot."""
    can=qvec(list(cumb.values()),list(cums.values()))
    wait=qvec(list(waitingb.values()),list(waitings.values()))
    executed=qvec(list(doneb.values()),list(dones.values()))
    med=float(np.median(can))
    spread=float(np.quantile(can,.65)-np.quantile(can,.35)) or 1.
    flags=np.array([bool(waitingb),bool(waitings),bool(doneb),bool(dones)],float)
    w=(wait-med)/spread;e=(executed-med)/spread
    if not flags[0]:w[:11]=0.
    if not flags[1]:w[11:]=0.
    if not flags[2]:e[:11]=0.
    if not flags[3]:e[11:]=0.
    return can, np.r_[(can-med)/spread,w,e,flags],med,spread

def run_market(bv,sv,events,noise,buyer_shade,seed,game,feedback):
    """Simulate one market under a buyer and seller shading split."""
    seller_shade=TOTAL-buyer_shade
    v=np.r_[bv,sv].astype(float);nb=len(bv)
    lohi,_,_=get_equilibrium(pd.DataFrame({'id':np.arange(len(v)),'side':['Buyer']*nb+['Seller']*len(sv),'valuation':v}))
    ce=float(np.mean(lohi))
    market=Round(np.random.default_rng(seed*1000+game),bv,sv,Config(),np.array([1.]),np.array([1.])) if feedback else None
    lastb,lasts={},{};rows=[]
    for j,(t,i) in enumerate(events):
        t=int(t);i=int(i)
        if (not feedback) or market.active[i]:
            shade=buyer_shade if i<nb else seller_shade
            p=float(max(1,round(v[i]*(1-shade*noise[j] if i<nb else 1+shade*noise[j]))))
            if feedback:market.post(t,i,i,'Buyer' if i<nb else 'Seller',p,float(v[i]))
            (lastb if i<nb else lasts)[i]=p
        if not (lastb and lasts):continue
        # Revealed schedule retains last-ever submitted quote per trader even after execution.
        revealed_mid=(max(lastb.values())+min(lasts.values()))/2
        if feedback:
            # True active book here is known exactly; this need not be reconstructible in OMIE.
            restingb={int(k):o['price'] for k,o in market.book.items() if o['side']=='Buyer'}
            restings={int(k):o['price'] for k,o in market.book.items() if o['side']=='Seller'}
            # Executed block mirrors the laboratory source feature: last *executed quote* per identity.
            doneb={};dones={}
            latest_rows={}
            for r in market.rows:
                latest_rows[int(r['id'])]=r
                if np.isfinite(r['match_time']) and r['match_time']<=t:
                    (doneb if r['side']=='Buyer' else dones)[int(r['id'])]=float(r['bid'])
            # Source-study waiting proxy = current latest quote that has not executed.
            wb={int(k):float(r['bid']) for k,r in latest_rows.items() if r['side']=='Buyer' and not(np.isfinite(r['match_time']) and r['match_time']<=t)}
            ws={int(k):float(r['bid']) for k,r in latest_rows.items() if r['side']=='Seller' and not(np.isfinite(r['match_time']) and r['match_time']<=t)}
            ntrades=len(market.deals)
        else:
            restingb=lastb;restings=lasts;doneb={};dones={};wb=lastb;ws=lasts;ntrades=0
        can,combined,med,sc=row_features(lastb,lasts,wb,ws,doneb,dones)
        rows.append({'seed':seed,'game':game,'market_id':f'{seed}-{game}',
            'feedback':feedback,'buyer_shade':buyer_shade,'seller_shade':seller_shade,
            'delta_shade':buyer_shade-seller_shade,'time':t,'event_index':j,'ce':ce,
            'phase':'post' if ntrades else 'pre','n_trades':ntrades,
            'revealed_mid':revealed_mid,
            'resting_mid':(max(restingb.values())+min(restings.values()))/2 if restingb and restings else np.nan,
            'n_resting_buyers':len(restingb),'n_resting_sellers':len(restings),
            'n_cumulative_buyers':len(lastb),'n_cumulative_sellers':len(lasts),
            '_can':can,'_rich':combined,'_med':med,'_sc':sc})
    return rows

def batch_predict(df,model3,models,feature_path=None):
    """Add the model predictions to the snapshot rows, optionally exporting features."""
    can=np.stack(df.pop('_can').to_numpy());rich=np.stack(df.pop('_rich').to_numpy())
    med=df.pop('_med').to_numpy(float);sc=df.pop('_sc').to_numpy(float)
    X=(can-med[:,None])/sc[:,None]
    assert rich.shape[1]==70,(rich.shape,)
    df['gbt_paper3']=med+sc*model3.predict(X)
    df['gbt_canonical100']=med+sc*models['canonical'].predict(X)
    df['gbt_combined100']=med+sc*models['combined_plus_blocks'].predict(rich)
    for n in ['gbt_paper3','gbt_canonical100','gbt_combined100','revealed_mid','resting_mid']:
        df['ape_'+n]=100*np.abs(df[n]-df.ce)/np.maximum(1,np.abs(df.ce))
    df['cep_minus_revealed_mid']=df.ce-df.revealed_mid
    df['cep_minus_resting_mid']=df.ce-df.resting_mid
    if feature_path is not None:
        export_features(df,X,rich,med,sc,feature_path)
    return df

def summarize(df,out):
    # Equal market weight: median of snapshot errors per seed/game/scenario/phase.
    """Aggregate errors per market and scenario, with paired effects."""
    agg={'n_snapshots':('time','size'),'ce':('ce','first'),
         'mid_bias':('cep_minus_revealed_mid','median'),
         'n_trades':('n_trades','max'),'resting_mid_available':('resting_mid',lambda x:x.notna().mean())}
    for name in ['gbt_paper3','gbt_canonical100','gbt_combined100','revealed_mid','resting_mid']:
        agg['mdape_'+name]=('ape_'+name,'median')
    market=df.groupby(['feedback','buyer_shade','seller_shade','delta_shade','seed','game','market_id','phase'],as_index=False).agg(**agg)
    market.to_csv(out/'market_phase_metrics.csv',index=False)
    all_market=df.groupby(['feedback','buyer_shade','seller_shade','delta_shade','seed','game','market_id'],as_index=False).agg(**agg)
    all_market.to_csv(out/'market_metrics.csv',index=False)
    grp=['feedback','buyer_shade','seller_shade','delta_shade']
    summ=all_market.groupby(grp,as_index=False).agg(markets=('market_id','nunique'),
         mean_mid_bias=('mid_bias','mean'),median_mid_bias=('mid_bias','median'),
         resting_available=('resting_mid_available','mean'),
         **{'median_'+col:(col,'median') for col in agg if col.startswith('mdape_')})
    summ.to_csv(out/'scenario_summary.csv',index=False)
    # Paired endpoint differences and bootstrap CI at whole-market unit (not snapshots).
    paired=[];rng=np.random.default_rng(944)
    for f in [False,True]:
        sel=all_market[all_market.feedback.eq(f)]
        a=sel[np.isclose(sel.buyer_shade,.35)].set_index('market_id')
        b=sel[np.isclose(sel.buyer_shade,.05)].set_index('market_id')
        overlap=a.index.intersection(b.index)
        d=(a.loc[overlap,'mid_bias']-b.loc[overlap,'mid_bias']).to_numpy(float)
        resamples=np.mean(d[rng.integers(0,len(d),size=(5000,len(d)))],axis=1)
        paired.append({'feedback':f,'markets':len(d),'mean_paired_bias_delta':d.mean(),
                       'median_paired_bias_delta':np.median(d),'share_positive':np.mean(d>0),
                       'bootstrap_mean_ci_low':np.quantile(resamples,.025),
                       'bootstrap_mean_ci_high':np.quantile(resamples,.975)})
    pd.DataFrame(paired).to_csv(out/'paired_endpoint_effects.csv',index=False)
    return summ,market,paired

def figures(summ,df,out):
    """Plot midpoint bias and model errors against the shading split."""
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for f in (False,True):
        s=summ[summ.feedback.eq(f)].sort_values('delta_shade')
        fig,ax=plt.subplots(figsize=(8,5))
        ax.plot(s.delta_shade,s.mean_mid_bias,'o-',label='CEP − revealed midpoint')
        ax.axhline(0,color='0.5',ls='--');ax.set_xlabel('Buyer shading − seller shading (fraction of valuation)')
        ax.set_ylabel('Mean market-level midpoint residual (price units)')
        ax.set_title('Fixed total shading 40% — '+('trading feedback' if f else 'fixed quote stream'))
        ax.legend();fig.tight_layout();fig.savefig(out/('shading_feedback.png' if f else 'shading_fixed_quotes.png'),dpi=160);plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,5))
        for col,label in [('median_mdape_revealed_mid','Revealed midpoint'),('median_mdape_resting_mid','Resting midpoint'),('median_mdape_gbt_paper3','Original 3-tree GBT'),('median_mdape_gbt_canonical100','Canonical 100-tree GBT'),('median_mdape_gbt_combined100','Combined blocks 100-tree GBT')]:
            ax.plot(s.delta_shade,s[col],marker='o',label=label)
        ax.set_xlabel('Buyer shading − seller shading')
        ax.set_ylabel('Median market MdAPE (%)')
        ax.set_title('Matched 96 markets, '+('with matching' if f else 'without matching'))
        ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/('errors_feedback.png' if f else 'errors_fixed_quotes.png'),dpi=160);plt.close(fig)

def main():
    """Run the fixed-total-shading experiment."""
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=12);p.add_argument('--games',type=int,default=8)
    p.add_argument('--offers',type=int,default=45)
    p.add_argument('--out',type=pathlib.Path)
    p.add_argument('--export-features',action='store_true');args=p.parse_args()
    out=args.out.resolve() if args.out else HERE/'results';out.mkdir(parents=True,exist_ok=True)
    now=time.monotonic()
    print('Training source-lab controls...',flush=True)
    paper,models,checks=model_train(out)
    print('Trained',checks,'elapsed',round(time.monotonic()-now,1),flush=True)
    sets,_,_=lab_inputs()
    rows=[]
    for seed in range(args.seeds):
        rng=np.random.default_rng(12000+seed)
        for game in range(args.games):
            source_index=int(rng.integers(len(sets)));base=sets[source_index];bv,sv=game_values(rng,base,Config())
            events=list(zip(offer_times(rng,args.offers),rng.integers(len(bv)+len(sv),size=args.offers)))
            noise=rng.uniform(.8,1.2,size=args.offers)
            for shade in SHADES:
                for feedback in [False,True]:
                    new_rows=run_market(bv,sv,events,noise,float(shade),seed,game,feedback)
                    for row in new_rows:
                        row.update(source_profile_index=source_index,base_market_id=f'{seed}:{game}',total_shading=TOTAL)
                    rows.extend(new_rows)
        print('Simulated seed',seed+1,'/',args.seeds,'snapshots',len(rows),flush=True)
    frame=pd.DataFrame(rows)
    assert len(frame)>0
    frame=batch_predict(frame,paper,models,out/'features.csv.gz' if args.export_features else None)
    frame.to_csv(out/'snapshot_predictions.csv.gz',index=False,compression='gzip')
    summ,market,paired=summarize(frame,out)
    figures(summ,frame,out)
    checks.update({'fixed_total_shading':TOTAL,'buyer_shades':SHADES.tolist(),'seller_shades':(TOTAL-SHADES).tolist(),
                   'paired_market_draws':args.seeds*args.games,'offers_per_draw':args.offers,'snapshot_count':len(frame),
                   'pricing':'buyer v*(1-sB*m), seller c*(1+sS*m), m fixed per event across scenarios',
                   'sampling':'at every planned quote opportunity after both sides first revealed, even when trader inactive',
                   'resting':'exact simulator Round.book, not possible to reconstruct exactly from field data',
                   'waiting':'latest quote per id not yet known executed, no cancellation timestamps; differs from exact active book',
                   'executed':'most recently executed submitted limit price per id, available after match_time',
                   'model_fit':'100-tree canonical and combined blocks train Ikica only, fixed capacity, no simulator fitting',
                   'market_metric':'median snapshot absolute percentage error within market, then median across equally weighted markets',
                   'endpoint_paired_effects':paired,'elapsed_sec':round(time.monotonic()-now,2)})
    (out/'checks.json').write_text(json.dumps(checks,indent=2))
    print('\nRESULTS\n',summ.to_string(index=False,float_format=lambda v:f'{v:.2f}'),flush=True)
    print('Paired effects',paired,flush=True)
if __name__=='__main__':main()
