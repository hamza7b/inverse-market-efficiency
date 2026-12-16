#!/usr/bin/env python3
"""Paired common-value-weight x fixed-total shading experiment.
Uses Hamza's unmodified simulator Round.post and frozen source-lab checkpoints.
No simulator labels used to train models. Values change with common-weight, including CEP.
"""
from __future__ import annotations
import sys, json, argparse, pathlib, os, time
import numpy as np, pandas as pd
import catboost as cb
HOME=pathlib.Path(__file__).resolve().parent
SIM=HOME.parents[2]
sys.path.insert(0,str(SIM))
from sim_paths import add_paper_imports
from feature_export import export_features
add_paper_imports()
from sim_market import Round,Config,offer_times
from data_helpers.comp_equilibrium import get_equilibrium
Q=np.linspace(0,1,11)

def equilibrium(b,s):
    """Equilibrium price (interval midpoint), interval width and quantity."""
    b=np.sort(np.asarray(b,float))[::-1];s=np.sort(np.asarray(s,float));n=min(len(b),len(s)); q=0
    for i in range(n):
        if b[i]>=s[i]:q+=1
        else:break
    if q==0: lo,hi=b[0],s[0]  # no profitable trade, use no-trade equilibrium range; midpoint is conventional only
    else:
        lo=max(s[q-1],b[q]) if q<len(b) else s[q-1]
        hi=min(b[q-1],s[q]) if q<len(s) else b[q-1]
    return (lo+hi)/2,float(hi-lo),q

def qvec(buy,sell):
    """Eleven buyer and eleven seller quote quantiles; zeros for an empty side."""
    return np.r_[np.quantile(list(buy),Q) if len(buy) else np.zeros(11),np.quantile(list(sell),Q) if len(sell) else np.zeros(11)]

def frow(lb,ls,market,t):
    """Features of one snapshot: canonical, plus waiting and executed blocks."""
    can=qvec(lb.values(),ls.values());med=float(np.median(can)); sc=float(np.quantile(can,.65)-np.quantile(can,.35));sc=sc if sc>1e-10 else 1.
    latest={int(r['id']):r for r in market.rows}
    db={};ds={};wb={};ws={}
    for i,r in latest.items():
        done=np.isfinite(r['match_time']) and r['match_time']<=t
        target=(db if r['side']=='Buyer' else ds) if done else (wb if r['side']=='Buyer' else ws)
        target[i]=float(r['bid'])
    # Executed block from last executed quote per participant, even if participant last update differs
    for r in market.rows:
        if np.isfinite(r['match_time']) and r['match_time']<=t:
            (db if r['side']=='Buyer' else ds)[int(r['id'])]=float(r['bid'])
    w=qvec(wb.values(),ws.values());e=qvec(db.values(),ds.values())
    flags=np.array([bool(wb),bool(ws),bool(db),bool(ds)],float)
    w=(w-med)/sc;e=(e-med)/sc
    if not wb:w[:11]=0.
    if not ws:w[11:]=0.
    if not db:e[:11]=0.
    if not ds:e[11:]=0.
    return (can-med)/sc,np.r_[(can-med)/sc,w,e,flags],med,sc

def market_rows(bv,sv,events,noise,shade,common_weight,market_id,total_shade,feedback=True):
    """Simulate one market under a shading split and return its snapshot rows."""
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
                     'ce':ce,'ce_interval_width':width,'equilibrium_quantity':q,'n_trades':nc,'revealed_mid':mid,'resting_mid':rest,
                     '_x':x,'_r':r,'_m':med,'_s':sc})
    return rows

def main():
    """Run the common-value and shading experiment and write its tables."""
    pa=argparse.ArgumentParser();pa.add_argument('--markets',type=int,default=30);pa.add_argument('--offers',type=int,default=45);pa.add_argument('--total-shading',type=float,default=.40)
    pa.add_argument('--out',type=pathlib.Path)
    pa.add_argument('--export-features',action='store_true')
    pa.add_argument('--seed',type=int,default=283041)
    args=pa.parse_args();out=args.out.resolve() if args.out else HOME/('results' if np.isclose(args.total_shading,.40) else f'results_total_{args.total_shading:.3f}');out.mkdir(parents=True,exist_ok=True)
    paper=cb.CatBoostRegressor();paper.load_model(str(HOME/'prior/previous/original_full_lab_baseline.cbm'))
    can=cb.CatBoostRegressor();can.load_model(str(HOME/'prior/results/ikica_flexible100_canonical.cbm'))
    rich=cb.CatBoostRegressor();rich.load_model(str(HOME/'prior/results/ikica_flexible100_combined_plus_blocks.cbm'))
    # Source lab valuations are obtained from the author's raw Data.csv, which this add-on needs as an input.
    raw_csv=HOME/'source_lab_data.csv'
    if not raw_csv.exists():
        raise FileNotFoundError(f'{raw_csv} (create via extract_source_profiles.py)')
    lab=pd.read_csv(raw_csv); profiles=[]
    for (treatment,game),g in lab.groupby(['treatment','game']):
        b=g[g.side.eq('Buyer')].valuation.to_numpy(float);s=g[g.side.eq('Seller')].valuation.to_numpy(float)
        if len(b)>=2 and len(s)>=2:profiles.append((b,s,str(treatment),str(game)))
    LAMS=[0.,.25,.5,.75,.95]; SHADES=[args.total_shading*x for x in (.125,.3125,.5,.6875,.875)]
    rng=np.random.default_rng(args.seed)
    rows=[];start=time.monotonic()
    for k in range(args.markets):
        b0,s0,source_treatment,source_game=profiles[int(rng.integers(len(profiles)))];n=len(b0)+len(s0)
        center,_,_=equilibrium(b0,s0)
        u=rng.normal(0,5,n)
        events=list(zip(offer_times(rng,args.offers),rng.integers(n,size=args.offers)))
        noise=rng.uniform(.8,1.2,size=args.offers)
        for lam in LAMS:
            v=np.r_[b0,s0]; vals=np.maximum(1,np.round(center+(1-lam)*(v-center)+lam*u))
            bv,sv=vals[:len(b0)],vals[len(b0):]
            for shade in SHADES:
                for fb in [False,True]:
                    new_rows=market_rows(bv,sv,events,noise,shade,lam,k,args.total_shading,fb)
                    for row in new_rows:
                        row.update(source_treatment=source_treatment,source_game=source_game,simulation_seed=args.seed,base_market_id=f'{args.seed}:{k}',total_shading=args.total_shading)
                    rows.extend(new_rows)
        if (k+1)%5==0:print('markets',k+1,'rows',len(rows),'elapsed',round(time.monotonic()-start),flush=True)
    df=pd.DataFrame(rows);X=np.stack(df.pop('_x'));R=np.stack(df.pop('_r'));m=df.pop('_m').to_numpy();s=df.pop('_s').to_numpy()
    assert R.shape[1]==70
    for name,model,arr in [('gbt_paper3',paper,X),('gbt_canonical100',can,X),('gbt_combined100',rich,R)]:
        df[name]=m+s*model.predict(arr)
    for name in ['revealed_mid','resting_mid','gbt_paper3','gbt_canonical100','gbt_combined100']:
        df['ape_'+name]=100*np.abs(df[name]-df.ce)/np.maximum(1,abs(df.ce))
    df['ce_minus_mid']=df.ce-df.revealed_mid
    df.to_csv(out/'snapshots.csv.gz',index=False,compression='gzip')
    if args.export_features:
        export_features(df,X,R,m,s,out/'features.csv.gz')
    agg={'n_snapshots':('event','size'),'median_bias':('ce_minus_mid','median'),'ce_width':('ce_interval_width','first'),
         'eq_quantity':('equilibrium_quantity','first'),'max_n_trades':('n_trades','max'),'resting_availability':('resting_mid',lambda x:x.notna().mean())}
    agg.update({f'mdape_{name}':('ape_'+name,'median') for name in ['revealed_mid','resting_mid','gbt_paper3','gbt_canonical100','gbt_combined100']})
    market=df.groupby(['market_id','lambda_common','buyer_shade','seller_shade','delta_shade','feedback'],as_index=False).agg(**agg)
    market.to_csv(out/'market_metrics.csv',index=False)
    group=market.groupby(['feedback','lambda_common','buyer_shade','seller_shade','delta_shade'],as_index=False).agg(
        n_markets=('market_id','size'),mean_bias=('median_bias','mean'),median_bias=('median_bias','median'),
        no_trade_rate=('eq_quantity',lambda z:(z==0).mean()),median_ce_width=('ce_width','median'),
        trading_rate=('max_n_trades',lambda z:(z>0).mean()),
        **{f'median_{n}':(n,'median') for n in agg if n.startswith('mdape_')})
    group.to_csv(out/'scenario_summary.csv',index=False)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for fb in [False,True]:
        sub=group[group.feedback.eq(fb)]
        fig,ax=plt.subplots(figsize=(8,5))
        for lam,g in sub.groupby('lambda_common'):
            g=g.sort_values('delta_shade');ax.plot(g.delta_shade,g.mean_bias,'o-',label=f'common {lam:.0%}')
        ax.axhline(0,c='0.5',ls='--');ax.set_xlabel('Buyer shading − seller shading');ax.set_ylabel('Mean CEP − revealed midpoint (price units)')
        ax.legend(title='Common component',fontsize=8);fig.tight_layout();fig.savefig(out/f'bias_2d_{int(fb)}.png',dpi=160);plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(14,4),sharey=True)
        for a,(name,label) in zip(axes,[('revealed_mid','Midpoint'),('gbt_canonical100','Canonical GBT'),('gbt_combined100','Waiting + executed GBT')]):
            for lam,g in sub.groupby('lambda_common'):
                g=g.sort_values('delta_shade');a.plot(g.delta_shade,g[f'median_mdape_{name}'],'o-',label=f'{lam:.0%}')
            a.set_title(label);a.set_xlabel('Buyer − seller shading')
        axes[0].set_ylabel('Median market MdAPE (%)');axes[-1].legend(title='Common value',fontsize=8)
        fig.tight_layout();fig.savefig(out/f'errors_2d_{int(fb)}.png',dpi=160);plt.close(fig)
    checks={'n_base_markets':args.markets,'simulation_seed':args.seed,'feature_export':args.export_features,'offers':args.offers,'common_weights':LAMS,'shade_levels':SHADES,
            'u_sd':5,'total_shading':args.total_shading,'source_profile':'Ikica lab, one draw per market (profile reused across interventions)',
            'common_values':'v_i(lam) = center + (1-lam)*(original_i-center) + lam*u_i, u_i fixed Normal(0,5)',
            'note':'This is shared reference-value concentration, NOT a dynamic common-value learning model; no private informational signals.',
            'equilibrium':'recomputed per common weight; when q=0 label uses midpoint of no-trade equilibrium interval, not a unique market-clearing price',
            'models':'frozen pretrained from Ikica; not retrained or recalibrated',
            'feedback':'Hamza simulator with trade matching and active trader exit vs fixed quote stream',
            'snapshots':len(df),'elapsed_sec':round(time.monotonic()-start,2)}
    (out/'checks.json').write_text(json.dumps(checks,indent=2))
    print('\nSUMMARY feedback true\n',group[group.feedback].to_string(index=False,float_format=lambda z:f'{z:.2f}'),flush=True)
if __name__=='__main__':main()
