"""Controlled shading study on the shared simulator, with fixed valuations and quote opportunities.

Two separate estimands:
* fixed_quote: each planned quote is observed, without any matching (pure mechanical effect)
* trade_feedback: same planned quote opportunities, but Round.post matches orders and traders exit
The only treatment change is the buy/sell markdown/markup as a fraction of valuation.
"""
import sys, pathlib, os
import numpy as np, pandas as pd
from catboost import CatBoostRegressor
ROOT=pathlib.Path(__file__).resolve().parent
SIM=ROOT.parents[1]
sys.path.insert(0,str(SIM))
from sim_paths import FEATURE_REF, add_paper_imports
add_paper_imports()
sys.path.insert(0,str(FEATURE_REF))
from feather_readonly import read_feather
pd.read_feather=read_feather
_original_query=pd.DataFrame.query
def query_compat(self,expr,*args,**kwargs):
    """DataFrame.query with the python engine, for the paper's loading code."""
    kwargs.setdefault('engine','python');kwargs['level']=kwargs.get('level',0)+1
    return _original_query(self,expr,*args,**kwargs)
pd.DataFrame.query=query_compat
from sim_market import lab_inputs, Round, Config, game_values, offer_times
from data_helpers.comp_equilibrium import get_equilibrium

Q=np.linspace(0,1,11)
SCENARIOS={'sym_low':(.10,.10),'sym_high':(.30,.30),'buyer_more':(.35,.05),'seller_more':(.05,.35),'buyer_mod':(.25,.10),'seller_mod':(.10,.25)}

def price_predict(model, buyers, sellers):
    """Quantile features of the current book with their median and scale."""
    if not buyers or not sellers:return np.nan
    x=np.r_[np.quantile(list(buyers.values()),Q),np.quantile(list(sellers.values()),Q)]
    med=float(np.median(x)); scale=float(np.quantile(x,.65)-np.quantile(x,.35)); scale=scale if scale!=0 else 1.
    return x,med,scale

def one_market(values, events, scales, mb, ms, model, feedback, identifiers, seed, game):
    """Simulate one market under given shading and return its snapshot rows."""
    bv,sv=values; val=np.r_[bv,sv].astype(float); nb=len(bv)
    truth=get_equilibrium(pd.DataFrame({'id':np.arange(len(val)),'side':['Buyer']*nb+['Seller']*len(sv),'valuation':val}))[0]
    ce=float(np.mean(truth))
    r=Round(np.random.default_rng(seed),bv,sv,Config(),np.array([1.]),np.array([1.])) if feedback else None
    b,s={},{}; data=[]
    for j,(t,i) in enumerate(events):
        i=int(i)
        if feedback and not r.active[i]:continue
        price=float(max(1,round(val[i]*(1-(mb if i<nb else -ms)*scales[j]))))
        if feedback: r.post(int(t),i,i,'Buyer' if i<nb else 'Seller',price,float(val[i]))
        (b if i<nb else s)[i]=price
        if b and s:
            mid=(max(b.values())+min(s.values()))/2.
            x,med,scale=price_predict(model,b,s)
            data.append({'seed':seed,'game':game,'scenario':identifiers,'feedback':feedback,'time':int(t),'ce':ce,'mid':mid,'_x':x,'_med':med,'_scale':scale,
                         'resid':ce-mid,'abs_mid':abs(ce-mid)/ce,
                         'n_deals':len(r.deals) if feedback else 0,'n_quotes':len(b)+len(s)})
    return data

def main():
    """Run the first shading experiment and draw its figures."""
    import argparse
    P=argparse.ArgumentParser();P.add_argument('--seeds',type=int,default=12);P.add_argument('--games',type=int,default=30); P.add_argument('--offers',type=int,default=80); a=P.parse_args()
    model=CatBoostRegressor();model.load_model(str(ROOT/'original_full_lab_baseline.cbm'))
    sets,_,_=lab_inputs();rows=[]
    for seed in range(a.seeds):
        rng=np.random.default_rng(12000+seed)
        for game in range(a.games):
            base=sets[int(rng.integers(len(sets)))];bv,sv=game_values(rng,base,Config())
            events=list(zip(offer_times(rng,a.offers),rng.integers(len(bv)+len(sv),size=a.offers)))
            scales=rng.uniform(.8,1.2,size=a.offers)
            for scenario,(mb,ms) in SCENARIOS.items():
                for feedback in [False,True]:
                    rows.extend(one_market((bv,sv),events,scales,mb,ms,model,feedback,scenario,seed,game))
        print('seed',seed+1,'/',a.seeds,flush=True)
    out=ROOT/'results';out.mkdir(exist_ok=True)
    df=pd.DataFrame(rows)
    xx=np.stack(df.pop('_x').to_numpy());med=df.pop('_med').to_numpy(float);sc=df.pop('_scale').to_numpy(float)
    model_pred=med+sc*model.predict((xx-med[:,None])/sc[:,None])
    df['model']=model_pred
    df['abs_model']=np.abs(df['ce'].to_numpy()-model_pred)/df['ce'].to_numpy()
    df.to_csv(out/'shading_snapshots.csv',index=False)
    # Aggregate per market, not directly over dependent snapshots.
    mk=df.groupby(['feedback','scenario','seed','game'],as_index=False).agg(
        ce=('ce','first'),n_snapshots=('time','size'),mid_bias=('resid','median'),mid_ape=('abs_mid','median'),model_ape=('abs_model','median'),
        trades=('n_deals','max'),n_quotes=('n_quotes','max'))
    mk.to_csv(out/'shading_market_metrics.csv',index=False)
    summ=mk.groupby(['feedback','scenario']).agg(markets=('game','size'),mean_mid_bias=('mid_bias','mean'),median_mid_bias=('mid_bias','median'),median_mid_ape=('mid_ape','median'),median_model_ape=('model_ape','median'),mean_trades=('trades','mean'),mean_n_quotes=('n_quotes','mean')).reset_index()
    summ['buyer_shading']=summ.scenario.map({k:v[0] for k,v in SCENARIOS.items()});summ['seller_shading']=summ.scenario.map({k:v[1] for k,v in SCENARIOS.items()});summ['delta_shading']=summ.buyer_shading-summ.seller_shading
    summ.to_csv(out/'shading_summary.csv',index=False)
    print(summ.to_string(index=False,float_format=lambda x:f'{x:.3f}'))
    # Paired market-level contrast, matched fixed valuations and planned quote opportunities.
    piv=mk.pivot(index=['feedback','seed','game'],columns='scenario',values='mid_bias')
    for feedback in [False,True]:
        z=piv.loc[feedback]; diff=z['buyer_more']-z['seller_more']
        print('paired buyer_more minus seller_more midpoint residual feedback',feedback,'n',len(diff),'mean',diff.mean(),'median',diff.median(),'share_positive',(diff>0).mean())
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for feedback in [False,True]:
        sub=summ[summ.feedback.eq(feedback)].sort_values('delta_shading')
        fig,ax=plt.subplots(figsize=(8,5));ax.plot(sub.delta_shading,sub.mean_mid_bias,'o-',label='Mean market median (CEP − midpoint)')
        ax.axhline(0,color='grey',linewidth=1);ax.set_xlabel('Buyer shading − seller shading (fraction of value)')
        ax.set_ylabel('CEP − revealed midpoint (laboratory price units)');ax.set_title('Controlled shading, '+('with' if feedback else 'without')+' execution feedback')
        ax.legend();fig.tight_layout();fig.savefig(out/('shading_with_trades.png' if feedback else 'shading_fixed_quotes.png'),dpi=160);plt.close(fig)
if __name__=='__main__':main()
