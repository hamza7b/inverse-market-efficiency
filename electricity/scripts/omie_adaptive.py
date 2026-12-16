"""Exploratory temporal drift and sequential correction study (December OMIE).
Run after omie_followup.py. No raw data or paper repository needed.
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from omie_followup import cluster_interval, weighted_median

ROOT=Path(__file__).resolve().parents[1]
Y='late_30m_spain_involved_vwap'
CHECKS=('legacy_open_5m','open_5m','rem_30m')
# Small, fixed context feature set, no selection using the test half.
F=['best_gap','da_gap','median_spread','paper_scale','imbalance','hour_sin','hour_cos']

def prepare(d,check):
    """Rows of one checkpoint with the residual target and context features."""
    z=d[d.checkpoint.eq(check)&d.future_30m].dropna(subset=[Y,'median_mid','best_mid','lab_gbt','day_ahead']).copy()
    z['residual']=z[Y]-z.median_mid
    z['best_gap']=z.best_mid-z.median_mid
    z['da_gap']=z.day_ahead-z.median_mid
    z['imbalance']=(z.n_bids-z.n_asks)/(z.n_bids+z.n_asks)
    z['hour_sin']=np.sin(2*np.pi*z.hour/24); z['hour_cos']=np.cos(2*np.pi*z.hour/24)
    assert z.contract_id.is_unique and np.isfinite(z[F]).all().all()
    return z.sort_values(['timestamp','contract_id'])

def fit_ridge(h):
    """Standardised ridge regression of the residual."""
    return make_pipeline(StandardScaler(),Ridge(alpha=20.)).fit(h[F],h.residual)

def experiment(z,check):
    """Compare static and updating corrections on the second half of the month."""
    train=z[z.day<=20231215]; test=z[z.day>=20231216]
    assert train.gate_closure.max()<test.timestamp.min()
    frozen=fit_ridge(train); c=train.residual.median()
    rows=[]
    for _,r in test.iterrows():
        # Even if multiple contracts open simultaneously, their target labels are unavailable.
        h=z[z.gate_closure<r.timestamp].copy()
        assert len(h)>=len(train) and r.contract_id not in set(h.contract_id)
        assert (h.timestamp<h.gate_closure).all()
        # Delivery days with at least one already closed sampled contract. May include partial days.
        days=np.sort(h.day.unique()); recent=h[h.day.isin(days[-3:])]
        age=(r.timestamp-h.gate_closure).dt.total_seconds().to_numpy()/86400
        # Each contract weighted by age, fixed half-life of 4 calendar days.
        w=2**(-age/4)
        same=h[h.hour.eq(r.hour)].sort_values('gate_closure').tail(3)
        mid=r.median_mid
        x=pd.DataFrame([r[F].to_dict()],columns=F)
        rows.append(dict(checkpoint=check,contract_id=r.contract_id,day=r.day,hour=r.hour,timestamp=r.timestamp,gate_closure=r.gate_closure,target=r[Y],n_history=len(h),n_recent=len(recent),latest_history_closure=h.gate_closure.max(),median_mid=mid,best_mid=r.best_mid,lab_gbt=r.lab_gbt,day_ahead=r.day_ahead,static_constant=mid+c,static_context_ridge=mid+frozen.predict(x)[0],expanding_median=mid+h.residual.median(),recent3day_median=mid+recent.residual.median(),decay4day_median=mid+weighted_median(h.residual,w),recent3_same_hour=mid+same.residual.median() if len(same) else mid,expanding_context_ridge=mid+fit_ridge(h).predict(x)[0],half_recent3day=mid+.5*recent.residual.median(),last_trade=r.last_trade))
    p=pd.DataFrame(rows)
    models=['median_mid','best_mid','lab_gbt','day_ahead','static_constant','static_context_ridge','expanding_median','recent3day_median','decay4day_median','recent3_same_hour','expanding_context_ridge','half_recent3day']
    scores=[]
    for scope,ms in [('core',models),('including_last_trade',models+['last_trade'])]:
        a=p.dropna(subset=ms+['target']); e=a[ms].sub(a.target,axis=0).abs()
        for m in ms:
            diff=e.median_mid-e[m]; lo,hi=cluster_interval(diff,a.day,B=2000)
            scores.append(dict(checkpoint=check,scope=scope,model=m,n=len(a),n_days=a.day.nunique(),medae=e[m].median(),mae=e[m].mean(),median_paired_advantage=diff.median(),day_bootstrap_lo=lo,day_bootstrap_hi=hi))
    daily=z.groupby('day').agg(n=('residual','size'),median_residual=('residual','median'),mean_residual=('residual','mean'),median_mid=('median_mid','median'),median_target=(Y,'median')).reset_index(); daily['checkpoint']=check
    assoc=[]
    for period,a in [('train',train),('test',test)]:
        for f in ['best_gap','da_gap','median_spread','paper_scale','imbalance','median_mid','hour','n_trades']:
            assoc.append(dict(checkpoint=check,period=period,feature=f,n=len(a),spearman_rho=spearmanr(a[f],a.residual).statistic))
    return p,pd.DataFrame(scores),daily,pd.DataFrame(assoc)

def main():
    """Run the drift and sequential correction study."""
    ap=argparse.ArgumentParser(); ap.add_argument('--input',type=Path,default=ROOT/'results/followup/checkpoints.csv'); ap.add_argument('--out',type=Path,default=ROOT/'results/adaptive'); args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(args.input,parse_dates=['timestamp','gate_closure']); res=[experiment(prepare(d,c),c) for c in CHECKS]
    for i,name in enumerate(['predictions','scores','daily_residuals','associations']):pd.concat([r[i] for r in res],ignore_index=True).to_csv(args.out/f'{name}.csv',index=False)
    s=pd.concat([r[1] for r in res]); print(s[s.scope.eq('core')].round(3).to_string(index=False)); print(pd.concat([r[3] for r in res]).query("checkpoint=='legacy_open_5m'").round(3).to_string(index=False))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    daily=res[0][2]; dates=pd.to_datetime(daily.day.astype(str)); fig,ax=plt.subplots(figsize=(9,4)); ax.plot(dates,daily.median_residual,'o-',color='#333333',label='Daily median'); ax.axhline(0,color='black',lw=.8); ax.axvline(pd.Timestamp('2023-12-16'),ls='--',color='#666666',label='Test period begins'); ax.set(ylabel='Reference − median midpoint (€/MWh)',xlabel='Delivery date',title='OMIE: daily variation in early midpoint residual'); ax.legend(); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(args.out/'daily_residual.png',dpi=180); plt.close(fig)
    a=res[0][1].query("scope=='core'").sort_values('medae'); fig,ax=plt.subplots(figsize=(8,6)); y=np.arange(len(a)); ax.barh(y-.18,a.medae,.35,label='Median absolute error',color='#555555'); ax.barh(y+.18,a.mae,.35,label='Mean absolute error',color='#bbbbbb',edgecolor='#555555',hatch='//'); ax.set_yticks(y,a.model); ax.invert_yaxis(); ax.set(xlabel='Error (€/MWh)',title='Second-half OMIE: fixed and sequential corrections'); ax.legend(); fig.tight_layout(); fig.savefig(args.out/'adaptive_scores.png',dpi=180); plt.close(fig)
    (args.out/'metadata.json').write_text(json.dumps(dict(target=Y,checkpoints=CHECKS,train='delivery dates Dec 1–15',test='delivery dates Dec 16–31',online='Only gate_closure strictly earlier than prediction timestamp; assumes trades available immediately at closure. No model selection on holdout. Sequential estimators update with earlier test labels once available.',features=F,notes='Fixed exploratory settings; 3 observed delivery days, half-life 4 calendar days, Ridge alpha 20, shrinkage 0.5. Day-ahead availability assumed, publication timestamps not verified. Cumulative submissions. Same-sample core comparison; last-trade subset separate. Eight test days; exploratory paired day-bootstrap. Not independent validation after inspecting this month.'),indent=2)+'\n')
if __name__=='__main__':main()
