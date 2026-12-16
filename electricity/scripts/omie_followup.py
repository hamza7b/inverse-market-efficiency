"""Exact OMIE cutoffs, paired comparisons, chronological residual learning.
Uses only the merged December 2023 electricity folder; never overwrites prior results.
"""
from pathlib import Path
import argparse, zipfile, json
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.stats import wilcoxon
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
AREA = '10YES-REE------0'
FEATURES = [f'running_{side}_bid_quant_{q:02d}' for side in ('buyer','seller') for q in range(11)]
CORE = ['lab_gbt','stage_clean','stage_augmented','best_mid','median_mid','day_ahead']
ALL = CORE + ['last_trade','running_vwap']
WINDOWS = (15,30,60)
TARGETS = [(w,t,f'late_{w}m_spain_involved_{t}') for w in WINDOWS for t in ('vwap','median')]
Q = np.linspace(0,1,11)

def load_model(name):
    """Load a CatBoost model from electricity/models."""
    m = CatBoostRegressor(); m.load_model(str(ROOT/'models'/name)); return m

def lab_predict(model, x):
    """Apply a price model with the paper's row normalisation."""
    center = np.median(x,axis=1)
    scale = np.quantile(x,.65,axis=1)-np.quantile(x,.35,axis=1)
    scale = np.where(scale>1e-10,scale,1.)
    return center+scale*model.predict((x-center[:,None])/scale[:,None],thread_count=2)

def read_day(z,kind,day,cols):
    """Read one day's order or trade file from the OMIE archive."""
    return pd.read_csv(z.open(f'{kind}_{day}.1'),sep=';',skiprows=2,encoding='latin-1',dtype=str,usecols=cols)

def num(s):
    """Parse Spanish-format numbers."""
    return pd.to_numeric(s.str.replace('.','',regex=False).str.replace(',','.',regex=False),errors='coerce')

def safe_wilcoxon(d):
    """Wilcoxon p-value, 1 if there is nothing to test."""
    return float(wilcoxon(d).pvalue) if len(d) and np.any(d!=0) else 1.0

def cluster_interval(d,days,seed=20261212,B=5000):
    # Paired bootstrap of delivery days; keep all contracts within sampled days.
    """95% paired bootstrap interval of the median, resampling delivery days."""
    rng=np.random.default_rng(seed); days=np.asarray(days); d=np.asarray(d)
    groups=[d[days==k] for k in np.unique(days)]
    if len(groups)<2: return (np.nan,np.nan)
    v=[np.median(np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])) for _ in range(B)]
    return tuple(np.quantile(v,[.025,.975]))

def build(models):
    """Assemble features, references and predictions for every contract and checkpoint."""
    results=ROOT/'results'
    audit=pd.read_csv(results/'market_audit.csv',parse_dates=['first_observed_order','first_reported_spain_involved_trade'])
    late=pd.read_csv(results/'omie_late_intraday_matched.csv',parse_dates=['delivery_start_cet','gate_closure_cet'])
    da=pd.read_csv(results/'omie_day_ahead_matched.csv')[['contract_id','da_price_es_eur_per_mwh']]
    assert audit.contract_id.is_unique and late.contract_id.is_unique and da.contract_id.is_unique
    info=audit.merge(late,on=['contract_id','day','hour'],validate='one_to_one').merge(da,on='contract_id',validate='one_to_one')
    rows=[]; diagnostics=[]
    with zipfile.ZipFile(ROOT/'data/orders_202312.zip') as zo, zipfile.ZipFile(ROOT/'data/trades_202312.zip') as zt:
        for day,group in info.groupby('day'):
            o=read_day(zo,'orders',day,['Contrato','Zona','Agente','Unidad','Precio','Tipo oferta','Momento de envío'])
            t=read_day(zt,'trades',day,['Contrato','Zona compra','Zona venta','Precio','Cantidad','Momento casación'])
            contracts=group.contract_id.str.split('|',regex=False).str[1]
            o=o[o.Contrato.isin(contracts)&o.Zona.eq(AREA)].copy()
            t=t[t.Contrato.isin(contracts)&(t['Zona compra'].eq(AREA)|t['Zona venta'].eq(AREA))].copy()
            o['ts']=pd.to_datetime(o['Momento de envío'],dayfirst=True,format='mixed',errors='coerce'); o['p']=num(o.Precio); o['side']=o['Tipo oferta'].map({'C':'buyer','V':'seller'})
            o=o.dropna(subset=['ts','p','side','Agente','Unidad'])
            t['ts']=pd.to_datetime(t['Momento casación'],dayfirst=True,format='mixed',errors='coerce'); t['p']=num(t.Precio); t['q']=num(t.Cantidad)
            t=t.dropna(subset=['ts','p','q'])
            for a in group.itertuples(index=False):
                cid=a.contract_id; contract=cid.split('|')[1]
                oo=o[o.Contrato.eq(contract)].sort_values('ts',kind='mergesort'); tt=t[t.Contrato.eq(contract)].sort_values('ts',kind='mergesort')
                assert len(oo)==a.n_orders and len(tt)==a.n_reported_spain_involved_trades, cid
                first=oo.ts.iloc[0]; first_trade=tt.ts.iloc[0]; gate=a.gate_closure_cet
                assert first==a.first_observed_order and first_trade==a.first_reported_spain_involved_trade and tt.ts.max()<=gate, cid
                assert a.delivery_start_cet.day==pd.Timestamp(str(day)).day and a.delivery_start_cet.hour==a.hour, cid
                rules={f'open_{k}m':first+pd.Timedelta(minutes=k) for k in (1,5,15,60)}
                rules.update({f'rem_{k}m':gate-pd.Timedelta(minutes=k) for k in (15,30,60)})
                rules['legacy_open_5m']=first.ceil('5min')
                prior=oo[oo.ts<first_trade]
                if len(prior): rules['pretrade_last']=prior.ts.iloc[-1]
                # Calculate target window first observed trade to check equality at boundary.
                future={}
                for w in WINDOWS:
                    win=tt[tt.ts>=gate-pd.Timedelta(minutes=w)]
                    future[w]=win.ts.min()
                    for typ,val in [('vwap',(win.p*win.q).sum()/win.q.sum() if win.q.sum()>0 else np.nan),('median',win.p.median())]:
                        saved=getattr(a,f'late_{w}m_spain_involved_{typ}')
                        assert np.isclose(val,saved,equal_nan=True,atol=1e-8), (cid,w,typ,val,saved)
                for name,cut in rules.items():
                    if cut<first or cut>=gate: continue
                    observed=oo[oo.ts<=cut]; seen=tt[tt.ts<=cut]
                    b=observed.loc[observed.side.eq('buyer'),'p'].to_numpy(); s=observed.loc[observed.side.eq('seller'),'p'].to_numpy()
                    x=np.r_[np.quantile(b,Q) if len(b) else np.zeros(11),np.quantile(s,Q) if len(s) else np.zeros(11)]
                    row=dict(contract_id=cid,day=day,hour=a.hour,checkpoint=name,timestamp=cut,gate_closure=gate,first_order=first,first_trade=first_trade,n_trades=len(seen),n_bids=len(b),n_asks=len(s),both_sides=bool(len(b) and len(s)),day_ahead=a.da_price_es_eur_per_mwh,last_trade=seen.p.iloc[-1] if len(seen) else np.nan,running_vwap=(seen.p*seen.q).sum()/seen.q.sum() if seen.q.sum()>0 else np.nan,best_mid=(b.max()+s.min())/2 if len(b) and len(s) else np.nan,median_mid=(np.median(b)+np.median(s))/2 if len(b) and len(s) else np.nan,median_spread=np.median(s)-np.median(b) if len(b) and len(s) else np.nan,**dict(zip(FEATURES,x)))
                    for w,typ,col in TARGETS:
                        row[col]=getattr(a,col); row[f'future_{w}m']=bool(cut<=gate-pd.Timedelta(minutes=w) and pd.notna(future[w]) and future[w]>cut)
                    rows.append(row)
                diagnostics.append(dict(contract_id=cid,day=day,hour=a.hour,n_orders=len(oo),n_trades=len(tt),last_trade_minutes_before_delivery=(a.delivery_start_cet-tt.ts.max()).total_seconds()/60))
    d=pd.DataFrame(rows)
    x=d[FEATURES].to_numpy(); d['lab_gbt']=lab_predict(models[0],x)
    d['paper_scale']=np.quantile(x,.65,axis=1)-np.quantile(x,.35,axis=1)
    for name,model in zip(['stage_clean','stage_augmented'],models[1:]):
        d[name]=np.where(d.n_trades.eq(0),lab_predict(model,x),d.lab_gbt)
    return d,pd.DataFrame(diagnostics)

def verify_legacy(d,model):
    """Check that rebuilt features and predictions match the earlier saved results."""
    old=pd.read_csv(ROOT/'results/omie_stageaware_all_snapshots.csv',parse_dates=['timestamp'])
    x=old[FEATURES].to_numpy(); err=np.max(np.abs(lab_predict(model,x)-old.cep_original_eur_per_mwh))
    assert err<1e-7,err
    old=old[old['mode'].eq('all_submissions')]
    for check in ('legacy_open_5m','rem_30m','rem_15m','rem_60m'):
        z=d[d.checkpoint.eq(check)].merge(old,on=['contract_id','timestamp'],suffixes=('','_old'),validate='one_to_one')
        assert len(z)==d.checkpoint.eq(check).sum(),(check,len(z))
        for c in FEATURES: assert np.allclose(z[c],z[c+'_old'],atol=1e-8), (check,c)
        assert np.allclose(z.lab_gbt,z.cep_original_eur_per_mwh,atol=1e-8),check
    return float(err)

def robustness(d):
    """Errors for every checkpoint, reference window and scope."""
    rows=[]
    for check,g in d.groupby('checkpoint'):
        for w,typ,y in TARGETS:
            for scope,estimators in [('core',CORE),('all_including_trade',ALL)]:
                eligible=g[g[f'future_{w}m']].copy(); z=eligible.dropna(subset=[y]+estimators)
                r={'checkpoint':check,'window_min':w,'target':typ,'scope':scope,'n_available':len(g),'n_prospective':len(eligible),'n_matched':len(z),'n_days':z.day.nunique(),'n_pretrade':int(z.n_trades.eq(0).sum())}
                if len(z):
                    e=z[estimators].sub(z[y],axis=0).abs(); r.update({f'medae_{k}':e[k].median() for k in estimators}); r['median_mid_wins_medae']=bool(e.median_mid.median()<e.lab_gbt.median()); r['best_mid_wins_medae']=bool(e.best_mid.median()<e.lab_gbt.median())
                    diff=e.lab_gbt-e.median_mid; r.update(median_mid_advantage=float(diff.median()),p_wilcoxon=safe_wilcoxon(diff),gap_eur=float((z[y]-z.median_mid).median()),gap_pct=float((100*(z[y]-z.median_mid)/z[y].abs().replace(0,np.nan)).median()),n_nonzero_reference=int(z[y].ne(0).sum()))
                rows.append(r)
    return pd.DataFrame(rows)

def weighted_median(x,w):
    """Median of x with weights w."""
    order=np.argsort(x); x=np.asarray(x)[order]; w=np.asarray(w)[order]
    return float(x[np.searchsorted(np.cumsum(w),w.sum()/2)])

def learn(d):
    # Fit independently at each checkpoint; no hyperparameter tuning on December 16–31.
    # Primary comparison at legacy_open_5m, exact open_5m is sensitivity.
    """Fit corrections on the first half of December and test on the second."""
    y='late_30m_spain_involved_vwap'; summaries=[]; predictions=[]; coefficients=[]
    for check in ['legacy_open_5m','open_5m','open_1m','open_15m','open_60m','rem_30m']:
        z=d[d.checkpoint.eq(check)&d.future_30m].dropna(subset=[y,'median_mid','lab_gbt','median_spread']).copy()
        train=z[z.day<=20231215].copy(); test=z[z.day>=20231216].copy()
        if min(len(train),len(test))<5: continue
        assert train.gate_closure.max()<test.timestamp.min(),check
        r=train[y]-train.median_mid; s=train.median_spread.to_numpy(); nz=np.abs(s)>1e-10
        c=float(r.median()); beta=weighted_median(r.to_numpy()[nz]/s[nz],np.abs(s[nz])) if nz.any() else 0.
        ps=train.paper_scale.to_numpy(); valid=ps>1e-10
        beta_scale=weighted_median(r.to_numpy()[valid]/ps[valid],ps[valid]) if valid.any() else 0.
        # Same information for the direct and residual learners; fixed, deliberately small models.
        f=FEATURES; X=train[f]; Xt=test[f]
        preds={'median_mid':test.median_mid,'lab_gbt':test.lab_gbt,'constant':test.median_mid+c,'spread':test.median_mid+beta*test.median_spread,'paper_scale_correction':test.median_mid+beta_scale*test.paper_scale,'day_ahead':test.day_ahead,'best_mid':test.best_mid}
        ridge=make_pipeline(StandardScaler(),Ridge(alpha=10.)); ridge.fit(X,r); preds['residual_ridge']=test.median_mid+ridge.predict(Xt)
        for kind,target in [('direct_gbt',train[y]),('residual_gbt',r)]:
            m=CatBoostRegressor(iterations=100,depth=3,learning_rate=.03,loss_function='MAE',random_seed=42,verbose=False,thread_count=2,allow_writing_files=False)
            m.fit(X,target); p=m.predict(Xt); preds[kind]=p+(test.median_mid if kind=='residual_gbt' else 0)
        out=test[['contract_id','day','checkpoint','timestamp',y]].copy(); out['last_trade']=test.last_trade; out['running_vwap']=test.running_vwap
        for k,p in preds.items():out[k]=np.asarray(p)
        predictions.append(out)
        coefficients.append(dict(checkpoint=check,n_train=len(train),n_test=len(test),train_days=train.day.nunique(),test_days=test.day.nunique(),constant=c,beta=beta,beta_paper_scale=beta_scale,train_gap_eur=r.median(),test_gap_eur=(test[y]-test.median_mid).median()))
        for scope,ests in [('core',list(preds)),('all_including_trade',list(preds)+['last_trade','running_vwap'])]:
            a=out.dropna(subset=ests+[y]); e=a[ests].sub(a[y],axis=0).abs()
            if not len(a):continue
            for k in ests:
                diff=e.median_mid-e[k]; lo,hi=cluster_interval(diff,a.day,B=2000)
                summaries.append(dict(checkpoint=check,scope=scope,model=k,n_train=len(train),n_test=len(a),n_test_days=a.day.nunique(),medae=e[k].median(),mae=e[k].mean(),median_paired_advantage=diff.median(),day_bootstrap_lo=lo,day_bootstrap_hi=hi,p_wilcoxon=safe_wilcoxon(diff)))
    return pd.DataFrame(summaries),pd.concat(predictions,ignore_index=True),pd.DataFrame(coefficients)

def main():
    """Run the follow-up analyses and save tables and metadata."""
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=ROOT/'results/followup'); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    models=[load_model(n) for n in ('original_full_lab_baseline.cbm','early_clean_lab.cbm','early_augmented_lab.cbm')]
    d,diagnostics=build(models); err=verify_legacy(d,models[0]); rob=robustness(d); scores,pred,coefs=learn(d)
    for name,frame in [('checkpoints',d),('contract_audit',diagnostics),('robustness',rob),('learning_scores',scores),('learning_predictions',pred),('learning_coefficients',coefs)]: frame.to_csv(a.out/f'{name}.csv',index=False)
    metadata=dict(contracts=int(d.contract_id.nunique()),days=int(d.day.nunique()),first_half_contracts=int(d[d.day<=20231215].contract_id.nunique()),second_half_contracts=int(d[d.day>=20231216].contract_id.nunique()),legacy_prediction_max_error=err,selection='16 odd-numbered December days x six delivery-start hours (02,06,10,14,18,22) plus four prior pilot contracts: Dec 1/4/7 at 16:00, Dec 10 at 20:00',second_month='not present in supplied data',checkpoint='Exact elapsed minutes from first observed Spanish order; legacy_open_5m is first 5-minute clock tick. pretrade_last is retrospective diagnostic.',targets='Last 15/30/60 min before gate closure; Spain-involved trades. Excludes comparisons with overlapping target window or same-timestamp target trade.',gap_percent='Median of 100*(reference-midpoint)/abs(reference) over nonzero references; EUR/MWh signed gap computed over all matched contracts.',features='Cumulative submissions, not active book; unweighted quantiles; spread = median ask - median bid (can be negative); paper_scale = combined Q65 - Q35. Both correction coefficients fitted by absolute loss on training data only.',uncertainty='Exploratory paired delivery-day bootstrap for median paired error improvement, not difference of medians; few held-out days. Wilcoxon at contract level descriptive, not adjusted for day dependence/multiple testing.')
    (a.out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2)); print(coefs.to_string(index=False)); print(scores[(scores.checkpoint=='legacy_open_5m')&(scores.scope=='core')].to_string(index=False)); print(rob[(rob.scope=='core')&(rob.window_min==30)&(rob.target=='vwap')].to_string(index=False))

if __name__=='__main__': main()
