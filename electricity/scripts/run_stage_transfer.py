"""OMIE Dec 2023 stage-aware CEP transfer: original versus early specialists.

Real OMIE trading records lack latent equilibrium price ground truth. Output
sensitivity diagnostics, not transfer accuracy. Incomplete order lifecycle means
price-quantile features are proxy representations, not a live orderbook.
"""
from __future__ import annotations
import json, sys, time, argparse, zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import catboost as cb

P=argparse.ArgumentParser()

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

P.add_argument(
    '--orders', type=Path,
    default=ROOT / 'data/orders_202312.zip'
)
P.add_argument(
    '--trades', type=Path,
    default=ROOT / 'data/trades_202312.zip'
)
P.add_argument(
    '--repo', type=Path,
    default=ROOT.parent / 'inverse_experimental_markets-main'
)
P.add_argument(
    '--baseline', type=Path,
    default=ROOT / 'models/original_full_lab_baseline.cbm'
)
P.add_argument(
    '--out', type=Path,
    default=ROOT / 'results'
)
A = P.parse_args()
O = A.out.resolve()
O.mkdir(parents=True, exist_ok=True)

A.repo = A.repo.resolve()
sys.path.insert(0, str(A.repo))

from feather_readonly import read_feather
pd.read_feather=read_feather
_origquery=pd.DataFrame.query
def query_compat(self,expr,*a,**kw):
 """DataFrame.query with the python engine, for the paper's loading code."""
 kw.setdefault('engine','python');kw['level']=kw.get('level',0)+1
 return _origquery(self,expr,*a,**kw)
pd.DataFrame.query=query_compat
from scripts import lin_eval as author
from data_helpers.preprocessors.scalers import normalize_feats,normalize_other,denormalize_feats
T=time.monotonic();Q=np.linspace(0.,1.,11)
AREA='10YES-REE------0'
# A prespecified day/hour grid spanning weekdays and weekends, with all four prior-pilot contracts added.
days=[1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31]
hours=[2,6,10,14,18,22]
planned={(d,h) for d in days for h in hours}|{(1,16),(4,16),(7,16),(10,20)}
selected=defaultdict(set)
for d,h in sorted(planned):
 dt=pd.Timestamp(year=2023,month=12,day=d); end=dt+pd.Timedelta(hours=h+1)
 contract=f'{dt:%Y%m%d} {h:02d}:00-{end:%Y%m%d %H:%M}'
 selected[dt.strftime('%Y%m%d')].add(contract)

def read_archive_day(z,kind,day):
 """Read one day's file from an OMIE archive."""
 df=pd.read_csv(z.open(f'{kind}_{day}.1'),sep=';',skiprows=2,encoding='latin-1',dtype=str,low_memory=False)
 return df.loc[:,~df.columns.str.startswith('Unnamed')].dropna(subset=['Contrato']).copy()

def conv_num(series):
 """Parse Spanish-format numbers."""
 return pd.to_numeric(series.astype('string').str.replace('.','',regex=False).str.replace(',','.',regex=False),errors='coerce')

lab=author.load_ikica();fc=author.feature_cols(lab);assert len(fc)==22
X=lab[fc].to_numpy(float); y=lab.ce_round.to_numpy(float)
early=lab.n_unique_deals_round.eq(0).to_numpy(); n_early=int(early.sum())

def fit(x,labels):
 """Fit the small quantile CatBoost price model."""
 xn,med,sca=normalize_feats(x,author.MIN_Q,author.MAX_Q)
 yn=normalize_other(labels[:,None],med,sca).ravel()
 model=cb.CatBoostRegressor(iterations=3,depth=3,learning_rate=.01,max_leaves=10,
  boost_from_average=True,loss_function='Quantile',grow_policy='Lossguide',task_type='CPU',verbose=False)
 model.fit(xn,yn,verbose=False)
 return model

def predict(model,x):
 """Predict prices and return them with the normalised features."""
 xn,med,sca=normalize_feats(x,author.MIN_Q,author.MAX_Q)
 pred=model.predict(xn)
 return denormalize_feats(np.asarray(pred).reshape(-1,1),med,sca).ravel(),xn

base=cb.CatBoostRegressor();base.load_model(str(A.baseline))
clean=fit(X[early],y[early]);clean.save_model(str(O/'early_clean_lab.cbm'))
print('Lab models ready: total',len(lab),'early',n_early,flush=True)
# Reconstruct the author's 22 quantiles under participant masking for augmented early specialist.
# Original laboratory feature match also guards against a mismatched source/feature definition.
raw=pd.read_csv(A.repo/'data/Data.csv').drop_duplicates()
mx=lab.groupby(['treatment','game','round'],as_index=False)['time'].max()
raw=raw.merge(mx,on=['treatment','game','round'],suffixes=('','_max'))
raw=raw[raw.time<=raw.time_max].sort_values(['treatment','game','round','time','id'],kind='mergesort').reset_index(drop=True)
rgs={k:(d.time.to_numpy(),d.id.to_numpy(),d.bid.to_numpy(float),d.side.eq('Buyer').to_numpy()) for k,d in raw.groupby(['treatment','game','round'],sort=False)}
tgs=lab.groupby(['treatment','game','round'],sort=False).indices
snap_time=lab.time.to_numpy()

def reconstruct(rate,seed):
 """Order-book quantiles with a share of traders hidden."""
 rng=np.random.default_rng(seed);out=np.zeros_like(X)
 for key,inds in tgs.items():
  ts,ids,p,buy=rgs[key];uniq=np.unique(ids)
  hidden=uniq[rng.random(len(uniq))<rate] if rate else np.array([],dtype=uniq.dtype)
  vis=~np.isin(ids,hidden)
  b={};s={};j=0
  for ix in inds:
   now=snap_time[ix]
   while j<len(ts) and ts[j]<=now:
    if vis[j]: (b if buy[j] else s)[ids[j]]=p[j]
    j+=1
   if b:out[ix,:11]=np.quantile(list(b.values()),Q)
   if s:out[ix,11:]=np.quantile(list(s.values()),Q)
 return out

aug_views=[X[early]]
for rate,seed in [(.25,191),(.25,193),(.5,197),(.5,199)]:
 augmented=reconstruct(rate,seed)
 aug_views.append(augmented[early]);print('Constructed augmented early',rate,seed,round(time.monotonic()-T),flush=True)
aug=fit(np.concatenate(aug_views),np.tile(y[early],5));aug.save_model(str(O/'early_augmented_lab.cbm'))
print('Augmented lab specialist fitted',round(time.monotonic()-T),flush=True)

records=[];market_audits=[];bad_orders=0;bad_trades=0
for day,contracts in selected.items():
 with zipfile.ZipFile(A.orders) as zo,zipfile.ZipFile(A.trades) as zt:
  oo=read_archive_day(zo,'orders',day);tt=read_archive_day(zt,'trades',day)
 oo=oo.loc[oo.Contrato.isin(contracts)&oo.Zona.eq(AREA)].copy()
 tt=tt.loc[tt.Contrato.isin(contracts)&(tt['Zona compra'].eq(AREA)|tt['Zona venta'].eq(AREA))].copy()
 oo['timestamp']=pd.to_datetime(oo['Momento de envío'],dayfirst=True,format='mixed',errors='coerce')
 tt['timestamp']=pd.to_datetime(tt['Momento casación'],dayfirst=True,format='mixed',errors='coerce')
 oo['price']=conv_num(oo.Precio);tt['price']=conv_num(tt.Precio)
 oo['side']=oo['Tipo oferta'].map({'C':'buyer','V':'seller'})
 is_valid=oo[['timestamp','price','side','Agente','Unidad']].notna().all(axis=1)
 bad_orders+=int((~is_valid).sum());oo=oo[is_valid].copy()
 ok=tt[['timestamp','price']].notna().all(axis=1)
 bad_trades+=int((~ok).sum());tt=tt[ok].copy()
 for contract in sorted(contracts):
  o=oo[oo.Contrato.eq(contract)].sort_values('timestamp',kind='mergesort')
  t=tt[tt.Contrato.eq(contract)].sort_values('timestamp',kind='mergesort')
  if len(o)<10:continue
  otime=o.timestamp.to_numpy('datetime64[ns]');oprice=o.price.to_numpy(float);oside=o.side.to_numpy();agent=o.Agente.to_numpy();unit=o.Unidad.to_numpy()
  tt_arr=t.timestamp.to_numpy('datetime64[ns]')
  first_order=otime[0];first_trade=tt_arr[0] if len(t) else np.datetime64('NaT')
  endstamp=otime[-1]
  # Regular observation grid starts at/after the first visible order (no pre-first-order leakage).
  grid=pd.date_range(pd.Timestamp(first_order).ceil('5min'),pd.Timestamp(endstamp).floor('5min'),freq='5min').to_numpy('datetime64[ns]')
  # Event-timed pretrade snapshots are stratified by the *observed* first-trade timestamp.
  # This targeted retrospective sample is not a deployable fixed-cadence monitoring rule.
  earlier=(otime<first_trade) if len(t) else np.ones(len(otime),dtype=bool)
  early_times=np.unique(otime[earlier]);
  if len(early_times)>30:
   early_times=early_times[np.unique(np.round(np.linspace(0,len(early_times)-1,30)).astype(int))]
  # Grid and early snapshots are separate analysis strata; avoid counting the same time twice.
  cutoffs=np.union1d(grid,early_times)
  if not len(cutoffs):continue
  key_codes=list(zip(oside,agent,unit));bid=[];ask=[];latest_b={};latest_s={};cur=0
  for cutoff in cutoffs:
   while cur<len(otime) and otime[cur]<=cutoff:
    if oside[cur]=='buyer':
     bid.append(oprice[cur]);latest_b[(agent[cur],unit[cur])]=oprice[cur]
    else:
     ask.append(oprice[cur]);latest_s[(agent[cur],unit[cur])]=oprice[cur]
    cur+=1
   if not cur:continue
   ntrades=int(np.searchsorted(tt_arr,cutoff,side='right')) if len(tt_arr) else 0
   phase='before_first_trade' if ntrades==0 else 'after_first_trade'
   snapshot_type='regular_5min' if np.isin(cutoff,grid) else 'early_order_event'
   for mode in ['all_submissions','latest_participant_unit']:
    b=bid if mode=='all_submissions' else list(latest_b.values());s=ask if mode=='all_submissions' else list(latest_s.values())
    vec=np.r_[np.quantile(b,Q) if b else np.zeros(11),np.quantile(s,Q) if s else np.zeros(11)]
    records.append({'contract_id':AREA+'|'+contract,'timestamp':pd.Timestamp(cutoff),'mode':mode,'snapshot_type':snapshot_type,
      'phase':phase,'n_spain_involved_trades_to_date':ntrades,'n_order_records_to_date':cur,
      'n_visible_buyer_submissions_to_date':len(bid),'n_visible_seller_submissions_to_date':len(ask),
      'n_visible_buyer_units':len(latest_b),'n_visible_seller_units':len(latest_s),
      **dict(zip(fc,vec))})
  market_audits.append({'contract_id':AREA+'|'+contract,'day':day,'hour':int(contract[9:11]),'n_orders':len(o),'n_reported_spain_involved_trades':len(t),
   'first_observed_order':str(pd.Timestamp(first_order)),'first_reported_spain_involved_trade':str(pd.Timestamp(first_trade)) if len(t) else '',
   'minutes_order_to_first_trade':round((first_trade-first_order)/np.timedelta64(1,'m'),4) if len(t) else np.nan,
   'n_5min_snapshots':len(grid),'n_early_event_timestamps':len(early_times),'first_trade_observed_in_file':bool(len(t))})
 print('Parsed day',day,'markets',len(market_audits),'snapshots',len(records)//2,'elapsed',round(time.monotonic()-T,1),flush=True)

frame=pd.DataFrame.from_records(records)
if frame.empty:raise ValueError('No qualifying markets')
for mode in ['all_submissions','latest_participant_unit']:
 mask=frame['mode'].eq(mode)
 v=frame.loc[mask,fc].to_numpy(float)
 p0,nx=predict(base,v);pe,_=predict(clean,v);pa,_=predict(aug,v)
 em=frame.loc[mask,'phase'].eq('before_first_trade').to_numpy()
 frame.loc[mask,'cep_original_eur_per_mwh']=p0
 frame.loc[mask,'cep_early_clean_gated_eur_per_mwh']=np.where(em,pe,p0)
 frame.loc[mask,'cep_early_augmented_gated_eur_per_mwh']=np.where(em,pa,p0)
 frame.loc[mask,'abs_earlyclean_minus_original_eur_mwh']=np.abs(np.where(em,pe,p0)-p0)
 frame.loc[mask,'abs_earlyaug_minus_original_eur_mwh']=np.abs(np.where(em,pa,p0)-p0)
 xlab,_m,_s=normalize_feats(X,author.MIN_Q,author.MAX_Q)
 bounds=np.percentile(xlab,[1,99],axis=0)
 frame.loc[mask,'outside_lab_p01_p99_any'] = ((nx<bounds[0])|(nx>bounds[1])).any(axis=1)
 frame.loc[mask,'outside_lab_p01_p99_fraction'] = ((nx<bounds[0])|(nx>bounds[1])).mean(axis=1)
 frame.loc[mask,'max_abs_normalized_feature']=np.abs(nx).max(axis=1)

frame.to_csv(O/'omie_stageaware_all_snapshots.csv',index=False)
pivot=frame.pivot(index=['contract_id','timestamp','snapshot_type','phase'],columns='mode',values='cep_original_eur_per_mwh').reset_index()
pivot['abs_original_representation_gap_eur_mwh']=(pivot['all_submissions']-pivot['latest_participant_unit']).abs()
pivot.to_csv(O/'matched_representation_gaps.csv',index=False)
market_df=pd.DataFrame(market_audits);market_df.to_csv(O/'market_audit.csv',index=False)
summary=[]
for (mode,typ,phase),z in frame.groupby(['mode','snapshot_type','phase']):
 summary.append({'mode':mode,'snapshot_type':typ,'phase':phase,'snapshots':len(z),'n_contracts':z.contract_id.nunique(),
   'median_original_cep':float(z.cep_original_eur_per_mwh.median()),'median_abs_early_clean_change':float(z.abs_earlyclean_minus_original_eur_mwh.median()),
   'p90_abs_early_clean_change':float(z.abs_earlyclean_minus_original_eur_mwh.quantile(.9)),
   'median_abs_early_aug_change':float(z.abs_earlyaug_minus_original_eur_mwh.median()),
   'p90_abs_early_aug_change':float(z.abs_earlyaug_minus_original_eur_mwh.quantile(.9)),
   'fraction_any_lab_range_exceeded':float(z.outside_lab_p01_p99_any.mean()),
   'fraction_predictions_change_clean_gt1eur':float((z.abs_earlyclean_minus_original_eur_mwh>1).mean()),
   'fraction_predictions_change_aug_gt1eur':float((z.abs_earlyaug_minus_original_eur_mwh>1).mean())})
pd.DataFrame(summary).to_csv(O/'stratified_summary.csv',index=False)
by_market=frame.groupby(['contract_id','mode','snapshot_type','phase'],as_index=False).agg(n_snapshots=('timestamp','size'),
 median_original=('cep_original_eur_per_mwh','median'),
 median_abs_clean_change=('abs_earlyclean_minus_original_eur_mwh','median'),
 mean_abs_clean_change=('abs_earlyclean_minus_original_eur_mwh','mean'),
 median_abs_aug_change=('abs_earlyaug_minus_original_eur_mwh','median'),
 fraction_ood=('outside_lab_p01_p99_any','mean'))
by_market.to_csv(O/'per_market_summary.csv',index=False)
summarymeta={'number_markets':len(market_df),'days':len(selected),'hours_per_selected_day':hours,'additional_pilot_contracts':4,
 'lab_training_snapshots':len(lab),'lab_early_snapshots':n_early,'n_feature_cols':len(fc),'features':fc,'total_field_snapshot_mode_rows':len(frame),
 'unique_snapshots':len(frame)//2,'bad_source_order_records_removed':bad_orders,'bad_source_trade_records_removed':bad_trades,
 'first_trade_marker':'Earliest OMIE trade record involving the Spanish bidding area within the same delivery contract; not verified full market trade stream',
 'early_event_sampling':'Up to 30 distinct submitted-order timestamps before first recorded Spain-involved trade; retrospectively focused diagnostic only',
 'regular_grid':'5 minutes after earliest observed order through final observed order per contract',
 'post_trade':'Specialist switched off, prediction identical to author baseline',
 'field_ground_truth':'Unavailable; no CEP prediction accuracy claims can be made',
 'prices':'EUR/MWh','timezone':'Source local naive timestamps; December Spain CET',
 'baseline_origin':'Original authors grid search, full lab model saved from previous author-matched experiment',
 'early_clean_model':'Original CatBoost fixed hyperparameters, training only n_unique_deals_round==0',
 'early_augmented_model':'Same fixed hyperparameters, trained on clean + four masking views of early lab snapshots',
 'limitations':['Public order records not full active orderbook','Submission quantiles are proxy representations','Participant identities/strategies differ from laboratory','Event-timed pre-trade sample is conditioned on first-trade time: descriptive, not deployable snapshot sampling','No causal or accuracy inference from prediction differences'],
 'elapsed_seconds':round(time.monotonic()-T,1)}
(O/'metadata.json').write_text(json.dumps(summarymeta,indent=2),encoding='utf8')
print('FINAL SUMMARY:',json.dumps({'n_markets':len(market_df),'n_snapshots':len(frame)//2,'median_first_trade_min':market_df.minutes_order_to_first_trade.median(),'n_with_early_event':(market_df.n_early_event_timestamps>0).sum(),'summary':summary},indent=2),flush=True)
