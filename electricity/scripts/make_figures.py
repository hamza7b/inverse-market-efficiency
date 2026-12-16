"""Draw the electricity figures from the saved result tables."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent.parent / 'results';p.mkdir(exist_ok=True)
a=pd.read_csv(p/'omie_stageaware_all_snapshots.csv',parse_dates=['timestamp'])
m=pd.read_csv(p/'market_audit.csv')
# 1: first trade lag from earliest submitted order
v=m.minutes_order_to_first_trade.to_numpy(float)
bins=[-1e-8,1,5,30,np.inf];labels=['<1 min','1–5 min','5–30 min','≥30 min']
ct=np.histogram(v,bins=bins)[0]
fig,ax=plt.subplots(figsize=(7.8,4.4));bars=ax.bar(labels,ct,color='0.55',edgecolor='0.15',hatch='///')
for bar,n in zip(bars,ct): ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.8,str(n),ha='center',fontsize=11)
ax.set_ylim(0,max(ct)*1.19);ax.set_ylabel('Delivery contracts');ax.set_title('Time from first submitted order to first Spain-involved trade')
fig.tight_layout();fig.savefig(p/'first_trade_lag_bins.png',dpi=180);plt.close(fig)
# 2: pretrade model sensitivity by quote-side availability
b=a[(a['mode']=='all_submissions')&(a.snapshot_type=='early_order_event')].copy()
b['availability']=np.where((b.n_visible_buyer_submissions_to_date>0)&(b.n_visible_seller_submissions_to_date>0),'Both sides observed','One side absent')
fig,ax=plt.subplots(figsize=(8.2,4.6))
data=[b.loc[b.availability==x,'abs_earlyclean_minus_original_eur_mwh'] for x in ['Both sides observed','One side absent']]
ax.boxplot(data,showfliers=False,patch_artist=True,boxprops=dict(facecolor='0.84'),medianprops=dict(color='black',linewidth=2))
ax.set_xticks([1,2],['Both sides observed','One side absent']);ax.set_ylabel('Absolute clean-specialist minus original CEP (€/MWh)');ax.set_title('Pre-trade specialist sensitivity to incomplete quotes')
ax.text(.98,.95,'Boxes: 25th–75th percentiles; whiskers: 1.5×IQR\nOutliers omitted from drawing',transform=ax.transAxes,ha='right',va='top',fontsize=9)
fig.tight_layout();fig.savefig(p/'early_shift_by_quote_coverage.png',dpi=180);plt.close(fig)
# 3: example with first trade delayed ~30 min
ex='10YES-REE------0|20231201 14:00-20231201 15:00'
q=a[(a.contract_id==ex)&(a['mode']=='all_submissions')].copy().sort_values('timestamp')
start=q.timestamp.min();tr=pd.to_datetime(m.loc[m.contract_id.eq(ex),'first_reported_spain_involved_trade'].iloc[0]);q=q[q.timestamp<=tr+pd.Timedelta(minutes=60)]
fig,ax=plt.subplots(figsize=(10,4.8))
ax.plot(q.timestamp,q.cep_original_eur_per_mwh,'-',linewidth=1.9,label='Original lab model')
ax.plot(q.timestamp,q.cep_early_clean_gated_eur_per_mwh,'--',linewidth=1.5,label='Stage-aware: early clean')
ax.plot(q.timestamp,q.cep_early_augmented_gated_eur_per_mwh,':',linewidth=2.2,label='Stage-aware: early augmented')
ax.axvline(tr,color='0.3',linestyle='-.',linewidth=1.2,label='First recorded trade')
ax.set_title('Illustrative contract: December 1, 14:00–15:00 delivery')
ax.set_xlabel('Trading time (local CET, 2023)');ax.set_ylabel('Predicted CEP (€/MWh)')
ax.legend(fontsize=9);fig.autofmt_xdate();fig.tight_layout();fig.savefig(p/'example_stage_gating.png',dpi=180);plt.close(fig)
print('created plots:',[x.name for x in p.glob('*.png')]);print('Lag bins',dict(zip(labels,ct)))
