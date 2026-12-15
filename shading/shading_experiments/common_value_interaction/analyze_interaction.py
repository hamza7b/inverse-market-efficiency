"""Summarize saved paired Hamza-simulator experiment without retraining."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'common_value_shading_package'
OUT=ROOT/'analysis'
OUT.mkdir(exist_ok=True)
frames=[]
for tot, sub in [(0.40,'results'),(0.04,'results_total_0.040')]:
    f=pd.read_csv(SRC/sub/'market_metrics.csv')
    f['total_shading']=tot
    frames.append(f)
d=pd.concat(frames,ignore_index=True)
d=d[d.feedback.eq(True)].copy()
assert set(d.market_id.nunique() for _,d in d.groupby(['total_shading','lambda_common','delta_shade']))=={24}
assert d.shape[0] == 24*5*5*2
# Direct comparison is per-market matched: positive means GBT more accurate than midpoint.
d['normalized_asymmetry']=(d.delta_shade/d.total_shading).round(5)
d['canonical_advantage_pp']=d.mdape_revealed_mid-d.mdape_gbt_canonical100
d['combined_advantage_pp']=d.mdape_revealed_mid-d.mdape_gbt_combined100
d['combined_vs_canonical_pp']=d.mdape_gbt_canonical100-d.mdape_gbt_combined100
summary=d.groupby(['total_shading','lambda_common','delta_shade']).agg(
    n_markets=('market_id','size'),
    mean_cep_minus_mid=('median_bias','mean'),
    median_mid_ape=('mdape_revealed_mid','median'),
    median_gbt_ape=('mdape_gbt_canonical100','median'),
    median_combined_ape=('mdape_gbt_combined100','median'),
    avg_canonical_advantage_pp=('canonical_advantage_pp','mean'),
    median_canonical_advantage_pp=('canonical_advantage_pp','median'),
    win_fraction_canonical=('canonical_advantage_pp',lambda x:(x>0).mean()),
    avg_combined_advantage_pp=('combined_advantage_pp','mean'),
    win_fraction_combined=('combined_advantage_pp',lambda x:(x>0).mean()),
    trade_fraction=('max_n_trades',lambda x:(x>0).mean()),
    median_resting_availability=('resting_availability','median'),
    median_eq_quantity=('eq_quantity','median'),
    median_ce_interval_width=('ce_width','median'),
).reset_index()
summary.to_csv(OUT/'interaction_grid.csv',index=False)

# Pre-specified symmetric level and endpoint shading contrasts.
sym=summary[np.isclose(summary.delta_shade,0)].copy()
sym.to_csv(OUT/'symmetric_shading_summary.csv',index=False)
# Pair by base market, across total shading; make sure market_id refers same base market.
key=['market_id','lambda_common','normalized_asymmetry']
a=d[d.total_shading==.4].set_index(key)
b=d[d.total_shading==.04].set_index(key)
assert a.index.is_unique and b.index.is_unique and set(a.index)==set(b.index)
paired=(a[['canonical_advantage_pp','combined_advantage_pp','median_bias','max_n_trades']]-b[['canonical_advantage_pp','combined_advantage_pp','median_bias','max_n_trades']]).reset_index()
paired.rename(columns={c:c+'_40minus4' for c in ['canonical_advantage_pp','combined_advantage_pp','median_bias','max_n_trades']},inplace=True)
paired.to_csv(OUT/'paired_total_shading_changes.csv',index=False)

# Bootstrap over base-market draws, preserving all factorial conditions within each draw.
rng=np.random.default_rng(80826)
rows=[]
for total in [0.04,0.40]:
    for lam in sorted(d.lambda_common.unique()):
        z=d[(d.total_shading==total)&np.isclose(d.lambda_common,lam)]
        lo=z[np.isclose(z.normalized_asymmetry,-.75)].set_index('market_id')['median_bias']
        hi=z[np.isclose(z.normalized_asymmetry,.75)].set_index('market_id')['median_bias']
        assert set(lo.index)==set(hi.index)
        delta=(hi-lo).sort_index().to_numpy()
        res=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(axis=1)
        rows.append({'total_shading':total,'lambda_common':lam,'n_markets':len(delta),
            'mean_paired_endpoint_bias_shift':delta.mean(),'minimum_individual_shift':delta.min(),
            'positive_fraction':(delta>0).mean(),
            'bootstrap_mean_ci_lower':np.quantile(res,.025),'bootstrap_mean_ci_upper':np.quantile(res,.975)})
contrast=pd.DataFrame(rows)
contrast.to_csv(OUT/'paired_asymmetry_contrast.csv',index=False)

for total in [0.04,0.40]:
    sub=summary[summary.total_shading==total]
    vals=sub.assign(normalized_asymmetry=lambda x:x.delta_shade/x.total_shading).pivot(index='lambda_common',columns='normalized_asymmetry',values='median_canonical_advantage_pp')
    fig,ax=plt.subplots(figsize=(8,5.5))
    lim=np.nanmax(np.abs(vals.values))
    im=ax.imshow(vals.values,origin='lower',aspect='auto',cmap='coolwarm',vmin=-lim,vmax=lim)
    ax.set_xticks(np.arange(len(vals.columns)),[f'{v*100:+.0f} pp' for v in vals.columns])
    ax.set_yticks(np.arange(len(vals.index)),[f'{v*100:.0f}%' for v in vals.index])
    ax.set_xlabel('(Buyer shading minus seller shading) / total shading')
    ax.set_ylabel('Common-value weight')
    ax.set_title(f'GBT advantage over revealed midpoint, total shading {total:.0%}\nmedian paired market error difference (positive = GBT better)')
    for i in range(len(vals.index)):
        for j in range(len(vals.columns)):
            ax.text(j,i,f'{vals.values[i,j]:+.1f}',ha='center',va='center',fontsize=9)
    fig.colorbar(im,ax=ax,label='Midpoint error minus GBT error (percentage points)')
    fig.tight_layout();fig.savefig(OUT/f'gbt_advantage_heatmap_{int(total*100):02d}pct.png',dpi=170);plt.close(fig)

fig,ax=plt.subplots(figsize=(8,5))
for total in [0.04,0.40]:
    z=sym[sym.total_shading==total].sort_values('lambda_common')
    ax.plot(z.lambda_common*100,z.trade_fraction*100,marker='o',label=f'Total shading {total:.0%}')
ax.set_ylim(-5,105)
ax.set_xlabel('Common-value weight (%)');ax.set_ylabel('Simulated markets with at least one trade (%)')
ax.set_title('Trade feasibility changes with both common values and shading')
ax.legend();fig.tight_layout();fig.savefig(OUT/'trade_rate_interaction.png',dpi=170);plt.close(fig)
print('DONE',d.shape,summary.shape)
print('symmetric:\n',sym[['total_shading','lambda_common','trade_fraction','median_mid_ape','median_gbt_ape','median_combined_ape','median_canonical_advantage_pp']].to_string(index=False))
print('contrast:\n',contrast.to_string(index=False))
