#!/usr/bin/env python3
"""Paired 20-seed shading sweep, with both midpoint definitions and feature export."""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
SIM=HERE.parents[1]
PKG=HERE/'common_value_shading_package'
RUN=PKG/'run_common_shading.py'
SOURCE=PKG/'source_lab_data.csv'
MODELS=['gbt_paper3','gbt_canonical100','gbt_combined100']
BASES=['revealed_mid','median_quantile_mid']
KEYS=['total_shading','lambda_common','asymmetry','feedback']

def digest(path):
 """SHA-256 of a file."""
 return hashlib.sha256(path.read_bytes()).hexdigest()

def batch_metrics(path):
    """Errors and advantages per market for one feature batch."""
    d=pd.read_csv(path)
    d['median_quantile_mid']=d.feature_median+d.feature_scale*(d.canonical_buy_q05+d.canonical_sell_q05)/2
    d['target_median_residual']=d.ce-d.median_quantile_mid
    d['target_median_residual_normalized']=d.target_median_residual/d.feature_scale
    d['asymmetry']=(d.delta_shade/d.total_shading).round(6)
    cols=BASES+MODELS
    for c in cols: d['ape_'+c]=100*(d[c]-d.ce).abs()/d.ce.abs().clip(lower=1)
    d['bias_best']=d.ce-d.revealed_mid; d['bias_median']=d.target_median_residual
    keys=KEYS+['simulation_seed','base_market_id','source_treatment','source_game']
    m=d.groupby(keys,as_index=False).agg(n_snapshots=('event','size'),eq_quantity=('equilibrium_quantity','first'),ce_width=('ce_interval_width','first'),n_trades=('n_trades','max'),median_bias_best=('bias_best','median'),median_bias_median=('bias_median','median'),**{'mdape_'+c:('ape_'+c,'median') for c in cols})
    for model in MODELS:
        for base in BASES: m[f'adv_{model}_vs_{base}']=m['mdape_'+base]-m['mdape_'+model]
    # Keep the original export intact; the median target is derivable from these inputs.
    return m

def summarize(d,out,expected):
    """Aggregate over seeds with bootstrap intervals and draw the figures."""
    cols=[c for c in d if c.startswith(('mdape_','adv_','median_bias_'))]
    cover=d.groupby(KEYS,as_index=False).agg(n_markets=('base_market_id','nunique'),n_seeds=('simulation_seed','nunique'),trade_fraction=('n_trades',lambda x:(x>0).mean()),zero_eq_fraction=('eq_quantity',lambda x:(x==0).mean()))
    cover['expected_markets']=expected
    v=d[d.eq_quantity.gt(0)] # price labels with zero equilibrium quantity are conventional
    seed=v.groupby(KEYS+['simulation_seed'],as_index=False)[cols].median()
    seed.to_csv(out/'seed_metrics.csv',index=False)
    s=v.groupby(KEYS,as_index=False).agg(n_price_markets=('base_market_id','nunique'),**{c:(c,'median') for c in cols})
    s=cover.merge(s,on=KEYS,how='left')
    rng=np.random.default_rng(99817); ci=[]
    for key,g in seed.groupby(KEYS):
        row=dict(zip(KEYS,key)); row['n_price_seeds']=len(g)
        for c in [c for c in cols if c.startswith('adv_')]:
            a=g[c].to_numpy(); row[c+'_seed_median']=np.median(a); row[c+'_seed_wins']=int((a>0).sum())
            if len(a)>1:
                b=np.median(a[rng.integers(len(a),size=(4000,len(a)))],axis=1)
                row[c+'_lo'],row[c+'_hi']=np.quantile(b,[.025,.975])
            else: row[c+'_lo']=row[c+'_hi']=np.nan
        ci.append(row)
    if ci: s=s.merge(pd.DataFrame(ci),on=KEYS,how='left')
    s.to_csv(out/'robustness_grid.csv',index=False); d.to_csv(out/'market_metrics_all.csv',index=False)
    g=s[s.feedback.eq(True)]; totals=sorted(g.total_shading.unique())
    for model in MODELS[:2]:
        for base in BASES:
            c=f'adv_{model}_vs_{base}'; lim=max(.1,float(g[c].abs().max()))
            fig,axs=plt.subplots(1,len(totals),figsize=(3.8*len(totals),4.4),squeeze=False,layout='constrained')
            for ax,t in zip(axs[0],totals):
                z=g[np.isclose(g.total_shading,t)].pivot(index='lambda_common',columns='asymmetry',values=c).reindex(index=[0,.25,.5,.75,.95],columns=[-.75,-.375,0,.375,.75]); a=z.to_numpy()
                im=ax.imshow(a,origin='lower',aspect='auto',cmap='PuOr',vmin=-lim,vmax=lim)
                ax.set_xticks(range(5),[f'{x:+.1%}' for x in z.columns],rotation=45); ax.set_yticks(range(5),[f'{x:.0%}' for x in z.index]); ax.set_title(f'Total shading {t:.0%}'); ax.set_xlabel('Relative asymmetry')
                for i,j in np.ndindex(a.shape):
                    if np.isfinite(a[i,j]): ax.text(j,i,f'{a[i,j]:+.1f}',ha='center',va='center',fontsize=8,color='white' if abs(a[i,j])>.65*lim else 'black')
            axs[0,0].set_ylabel('Common-reference weight'); fig.colorbar(im,ax=axs[0].tolist(),label='Median paired MdAPE difference (pp)'); fig.suptitle(f'{model} vs {base}: positive = GBT better'); fig.savefig(out/f'{model}_vs_{base}.png',dpi=150); plt.close(fig)
    sym=g[np.isclose(g.asymmetry,0)]
    fig,ax=plt.subplots(figsize=(8,5))
    for lam,z in sym.groupby('lambda_common'):
        z=z.sort_values('total_shading'); ax.plot(z.total_shading*100,z.trade_fraction*100,'o-',label=f'{lam:.0%}')
    ax.set(xlabel='Total shading (%)',ylabel='Markets with trades (%)',ylim=(-5,105),title='Trading frequency under symmetric shading'); ax.legend(title='Common-reference weight'); fig.tight_layout(); fig.savefig(out/'trade_frequency.png',dpi=150); plt.close(fig)
    print(sym[['total_shading','lambda_common','n_markets','trade_fraction','adv_gbt_paper3_vs_median_quantile_mid','adv_gbt_canonical100_vs_revealed_mid']].to_string(index=False))

def main():
    """Run or resume the controlled shading grid."""
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--seeds',type=int,default=20); p.add_argument('--markets-per-seed',type=int,default=5); p.add_argument('--offers',type=int,default=36); p.add_argument('--first-seed',type=int,default=283041); p.add_argument('--totals',type=float,nargs='+',default=[.04,.10,.20,.30,.40]); p.add_argument('--out',type=Path,default=SIM/'robust_data'/'grid'); a=p.parse_args()
    if min(a.seeds,a.markets_per_seed,a.offers)<1 or len(set(a.totals))!=len(a.totals) or any(t<=0 or t>=1 for t in a.totals): p.error('positive counts and distinct totals in (0,1) required')
    if not SOURCE.is_file(): p.error(f'Missing {SOURCE}; run extract_source_profiles.py first')
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    shared_sim=SIM.parent/'sim'/'sim_market.py'
    inputs=[SOURCE,RUN,SIM/'feature_export.py',Path(__file__)]+sorted((PKG/'prior').rglob('*.cbm'))
    meta={k:v for k,v in vars(a).items() if k!='out'}; meta['sha256']={str(x.relative_to(SIM)):digest(x) for x in inputs}
    meta['sha256']['sim_market.py']=hashlib.sha256(shared_sim.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    mf=out/'design.json'
    if mf.exists() and json.loads(mf.read_text())!=meta: raise ValueError('Output directory belongs to a different design; choose a new --out')
    mf.write_text(json.dumps(meta,indent=2)); frames=[]
    for seed in range(a.first_seed,a.first_seed+a.seeds):
        for total in a.totals:
            dest=out/'batches'/f'seed_{seed}'/f'total_{total:.6f}'; dest.mkdir(parents=True,exist_ok=True); done=dest/'batch_metrics.csv'; features=dest/'features.csv.gz'
            if done.is_file() and features.is_file():
                m=pd.read_csv(done); print('Resume',seed,total,flush=True)
            else:
                with (dest/'run.log').open('w') as log:
                    subprocess.run([sys.executable,str(RUN),'--markets',str(a.markets_per_seed),'--offers',str(a.offers),'--total-shading',str(total),'--seed',str(seed),'--export-features','--out',str(dest)],stdout=log,stderr=subprocess.STDOUT,check=True)
                m=batch_metrics(features); tmp=done.with_suffix('.tmp'); m.to_csv(tmp,index=False); tmp.replace(done); print('Completed',seed,total,flush=True)
            frames.append(m)
    summarize(pd.concat(frames,ignore_index=True),out,a.seeds*a.markets_per_seed)
if __name__=='__main__': main()
