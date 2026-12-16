"""Rebuild compact report tables from archived scientific outputs (no fitting)."""
import argparse
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def main():
    """Rebuild the report's evidence tables from the saved results."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'report_evidence_repro');a=p.parse_args();out=a.out
    if out.exists() and any(out.iterdir()):p.error('choose an empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    e=ROOT/'electricity/results';s=ROOT/'shading/robust_data'
    def read(path):
     """Read a CSV."""
     return pd.read_csv(path)
    def save(d,name):
     """Write a table to the output folder."""
     d.to_csv(out/(name+'.csv'),index=False)
    def subset(path,name,**filters):
        """Save the rows of a CSV matching the filters."""
        d=read(path)
        for col,v in filters.items():d=d[d[col].eq(v)]
        save(d,name)
    d=read(e/'followup/robustness.csv')
    d['median_minus_lab_medae']=d.medae_median_mid-d.medae_lab_gbt
    d['best_minus_lab_medae']=d.medae_best_mid-d.medae_lab_gbt
    d['median_minus_best_medae']=d.medae_median_mid-d.medae_best_mid
    cols=['checkpoint','window_min','target','scope','n_available','n_prospective','n_matched','n_days','n_pretrade','medae_lab_gbt','medae_stage_clean','medae_stage_augmented','medae_best_mid','medae_median_mid','medae_day_ahead','medae_last_trade','medae_running_vwap','median_mid_advantage','median_minus_lab_medae','best_minus_lab_medae','median_minus_best_medae']
    save(d[cols],'omie_robustness_appendix')
    rows=[]
    for cp,g in d[(d.scope=='core') & (d.n_matched>0)].groupby('checkpoint',sort=False):
        rows.append(dict(checkpoint=cp,valid_targets=len(g),median_beats_lab=int((g.median_minus_lab_medae<0).sum()),best_beats_lab=int((g.best_minus_lab_medae<0).sum()),median_beats_best=int((g.median_minus_best_medae<0).sum()),min_contracts=g.n_matched.min(),max_contracts=g.n_matched.max()))
    save(pd.DataFrame(rows),'omie_cutoff_summary')
    subset(e/'followup/learning_scores.csv','omie_local_learning',checkpoint='legacy_open_5m',scope='core')
    subset(e/'followup/learning_coefficients.csv','omie_local_coefficients',checkpoint='legacy_open_5m')
    subset(e/'adaptive/scores.csv','omie_adaptive_learning',checkpoint='legacy_open_5m',scope='core')
    subset(e/'sim_transfer/scores.csv','omie_zero_shot_primary',period='all_december',checkpoint='legacy_open_5m',scope='core')
    d=read(s/'grid/robustness_grid.csv');c='adv_gbt_paper3_vs_median_quantile_mid'
    save(d[d.feedback.eq(True)&np.isclose(d.lambda_common,0)&np.isclose(d.asymmetry,.75)][['total_shading',c,c+'_seed_median',c+'_lo',c+'_hi',c+'_seed_wins']].sort_values('total_shading'),'shading_threshold')
    for suffix,run in [('22','learning_v1'),('70','learning_v2_rich')]:
        subset(s/run/'scores.csv','learning_'+suffix,test_subset='all')
        subset(s/run/'contrasts.csv','learning_contrasts_'+suffix,test_subset='all')
    subset(s/'feature_diagnostics/feature_contrasts.csv','feature_pairwise',regime='all')
    subset(s/'feature_ablation/ablation_scores.csv','ablation_by_phase',regime='all')
    subset(s/'feature_ablation/ablation_contrasts.csv','ablation_pairwise',regime='all')
    d=read(e/'sim_transfer/predictions.csv').query("checkpoint == 'legacy_open_5m'");y=d.late_30m_spain_involved_vwap
    pairs=[('sim_narrow_direct','sim_diverse_matched_direct'),('sim_narrow_residual','sim_diverse_matched_residual'),('lab_gbt','sim_diverse_full_direct'),('lab_gbt','sim_diverse_full_residual'),('median_mid','sim_diverse_full_direct'),('median_mid','sim_diverse_full_residual')]
    rows=[]
    for base,chall in pairs:
        z=d.assign(diff=(d[base]-y).abs()-(d[chall]-y).abs()).dropna(subset=['diff']);groups=[g['diff'].to_numpy() for _,g in z.groupby('day')];rng=np.random.default_rng(433)
        draws=rng.integers(len(groups),size=(10000,len(groups)));lo,hi=np.quantile([np.median(np.concatenate([groups[i] for i in ix])) for ix in draws],[.025,.975])
        rows.append(dict(baseline=base,challenger=chall,contracts=len(z),days=len(groups),paired_advantage_eur=z['diff'].median(),bootstrap_lo=lo,bootstrap_hi=hi,win_fraction=(z['diff']>0).mean()))
    save(pd.DataFrame(rows),'omie_transfer_pairwise')
    for n in ['scores.csv','contrasts.csv','coverage.csv','metadata.json']:shutil.copyfile(s/'frozen_validation'/n,out/('frozen_'+n))
    print('Wrote report evidence to',out)
if __name__=='__main__':main()
