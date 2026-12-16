"""Verify original grid dependencies and frozen model bytes in a clean clone."""
import argparse, hashlib, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; SIM=ROOT/'shading'
sys.path.insert(0,str(SIM/'robust_learning'))
from grid_provenance import verify_dependency
def check():
 """Verify that required artefacts exist and recorded hashes match."""
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('--with-batches',action='store_true'); p.add_argument('--with-raw',action='store_true'); a=p.parse_args()
 design=json.loads((SIM/'robust_data/grid/design.json').read_text()); bad=[]
 def verify(path, expected=None):
  """Check one file, recording it if it is missing or changed."""
  ok=path.is_file() and (expected is None or hashlib.sha256(path.read_bytes()).hexdigest()==expected)
  if not ok: bad.append(str(path.relative_to(ROOT)))
  return ok
 for key,h in design['sha256'].items():
  if not verify_dependency(SIM,key,h): bad.append('Historical grid dependency: '+key)
 frozen=SIM/'robust_data/frozen_validation'; meta=json.loads((frozen/'metadata.json').read_text())
 pkg=SIM/'shading_experiments/common_value_interaction/common_value_shading_package'
 paths={'paper_gbt':pkg/'prior/previous/original_full_lab_baseline.cbm', 'narrow_22':SIM/'robust_data/learning_v1/models/narrow_direct.cbm','matched_22':SIM/'robust_data/learning_v1/models/diverse_matched_direct.cbm','full_22':SIM/'robust_data/learning_v1/models/diverse_full_direct.cbm','full_70':SIM/'robust_data/learning_v2_rich/models/diverse_full_direct.cbm'}
 for k,v in paths.items(): verify(v,meta['models'][k])
 for run in ['learning_v1','learning_v2_rich']:
  for m in ['narrow','diverse_matched','diverse_full']:
   for t in ['direct','residual']:verify(SIM/'robust_data'/run/'models'/f'{m}_{t}.cbm')
  for f in ['profile_split.csv','metadata.json','scores.csv','contrasts.csv','test_predictions.csv.gz']: verify(SIM/'robust_data'/run/f)
 for name in ['flags_only','trade_count','waiting','executed']: verify(SIM/'robust_data/feature_ablation/models'/f'{name}.cbm')
 for f in ['scores.csv','contrasts.csv','coverage.csv','market_scores.csv']: verify(frozen/f)
 for name in ['original_full_lab_baseline','early_clean_lab','early_augmented_lab']:verify(ROOT/'electricity/models'/f'{name}.cbm')
 for f in ['results/followup/checkpoints.csv','results/followup/robustness.csv','results/adaptive/scores.csv','results/sim_transfer/scores.csv','results/omie_stageaware_all_snapshots.csv','results/market_audit.csv']:verify(ROOT/'electricity'/f)
 if a.with_batches:
  for seed in range(design['first_seed'],design['first_seed']+design['seeds']):
   for t in design['totals']:verify(SIM/'robust_data/grid/batches'/f'seed_{seed}'/f'total_{t:.6f}'/'features.csv.gz')
 if a.with_raw:
  for n,h in {'orders_202312.zip':'b522d5819c47683a28ef146f4ddee929103c3907432893d9ab0a14a57f22b11e','trades_202312.zip':'bbd4dd8e9893bbae3cbfbafa0677d765041d3bcb7cb7af05753de3c3be5ed05d'}.items():verify(ROOT/'electricity/data'/n,h)
 if bad:raise SystemExit('Missing or changed files:\n'+'\n'.join(bad))
 print('PASS: required artifacts, historical model hashes and documented source compatibility verified.')
if __name__=='__main__':check()
