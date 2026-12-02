"""Offline audit; run from repository root. No API or GPU calls."""
import hashlib,json,sqlite3,subprocess
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import median
r=Path(__file__).resolve().parent
repo=Path.cwd().resolve()
def read(p):return json.loads(p.read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
spec=read(r/'matvec-1/registration.json')['spec']
git=['git','-c',f'safe.directory={repo.as_posix()}','show']
for name,h in spec['code_hashes'].items():
 assert sha(subprocess.check_output(git+[spec['revision']+':'+name]))==h,name
assert sha(subprocess.check_output(git+[spec['revision']+':scripts/run_broad_followups.py']))==spec['followup_runner_hash']
total=Decimal(0);calls=0;conditions=[]
for folder in sorted((r/'matvec-1').glob('case-*/*-portfolio')):
 s=read(folder/'summary.json');assert s['status']=='complete'
 assert len(s['history'])==8
 cost=Decimal(0);n=0
 for p in folder.glob('chain-*/usage.sqlite3'):
  with sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True) as db:
   rows=db.execute('SELECT committed,completed,input_tokens,output_tokens FROM calls').fetchall()
  assert len(rows)==20
  for reserved,settled,nt,ot in rows:
   assert settled is not None and Decimal(str(settled))==Decimal(str(reserved))
   assert Decimal(str(settled))==(Decimal(nt)*2+Decimal(ot)*8)/1000000
   cost+=Decimal(str(settled));n+=1
 assert cost<=Decimal('1.5') and n==40
 final=s['final']['result'];assert final['status']=='ok'
 assert len(final['validation'])==9 and all(v['inputs_unchanged'] for v in final['validation'])
 conditions.append(dict(seed=folder.parent.name.split('-')[-1],arm=folder.name,cost=str(cost),
  final_source=s['final']['source'],fallback=s['final']['candidate_id']==0,
  categories=dict(Counter(h['result']['status'] for h in s['history']))))
 total+=cost;calls+=n
assert total==Decimal('6.406106') and calls==240
def locate(source):
 for remote,local in [('broad-followups-20261202/',r),('broad-comparison-20261202/study/',repo/'results/broad_comparison_3632978/study')]:
  if remote in source:return local/source.split(remote,1)[1]
 raise ValueError(source)
pairs=[]
for phase in ['replay-1','replay-2','matvec-1']:
 for p in sorted((r/phase).rglob('sources.json')):
  d=p.parent;sources=read(p)
  for side in ['left','right']:
   assert sha(locate(sources[side]).read_text().encode())==sources[side+'_hash']
  ratios=[];envs=[]
  for i in range(2):
   result=read(d/f'orientation_{i}.result.json');assert result['status']=='ok'
   envs.append(result['environment'])
   for m in [result,result['confirmation']]:
    x=m['candidate']['median_ms']/m['incumbent']['median_ms'];ratios.append(x if i==0 else 1/x)
  s=read(d/'summary.json');assert ratios==s['left_over_right_ratios']
  winner='left' if max(ratios)<1/1.01 else 'right' if min(ratios)>1.01 else 'unresolved'
  assert winner==s['winner']
  pairs.append(dict(phase=phase,name=d.parent.name if phase=='matvec-1' else d.name,winner=winner,
   median_ratio=median(ratios),ratios=ratios,gpu_uuids=sorted(set(e['uuid'] for e in envs))))
assert len(pairs)==25
result=dict(code_revision=spec['revision'],code_hashes_verified=len(spec['code_hashes']),calls=calls,
 settled_usd=str(total),pending_calls=0,conditions=conditions,pairs=pairs,
 matvec_counts=dict(Counter({'left':'single','right':'multi','unresolved':'unresolved'}[p['winner']] for p in pairs if p['phase']=='matvec-1')),
 prior_round_plus_recovery_usd=str(Decimal('29.497504')+total),
 unused_round_ceiling_usd=str(Decimal('43.2')-Decimal('29.497504')-total),
 conservative_exposure_usd=str(Decimal('114.1303676')+total))
(r/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['conditions','pairs']}))
