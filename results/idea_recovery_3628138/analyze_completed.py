"""Reproduce the recovery audit from preserved condition, prompt and ledger files."""
import ast
import collections
import json
import math
import sqlite3
from pathlib import Path

ROOT=Path(__file__).resolve().parent
load=lambda path:json.loads(path.read_text(encoding='utf-8'))
study=ROOT/'study'
assert load(study/'verification.json')['status']=='passed'
rows=[]
totals=collections.Counter()
failures=collections.Counter()
for path in sorted((study/'campaign').glob('case-*/*/summary.json')):
    summary=load(path)
    chain_paths=sorted(path.parent.glob('chain-*/summary.json'))
    chains=[load(c) for c in chain_paths]
    history=[h for chain in chains for h in chain['history']]
    statuses=collections.Counter(h['result']['status'] for h in history)
    failures.update(statuses)
    committed=completed=0.
    calls=implementation_calls=unresolved=0
    for chain_path,chain in zip(chain_paths,chains):
        with sqlite3.connect((chain_path.parent/'usage.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
            records=db.execute('SELECT committed,completed,stage FROM calls').fetchall()
        committed+=sum(row[0] for row in records)
        completed+=sum(row[1] or 0 for row in records)
        unresolved+=sum(row[1] is None for row in records)
        calls+=len(records)
        implementation_calls+=sum(row[2]=='implement' for row in records)
        if summary['status']=='complete':
            assert load(chain_path.parent/'matched-evidence.json')['identical']
            events=[json.loads(line) for line in (chain_path.parent/'model_events.jsonl').read_text().splitlines()]
            requests=[e['stage'] for e in events if e['event']=='request']
            assert requests==['analyze','advise','implement','review']*len(chain['history'])
    assert math.isclose(committed,summary['committed_usd'],abs_tol=1e-9)
    assert math.isclose(completed,summary['estimated_usd'],abs_tol=1e-9)
    assert unresolved==0 and math.isclose(committed,completed)
    row=dict(case=int(path.parent.parent.name[5:]),condition=path.parent.name,status=summary['status'],
             error=summary.get('error'),chains=len(chains),attempts=len(history),calls=calls,
             implementation_calls=implementation_calls,candidate_statuses=dict(statuses),
             committed_usd=committed,completed_usd=completed,wall_seconds=summary['wall_seconds'],
             speedup=summary.get('speedup'))
    if summary.get('final'):
        source=path.parent/summary['final']['source']
        tree=ast.parse(source.read_text())
        row['final_source']=source.relative_to(ROOT).as_posix()
        row['jit_functions']=[f.name for f in tree.body if isinstance(f,ast.FunctionDef) and f.decorator_list]
    rows.append(row)
    totals.update(dict(calls=calls,attempts=len(history),implementation_calls=implementation_calls,
                       chains=len(chains),committed_usd=committed,completed_usd=completed))
pairs=[]
for path in sorted((study/'campaign').glob('case-*/*/direct.result.json')):
    result=load(path)
    assert result['status']=='ok'
    left,right=path.parent.name.split('-vs-')
    ratio=result['candidate']['median_ms']/result['incumbent']['median_ms']
    pairs.append(dict(case=int(path.parent.parent.name[5:]),left=left,right=right,left_over_right_ms=ratio,
                      lower_latency=left if ratio<1 else right,
                      lower_latency_pct=100*(1-min(ratio,1/ratio)),
                      confirmed_left_faster=result['confirmed'],
                      confirmation_left_over_right_ms=result['confirmation']['candidate']['median_ms']/
                        result['confirmation']['incumbent']['median_ms'] if 'confirmation' in result else None))
assert len(rows)==8 and sum(row['status']=='complete' for row in rows)==7 and len(pairs)==6
assert totals['calls']==182 and totals['attempts']==46 and totals['implementation_calls']==45
assert math.isclose(totals['committed_usd'],4.055948)
summary=dict(rows=rows,pairs=pairs,totals=dict(totals),candidate_statuses=dict(failures),
             original_failed_cohort_usd=2.76048,combined_incremental_usd=6.816428,
             remaining_incremental_usd=3.944052,
             caveat='Two development tasks, one seed block; incomplete single-portfolio matvec. No population inference. Reverse-direction improvements lack a second confirmation round.')
(ROOT/'diagnostic-summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(totals=dict(totals),complete_conditions=7,available_pairs=6,statuses=dict(failures))))
