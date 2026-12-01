"""Rebuild failed-cohort diagnostics from preserved search and ledger records."""
import collections
import json
import math
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
load = lambda p: json.loads(p.read_text(encoding='utf-8'))
rows = []
accounting = dict(calls=0, committed_usd=0., completed_usd=0., unresolved=0)
for path in sorted((ROOT/'study/campaign').glob('case-*/*/summary.json')):
    condition = load(path)
    if 'chains' not in condition:
        continue
    chain = load(path.parent/'chain-0/summary.json')
    assert condition['status']=='interrupted' and condition['error']=='mismatched shared evidence'
    assert len(condition['chains'])==1
    evidence = load(path.parent/'chain-0/matched-evidence.json')
    assert not evidence['identical'] and not any(evidence['stages'].values())
    rows.append(dict(case=int(path.parent.parent.name[5:]), condition=path.parent.name,
        cost=condition['estimated_usd'], calls=chain['budget']['calls'], attempts=len(chain['history']),
        statuses=dict(collections.Counter(h['result']['status'] for h in chain['history'])),
        accepted=sum(h['accepted'] for h in chain['history']), chain_speedup=chain['speedup'],
        final_candidate=chain['final']['candidate_id'], error=condition['error']))
    database=path.parent/'chain-0/usage.sqlite3'
    with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as db:
        calls=db.execute('select committed,completed from calls').fetchall()
    accounting['calls']+=len(calls)
    accounting['committed_usd']+=sum(r[0] for r in calls)
    accounting['completed_usd']+=sum(r[1] or 0 for r in calls)
    accounting['unresolved']+=sum(r[1] is None for r in calls)
assert len(rows)==8 and accounting['calls']==128 and accounting['unresolved']==0
assert sum(r['attempts'] for r in rows)==32
assert math.isclose(accounting['committed_usd'],accounting['completed_usd'])
assert math.isclose(accounting['completed_usd'],2.76048)
report=load(ROOT/'study/campaign/portfolio-report.json')
assert not report['complete'] and all(p['left_over_right_ms'] is None for p in report['pairs'])
screen=[]
for row in load(ROOT/'study/task-screen.json')['rows']:
    directory=ROOT/'study/preflight'/str(row['case'])
    screen.append(dict(case=row['case'], family=row['family'],reference_speedup=row['reference_speedup'],
        eligible=row['eligible'],calibration_false_wins=load(directory/'calibrate.json')['confirmations'],
        hold_false_wins=load(directory/'hold.json')['self']['confirmations']))
assert {r['case'] for r in screen if r['eligible']}=={4,2}
assert all(r['calibration_false_wins']==r['hold_false_wins']==0 for r in screen)
summary=dict(rows=rows,screen=screen,accounting=accounting,remaining_incremental_usd=8-accounting['committed_usd'],
    note='Invalid matched-evidence cohort. Chain speedups are diagnostic, not condition endpoints or comparative evidence.')
(ROOT/'diagnostic-summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(conditions=len(rows),attempts=32,accounting=accounting,valid_pairs=0)))
