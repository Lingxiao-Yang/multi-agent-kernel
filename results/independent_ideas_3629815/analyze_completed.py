"""Reproduce outcomes, costs, stage/evidence checks and proposal visibility audit."""
import ast
import collections
import csv
import json
import math
import sqlite3
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parent
STUDY=ROOT/'study'
STAGES=['idea_a','idea_b','critic','implement','review']
load=lambda p:json.loads(p.read_text(encoding='utf-8'))
spec=load(STUDY/'registration.json')
assert spec['revision']=='935dbe34d008414ed5f989f26049128bea284bbd'
assert load(STUDY/'verification.json')['status']=='passed'
rows=[];proposals=[];totals=collections.Counter();finishes=collections.Counter()
systems=collections.defaultdict(set)
for seed in spec['seeds']:
    for case in spec['cases']:
        for arm in spec['arms']:
            directory=STUDY/'campaign'/f'case-{case}-seed-{seed}'/arm
            summary=load(directory/'summary.json')
            assert summary['status']=='complete' and len(summary['history'])==6
            statuses=collections.Counter(h['result']['status'] for h in summary['history'])
            usage=collections.Counter()
            for index in range(3):
                chain=directory/f'chain-{index}'
                s=load(chain/'summary.json')
                assert s['status']=='complete' and len(s['history'])==2
                assert s['budget']['attempts']==s['budget']['implementation_calls']==2
                assert load(chain/'matched-evidence.json')['identical']
                events=[json.loads(line) for line in (chain/'model_events.jsonl').read_text().splitlines()]
                requests=[e for e in events if e['event']=='request']
                replies=[e for e in events if e['event']=='response']
                assert [e['stage'] for e in requests]==STAGES*2
                assert [(e['id'],e['stage']) for e in requests]==[(e['id'],e['stage']) for e in replies]
                assert all(e['model']==spec['model'] for e in replies)
                for e in requests:
                    systems[e['stage']].add(next(m['content'] for m in e['messages'] if m['role']=='system'))
                with sqlite3.connect((chain/'usage.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
                    records=db.execute('SELECT id,stage,input_tokens,output_tokens,committed,completed FROM calls ORDER BY id').fetchall()
                expected=[(r['id'],r['stage'],r['metadata']['usage']['prompt_tokens'],r['metadata']['usage']['completion_tokens']) for r in replies]
                assert [r[:4] for r in records]==expected
                assert all(c==d and d is not None for *_,c,d in records)
                for _,stage,inputs,outputs,cost,_ in records:
                    assert outputs<=spec['stage_output_caps'][stage]
                    assert math.isclose(cost,(inputs*spec['input_price']+outputs*spec['output_price'])/1e6)
                    usage.update(calls=1,input_tokens=inputs,output_tokens=outputs,committed_usd=cost)
                finishes.update(r['metadata']['finish_reason'] for r in replies)
                for attempt in range(2):
                    reqs=requests[attempt*5:attempt*5+5]
                    ans=[json.loads(r['content']) for r in replies[attempt*5:attempt*5+5]]
                    contexts=[json.loads(next(m['content'] for m in r['messages'] if m['role']=='user')) for r in reqs]
                    a,b=contexts[:2]
                    assert 'previous_idea' not in a
                    assert ('previous_idea' in b)==(arm=='single-portfolio')
                    if arm=='single-portfolio': assert b['previous_idea']==ans[0]
                    assert {k:v for k,v in a.items() if k!='stage'}=={k:v for k,v in b.items() if k not in ('stage','previous_idea')}
                    assert contexts[2]['ideas']==ans[:2]
                    assert contexts[3]['selected_idea']==ans[2]['selected_idea']
                    assert not contexts[3]['selection_fallback']
                    h=s['history'][attempt]
                    proposals.append(dict(case=case,seed=seed,arm=arm,chain=index,attempt=attempt+1,
                        idea_a=ans[0].get('idea'),idea_b=ans[1].get('idea'),
                        selected_idea=ans[2]['selected_idea'],criticism=ans[2].get('criticism'),
                        implementation_plan=ans[2].get('implementation_plan'),status=h['result']['status'],
                        accepted=h['accepted'],error=h['result'].get('error'),
                        source_directory=chain.relative_to(ROOT).as_posix()))
            assert usage['calls']==30 and math.isclose(usage['committed_usd'],summary['committed_usd'])
            final=directory/summary['final']['source']
            tree=ast.parse(final.read_text(encoding='utf-8'))
            row=dict(case=case,seed=seed,arm=arm,speedup=summary['speedup'],
                committed_usd=usage['committed_usd'],candidate_statuses=dict(statuses),
                wall_seconds=summary['wall_seconds'],final_source=final.relative_to(ROOT).as_posix(),
                jit_functions=[f.name for f in tree.body if isinstance(f,ast.FunctionDef) and f.decorator_list])
            rows.append(row);totals.update(usage);totals.update(attempts=6,chains=3)
assert all(len(prompts)==1 for prompts in systems.values())
assert len(rows)==8 and totals['calls']==240 and totals['attempts']==48 and totals['chains']==24
assert math.isclose(totals['committed_usd'],4.148082)
assert finishes=={'stop':240}
pairs=load(STUDY/'report.json')['pairs']
for pair in pairs:
    ratios=pair['left_over_right_ratios'];threshold=pair['threshold']
    assert len(ratios)==4
    expected='left' if max(ratios)<1/threshold else 'right' if min(ratios)>threshold else 'unresolved'
    assert pair['winner']==expected
    pair['median_left_over_right']=statistics.median(ratios)
    pair['single_latency_reduction_pct']=100*(1-statistics.median(ratios))
assert collections.Counter(p['winner'] for p in pairs)=={'left':1,'unresolved':3}
aggregate={}
for arm in spec['arms']:
    states=collections.Counter()
    for row in rows:
        if row['arm']==arm:states.update(row['candidate_statuses'])
    aggregate[arm]=dict(states)
summary=dict(rows=rows,pairs=pairs,totals=dict(totals),candidate_statuses=aggregate,
    finish_reasons=dict(finishes),visibility_checks_passed=48,shared_system_prompts=True,
    saved_pairs=load(STUDY/'saved-pairs.json')['rows'],
    previous_incremental_usd=6.816428,combined_incremental_usd=10.964510,
    remaining_authorized_usd=3.851918,
    caveat='Two development tasks, two seed blocks. Four timing rounds per pair are not independent searches.')
(ROOT/'diagnostic-summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
(ROOT/'proposal-catalog.json').write_text(json.dumps(proposals,indent=2)+'\n',encoding='utf-8')
with (ROOT/'proposal-catalog.csv').open('w',encoding='utf-8',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(proposals[0]));writer.writeheader();writer.writerows(proposals)
print(json.dumps(dict(totals=dict(totals),finish_reasons=dict(finishes),candidate_statuses=aggregate,
    winners=dict(collections.Counter(p['winner'] for p in pairs)),visibility_checks=48)))
