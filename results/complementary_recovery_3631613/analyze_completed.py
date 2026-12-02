"""Offline audit of the complete complementary-repair pilot; no GPU or API calls."""
import ast
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics
import subprocess

from kernel_study.records import ROOT, digest, read_json


def save(path, value):
    path.write_bytes((json.dumps(value, indent=2, allow_nan=False)+'\n').encode())


def dot_modes(source):
    modes=[]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='dot':
            options={k.arg:ast.unparse(k.value) for k in node.keywords}
            modes.append(options.get('input_precision','omitted (backend default)'))
    return modes


def validation(result):
    assert result['status']=='ok'
    records=result['validation']
    expected=[(s,'random') for s in range(10001,10006)]
    expected += [(10001,e) for e in ['zeros','constant','large','negative','alternating_sign']]
    assert [(r['seed'],r['edge']) for r in records]==expected
    assert all(r['inputs_unchanged'] and r['elements']==128 for r in records)


def audit(root):
    study=root/'study'
    spec=read_json(study/'registration.json')
    revision=spec['revision']
    assert revision=='6582add5491620fa7bf07e458e7375c9bafb0b9b'
    git=['git','-c','safe.directory='+ROOT.as_posix(),'-C',str(ROOT)]
    for name,sha in spec['code_hashes'].items():
        text=subprocess.check_output(git+['show',revision+':'+name]).decode().replace('\r\n','\n')
        assert digest(text)==sha,name
    gate=read_json(study/'verification.json')
    assert gate['status']=='passed' and gate['new_api_calls']==0 and gate['registration_hash']==digest(spec)
    assert gate['control']['positive']=='complete'
    assert gate['control']['negative']=='shared_ncu_evidence_missing_or_mismatched'
    assert read_json(study/'status.json')['status']=='complete'
    baseline=read_json(study/'control/starting-metrics.json')['metrics']
    report=read_json(study/'report.json')
    assert report['complete']
    stages=['idea_a','idea_b','critic','implement','review']
    totals=Decimal(0)
    rows=[]
    attempts=[]
    pairs=[]
    for seed in spec['seeds']:
        pair=study/'campaign'/f'case-56-seed-{seed}'
        assert read_json(pair/'schedule.json')['order']==(spec['arms'] if seed==401 else spec['arms'][::-1])
        for arm in spec['arms']:
            folder=pair/arm
            summary=read_json(folder/'summary.json')
            assert summary['status']=='complete' and len(summary['history'])==8
            manifest=read_json(folder/'manifest.json')
            assert manifest['registration_hash']==digest(spec) and manifest['code_hashes']==spec['code_hashes']
            assert manifest['protocol']['shared_ncu_metrics']==baseline
            assert manifest['protocol']['chain_attempts']==[4,4]
            cost=Decimal(0)
            inputs=outputs=0
            repaired=[]
            for index in range(2):
                chain=folder/f'chain-{index}'
                chain_summary=read_json(chain/'summary.json')
                cm=read_json(chain/'manifest.json')
                assert cm['code_hashes']==spec['code_hashes'] and cm['seed']==seed*1000+index*100
                assert cm['scheduler_job_id']=='3631613'
                assert cm['variant']==('single-sequential' if arm.startswith('single') else 'multi-independent')
                assert chain_summary['status']=='complete' and len(chain_summary['history'])==4
                assert read_json(chain/'matched-evidence.json')['identical']
                with sqlite3.connect((chain/'usage.sqlite3').resolve().as_uri()+'?mode=ro',uri=True) as db:
                    ledgers=db.execute('SELECT id,stage,committed,completed,input_tokens,output_tokens FROM calls ORDER BY id').fetchall()
                assert len(ledgers)==20 and [r[1] for r in ledgers]==stages*4
                events=[json.loads(line) for line in (chain/'model_events.jsonl').read_text().splitlines()]
                requests=[e for e in events if e['event']=='request']
                responses=[e for e in events if e['event']=='response']
                assert len(requests)==len(responses)==20
                assert not any(e['event'] in ['request_error','budget_stop'] for e in events)
                for offset,(ledger,request,response) in enumerate(zip(ledgers,requests,responses)):
                    number,stage,committed,completed,nt,ot=ledger
                    assert number==request['id']==response['id']==offset+1
                    assert request['stage']==response['stage']==stage
                    assert response['model']==spec['model']
                    usage=response['metadata']['usage']
                    assert (nt,ot)==(usage['prompt_tokens'],usage['completion_tokens'])
                    assert ot<=spec['stage_output_caps'][stage]
                    actual=(Decimal(nt)*2+Decimal(ot)*8)/1000000
                    assert Decimal(str(committed))==Decimal(str(completed))==actual
                    cost+=actual
                    inputs+=nt;outputs+=ot
                    context=json.loads(request['messages'][1]['content'])
                    attempt=offset//5+1
                    assert context['attempt']==attempt and context['direction_menu']==spec['direction_menu']
                    assert context['profile_scope_note']==spec['profile_scope_note']
                    if stage in ('idea_a','idea_b'):
                        direction=(attempt-1)%2 if stage=='idea_a' else 1-(attempt-1)%2
                        assert context['assigned_direction']==spec['direction_menu'][direction]
                        visible=arm.startswith('single') and stage=='idea_b'
                        assert ('previous_idea' in context)==visible
                        if visible:
                            assert context['previous_idea']==json.loads(responses[offset-1]['content'])
                    if stage=='idea_a':
                        assert len(context['history'])==attempt-1
                        assert ('previous_proposal' in context)==(attempt>1)
                history=chain_summary['history']
                for h in history:
                    attempt=h['attempt']
                    source=chain/f'candidate_{attempt:03d}.py'
                    if 'source_hash' in h:
                        assert digest(source.read_text(encoding='utf-8'))==h['source_hash']
                    if attempt>1 and history[attempt-2]['result']['status']!='ok' and h['result']['status']=='ok':
                        repaired.append(dict(chain=index,attempt=attempt))
                    attempts.append(dict(seed=seed,arm=arm,chain=index,attempt=attempt,
                        status=h['result']['status'],accepted=h['accepted'],
                        dot_input_precision=dot_modes(source.read_text(encoding='utf-8')) if source.exists() else [],
                        error=h['result'].get('error'),rationale=h.get('rationale')))
            assert cost<=Decimal(str(spec['condition_cap_usd']))
            assert inputs+outputs<=spec['token_cap_per_condition']
            assert abs(float(cost)-summary['committed_usd'])<1e-10
            final=summary['final'];result=final['result'];validation(result)
            source=folder/final['source']
            counts=Counter(h['result']['status'] for h in summary['history'])
            rows.append(dict(seed=seed,arm=arm,calls=40,attempts=8,cost_usd=float(cost),input_tokens=inputs,output_tokens=outputs,
                search_statuses=dict(counts),accepted_during_search=sum(h['accepted'] for h in summary['history']),
                repairs_followed_by_valid_candidate=repaired,final_candidate_id=final['candidate_id'],
                final_source=source.relative_to(root).as_posix(),final_source_hash=digest(source.read_text()),
                dot_input_precision=dot_modes(source.read_text()),baseline_speedup=summary['speedup'],
                finalist_ms=result['candidate']['median_ms'],
                eager_speedup=result['library']['median_ms']/result['library_candidate']['median_ms'],
                compile_speedup=result['compile']['median_ms']/result['compile_candidate']['median_ms'],
                final_validation_samples=len(result['validation']),
                random_max_abs_error=max(v['max_abs_error'] for v in result['validation'] if v['edge']=='random'),
                edge_max_abs_error=max(v['max_abs_error'] for v in result['validation'] if v['edge']!='random')))
            totals+=cost
        direct=pair/'direct'
        sources=read_json(direct/'sources.json')
        for side,arm in zip(('left','right'),spec['arms']):
            endpoint=read_json(pair/arm/'summary.json')['final']['source']
            assert digest((pair/arm/endpoint).read_text())==sources[side+'_hash']
        ratios=[]
        for orientation in range(2):
            result=read_json(direct/f'orientation_{orientation}.result.json');validation(result)
            for measurement in [result,result['confirmation']]:
                ratio=measurement['candidate']['median_ms']/measurement['incumbent']['median_ms']
                ratios.append(ratio if orientation==0 else 1/ratio)
        ds=read_json(direct/'summary.json')
        assert ratios==ds['left_over_right_ratios']
        winner='left' if max(ratios)<1/1.01 else 'right' if min(ratios)>1.01 else 'unresolved'
        assert winner==ds['winner']
        pairs.append(dict(seed=seed,single_over_multi_ratios=ratios,median_ratio=statistics.median(ratios),
            winner={'left':'single','right':'multi','unresolved':'unresolved'}[winner]))
    assert len(attempts)==32 and len(rows)==4
    assert totals<=Decimal('3.80') and abs(float(totals)-report['committed_usd'])<1e-10
    result=dict(revision=revision,verified_code_files=len(spec['code_hashes']),complete=True,
        api_calls=160,candidates=32,settled_usd=float(totals),outstanding_usd=0,
        remaining_incremental_authorization_usd=float(Decimal('3.851918')-totals),
        conservative_total_exposure_usd=float(Decimal('81.4712996')+totals),
        conditions=rows,pairs=pairs,
        interpretation='One single win and one unresolved pair under registered output gates. Single finalists omit dot input_precision; baseline and multi finalists specify ieee. Precision and algorithm effects are not separated. No multi advantage or population-level claim.')
    save(root/'audit-summary.json',result)
    save(root/'candidate-audit.json',attempts)
    save(root/'artifact-sha256.json',{p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob('*')) if p.is_file() and p.name!='artifact-sha256.json'
        and '__pycache__' not in p.parts and p.suffix!='.pyc'})
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    audit(parser.parse_args().root)
