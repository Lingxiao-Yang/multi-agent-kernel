"""Offline accounting, matched outcomes and descriptive search-mechanism audit."""
import argparse
import ast
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from statistics import median


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(value):
    text=value if isinstance(value,str) else json.dumps(value,sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def error_category(result):
    status=result['status']
    message=result.get('error','').lower()
    if status=='ok': return 'valid'
    if result.get('kind')=='precision_policy' or 'precision policy' in message: return 'precision_policy'
    if 'unexpected keyword' in message and 'mask' in message: return 'invalid_mask_argument'
    if 'unsupported tensor index' in message or 'semantic' in message: return 'tensor_index_or_semantic'
    if 'has no attribute' in message: return 'unknown_api'
    if 'power of two' in message or 'constexpr' in message: return 'shape_or_constexpr'
    return status


def lexical_similarity(left,right):
    # Lexical overlap is inspectable, but deliberately not called semantic diversity.
    sets=[set(re.findall(r'[a-z][a-z0-9_]+',json.dumps(v,sort_keys=True).lower())) for v in (left,right)]
    union=sets[0]|sets[1]
    return len(sets[0]&sets[1])/len(union) if union else None


def analyze(root):
    spec=read(root/'registration.json')
    stages=['idea_a','idea_b','critic','implement','review']
    rows=[];pairs=[];catalog=[]
    for key in spec['cases']:
        for seed in spec['seeds']:
            directory=root/'tasks'/key/'campaign'/f'case-{key}-seed-{seed}'
            for arm in spec['arms']:
                folder=directory/arm
                path=folder/'summary.json'
                summary=read(path) if path.exists() else dict(status='missing')
                counts=Counter();calls=0;committed=completed=Decimal(0);pending=0
                total_tokens=0
                repairs=accepted=0
                for chain in sorted(folder.glob('chain-*')):
                    ledger=chain/'usage.sqlite3'
                    if not ledger.exists(): continue
                    with sqlite3.connect(ledger.resolve().as_uri()+'?mode=ro',uri=True) as db:
                        records=db.execute('SELECT id,stage,committed,completed,input_tokens,output_tokens FROM calls ORDER BY id').fetchall()
                    events=[json.loads(l) for l in (chain/'model_events.jsonl').read_text(encoding='utf-8').splitlines()]
                    requests={e['id']:e for e in events if e['event']=='request'}
                    responses={e['id']:e for e in events if e['event']=='response'}
                    if summary['status']=='complete':
                        assert len(records)==20 and [r[1] for r in records]==stages*4
                        assert len(requests)==len(responses)==20
                    for number,stage,reserved,settled,nt,ot in records:
                        value=Decimal(str(reserved));assert value.is_finite() and value>=0
                        committed+=value;calls+=1;total_tokens+=nt+ot
                        if settled is None:
                            pending+=1
                        else:
                            paid=Decimal(str(settled));assert paid.is_finite() and paid>=0 and paid==value
                            completed+=paid
                            if number in responses:
                                response=responses[number]
                                assert response['model']==spec['model']
                                usage=response['metadata']['usage']
                                assert (nt,ot)==(usage['prompt_tokens'],usage['completion_tokens'])
                                assert paid==(Decimal(nt)*spec['input_price']+Decimal(ot)*spec['output_price'])/1000000
                    manifest_path=chain/'manifest.json'
                    if manifest_path.exists():
                        manifest=read(manifest_path)
                        assert manifest['code_hashes']==spec['code_hashes']
                        assert manifest['protocol']['precision_policy']==spec['precision_policy']
                        assert manifest['protocol']['chain_attempts']==[4,4]
                    history=read(chain/'summary.json').get('history',[]) if (chain/'summary.json').exists() else (
                        read(chain/'state.json')['history'] if (chain/'state.json').exists() else [])
                    for h in history:
                        attempt=h['attempt'];result=h['result'];category=error_category(result)
                        counts[category]+=1;accepted+=bool(h['accepted'])
                        repaired=attempt>1 and history[attempt-2]['result']['status']!='ok' and result['status']=='ok'
                        repairs+=repaired
                        contexts={};answers={}
                        for number,request in requests.items():
                            context=json.loads(request['messages'][1]['content'])
                            if context['attempt']!=attempt: continue
                            stage=request['stage'];contexts[stage]=context
                            assert context['direction_menu']==spec['selected_cases'][key]['directions']
                            assert context['profile_scope_note']==spec['profile_scope_note']
                            if stage in ('idea_a','idea_b'):
                                visible=arm.startswith('single') and stage=='idea_b'
                                assert ('previous_idea' in context)==visible
                                offset=(attempt-1)%2
                                assert context['assigned_direction']==context['direction_menu'][offset if stage=='idea_a' else 1-offset]
                            if number in responses:
                                try: answers[stage]=json.loads(responses[number]['content'])
                                except json.JSONDecodeError: answers[stage]={'response_error':'malformed JSON'}
                        source=chain/f'candidate_{attempt:03d}.py'
                        source_hash=ast_hash=None
                        if source.exists():
                            text=source.read_text(encoding='utf-8');source_hash=digest(text)
                            if 'source_hash' in h: assert source_hash==h['source_hash']
                            try: ast_hash=digest(ast.dump(ast.parse(text)))
                            except SyntaxError: pass
                        chosen=contexts.get('implement',{}).get('selected_idea')
                        catalog.append(dict(task=key,seed=seed,arm=arm,chain=chain.name,attempt=attempt,
                            status=result['status'],error_category=category,error=result.get('error'),
                            accepted=h['accepted'],failure_to_valid_transition=repaired,
                            repeated_error_category=attempt>1 and category!='valid' and category==error_category(history[attempt-2]['result']),
                            source_hash=source_hash,ast_hash=ast_hash,selected_idea=chosen,
                            selection_fallback=contexts.get('implement',{}).get('selection_fallback'),
                            lexical_proposal_jaccard=lexical_similarity(answers.get('idea_a'),answers.get('idea_b'))
                                if 'idea_a' in answers and 'idea_b' in answers else None,
                            proposals=[answers.get('idea_a'),answers.get('idea_b')],critic=answers.get('critic'),review=answers.get('review')))
                assert committed<=Decimal(str(spec['condition_cap_usd']))
                assert total_tokens<=spec['token_cap_per_condition']
                final=summary.get('final');endpoint={}
                if final:
                    result=final['result'];assert result['status']=='ok'
                    case=spec['selected_cases'][key]['case']
                    edges=['zeros','constant','large','negative']+case.get('extra_stress_edges',[])
                    expected=[(s,'random') for s in range(10001,10006)]+[(10001,e) for e in edges]
                    assert [(v['seed'],v['edge']) for v in result['validation']]==expected
                    assert all(v['inputs_unchanged'] for v in result['validation'])
                    endpoint=dict(final_source=final['source'],fallback=final['candidate_id']==0,
                        final_latency_ms=result['candidate']['median_ms'],baseline_speedup=summary['speedup'],
                        eager_speedup=result['library']['median_ms']/result['library_candidate']['median_ms'],
                        compile_speedup=result['compile']['median_ms']/result['compile_candidate']['median_ms'])
                if summary['status']=='complete':
                    assert calls==40 and sum(counts.values())==8 and pending==0 and len(summary['chains'])==2
                rows.append(dict(task=key,seed=seed,arm=arm,status=summary['status'],calls=calls,
                    committed_usd=float(committed),completed_usd=float(completed),pending_calls=pending,
                    candidate_categories=dict(counts),accepted=accepted,repair_transitions=repairs,**endpoint))
            direct=directory/'direct/summary.json'
            if direct.exists() and read(direct)['status']=='ok':
                saved=read(direct);ratios=[]
                sources=read(directory/'direct/sources.json')
                for side,arm in zip(('left','right'),spec['arms']):
                    endpoint=read(directory/arm/'summary.json')['final']['source']
                    assert digest((directory/arm/endpoint).read_text())==sources[side+'_hash']
                for orientation in range(2):
                    measurement=read(directory/'direct'/f'orientation_{orientation}.result.json')
                    assert measurement['status']=='ok'
                    for result in [measurement,measurement['confirmation']]:
                        ratio=result['candidate']['median_ms']/result['incumbent']['median_ms']
                        ratios.append(ratio if orientation==0 else 1/ratio)
                assert ratios==saved['left_over_right_ratios']
                winner='single' if max(ratios)<1/1.01 else 'multi' if min(ratios)>1.01 else 'unresolved'
                assert saved['winner']=={'single':'left','multi':'right','unresolved':'unresolved'}[winner]
                pairs.append(dict(task=key,seed=seed,winner=winner,ratios=ratios,median_ratio=median(ratios)))
            else:
                pairs.append(dict(task=key,seed=seed,winner='missing'))
    total=sum((Decimal(str(r['committed_usd'])) for r in rows),Decimal(0))
    assert total<=Decimal(str(spec['pilot_cap_usd']))
    task_counts={key:dict(Counter(p['winner'] for p in pairs if p['task']==key)) for key in spec['cases']}
    result=dict(complete=all(r['status']=='complete' for r in rows) and all(p['winner']!='missing' for p in pairs),
        counts=dict(Counter(p['winner'] for p in pairs)),by_task=task_counts,conditions=rows,pairs=pairs,
        calls=sum(r['calls'] for r in rows),committed_usd=float(total),completed_usd=sum(r['completed_usd'] for r in rows),
        pending_calls=sum(r['pending_calls'] for r in rows),
        caveat='Development tasks. Timing repeats are not independent searches. Lexical similarity and AST novelty are descriptive proxies, not semantic or causal estimates. Missing pairs are never scored as wins.')
    (root/'analysis.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (root/'mechanism-catalog.json').write_text(json.dumps(catalog,indent=2),encoding='utf-8')
    lines=['# Broad comparison results','',f"Complete: {result['complete']}; calls: {result['calls']}; committed: ${total}.",'',
           '| Task | Single wins | Multi wins | Unresolved | Missing |','|---|---:|---:|---:|---:|']
    for key,count in task_counts.items():
        lines.append(f"| {key} | {count.get('single',0)} | {count.get('multi',0)} | {count.get('unresolved',0)} | {count.get('missing',0)} |")
    lines+=['',result['caveat'],'','Full costs, endpoints and paired ratios: analysis.json. All proposal/critic/repair traces: mechanism-catalog.json.']
    (root/'analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    result=analyze(parser.parse_args().root)
    print(json.dumps({k:result[k] for k in ['complete','counts','calls','committed_usd','pending_calls']}))
