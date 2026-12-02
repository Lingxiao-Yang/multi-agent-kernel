"""Matched complementary directions with longer repair chains and a $3.80 ceiling."""
import argparse
import os
import shutil
import sqlite3
import subprocess
from decimal import Decimal
from functools import partial
from pathlib import Path

from kernel_study.agents import ideas
from kernel_study.campaign import portfolio as p
from kernel_study.judge import symmetric
from kernel_study.providers import MeteredChat
from kernel_study.records import ROOT, code_hashes, digest, event, read_json, write_json
from scripts.run_broader_task_screen import PHASES, assess
from scripts.run_idea_recovery import verify_case

EXPECTED_PRIOR = Decimal('10.964510')
REMAINING = Decimal('3.851918')
PRIOR_EXPOSURE = Decimal('70.5067896')


def prior_usage(roots):
    if len(roots)!=3 or len({str(r.resolve()) for r in roots})!=3:
        raise ValueError('three distinct prior cohorts required')
    total=Decimal(0)
    count=0
    hashes={}
    for root in roots:
        files=sorted((root/'campaign').glob('case-*/*/chain-*/usage.sqlite3'))
        if not files:
            raise ValueError('missing previous ledgers')
        for path in files:
            with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
                rows=db.execute('SELECT id,committed,completed,input_tokens,output_tokens FROM calls ORDER BY id').fetchall()
            for _,committed,completed,*_ in rows:
                value=Decimal(str(committed))
                if completed is None or committed!=completed or not value.is_finite() or value<0:
                    raise ValueError('prior ledger unsettled or invalid')
                total+=value
            count+=len(rows)
            hashes[str(path.resolve())]=digest(rows)
    total=total.quantize(Decimal('0.000001'))
    if total!=EXPECTED_PRIOR or count!=550:
        raise ValueError('prior spending changed; reconcile before inference')
    return dict(committed_usd=float(total),calls=count,ledger_hashes=hashes)


def validate_spec(spec):
    cap=Decimal(str(spec['pilot_cap_usd']))
    per=Decimal(str(spec['condition_cap_usd']))
    if (not cap.is_finite() or not per.is_finite() or per<=0 or cap!=per*4 or
            cap>REMAINING or cap>Decimal('3.80') or PRIOR_EXPOSURE+EXPECTED_PRIOR+cap>100):
        raise ValueError('pilot exceeds approved remaining budget')
    if (spec['case_key']!='l2-56' or spec['seeds']!=[401,402] or
            spec['arms']!=['single-portfolio','multi-portfolio'] or spec['chain_attempts']!=[4,4]):
        raise ValueError('unregistered condition schedule')
    if (spec['model']!='gpt-4.1-2025-04-14' or spec['endpoint']!='https://api.openai.com/v1' or
            spec['input_price']!=2 or spec['output_price']!=8):
        raise ValueError('model, endpoint or pricing changed')
    if spec.get('ncu_capture')!='cuda-profiler-api-v1':
        raise ValueError('explicit scoped NCU capture required')
    menu=spec['direction_menu']
    if len(menu)!=2 or any(not isinstance(s,str) or not s.strip() for s in menu) or menu[0]==menu[1]:
        raise ValueError('two complementary directions required')
    return spec


def registered_case(screen):
    frozen=read_json(screen/'registration.json')
    if frozen['revision']!='948576831414d3efbc9f0917305ca2212a3d5d74':
        raise ValueError('unexpected source screen revision')
    if frozen['spec']!=read_json(ROOT/'configs/broader_task_screen.json') or frozen['plan']!=p.kernelbench.experiment():
        raise ValueError('screen definition or hardware/software registration changed')
    case=dict(frozen['spec']['cases']['l2-56'])
    reports={phase:read_json(screen/'l2-56'/(phase+'.json')) for phase in PHASES}
    selected=assess(case,reports,frozen['spec'],frozen['plan'],frozen['sources']['l2-56'])
    if not selected['eligible']:
        raise ValueError('task no longer qualifies')
    if (digest(p.starts.start(case))!=frozen['sources']['l2-56']['native'] or
            digest(p.kernelbench.task_path(case).read_text())!=frozen['sources']['l2-56']['upstream']):
        raise ValueError('qualified native or upstream task changed')
    return case,frozen['plan'],selected


def failed_round_record(directory):
    status=read_json(directory/'status.json')
    if (status.get('status')!='verification_failed' or status.get('new_api_calls')!=0 or
            (directory/'pilot.lock').exists() or list(directory.rglob('usage.sqlite3'))):
        raise ValueError('predecessor may have spent money; reconcile before retry')
    return dict(directory=str(directory.resolve()),status_hash=digest(status),
                registration_hash=digest(read_json(directory/'registration.json')),new_api_calls=0)


def registration(screen,roots,failed_round=None):
    spec=validate_spec(read_json(ROOT/'configs/complementary_repair.json'))
    case,plan,selected=registered_case(screen)
    if failed_round is None:
        raise ValueError('recovery requires preserved failed-round evidence')
    predecessor=failed_round_record(failed_round)
    return dict(spec,revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
                code_hashes=code_hashes(),screen=str(screen.resolve()),history=[str(r.resolve()) for r in roots],
                prior_usage=prior_usage(roots),selected_screen=selected,case=case,predecessor=predecessor,
                candidates_per_condition=8,calls_per_condition=40,token_cap_per_condition=500000,
                stage_sequence=list(ideas.STAGES),stage_output_caps=ideas.CAPS,
                prior_conservative_exposure_usd=float(PRIOR_EXPOSURE+EXPECTED_PRIOR))


def make_protocol(spec,plan,metrics):
    protocol=p.search_protocol(spec,plan,metrics)
    protocol.update(idea_protocol=ideas.VERSION,chain_attempts=spec['chain_attempts'],
                    candidate_cap=8,call_cap=40,stage_output_caps=ideas.CAPS,
                    direction_menu=spec['direction_menu'],profile_scope_note=spec['profile_scope_note'])
    return protocol


def verify(output,screen,roots,failed_round=None):
    if os.getenv('OPENAI_API_KEY'):
        raise ValueError('verification must run without API credentials')
    output.mkdir(parents=True,exist_ok=False)
    journal=output/'steps.jsonl'
    event(journal,'verification_started',new_api_calls=0)
    try:
        spec=registration(screen,roots,failed_round)
        write_json(output/'registration.json',spec)
        case,plan,_=registered_case(screen)
        device=p.check_device(plan)
        # Adapt only the directory layout expected by the established evidence control.
        preflight=output/'preflight'/str(case['public_id'])
        preflight.mkdir(parents=True)
        shutil.copyfile(screen/'l2-56/input.py',preflight/'input.py')
        control=verify_case(case,dict(spec,seed=401),plan,output/'preflight',output/'control')
        write_json(output/'verification.json',dict(status='passed',registration_hash=digest(spec),
                   device=device,control=control,new_api_calls=0))
        write_json(output/'status.json',dict(status='verified',new_api_calls=0))
        event(journal,'verification_finished',status='passed',new_api_calls=0)
    except Exception as exc:
        write_json(output/'status.json',dict(status='verification_failed',error=str(exc),new_api_calls=0))
        event(journal,'verification_failed',error=str(exc),new_api_calls=0)
        raise


def report(output,spec):
    rows=[]
    pairs=[]
    for seed in spec['seeds']:
        directory=output/'campaign'/f'case-56-seed-{seed}'
        for arm in spec['arms']:
            path=directory/arm/'summary.json'
            summary=read_json(path) if path.exists() else {'status':'missing'}
            committed=completed=Decimal(0)
            calls=0
            for path in (directory/arm).glob('chain-*/usage.sqlite3'):
                with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
                    records=db.execute('SELECT committed,completed FROM calls').fetchall()
                calls+=len(records)
                committed+=sum((Decimal(str(c)) for c,_ in records),Decimal(0))
                completed+=sum((Decimal(str(c)) for _,c in records if c is not None),Decimal(0))
            rows.append(dict(seed=seed,arm=arm,status=summary['status'],speedup=summary.get('speedup'),
                             committed_usd=float(committed),completed_usd=float(completed),calls=calls,
                             error=summary.get('error')))
        path=directory/'direct/summary.json'
        pairs.append(dict(seed=seed,**(read_json(path) if path.exists() else {'status':'missing'})))
    complete=all(r['status']=='complete' for r in rows) and all(r['status']=='ok' for r in pairs)
    result=dict(complete=complete,rows=rows,pairs=pairs,
                committed_usd=sum(r['committed_usd'] for r in rows),completed_usd=sum(r['completed_usd'] for r in rows),
                caveat='One selected development task, two seed blocks. Both arms receive identical complementary direction assignments. No population-level superiority claim.')
    write_json(output/'report.json',result)
    return result


def pilot(output):
    spec=read_json(output/'registration.json')
    gate=read_json(output/'verification.json')
    predecessor=spec.get('predecessor',{}).get('directory')
    if (spec!=registration(Path(spec['screen']),[Path(s) for s in spec['history']],Path(predecessor) if predecessor else None) or
            gate['status']!='passed' or gate['registration_hash']!=digest(spec) or
            gate['new_api_calls']!=0 or read_json(output/'status.json')['status']!='verified'):
        raise ValueError('verification, registration or prior accounting changed')
    if not os.getenv('OPENAI_API_KEY'):
        raise ValueError('missing API credential')
    (output/'pilot.lock').open('x').close()
    write_json(output/'status.json',dict(status='pilot_running'))
    try:
        case,plan,_=registered_case(Path(spec['screen']))
        p.check_device(plan)
        case=dict(case,id='level2_56',problem=p.benchmark_problem(p.kernelbench.task_path(case).read_text(),plan['timing']['warmup_ms']))
        case['test']=p.kernelbench.test_source(case)
        # Identical measured starting evidence across both seeds and arms, from the zero-API gate.
        metrics=read_json(output/'control/starting-metrics.json')['metrics']
        protocol=make_protocol(spec,plan,metrics)
        for index,seed in enumerate(spec['seeds']):
            directory=output/'campaign'/f'case-56-seed-{seed}'
            directory.mkdir(parents=True,exist_ok=False)
            order=spec['arms'] if index%2==0 else list(reversed(spec['arms']))
            write_json(directory/'schedule.json',dict(seed=seed,order=order,chain_attempts=spec['chain_attempts']))
            for arm in order:
                event(output/'steps.jsonl','condition_started',seed=seed,arm=arm)
                result=p.run_condition(case,arm,seed,protocol,directory/arm,spec,metrics,
                    provider_factory=partial(MeteredChat,stage_output_caps=ideas.CAPS))
                event(output/'steps.jsonl','condition_finished',seed=seed,arm=arm,status=result['status'],
                      committed_usd=result['committed_usd'])
                print(seed,arm,result['status'],result['committed_usd'],flush=True)
                report(output,spec)
            summaries=[read_json(directory/arm/'summary.json') for arm in spec['arms']]
            if all(s['status']=='complete' for s in summaries):
                symmetric.measure(directory/'direct',case,protocol,
                    directory/spec['arms'][0]/summaries[0]['final']['source'],
                    directory/spec['arms'][1]/summaries[1]['final']['source'])
    finally:
        result=report(output,spec)
        write_json(output/'status.json',dict(status='complete' if result['complete'] else 'pilot_incomplete',
                   committed_usd=result['committed_usd'],completed_usd=result['completed_usd']))
        event(output/'steps.jsonl','pilot_finished',complete=result['complete'],committed_usd=result['committed_usd'])
    if not result['complete']:
        raise SystemExit(2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['verify','pilot'])
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--screen',type=Path)
    parser.add_argument('--history',type=Path,nargs=3)
    parser.add_argument('--failed-round',type=Path)
    args=parser.parse_args()
    if args.phase=='verify':
        if args.screen is None or args.history is None or args.failed_round is None:
            parser.error('verify requires screen, three history roots and failed-round evidence')
        verify(args.output.resolve(),args.screen.resolve(),[p.resolve() for p in args.history],args.failed_round.resolve())
    else:
        pilot(args.output.resolve())


if __name__=='__main__': main()
