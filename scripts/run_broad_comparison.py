"""Six-task matched comparison, with no library-headroom exclusion or paid retries."""
import argparse
from decimal import Decimal
from functools import partial
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess

from kernel_study.agents import ideas
from kernel_study.campaign import portfolio as p
from kernel_study.judge import symmetric
from kernel_study.providers import MeteredChat
from kernel_study.records import ROOT, code_hashes, digest, event, read_json, write_json
from scripts.run_broader_task_screen import PHASES, assess
from scripts.run_complementary_repair import prior_usage
from scripts.run_idea_recovery import verify_case

KEYS=['l1-4','l1-2','l1-89','l1-82','l1-42','l2-56']
SEEDS=[501,502,503]
ARMS=['single-portfolio','multi-portfolio']


def ledger_usage(paths):
    cost=settled=Decimal(0)
    calls=pending=0
    hashes={}
    for path in sorted(paths):
        with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
            rows=db.execute('SELECT id,committed,completed,input_tokens,output_tokens FROM calls ORDER BY id').fetchall()
        for _,committed,completed,*_ in rows:
            value=Decimal(str(committed))
            if not value.is_finite() or value<0:
                raise ValueError('invalid usage reservation')
            cost+=value
            if completed is None:
                pending+=1
            else:
                actual=Decimal(str(completed))
                if not actual.is_finite() or actual<0 or actual!=value:
                    raise ValueError('invalid settled usage')
                settled+=actual
        calls+=len(rows)
        hashes[str(path.resolve())]=digest(rows)
    return dict(calls=calls,committed_usd=float(cost),completed_usd=float(settled),
                pending_calls=pending,ledger_hashes=hashes)


def validate_spec(spec,authorization):
    if (spec['cases']!=KEYS or spec['seeds']!=SEEDS or spec['arms']!=ARMS or
            spec['chain_attempts']!=[4,4] or spec['token_cap_per_condition']!=500000):
        raise ValueError('unregistered matrix')
    cap=Decimal(str(spec['pilot_cap_usd']))
    each=Decimal(str(spec['condition_cap_usd']))
    if (not cap.is_finite() or not each.is_finite() or each<=0 or cap!=each*36 or cap>Decimal('43.2') or
            cap>Decimal(str(authorization['round_cap_usd'])) or
            Decimal('84.6328636')+cap>Decimal(str(authorization['overall_conservative_cap_usd']))):
        raise ValueError('unapproved spending ceiling')
    if (spec['model']!='gpt-4.1-2025-04-14' or spec['endpoint']!='https://api.openai.com/v1' or
            spec['input_price']!=2 or spec['output_price']!=8 or
            spec['precision_policy']!='explicit-ieee-dot-v1' or
            spec['diagnostic_feedback']!='compiler-facts-v1' or spec['ncu_capture']!='cuda-profiler-api-v1'):
        raise ValueError('unregistered model or evidence policy')
    return spec


def selected_cases(scratch):
    plan=p.kernelbench.experiment()
    old=scratch/'idea-search-recovery-20261130/study'
    broad=scratch/'broader-tasks-20261201/study'
    frozen=read_json(broad/'registration.json')
    if frozen['plan']!=plan or frozen['spec']!=read_json(ROOT/'configs/broader_task_screen.json'):
        raise ValueError('historical screen definition changed')
    menu=read_json(ROOT/'configs/idea_task_screen.json')['algorithm_directions']
    rows={}
    for key in KEYS:
        if key in ('l1-4','l1-2'):
            number=int(key.split('-')[1])
            case,headroom,hashes=p.check_preflight(number,old/'preflight',plan)
            rows[key]=dict(case=case,headroom=headroom,screen_hashes=hashes,directions=menu[str(number)],
                           native_hash=digest(p.starts.start(case)),upstream_hash=digest(p.kernelbench.task_path(case).read_text()))
        else:
            case=dict(frozen['spec']['cases'][key])
            reports={phase:read_json(broad/key/(phase+'.json')) for phase in PHASES}
            # New prospective selection policy only. Old screen records remain unchanged.
            result=assess(case,reports,dict(frozen['spec'],min_reference_headroom=0),plan,frozen['sources'][key])
            if not result['eligible']:
                raise ValueError('numerical/timing eligibility failed')
            if (digest(p.starts.start(case))!=frozen['sources'][key]['native'] or
                    digest(p.kernelbench.task_path(case).read_text())!=frozen['sources'][key]['upstream']):
                raise ValueError('screen source drift')
            rows[key]=dict(case=case,headroom=result['reference_speedup'],screen_hashes=result['hashes'],
                directions=case['algorithm_directions'],native_hash=frozen['sources'][key]['native'],
                upstream_hash=frozen['sources'][key]['upstream'])
    return rows


def registration(scratch):
    authorization=read_json(ROOT/'configs/broad_comparison_authorization.json')
    spec=validate_spec(read_json(ROOT/'configs/broad_comparison.json'),authorization)
    roots=[scratch/name/'study' for name in ['idea-search-20261130','idea-search-recovery-20261130','independent-ideas-20261201']]
    prior=prior_usage(roots)
    last=scratch/'complementary-repair-recovery-20261202/study'
    recent=ledger_usage((last/'campaign').glob('case-*/*/chain-*/usage.sqlite3'))
    if (read_json(last/'status.json')['status']!='complete' or recent['calls']!=160 or recent['pending_calls'] or
            Decimal(str(recent['committed_usd']))!=Decimal('3.161564')):
        raise ValueError('latest cohort usage changed; reconcile before inference')
    return dict(spec,authorization=authorization,scratch=str(scratch.resolve()),
                revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
                code_hashes=code_hashes(),prior_usage=prior,recent_usage=recent,selected_cases=selected_cases(scratch),
                stage_sequence=list(ideas.STAGES),stage_output_caps=ideas.CAPS)


def make_protocol(spec,plan,metrics,directions,kernel_timings):
    protocol=p.search_protocol(spec,plan,metrics)
    protocol.update(idea_protocol=ideas.VERSION,chain_attempts=spec['chain_attempts'],candidate_cap=8,call_cap=40,
                    stage_output_caps=ideas.CAPS,direction_menu=directions,profile_scope_note=spec['profile_scope_note'],
                    shared_kernel_timings=kernel_timings)
    return protocol


def verify(output,scratch):
    if os.getenv('OPENAI_API_KEY'):
        raise ValueError('verification requires no API credential')
    output.mkdir(parents=True,exist_ok=False)
    journal=output/'steps.jsonl'
    event(journal,'verification_started',new_api_calls=0)
    try:
        spec=registration(scratch)
        write_json(output/'registration.json',spec)
        plan=p.kernelbench.experiment()
        device=p.check_device(plan)
        controls=[]
        for key in KEYS:
            case=spec['selected_cases'][key]['case']
            folder=output/'preflight'/str(case['public_id'])
            folder.mkdir(parents=True)
            (folder/'input.py').write_text(p.starts.start(case))
            event(journal,'case_verification_started',case=key,new_api_calls=0)
            control=verify_case(case,dict(spec,seed=501),plan,output/'preflight',output/'controls'/key)
            profile=read_json(output/'controls'/key/'enabled/baseline.result.json')['profile']
            if not profile.get('kernel_timings',{}).get('kernels'):
                raise ValueError('missing kernel timing coverage')
            controls.append(dict(key=key,**control))
            write_json(output/'partial-verification.json',controls)
            event(journal,'case_verification_passed',case=key,new_api_calls=0)
        write_json(output/'verification.json',dict(status='passed',registration_hash=digest(spec),device=device,
                                                  controls=controls,new_api_calls=0))
        write_json(output/'status.json',dict(status='verified',new_api_calls=0))
        event(journal,'verification_finished',new_api_calls=0)
    except Exception as exc:
        write_json(output/'status.json',dict(status='verification_failed',error=str(exc),new_api_calls=0))
        event(journal,'verification_failed',error=str(exc),new_api_calls=0)
        raise


def report_task(output,key,spec):
    root=output/'tasks'/key
    rows=[];pairs=[]
    for seed in SEEDS:
        directory=root/'campaign'/f'case-{key}-seed-{seed}'
        for arm in ARMS:
            path=directory/arm/'summary.json'
            summary=read_json(path) if path.exists() else dict(status='missing')
            usage=ledger_usage((directory/arm).glob('chain-*/usage.sqlite3'))
            rows.append(dict(task=key,seed=seed,arm=arm,status=summary['status'],speedup=summary.get('speedup'),
                             error=summary.get('error'),**usage))
        path=directory/'direct/summary.json'
        pairs.append(dict(task=key,seed=seed,**(read_json(path) if path.exists() else dict(status='missing'))))
    complete=all(r['status']=='complete' for r in rows) and all(r['status']=='ok' for r in pairs)
    result=dict(complete=complete,rows=rows,pairs=pairs,committed_usd=sum(r['committed_usd'] for r in rows),
                completed_usd=sum(r['completed_usd'] for r in rows),pending_calls=sum(r['pending_calls'] for r in rows))
    write_json(root/'report.json',result)
    return result


def authorize_task(output,key):
    if key not in KEYS:
        raise ValueError('unregistered task')
    spec=read_json(output/'registration.json')
    gate=read_json(output/'verification.json')
    if (spec!=registration(Path(spec['scratch'])) or gate['status']!='passed' or gate['new_api_calls']!=0 or
            gate['registration_hash']!=digest(spec) or [c['key'] for c in gate['controls']]!=KEYS or
            any(c['status']!='passed' or c['new_api_calls']!=0 for c in gate['controls'])):
        raise ValueError('verification or accounting drift')
    return spec


def pilot(output,key):
    spec=authorize_task(output,key)
    if not os.getenv('OPENAI_API_KEY'):
        raise ValueError('missing API credential')
    root=output/'tasks'/key
    root.mkdir(parents=True,exist_ok=False)  # exclusive task ownership; never reset a partial allowance
    (root/'pilot.lock').touch(exist_ok=False)
    write_json(root/'status.json',dict(status='running'))
    journal=root/'steps.jsonl'
    try:
        plan=p.kernelbench.experiment();device=p.check_device(plan)
        event(journal,'task_started',task=key,device=device,ceiling_usd=spec['condition_cap_usd']*6)
        selected=spec['selected_cases'][key]
        case=dict(selected['case'],id=key)
        case['problem']=p.benchmark_problem(p.kernelbench.task_path(case).read_text(),plan['timing']['warmup_ms'])
        case['test']=p.kernelbench.test_source(case)
        control=output/'controls'/key
        metrics=read_json(control/'starting-metrics.json')['metrics']
        kernel_timings=read_json(control/'enabled/baseline.result.json')['profile']['kernel_timings']
        protocol=make_protocol(spec,plan,metrics,selected['directions'],kernel_timings)
        for index,seed in enumerate(SEEDS):
            directory=root/'campaign'/f'case-{key}-seed-{seed}'
            directory.mkdir(parents=True,exist_ok=False)
            order=ARMS if (KEYS.index(key)+index)%2==0 else ARMS[::-1]
            write_json(directory/'schedule.json',dict(task=key,seed=seed,order=order))
            for arm in order:
                event(journal,'condition_started',task=key,seed=seed,arm=arm)
                result=p.run_condition(case,arm,seed,protocol,directory/arm,spec,metrics,
                    provider_factory=partial(MeteredChat,stage_output_caps=ideas.CAPS))
                event(journal,'condition_finished',task=key,seed=seed,arm=arm,status=result['status'],
                      committed_usd=result['committed_usd'])
                print(key,seed,arm,result['status'],result['committed_usd'],flush=True)
                report_task(output,key,spec)
            summaries=[read_json(directory/arm/'summary.json') for arm in ARMS]
            if all(s['status']=='complete' for s in summaries):
                symmetric.measure(directory/'direct',case,protocol,
                    directory/ARMS[0]/summaries[0]['final']['source'],directory/ARMS[1]/summaries[1]['final']['source'])
    finally:
        result=report_task(output,key,spec)
        write_json(root/'status.json',dict(status='complete' if result['complete'] else 'incomplete',
                    committed_usd=result['committed_usd'],completed_usd=result['completed_usd'],pending_calls=result['pending_calls']))
        event(journal,'task_finished',complete=result['complete'],committed_usd=result['committed_usd'])
    if not result['complete']:
        raise SystemExit(2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['verify','pilot'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--scratch',type=Path)
    parser.add_argument('--task',choices=KEYS)
    args=parser.parse_args()
    if args.phase=='verify':
        if args.scratch is None: parser.error('verify requires scratch')
        verify(args.output.resolve(),args.scratch.resolve())
    else:
        if args.task is None: parser.error('pilot requires task')
        pilot(args.output.resolve(),args.task)


if __name__=='__main__': main()
