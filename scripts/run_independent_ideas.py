"""Preregistered, budget-matched independent versus sequential idea generation."""
import argparse
import json
import os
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
from scripts.run_idea_recovery import verify_case

CASES = [4,2]
SEEDS = [301,302]
ARMS = ['single-portfolio','multi-portfolio']
PRIOR_EXPOSURE = Decimal('70.5067896')
PREVIOUS_SPENDING = Decimal('6.816428')


def spending(roots):
    amount=Decimal(0)
    calls=0
    fingerprints={}
    for root in roots:
        files=sorted((root/'campaign').glob('case-*/*/chain-*/usage.sqlite3'))
        if not files:
            raise ValueError('missing previous ledgers')
        for path in files:
            with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
                rows=db.execute('SELECT id,committed,completed,input_tokens,output_tokens FROM calls ORDER BY id').fetchall()
            for _,committed,completed,*_ in rows:
                if completed is None or committed!=completed or not Decimal(str(committed)).is_finite():
                    raise ValueError('unsettled or invalid prior ledger')
                amount+=Decimal(str(committed))
            calls+=len(rows)
            fingerprints[str(path.resolve())]=digest(rows)
    amount=amount.quantize(Decimal('0.000001'))
    if amount!=PREVIOUS_SPENDING or calls!=310:
        raise ValueError('previous spending changed; reconcile before launch')
    return dict(committed_usd=float(amount),calls=calls,ledger_hashes=fingerprints)


def registration(previous,failed,pilot_cap):
    cap=Decimal(str(pilot_cap))
    if not cap.is_finite() or cap<=0 or cap>8 or PRIOR_EXPOSURE+PREVIOUS_SPENDING+cap>100:
        raise ValueError('invalid or excessive pilot ceiling')
    old=read_json(previous/'portfolio-registration.json')
    return dict(revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        code_hashes=code_hashes(),cases=CASES,seeds=SEEDS,arms=ARMS,
        condition_cap_usd=float(cap/8),pilot_cap_usd=float(cap),prior_usage=spending([failed,previous]),
        prior_exposure_usd=float(PRIOR_EXPOSURE+PREVIOUS_SPENDING),
        previous=str(previous.resolve()),failed=str(failed.resolve()),
        model=old['model'],endpoint=old['endpoint'],input_price=old['input_price'],output_price=old['output_price'],
        task_screen=old['task_screen'],stage_sequence=list(ideas.STAGES),stage_output_caps=ideas.CAPS,
        idea_protocol=ideas.VERSION,candidates_per_arm=6,calls_per_arm=30,token_cap_per_arm=500000,
        design='Three independent two-attempt restarts in both arms. Only idea B visibility of idea A differs. Same system prompts, shared evidence, critic and judge. Malformed JSON becomes error context; no retry or skipped stage.',
        development_only=True)


def case_and_plan(case_id,previous):
    plan=p.kernelbench.experiment()
    case,ratio,hashes=p.check_preflight(case_id,previous/'preflight',plan)
    if ratio<1.2:
        raise ValueError('lost registered headroom')
    case['problem']=p.benchmark_problem(p.kernelbench.task_path(case).read_text(),plan['timing']['warmup_ms'])
    case['test']=p.kernelbench.test_source(case)
    return case,plan,hashes


def verify(output,previous,failed,pilot_cap):
    output.mkdir(parents=True,exist_ok=False)
    journal=output/'steps.jsonl'
    event(journal,'verification_started',new_api_calls=0)
    try:
        if os.getenv('OPENAI_API_KEY'):
            raise ValueError('verification must not have an API credential')
        spec=registration(previous,failed,pilot_cap)
        plan=p.kernelbench.experiment()
        device=p.check_device(plan)
        rows=p.screen(previous/'preflight',output/'task-screen.json')
        if rows!=read_json(previous/'task-screen.json')['rows']:
            raise ValueError('original screen changed')
        write_json(output/'registration.json',spec)
        controls=[]
        for case_id in CASES:
            case,plan,hashes=case_and_plan(case_id,previous)
            if hashes!=spec['task_screen'][str(case_id)]['hashes']:
                raise ValueError('shortlist evidence changed')
            controls.append(verify_case(case,dict(spec,seed=301),plan,previous/'preflight',output/'controls'/f'case-{case_id}'))
            event(journal,'gpu_control_passed',**controls[-1])
        # Recheck every available original registered pair, regardless of winner.
        pairs=[]
        for pair in read_json(previous/'campaign/portfolio-report.json')['pairs']:
            if pair['left_over_right_ms'] is None:
                continue
            left,right=pair['contrast'].split('-vs-')
            directory=previous/'campaign'/f"case-{pair['case']}"
            a,b=[read_json(directory/arm/'summary.json') for arm in (left,right)]
            if a['status']!='complete' or b['status']!='complete':
                raise ValueError('cannot replay incomplete finalist')
            case,_,_=case_and_plan(pair['case'],previous)
            result=symmetric.measure(output/'saved-pairs'/f"case-{pair['case']}"/pair['contrast'],case,
                a['manifest']['protocol'],directory/left/a['final']['source'],directory/right/b['final']['source'])
            pairs.append(dict(case=pair['case'],contrast=pair['contrast'],**result))
        write_json(output/'saved-pairs.json',dict(rows=pairs,new_api_calls=0))
        if any(row['status']!='ok' for row in pairs) or len(pairs)!=6:
            raise ValueError('saved finalist timing verification incomplete')
        write_json(output/'verification.json',dict(status='passed',registration_hash=digest(spec),
                   device=device,controls=controls,new_api_calls=0))
        write_json(output/'status.json',dict(status='verified',new_api_calls=0))
        event(journal,'verification_finished',status='passed',new_api_calls=0)
    except Exception as exc:
        write_json(output/'status.json',dict(status='verification_failed',error=str(exc),new_api_calls=0))
        event(journal,'verification_failed',error=str(exc),new_api_calls=0)
        raise


def report(output,spec):
    rows=[]
    pairs=[]
    for seed in SEEDS:
        for case in CASES:
            directory=output/'campaign'/f'case-{case}-seed-{seed}'
            for arm in ARMS:
                path=directory/arm/'summary.json'
                s=read_json(path) if path.exists() else dict(status='missing')
                # Count outstanding reservations even if a summary could not be written.
                committed=completed=0.
                for ledger in (directory/arm).glob('chain-*/usage.sqlite3'):
                    with sqlite3.connect(ledger.resolve().as_uri()+'?mode=ro',uri=True) as db:
                        c,d=db.execute('SELECT COALESCE(SUM(committed),0),COALESCE(SUM(completed),0) FROM calls').fetchone()
                    committed+=c;completed+=d
                rows.append(dict(case=case,seed=seed,arm=arm,status=s['status'],speedup=s.get('speedup'),
                                 committed_usd=committed,completed_usd=completed,error=s.get('error')))
            pair=directory/'direct/summary.json'
            pairs.append(dict(case=case,seed=seed,**(read_json(pair) if pair.exists() else dict(status='missing'))))
    complete=all(row['status']=='complete' for row in rows) and all(pair['status']=='ok' for pair in pairs)
    result=dict(complete=complete,rows=rows,pairs=pairs,committed_usd=sum(r['committed_usd'] for r in rows),
                completed_usd=sum(r['completed_usd'] for r in rows),
                caveat='Two development tasks and two seed blocks. Test information isolation, not generic agent superiority.')
    write_json(output/'report.json',result)
    return result


def pilot(output):
    spec=read_json(output/'registration.json')
    previous,failed=Path(spec['previous']),Path(spec['failed'])
    gate=read_json(output/'verification.json')
    if (spec!=registration(previous,failed,spec['pilot_cap_usd']) or gate['status']!='passed'
            or gate['registration_hash']!=digest(spec) or read_json(output/'status.json')['status']!='verified'):
        raise ValueError('verified registration/accounting changed or pilot already started')
    if not os.getenv('OPENAI_API_KEY'):
        raise ValueError('missing API credential')
    # Exclusive creation prevents concurrent resubmission from resetting allowances.
    (output/'pilot.lock').open('x').close()
    write_json(output/'status.json',dict(status='pilot_running'))
    try:
        p.check_device(p.kernelbench.experiment())
        for si,seed in enumerate(SEEDS):
            for ci,case_id in enumerate(CASES):
                case,plan,hashes=case_and_plan(case_id,previous)
                if hashes!=spec['task_screen'][str(case_id)]['hashes']:
                    raise ValueError('task evidence drift')
                directory=output/'campaign'/f'case-{case_id}-seed-{seed}'
                directory.mkdir(parents=True,exist_ok=False)
                metrics=p.roles.starting_metrics(directory,previous/'preflight'/str(case_id)/'input.py',p.kernelbench.task_path(case))
                protocol=p.search_protocol(spec,plan,metrics)
                protocol.update(idea_protocol=ideas.VERSION,call_cap=30,stage_output_caps=ideas.CAPS)
                order=ARMS if (si+ci)%2==0 else list(reversed(ARMS))
                write_json(directory/'schedule.json',dict(order=order,seed=seed))
                for arm in order:
                    event(output/'steps.jsonl','arm_started',case=case_id,seed=seed,arm=arm)
                    result=p.run_condition(case,arm,seed,protocol,directory/arm,spec,metrics,
                        provider_factory=partial(MeteredChat,stage_output_caps=ideas.CAPS))
                    event(output/'steps.jsonl','arm_finished',case=case_id,seed=seed,arm=arm,
                          status=result['status'],committed_usd=result['committed_usd'])
                    print(case_id,seed,arm,result['status'],result['estimated_usd'],flush=True)
                    report(output,spec)
                summaries=[read_json(directory/arm/'summary.json') for arm in ARMS]
                if all(s['status']=='complete' for s in summaries):
                    symmetric.measure(directory/'direct',case,protocol,
                        directory/ARMS[0]/summaries[0]['final']['source'],
                        directory/ARMS[1]/summaries[1]['final']['source'])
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
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--previous',type=Path)
    parser.add_argument('--failed',type=Path)
    parser.add_argument('--pilot-cap',type=float)
    args=parser.parse_args()
    if args.phase=='verify':
        if args.previous is None or args.failed is None or args.pilot_cap is None:
            parser.error('verify requires --previous, --failed and --pilot-cap')
        verify(args.output.resolve(),args.previous.resolve(),args.failed.resolve(),args.pilot_cap)
    else:
        pilot(args.output.resolve())


if __name__=='__main__': main()
