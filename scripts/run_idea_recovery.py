"""GPU-only evidence gate, then a separately scheduled, fresh matched pilot."""
import argparse
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

from kernel_study.agents.local import search
from kernel_study.campaign import portfolio as p
from kernel_study.records import ROOT, code_hashes, digest, event, read_json, write_json

# Explicit authorization: original $8 plus $2.76048 approved after the failed run.
APPROVED_INCREMENTAL_USD = Decimal('10.76048')
CONDITION_CAP_USD = 1


class NoInference:
    name = 'gpu-verification-no-inference'
    model = 'none'

    def complete(self, *args, **kwargs):
        raise RuntimeError('verification attempted an inference call')


def previous_accounting(previous):
    spec = p.validate_registration(read_json(previous/'portfolio-registration.json'))
    totals = dict(calls=0, committed_usd=0., completed_usd=0.)
    for case in spec['cases']:
        for condition in p.CONDITIONS:
            directory = previous/'campaign'/f'case-{case}'/condition
            summary = read_json(directory/'summary.json')
            if summary.get('error') != 'mismatched shared evidence':
                raise ValueError('recovery requires the preserved failed-evidence cohort')
            ledgers = sorted(directory.glob('chain-*/usage.sqlite3'))
            if not ledgers:
                raise ValueError('missing previous ledger')
            committed = completed = 0.
            for ledger in ledgers:
                with sqlite3.connect(ledger.resolve().as_uri()+'?mode=ro',uri=True) as db:
                    calls = db.execute('SELECT committed,completed FROM calls').fetchall()
                if any(b is None or a != b or not math.isfinite(a) or a < 0 for a,b in calls):
                    raise ValueError('previous spending is unsettled or invalid')
                totals['calls'] += len(calls)
                committed += sum(a for a,b in calls)
                completed += sum(b for a,b in calls)
            if not math.isclose(committed,summary['committed_usd'],abs_tol=1e-9):
                raise ValueError('previous summary and ledger disagree')
            totals['committed_usd'] += committed
            totals['completed_usd'] += completed
    # Registered prices yield micro-dollar precision; remove binary float noise.
    for key in ('committed_usd','completed_usd'):
        totals[key] = float(Decimal(str(totals[key])).quantize(Decimal('0.000001')))
    if Decimal(str(totals['committed_usd'])) + 8*CONDITION_CAP_USD > APPROVED_INCREMENTAL_USD:
        raise ValueError('recovery exceeds combined incremental authorization')
    return totals


def recovery_registration(previous, revision):
    original = read_json(previous/'portfolio-registration.json')
    usage = previous_accounting(previous)
    spec = dict(original, revision=revision, condition_cap_usd=CONDITION_CAP_USD,
                prior_committed_usd=float(Decimal(str(original['prior_committed_usd']))+
                                          Decimal(str(usage['committed_usd']))))
    spec['recovery'] = dict(previous_directory=str(previous.resolve()), previous_revision=original['revision'],
                            previous_registration_hash=digest(original), previous_usage=usage,
                            approved_combined_incremental_usd=float(APPROVED_INCREMENTAL_USD),
                            note='Fresh cohort; preserve original shortlist, seeds, model and search limits. Do not pool with failed cohort.')
    return p.validate_registration(spec)


def verify_case(case, spec, plan, preflight, directory):
    directory.mkdir(parents=True,exist_ok=False)
    source = preflight/str(case['public_id'])/'input.py'
    if digest(source.read_text()) != digest(p.starts.start(case)):
        raise ValueError('preflight input source changed')
    case = dict(case, problem=p.benchmark_problem(p.kernelbench.task_path(case).read_text(),plan['timing']['warmup_ms']),
                test=p.kernelbench.test_source(case))
    metrics = (p.roles.starting_metrics(directory,source,p.kernelbench.task_path(case),case=case)
               if spec.get('ncu_capture')=='cuda-profiler-api-v1' else
               p.roles.starting_metrics(directory,source,p.kernelbench.task_path(case)))
    protocol = p.search_protocol(spec,plan,metrics)
    # Real GPU worker, baseline correctness and fresh endpoint validation; no provider/network.
    positive = search(case,'single',spec['seed'],dict(protocol,candidate_cap=0,call_cap=0),
                      NoInference(),directory/'enabled')
    events = [json.loads(line) for line in (directory/'enabled/events.jsonl').read_text().splitlines()]
    if (positive['status']!='complete' or positive['budget']['calls']!=0
            or not any(e['event']=='shared_evidence_verified' for e in events)):
        raise ValueError('enabled GPU evidence verification failed')
    # Deliberately recreate the original omission with an otherwise callable search.
    negative = search(case,'multi',spec['seed'],dict(protocol,candidate_cap=1,call_cap=4,
                      feedback_mode='timing-and-compiler-resources'),NoInference(),directory/'disabled')
    if (negative['status']!='interrupted' or negative['budget']['calls']!=0
            or negative['budget']['attempts']!=0
            or negative['stop_reason']!='shared_ncu_evidence_missing_or_mismatched'):
        raise ValueError('disabled GPU evidence did not fail before inference')
    result = dict(case=case['public_id'],status='passed',new_api_calls=0,
                  metric_hash=digest(metrics),positive=positive['status'],negative=negative['stop_reason'])
    write_json(directory/'verification.json',result)
    return result


def verify(previous, output):
    output.mkdir(parents=True,exist_ok=False)
    journal = output/'steps.jsonl'
    event(journal,'recovery_verification_started',previous=str(previous),new_api_calls=0)
    try:
        if os.getenv('OPENAI_API_KEY'):
            raise ValueError('verification must run without API credentials')
        revision = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
        spec = recovery_registration(previous,revision)
        plan = p.kernelbench.experiment()
        device = p.check_device(plan)
        # Audit all six original screen rows, not only the two favorable selections.
        rows = p.screen(previous/'preflight',output/'task-screen.json')
        if rows != read_json(previous/'task-screen.json')['rows']:
            raise ValueError('screen records or current task/runtime inputs changed')
        rules = read_json(ROOT/'configs/idea_task_screen.json')
        if digest(rules) != spec['screen_criteria_hash']:
            raise ValueError('task selection rules changed')
        shutil.copytree(previous/'preflight',output/'preflight')
        write_json(output/'portfolio-registration.json',spec)
        results = []
        for case_id in spec['cases']:
            case,ratio,hashes = p.check_preflight(case_id,output/'preflight',plan)
            if ratio < 1.2 or hashes != spec['task_screen'][str(case_id)]['hashes']:
                raise ValueError('shortlist evidence changed')
            results.append(verify_case(case,spec,plan,output/'preflight',output/'verification'/f'case-{case_id}'))
            event(journal,'case_evidence_verified',**results[-1])
        write_json(output/'verification.json',dict(status='passed',revision=revision,code_hashes=code_hashes(),
                   registration_hash=digest(spec),device=device,cases=results,new_api_calls=0))
        write_json(output/'status.json',dict(status='screen_complete',selected=spec['cases'],new_api_calls=0,
                   screen_source=str(previous/'preflight'),verification='passed'))
        event(journal,'recovery_ready',registration=spec,new_api_calls=0)
    except Exception as exc:
        write_json(output/'status.json',dict(status='verification_failed',error=str(exc),new_api_calls=0))
        event(journal,'recovery_verification_failed',error=str(exc),new_api_calls=0)
        raise


def authorize_pilot(output):
    spec = p.validate_registration(read_json(output/'portfolio-registration.json'))
    gate = read_json(output/'verification.json')
    revision = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    if (gate['status']!='passed' or gate['new_api_calls']!=0 or gate['revision']!=revision
            or spec['revision']!=revision or gate['code_hashes']!=code_hashes()
            or gate['registration_hash']!=digest(spec)
            or [row['case'] for row in gate['cases']]!=spec['cases']
            or any(row['status']!='passed' or row['new_api_calls']!=0 for row in gate['cases'])):
        raise ValueError('pilot requires matching successful GPU verification')
    previous = Path(spec['recovery']['previous_directory'])
    if spec != recovery_registration(previous,revision):
        raise ValueError('previous accounting or recovery registration changed')
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['verify','pilot'])
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--previous',type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.phase=='verify':
        if args.previous is None: parser.error('--previous is required for verify')
        verify(args.previous.resolve(),output)
    else:
        spec = authorize_pilot(output)
        event(output/'steps.jsonl','verified_pilot_launch',condition_cap_usd=spec['condition_cap_usd'],
              prior_exposure_usd=spec['prior_committed_usd'])
        subprocess.run([sys.executable,'-m','scripts.run_idea_study','pilot','--output',str(output),
                        '--prior-exposure',str(spec['prior_committed_usd'])],check=True)


if __name__=='__main__': main()
