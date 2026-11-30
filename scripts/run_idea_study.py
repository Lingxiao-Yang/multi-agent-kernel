"""Zero-inference task screening followed by a separately scheduled $8 pilot."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from kernel_study.campaign.portfolio import report, run_case, screen, validate_registration
from kernel_study.records import ROOT, digest, event, read_json, write_json


def screen_and_freeze(root, prior):
    if (root/'screen-started.json').exists():
        raise ValueError('screen already started; do not overwrite its records')
    write_json(root/'screen-started.json', dict(status='running'))
    journal=root/'steps.jsonl'
    plan=read_json(ROOT/'configs/agent_baseline.json')
    rules=read_json(ROOT/'configs/idea_task_screen.json')
    for case in plan['cases']:
        for phase in ('preflight','stress','calibrate','hold'):
            command=[sys.executable,'-c','from kernel_study.cli import main; main()',
                     'preflight',phase,'--case',case,'--output',str(root/'preflight')]
            event(journal,'screen_phase_started',case=case,phase=phase,command=command)
            with (root/f'screen-{case}-{phase}.log').open('w') as log:
                try:
                    result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=600)
                    code=result.returncode
                except subprocess.TimeoutExpired:
                    code=124
            event(journal,'screen_phase_finished',case=case,phase=phase,returncode=code)
            if code:
                break
    rows=screen(root/'preflight',root/'task-screen.json')
    eligible=sorted([r for r in rows if r['eligible']],key=lambda r:(-r['reference_speedup'],r['case']))
    if len(eligible)<2:
        write_json(root/'status.json',dict(status='screen_insufficient',eligible=len(eligible),new_api_calls=0))
        raise SystemExit('Fewer than two eligible tasks; paid pilot will not run.')
    chosen=eligible[:2]
    revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    spec=dict(revision=revision,cases=[r['case'] for r in chosen],seed=201,condition_cap_usd=1,
              prior_committed_usd=prior,model='gpt-4.1-2025-04-14',endpoint='https://api.openai.com/v1',
              input_price=2,output_price=8,screen_criteria_hash=digest(rules),
              task_screen={str(r['case']):dict(r,algorithm_directions=rules['algorithm_directions'][str(r['case'])])
                           for r in chosen})
    validate_registration(spec)
    write_json(root/'portfolio-registration.json',spec)
    write_json(root/'status.json',dict(status='screen_complete',selected=spec['cases'],new_api_calls=0))
    event(journal,'shortlist_frozen',registration=spec)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['screen','pilot'])
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--prior-exposure',type=float,required=True)
    args=parser.parse_args();root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    if args.phase=='screen':
        screen_and_freeze(root,args.prior_exposure)
    else:
        if read_json(root/'status.json')['status']!='screen_complete':
            raise ValueError('paid pilot requires completed fresh task screen')
        spec=validate_registration(read_json(root/'portfolio-registration.json'))
        if spec['prior_committed_usd']!=args.prior_exposure:
            raise ValueError('budget registration changed')
        if not os.getenv('OPENAI_API_KEY'):
            raise ValueError('missing API key')
        write_json(root/'status.json',dict(status='pilot_running',cases=spec['cases']))
        for case in spec['cases']:
            run_case(argparse.Namespace(case=case,registration=root/'portfolio-registration.json',
                                       preflight=root/'preflight',output=root/'campaign'))
        report(root/'campaign')
        result=read_json(root/'campaign/portfolio-report.json')
        write_json(root/'status.json',dict(status='complete' if result['complete'] else 'pilot_incomplete',
                                         estimated_usd=result['estimated_usd']))
        event(root/'steps.jsonl','pilot_finished',complete=result['complete'],estimated_usd=result['estimated_usd'])
        if not result['complete']: raise SystemExit(2)


if __name__=='__main__': main()
