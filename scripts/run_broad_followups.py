"""Prospective matched matvec recovery and frozen-endpoint GPU ablations."""
import argparse
from decimal import Decimal
from functools import partial
import os
from pathlib import Path
import random
import subprocess
from scripts import run_broad_comparison as b
from kernel_study.records import ROOT, read_json, write_json, event, digest, code_hashes


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=['matvec','replay'])
    ap.add_argument('--parent',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--session',type=int,default=1)
    args=ap.parse_args()
    parent=args.parent.resolve();out=args.output.resolve()
    original=read_json(parent/'registration.json')
    usage=b.ledger_usage(parent.glob('tasks/*/campaign/*/*/chain-*/usage.sqlite3'))
    assert usage['calls']==1433 and not usage['pending_calls']
    assert Decimal(str(usage['committed_usd']))==Decimal('29.497504')
    assert read_json(parent/'verification.json')['status']=='passed'
    out.mkdir(parents=True,exist_ok=False)
    spec=dict(original,version='broad-followups-v1',condition_cap_usd=1.5,
              pilot_cap_usd=9,token_cap_per_condition=1000000,
              revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),code_hashes=code_hashes())
    spec['followup_runner_hash']=digest(Path(__file__).read_text())
    write_json(out/'registration.json',dict(spec=spec,parent_registration_hash=digest(original),
        parent_usage=usage,phase=args.phase,session=args.session,
        authorization='User: follow-ups sound reasonable, conduct them. $9 within unused $13.702496; no automatic retries.',
        maximum_conservative_exposure_usd='123.1303676'))
    plan=b.p.kernelbench.experiment();b.p.check_device(plan)
    journal=out/'steps.jsonl';event(journal,'started',phase=args.phase,session=args.session)
    def context(key):
        selected=original['selected_cases'][key];case=dict(selected['case'],id=key)
        case['problem']=b.p.benchmark_problem(b.p.kernelbench.task_path(case).read_text(),plan['timing']['warmup_ms'])
        case['test']=b.p.kernelbench.test_source(case)
        control=parent/'controls'/key
        metrics=read_json(control/'starting-metrics.json')['metrics']
        timing=read_json(control/'enabled/baseline.result.json')['profile']['kernel_timings']
        return case,b.make_protocol(spec,plan,metrics,selected['directions'],timing),metrics
    if args.phase=='matvec':
        assert os.getenv('OPENAI_API_KEY')
        case,protocol,metrics=context('l1-4')
        for i,seed in enumerate(b.SEEDS):
            folder=out/f'case-l1-4-seed-{seed}';folder.mkdir()
            order=b.ARMS if i%2==0 else b.ARMS[::-1]
            for arm in order:
                result=b.p.run_condition(case,arm,seed,protocol,folder/arm,spec,metrics,
                    provider_factory=partial(b.MeteredChat,stage_output_caps=b.ideas.CAPS))
                event(journal,'condition_finished',seed=seed,arm=arm,status=result['status'],cost=result['committed_usd'])
            summaries=[read_json(folder/a/'summary.json') for a in b.ARMS]
            if all(s['status']=='complete' for s in summaries):
                b.symmetric.measure(folder/'direct',case,protocol,*[folder/a/s['final']['source'] for a,s in zip(b.ARMS,summaries)])
        usage=b.ledger_usage(out.glob('case-*/*/chain-*/usage.sqlite3'))
        assert usage['committed_usd']<=9
        write_json(out/'usage.json',usage)
    else:
        assert not os.getenv('OPENAI_API_KEY')
        jobs=[]
        for key in ['l1-42','l2-56']:
            for seed in b.SEEDS:
                folder=parent/'tasks'/key/'campaign'/f'case-{key}-seed-{seed}'
                sources=[folder/a/read_json(folder/a/'summary.json')['final']['source'] for a in b.ARMS]
                jobs.append((f'{key}-{seed}-endpoint',key,*sources))
        sources_dir=out/'sources';sources_dir.mkdir()
        pool=(parent/'controls/l1-42/enabled/baseline.py').read_text()
        static=pool.replace('range(4)','tl.static_range(4)')
        assert static!=pool
        (sources_dir/'pool_static.py').write_text(static)
        jobs.append(('pool-static-vs-original','l1-42',sources_dir/'pool_static.py',parent/'controls/l1-42/enabled/baseline.py'))
        # Cross the same two tile/warp settings with both full-intermediate and partial-sum structures.
        folder=parent/'tasks/l2-56/campaign/case-l2-56-seed-503'
        full=(folder/'single-portfolio/candidate_006.py').read_text()
        partial_src=(folder/'multi-portfolio/candidate_004.py').read_text()
        full_other=full.replace('BM, BN, BK = 64, 128, 32','BM, BN, BK = 32, 256, 32').replace('num_warps=4','num_warps=8')
        partial_other=partial_src.replace('BM = 32','BM = 64').replace('BN = 256','BN = 128').replace('num_warps=8','num_warps=4')
        assert full_other!=full and partial_other!=partial_src
        for name,src in [('full_small',full_other),('partial_large',partial_other)]:
            (sources_dir/(name+'.py')).write_text(src)
        jobs.extend([
            ('gemm-full-tile-swap','l2-56',folder/'single-portfolio/candidate_006.py',sources_dir/'full_small.py'),
            ('gemm-partial-tile-swap','l2-56',sources_dir/'partial_large.py',folder/'multi-portfolio/candidate_004.py'),
            ('gemm-structure-large','l2-56',folder/'single-portfolio/candidate_006.py',sources_dir/'partial_large.py'),
            ('gemm-structure-small','l2-56',sources_dir/'full_small.py',folder/'multi-portfolio/candidate_004.py')])
        random.Random(7000+args.session).shuffle(jobs)
        write_json(out/'schedule.json',[dict(name=n,task=k,left=str(l),right=str(r),left_hash=digest(l.read_text()),right_hash=digest(r.read_text())) for n,k,l,r in jobs])
        statuses=[]
        for name,key,left,right in jobs:
            case,protocol,_=context(key)
            result=b.symmetric.measure(out/name,case,protocol,left,right)
            event(journal,'measurement_finished',name=name,result=result)
            statuses.append(result['status'])
        write_json(out/'status.json',dict(complete=all(s=='ok' for s in statuses),measurements=len(statuses),new_api_calls=0))
        if not all(s=='ok' for s in statuses):
            raise SystemExit('One or more replay/ablation measurements failed; inspect raw records.')
    event(journal,'finished',phase=args.phase)


if __name__=='__main__':main()
