"""Reproduce the frozen task-screen decisions from downloaded artifacts."""
import argparse
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

from kernel_study.records import ROOT, digest, read_json, write_json
from scripts.run_broader_task_screen import PHASES, assess


def audit(root):
    study=root/'study'
    frozen=read_json(study/'registration.json')
    published=read_json(study/'screen.json')
    assert published['status']=='screened'
    assert published['new_api_calls']==0 and published['api_cost_usd']==0
    revision=frozen['revision']
    git=['git','-c','safe.directory='+ROOT.as_posix(),'-C',str(ROOT)]
    original_source=subprocess.check_output(git+['show',revision+':scripts/run_broader_task_screen.py']).decode()
    namespace={'__name__':'frozen_screen_audit'}
    exec(compile(original_source,'frozen_run_broader_task_screen.py','exec'),namespace)
    original_assess=namespace['assess']
    for name,expected in frozen['code_hashes'].items():
        text=subprocess.check_output(git+['show',revision+':'+name]).decode('utf-8').replace('\r\n','\n')
        assert digest(text)==expected, ('committed code drift',name)
    assert frozen['spec']==json.loads(subprocess.check_output(git+['show',revision+':configs/broader_task_screen.json']))
    assert frozen['plan']==json.loads(subprocess.check_output(git+['show',revision+':configs/agent_baseline.json']))
    rows=[]
    assert [r['case'] for r in published['rows']]==list(frozen['spec']['cases'])
    for recorded in published['rows']:
        key=recorded['case']
        case=frozen['spec']['cases'][key]
        folder=study/key
        reports={p:read_json(folder/(p+'.json')) for p in PHASES if (folder/(p+'.json')).exists()}
        failures={p:read_json(folder/(p+'.failed.json')) for p in PHASES if (folder/(p+'.failed.json')).exists()}
        if (folder/'input.py').exists():
            assert digest((folder/'input.py').read_text())==frozen['sources'][key]['native']
        if failures:
            assert not recorded['eligible'] and len(failures)==1
            failed_phase=next(iter(failures))
            assert list(reports)==list(PHASES[:PHASES.index(failed_phase)])
            assert recorded['reason']==failures[failed_phase]['error']
        else:
            try:
                result=original_assess(case,reports,frozen['spec'],frozen['plan'],frozen['sources'][key])
            except Exception as exc:
                assert not recorded['eligible'] and recorded['reason']==str(exc)
            else:
                assert recorded==dict(case=key,family=case['family'],**result)
        timings={}
        if 'preflight' in reports:
            for name,timing in reports['preflight']['timings'].items():
                for side in ('forward','start'):
                    values=timing[side]['samples_ms']
                    assert len(values)==frozen['plan']['timing']['timing_repeats']
                    assert all(math.isfinite(x) and x>0 for x in values)
                    assert statistics.median(values)==timing[side]['median_ms']
                ratio=timing['start']['median_ms']/timing['forward']['median_ms']
                assert math.isclose(ratio,timing['paired_speedup'],rel_tol=1e-12)
                timings[name]=dict(ms=timing['forward']['median_ms'],paired_native_ms=timing['start']['median_ms'],speedup=ratio)
        noise={}
        for phase in ('calibrate','hold'):
            if phase not in reports: continue
            control=reports[phase] if phase=='calibrate' else reports[phase]['self']
            calculated=[]
            for trial in control['trials']:
                ratios=[]
                for a,b in trial['rounds']:
                    for side in (a,b): assert statistics.median(side['samples_ms'])==side['median_ms']
                    ratios.append(b['median_ms']/a['median_ms'])
                assert ratios==trial['ratios']
                calculated.append(min(ratios)>control['threshold'])
            assert sum(calculated)==control['confirmations']
            noise[phase]=dict(trials=len(calculated),false_wins=sum(calculated),threshold=control['threshold'])
        try:
            if failures:
                raise ValueError(recorded['reason'])
            corrected=assess(case,reports,frozen['spec'],frozen['plan'],frozen['sources'][key])
        except Exception as exc:
            corrected=dict(eligible=False,reason=str(exc))
        rows.append(dict(**recorded,corrected_assessment=corrected,completed_phases=list(reports),failures=failures,timings=timings,noise=noise,
                         stress_samples=len(reports.get('stress',{}).get('checks',{}).get('native',[]))))
    assert [r['case'] for r in rows if r['eligible']]==published['eligible_cases']
    assert not list(study.rglob('usage.sqlite3')), 'unexpected inference ledger'
    output=dict(revision=revision,assessment_revision=subprocess.check_output(git+['rev-parse','HEAD']).decode().strip(),
                corrected_assessor_sha256=digest((ROOT/'scripts/run_broader_task_screen.py').read_text()),
                verified_code_files=len(frozen['code_hashes']),new_api_calls=0,
                api_cost_usd=0,original_eligible_cases=published['eligible_cases'],
                corrected_eligible_cases=[r['case'] for r in rows if r['corrected_assessment']['eligible']],
                correction='Use the same GPU-name case/hyphen normalization as check_device; raw results unchanged.',
                rows=rows)
    write_json(root/'audit-summary.json',output)
    manifest={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(root.rglob('*')) if p.is_file() and p.name!='artifact-sha256.json'
              and '__pycache__' not in p.parts and p.suffix!='.pyc'}
    write_json(root/'artifact-sha256.json',manifest)
    print(json.dumps(output,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    audit(parser.parse_args().root)
