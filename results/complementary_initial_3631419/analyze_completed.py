"""Reproduce zero-spend failure accounting and numerical diagnostic totals."""
import hashlib
import json
import math
import subprocess
from pathlib import Path

from kernel_study.records import ROOT,digest,read_json,write_json


def audit(root):
    registration=read_json(root/'diagnosis/registration.json')
    revision=registration['revision']
    git=['git','-c','safe.directory='+ROOT.as_posix(),'-C',str(ROOT)]
    assert revision=='8d3e3747b27187e07420ee6d7ba6b5ca0152c13d'
    for path,expected in registration['code_hashes'].items():
        source=subprocess.check_output(git+['show',revision+':'+path]).decode().replace('\r\n','\n')
        assert digest(source)==expected,path
    assert read_json(root/'study/registration.json')['code_hashes']==registration['code_hashes']
    assert read_json(root/'study/status.json')['new_api_calls']==0
    assert read_json(root/'study/status.json')['status']=='verification_failed'
    assert not list((root/'study').rglob('usage.sqlite3'))
    assert not (root/'study/pilot.lock').exists()
    diagnosis=read_json(root/'diagnosis/diagnosis.json')
    rows=diagnosis['rows']
    assert len(rows)==20 and diagnosis['new_api_calls']==0
    expected=[(s,'random') for s in registration['plan']['final_validation_seeds']]
    expected += [(10001,e) for e in ['zeros','constant','large','negative','alternating_sign']]
    totals={}
    for variant,source_hash in registration['sources'].items():
        assert digest((root/'diagnosis'/(variant+'.py')).read_text())==source_hash
        samples=[r for r in rows if r['variant']==variant]
        assert [(r['seed'],r['edge']) for r in samples]==expected
        for row in samples:
            assert row['status']=='measured' and row['elements']==1024
            gate='eager' if row['edge']=='random' else 'fp64'
            assert row['registered_gate']==gate and row['gate_bad_count']==row[gate+'_bad_count']
            assert not row['failing_elements_truncated']
            assert row['gate_bad_count']==len(row['failing_elements'])
            assert row['native_closer_at_failed_elements']==sum(d['native_fp64_error']<d['eager_fp64_error'] for d in row['failing_elements'])
            for d in row['failing_elements']:
                assert 0<=d['index']<1024
                assert math.isclose(abs(d['native']-d['fp64']),d['native_fp64_error'],abs_tol=1e-12)
                assert math.isclose(abs(d['eager']-d['fp64']),d['eager_fp64_error'],abs_tol=1e-12)
                allowed=d['eager_fp64_error']+registration['case']['atol']+registration['case']['rtol']*abs(d['fp64'])
                assert math.isclose(allowed,d['fp64_tolerance'],abs_tol=1e-12)
        passed=all(r['gate_bad_count']==0 for r in samples)
        assert diagnosis['all_registered_numeric_checks_passed'][variant]==passed
        totals[variant]=dict(samples=10,numeric_pass=passed,
            random_bad_by_seed={str(r['seed']):r['gate_bad_count'] for r in samples if r['edge']=='random'},
            edge_bad={r['edge']:r['gate_bad_count'] for r in samples if r['edge']!='random'},
            total_bad_elements=sum(r['gate_bad_count'] for r in samples),
            total_tested_elements=sum(r['elements'] for r in samples),
            closer_to_fp64_among_rejected=sum(r['native_closer_at_failed_elements'] for r in samples))
    summary=dict(revision=revision,verified_code_files=len(registration['code_hashes']),api_calls=0,api_cost_usd=0,
                 diagnostic=totals,pilot_status='cancelled before execution after verification failed',
                 verification_error=read_json(root/'study/status.json')['error'],
                 note='No single/multi outcomes exist. Neither numerical variant qualifies under unchanged gates.')
    write_json(root/'audit-summary.json',summary)
    manifest={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(root.rglob('*')) if p.is_file() and p.name!='artifact-sha256.json'
              and '__pycache__' not in p.parts and p.suffix!='.pyc'}
    write_json(root/'artifact-sha256.json',manifest)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    audit(parser.parse_args().root)
