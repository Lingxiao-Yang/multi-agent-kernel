"""Reproduce the pinned offline analysis without altering the downloaded records.

Run from a checkout containing the executed revision:
  python results/broad_comparison_3632978/audit_results.py --repo .
Optionally verify the original transfer with --archive tmp/broad-completed.tar.xz.
Use Python 3.12, matching the experiment's AST serialization. No model calls or
GPU work are performed. Only audit.json is written persistently.
"""
import argparse
import ast
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tarfile


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path('.'))
    parser.add_argument('--archive',type=Path)
    args=parser.parse_args()
    if sys.version_info[:2] != (3,12):
        raise SystemExit('Use Python 3.12: AST hash serialization is Python-version dependent.')
    root=Path(__file__).resolve().parent
    study=root/'study'
    spec=read(study/'registration.json')
    repo=args.repo.resolve()
    def blob(path):
        return subprocess.check_output(['git','-c',f'safe.directory={repo.as_posix()}',
            '-C',str(repo),'show',f"{spec['revision']}:{path}"])
    for path,expected in spec['code_hashes'].items():
        assert sha(blob(path))==expected, path
    raw=read(root/'raw_manifest.json')
    for path,expected in raw['sha256'].items():
        assert sha((root/path).read_bytes())==expected, path
    if args.archive:
        assert sha(args.archive.read_bytes())==raw['archive_sha256']
        with tarfile.open(args.archive) as archive:
            files=[m for m in archive.getmembers() if m.isfile()]
            assert len(files)==len(raw['sha256'])
            for member in files:
                assert sha(archive.extractfile(member).read())==raw['sha256'][member.name]
    # Execute the exact registered analyzer, then restore its three derived files.
    derived=['analysis.json','analysis.md','mechanism-catalog.json']
    original={name:(study/name).read_bytes() for name in derived}
    namespace={'__name__':'pinned_broad_analyzer'}
    exec(compile(blob('scripts/analyze_broad_comparison.py'),'<pinned-analyzer>','exec'),namespace)
    try:
        reproduced=namespace['analyze'](study)
        expected=json.loads(original['analysis.json'])
        float_delta=reproduced['completed_usd']-expected['completed_usd']
        assert abs(float_delta)<1e-10
        reproduced['completed_usd']=expected['completed_usd']
        assert reproduced==expected
        assert read(study/'mechanism-catalog.json')==json.loads(original['mechanism-catalog.json'])
        assert (study/'analysis.md').read_bytes()==original['analysis.md']
    finally:
        for name,data in original.items():
            (study/name).write_bytes(data)
    catalog=json.loads(original['mechanism-catalog.json'])
    exact=Decimal(0);ledgers=0;calls=0
    for path in study.glob('tasks/*/campaign/*/*/chain-*/usage.sqlite3'):
        ledgers+=1
        with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
            records=db.execute('SELECT completed FROM calls').fetchall()
        assert all(r[0] is not None for r in records)
        calls+=len(records)
        exact+=sum((Decimal(str(r[0])) for r in records),Decimal(0))
    assert calls==expected['calls']==1433 and exact==Decimal('29.497504')
    interrupted=[];endpoints=[]
    for c in expected['conditions']:
        directory=study/'tasks'/c['task']/'campaign'/f"case-{c['task']}-seed-{c['seed']}"/c['arm']
        summary=read(directory/'summary.json')
        if c['status']!='complete':
            for p in directory.glob('chain-*/summary.json'):
                chain=read(p)
                if chain['status']=='interrupted':
                    interrupted.append(dict(task=c['task'],seed=c['seed'],arm=c['arm'],
                        chain=p.parent.name,reason=chain['stop_reason'],budget=chain['budget']))
            continue
        result=summary['final']['result']
        tree=ast.parse((directory/c['final_source']).read_text(encoding='utf-8'))
        dots=0;casts=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):
                if node.func.attr=='dot':
                    opts={k.arg:k.value for k in node.keywords}
                    assert isinstance(opts.get('input_precision'),ast.Constant)
                    assert opts['input_precision'].value=='ieee'
                    assert 'allow_tf32' not in opts
                    dots+=1
                if node.func.attr=='to':
                    casts.append(ast.unparse(node))
        env=result['environment']
        assert env['gpu']=='NVIDIA A100-PCIE-40GB' and env['triton']=='3.7.1'
        endpoints.append(dict(task=c['task'],seed=c['seed'],arm=c['arm'],source=c['final_source'],
            source_sha256=sha((directory/c['final_source']).read_bytes()),
            validation_cases=len(result['validation']),gpu_uuid=env['uuid'],
            ieee_dot_calls=dots,explicit_to_casts=casts))
    assert len(interrupted)==4 and all(x['reason']=='condition_token_reservation' for x in interrupted)
    aggregates=[]
    for task in spec['cases']:
        for arm in spec['arms']:
            rows=[x for x in catalog if x['task']==task and x['arm']==arm]
            conditions=[x for x in expected['conditions'] if x['task']==task and x['arm']==arm]
            aggregates.append(dict(task=task,arm=arm,candidates=len(rows),
                categories=dict(Counter(x['error_category'] for x in rows)),
                failure_to_valid_transitions=sum(x['failure_to_valid_transition'] for x in rows),
                repeated_error_categories=sum(x['repeated_error_category'] for x in rows),
                fallback_endpoints=sum(x.get('fallback',False) for x in conditions),
                completed_usd=str(sum((Decimal(str(x['completed_usd'])) for x in conditions),Decimal(0)))))
    report=dict(executed_revision=spec['revision'],registered_code_hashes_verified=len(spec['code_hashes']),
        audit_python=sys.version,
        raw_files_verified=len(raw['sha256']),archive_sha256=raw['archive_sha256'],
        analyzer_reproduced=True,mechanism_catalog_reproduced=True,
        completed_usd_float_delta=float_delta,
        float_note='Only completed_usd floating summation is allowed to differ by less than 1e-10; every other field matches exactly. Raw derived files restored byte-for-byte.',
        sqlite_ledgers=ledgers,calls=calls,settled_usd=str(exact),pending_calls=0,
        round_unspent_ceiling_usd=str(Decimal('43.20')-exact),
        conservative_exposure_usd=str(Decimal('84.6328636')+exact),
        counts=expected['counts'],candidate_history_records=len(catalog),
        complete_conditions=len(endpoints),interrupted_conditions=interrupted,
        endpoint_audit=endpoints,aggregates=aggregates)
    (root/'audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['registered_code_hashes_verified','raw_files_verified',
        'analyzer_reproduced','sqlite_ledgers','calls','settled_usd','counts','candidate_history_records']}))


if __name__=='__main__':
    main()
