import json
import sqlite3

import pytest

from kernel_study.records import digest, read_json, write_json
from scripts import run_idea_recovery as r


@pytest.fixture
def previous(tmp_path):
    root=tmp_path/'old'
    write_json(root/'portfolio-registration.json',dict(cases=[4,2],seed=201,revision='a'*40,
        condition_cap_usd=1,prior_committed_usd=70.5067896,model='test',endpoint='https://example.invalid',
        input_price=2,output_price=8,task_screen={'4':{},'2':{}}))
    for case in (4,2):
        for condition in r.p.CONDITIONS:
            directory=root/'campaign'/f'case-{case}'/condition
            write_json(directory/'summary.json',dict(error='mismatched shared evidence',committed_usd=.34506))
            chain=directory/'chain-0';chain.mkdir()
            with sqlite3.connect(chain/'usage.sqlite3') as db:
                db.execute('CREATE TABLE calls (committed REAL, completed REAL)')
                db.execute('INSERT INTO calls VALUES (?,?)',(.34506,.34506))
    return root


def test_recovery_carries_previous_spending_without_changing_search(previous):
    spec=r.recovery_registration(previous,'b'*40)
    assert spec['prior_committed_usd']==pytest.approx(73.2672696)
    assert spec['condition_cap_usd']==1 and spec['seed']==201 and spec['cases']==[4,2]
    assert spec['recovery']['previous_usage']['committed_usd']==2.76048
    assert spec['recovery']['approved_combined_incremental_usd']==10.76048
    assert read_json(previous/'portfolio-registration.json')['revision']=='a'*40


@pytest.mark.parametrize('failure',['unsettled','summary_mismatch','over_budget'])
def test_recovery_refuses_unsettled_or_unauthorized_spending(previous,failure):
    directory=previous/'campaign/case-4/single-chain'
    with sqlite3.connect(directory/'chain-0/usage.sqlite3') as db:
        if failure=='unsettled': db.execute('UPDATE calls SET completed=NULL')
        else: db.execute('UPDATE calls SET committed=.5, completed=.5')
    if failure=='over_budget':
        write_json(directory/'summary.json',dict(error='mismatched shared evidence',committed_usd=.5))
    with pytest.raises(ValueError): r.recovery_registration(previous,'b'*40)


@pytest.mark.parametrize('mutation',[None,'revision','hashes','registration','case_missing','case_failed','accounting'])
def test_paid_launch_requires_unchanged_gpu_gate_and_accounting(tmp_path,previous,monkeypatch,mutation):
    revision='b'*40
    monkeypatch.setattr(r.subprocess,'check_output',lambda *a,**k: revision)
    monkeypatch.setattr(r,'code_hashes',lambda: {'runner':'fixed'})
    output=tmp_path/'new'
    spec=r.recovery_registration(previous,revision)
    write_json(output/'portfolio-registration.json',spec)
    gate=dict(status='passed',new_api_calls=0,revision=revision,code_hashes={'runner':'fixed'},
              registration_hash=digest(spec),cases=[dict(case=c,status='passed',new_api_calls=0) for c in [4,2]])
    if mutation=='revision': gate['revision']='c'*40
    if mutation=='hashes': gate['code_hashes']={'runner':'changed'}
    if mutation=='registration': gate['registration_hash']='changed'
    if mutation=='case_missing': gate['cases'].pop()
    if mutation=='case_failed': gate['cases'][0]['status']='failed'
    if mutation=='accounting':
        with sqlite3.connect(previous/'campaign/case-4/single-chain/chain-0/usage.sqlite3') as db:
            db.execute('UPDATE calls SET completed=NULL')
    write_json(output/'verification.json',gate)
    if mutation:
        with pytest.raises(ValueError): r.authorize_pilot(output)
    else:
        assert r.authorize_pilot(output)==spec


def test_zero_api_gpu_gate_requires_both_positive_and_negative_controls(tmp_path,monkeypatch):
    source=tmp_path/'preflight/4/input.py';source.parent.mkdir(parents=True);source.write_text('baseline')
    problem=tmp_path/'problem.py';problem.write_text('problem')
    monkeypatch.setattr(r.p.starts,'start',lambda case:'baseline')
    monkeypatch.setattr(r.p.kernelbench,'task_path',lambda case:problem)
    monkeypatch.setattr(r.p.kernelbench,'test_source',lambda case:'test')
    monkeypatch.setattr(r.p,'benchmark_problem',lambda *a:'problem')
    monkeypatch.setattr(r.p.roles,'starting_metrics',lambda *a:{'kernel':{'counter':1}})
    monkeypatch.setattr(r.p,'search_protocol',lambda *a:{'feedback_mode':'timing-and-ncu'})
    modes=[]
    def search(case,variant,seed,protocol,provider,directory):
        assert isinstance(provider,r.NoInference)
        modes.append(protocol['feedback_mode'])
        directory.mkdir()
        if protocol['feedback_mode']=='timing-and-ncu':
            assert protocol['candidate_cap']==protocol['call_cap']==0
            (directory/'events.jsonl').write_text(json.dumps(dict(event='shared_evidence_verified'))+'\n')
            return dict(status='complete',budget=dict(calls=0))
        assert protocol['candidate_cap']==1 and protocol['call_cap']==4
        return dict(status='interrupted',budget=dict(calls=0,attempts=0),
                    stop_reason='shared_ncu_evidence_missing_or_mismatched')
    monkeypatch.setattr(r,'search',search)
    result=r.verify_case({'public_id':4},{'seed':201},{'timing':{'warmup_ms':1}},
                         tmp_path/'preflight',tmp_path/'verify')
    assert result['status']=='passed' and result['new_api_calls']==0
    assert modes==['timing-and-ncu','timing-and-compiler-resources']
