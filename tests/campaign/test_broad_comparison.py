import json
from functools import partial
import sqlite3

import pytest

from kernel_study.agents import ideas, local
from kernel_study.campaign import portfolio as p
from kernel_study.judge import select
from kernel_study.providers import ChatProvider, MeteredChat, Reply
from kernel_study.records import ROOT, code_hashes, read_json, write_json
from scripts import run_broad_comparison as runner
from scripts.analyze_broad_comparison import analyze, error_category, lexical_similarity


def spec():
    return read_json(ROOT/'configs/broad_comparison.json')


@pytest.mark.parametrize('field,value',[('pilot_cap_usd',44),('condition_cap_usd',1.3),
    ('pilot_cap_usd',float('nan')),('cases',['l2-56']),('seeds',[501]),('precision_policy','none')])
def test_matrix_and_authorized_spend_fail_closed(field,value):
    registered=spec();registered[field]=value
    with pytest.raises(ValueError):
        runner.validate_spec(registered,read_json(ROOT/'configs/broad_comparison_authorization.json'))


def test_original_overall_cap_cannot_authorize_matrix():
    authorization=read_json(ROOT/'configs/broad_comparison_authorization.json')
    assert runner.validate_spec(spec(),authorization)
    authorization['overall_conservative_cap_usd']=100
    with pytest.raises(ValueError,match='spending'):
        runner.validate_spec(spec(),authorization)


def test_partial_ledger_preserves_unsettled_reservation(tmp_path):
    ledger=tmp_path/'usage.sqlite3'
    with sqlite3.connect(ledger) as db:
        db.execute('CREATE TABLE calls(id INTEGER, committed REAL, completed REAL, input_tokens INTEGER, output_tokens INTEGER)')
        db.executemany('INSERT INTO calls VALUES(?,?,?,?,?)',[(1,.1,.1,1,1),(2,.4,None,4,4)])
    usage=runner.ledger_usage([ledger])
    assert usage['calls']==2 and usage['pending_calls']==1
    assert usage['committed_usd']==.5 and usage['completed_usd']==.1


def test_missing_pairs_not_called_ties_or_wins(tmp_path):
    write_json(tmp_path/'registration.json',spec())
    result=analyze(tmp_path)
    assert result['counts']=={'missing':18} and not result['complete']
    assert result['calls']==0 and result['committed_usd']==0


def test_pilot_gate_rejects_registration_drift_before_directory_creation(tmp_path,monkeypatch):
    write_json(tmp_path/'registration.json',dict(scratch=str(tmp_path)))
    write_json(tmp_path/'verification.json',dict(status='passed'))
    monkeypatch.setattr(runner,'registration',lambda *a:{'changed':True})
    with pytest.raises(ValueError,match='drift'):
        runner.pilot(tmp_path,'l1-4')
    assert not (tmp_path/'tasks').exists()


def test_task_cannot_be_restarted_with_reset_budget(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'authorize_task',lambda *a:spec())
    monkeypatch.setenv('OPENAI_API_KEY','test-only')
    folder=tmp_path/'tasks/l1-4';folder.mkdir(parents=True)
    with pytest.raises(FileExistsError):runner.pilot(tmp_path,'l1-4')


@pytest.mark.parametrize('arm',['single-portfolio','multi-portfolio'])
def test_full_condition_and_offline_audit(tmp_path,monkeypatch,public_case,mock_environment,arm):
    metrics={'kernel':{'counter':1}}
    evidence=dict(metrics=metrics,roofline={'bound':'memory'})
    monkeypatch.setattr(local,'describe_ncu',lambda *a:evidence)
    monkeypatch.setattr(p,'describe_ncu',lambda *a:evidence)
    plan=p.kernelbench.experiment()
    validations=[dict(seed=s,edge='random',inputs_unchanged=True) for s in plan['final_validation_seeds']]
    validations += [dict(seed=10001,edge=e,inputs_unchanged=True) for e in ['zeros','constant','large','negative']]
    timings=dict(kernels=[dict(kernel='test',median_ms=1)])
    def worker(request,*args):
        result=dict(status='ok',confirmed=False,paired_speedup=1,candidate={'median_ms':1},
                    incumbent={'median_ms':1},library={'median_ms':1},library_candidate={'median_ms':1},
                    compile={'median_ms':1},compile_candidate={'median_ms':1},validation=validations)
        if request.get('shared_ncu_metrics'):
            assert request['shared_kernel_timings']==timings
            result['profile']={'ncu':evidence,'kernel_timings':timings}
        return result
    monkeypatch.setattr(local,'run_worker',worker)
    monkeypatch.setattr(select,'run_worker',worker)
    contexts=[]
    def send(self,messages,stage,*args):
        context=json.loads(messages[1]['content']);contexts.append((stage,context))
        answer={'idea':stage}
        if stage=='critic':answer={'selected_idea':0,'implementation_plan':'test'}
        if stage=='implement':answer={'source':context['incumbent']['source'],'rationale':'test'}
        return Reply(json.dumps(answer),1,1,self.model,{'usage':dict(prompt_tokens=1,completion_tokens=1)})
    monkeypatch.setattr(ChatProvider,'send_messages',send)
    registered=spec();registered.update(code_hashes=code_hashes(),
        selected_cases={key:dict(case=public_case,directions=['fusion','decomposition']) for key in runner.KEYS})
    write_json(tmp_path/'registration.json',registered)
    protocol=runner.make_protocol(registered,plan,metrics,['fusion','decomposition'],timings)
    output=tmp_path/'tasks/l1-4/campaign/case-l1-4-seed-501'/arm
    result=p.run_condition(public_case,arm,501,protocol,output,registered,metrics,
                          provider_factory=partial(MeteredChat,stage_output_caps=ideas.CAPS))
    assert result['status']=='complete' and sum(u['calls'] for u in result['usage'])==40
    assert [stage for stage,_ in contexts]==list(ideas.STAGES)*8
    for stage,context in contexts:
        assert 'compiler_guidance' in context and 'precision_policy' in context
        if stage=='idea_b': assert ('previous_idea' in context)==arm.startswith('single')
    audit=analyze(tmp_path)
    assert audit['calls']==40 and audit['committed_usd']==pytest.approx(.0004)
    assert audit['counts']=={'missing':18}
    assert len(read_json(tmp_path/'mechanism-catalog.json'))==8


def test_mechanism_labels_are_descriptive():
    assert error_category(dict(status='compile_error',error='unsupported tensor index: int32[]'))=='tensor_index_or_semantic'
    assert error_category(dict(status='static_rejected',kind='precision_policy'))=='precision_policy'
    assert lexical_similarity({'idea':'tile partial sums'},{'idea':'tile partial sums'})==1
