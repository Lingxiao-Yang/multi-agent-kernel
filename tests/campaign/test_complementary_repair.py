import copy
import json
from functools import partial

import pytest

from kernel_study.agents import ideas,local
from kernel_study.campaign import portfolio as p
from kernel_study.judge import select
from kernel_study.providers import ChatProvider,MeteredChat,Reply
from kernel_study.records import ROOT,read_json,write_json
from scripts import run_complementary_repair as runner


@pytest.mark.parametrize('independent',[True,False])
@pytest.mark.parametrize('attempt',[1,2,3,4])
def test_complementary_directions_match_and_rotate(independent,attempt):
    contexts={}
    def call(stage,context):
        contexts[stage]=copy.deepcopy(context)
        return {'selected_idea':1,'implementation_plan':'test'} if stage=='critic' else {'idea':stage}
    context={'attempt':attempt,'history':[{'failure':'prior measured failure'}]}
    ideas.plan(call,context,independent,direction_menu=['fusion','decomposition'])
    offset=(attempt-1)%2
    assert contexts['idea_a']['assigned_direction']==['fusion','decomposition'][offset]
    assert contexts['idea_b']['assigned_direction']==['fusion','decomposition'][1-offset]
    assert ('previous_idea' in contexts['idea_b'])== (not independent)
    for stage in ('idea_a','idea_b','critic'):
        assert contexts[stage]['direction_menu']==['fusion','decomposition']
        assert contexts[stage]['history']==context['history']
    assert context['direction_menu']==['fusion','decomposition']


@pytest.mark.parametrize('menu',[[],['a'],['a','a'],['a',None],['a','']])
def test_bad_direction_menu_rejected_before_calls(menu):
    def no_call(*args): raise AssertionError('unexpected call')
    with pytest.raises(ValueError): ideas.plan(no_call,{'attempt':1},True,menu)


def test_eight_attempt_schedule_is_matched_and_noncolliding():
    a=p.allocations('single-portfolio',401,[4,4])
    assert a==p.allocations('multi-portfolio',401,[4,4])
    assert sum(n for _,n in a)==8
    assert len({seed+i for seed,n in a for i in range(1,n*5+1)})==40
    for invalid in ([0,4],[4,False],[10,1],[8,8,1]):
        with pytest.raises(ValueError):p.allocations('multi-portfolio',401,invalid)


@pytest.mark.parametrize('field,value',[('pilot_cap_usd',4),('condition_cap_usd',1),
                                      ('pilot_cap_usd',float('nan')),('chain_attempts',[2,2,2]),
                                      ('seeds',[401]),('model','other')])
def test_registered_limits_reject_drift(field,value):
    spec=read_json(ROOT/'configs/complementary_repair.json')
    spec[field]=value
    with pytest.raises(ValueError): runner.validate_spec(spec)


@pytest.mark.parametrize('arm',['single-portfolio','multi-portfolio'])
def test_real_longer_chain_runner_audits_all_40_calls(tmp_path,monkeypatch,public_case,mock_environment,arm):
    metrics={'kernel':{'counter':1}}
    evidence=dict(metrics=metrics,roofline={'bound':'memory'})
    monkeypatch.setattr(local,'describe_ncu',lambda *a:evidence)
    monkeypatch.setattr(p,'describe_ncu',lambda *a:evidence)
    def worker(request,*args):
        result=dict(status='ok',confirmed=False,paired_speedup=1,
                    candidate={'median_ms':1},incumbent={'median_ms':1})
        if request.get('shared_ncu_metrics'):result['profile']={'ncu':evidence}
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
    spec=read_json(ROOT/'configs/complementary_repair.json')
    protocol=runner.make_protocol(spec,p.kernelbench.experiment(),metrics)
    result=p.run_condition(public_case,arm,401,protocol,tmp_path/'run',spec,metrics,
                          provider_factory=partial(MeteredChat,stage_output_caps=ideas.CAPS))
    assert result['status']=='complete' and len(result['chains'])==2
    assert [stage for stage,_ in contexts]==list(ideas.STAGES)*8
    assert sum(u['calls'] for u in result['usage'])==40
    assert sum(u['attempts'] for u in result['usage'])==8
    assert result['committed_usd']==pytest.approx(.0004)
    for stage,c in contexts:
        assert c['profile_scope_note']==spec['profile_scope_note']
        if stage=='idea_b':assert ('previous_idea' in c)==(arm=='single-portfolio')
        if stage in ('idea_a','idea_b'):
            offset=(c['attempt']-1)%2
            assert c['assigned_direction']==spec['direction_menu'][offset if stage=='idea_a' else 1-offset]
    assert [c['attempt'] for stage,c in contexts if stage=='implement']==[1,2,3,4]*2


def test_pilot_gate_rejects_changed_registration_before_provider(tmp_path,monkeypatch):
    spec=dict(screen='screen',history=['a','b','c'])
    write_json(tmp_path/'registration.json',spec)
    write_json(tmp_path/'verification.json',{'status':'passed'})
    monkeypatch.setattr(runner,'registration',lambda *a:{'changed':True})
    with pytest.raises(ValueError,match='verification'):
        runner.pilot(tmp_path)
    assert not (tmp_path/'pilot.lock').exists()


def test_prior_accounting_rejects_missing_and_duplicate_cohorts(tmp_path):
    with pytest.raises(ValueError,match='distinct'):
        runner.prior_usage([tmp_path]*3)
    with pytest.raises(ValueError,match='missing'):
        runner.prior_usage([tmp_path/'a',tmp_path/'b',tmp_path/'c'])


@pytest.mark.parametrize('mutation',['status','lock','ledger'])
def test_recovery_cannot_reset_a_predecessor_with_possible_api_spend(tmp_path,mutation):
    write_json(tmp_path/'status.json',{'status':'verification_failed','new_api_calls':0})
    write_json(tmp_path/'registration.json',{'revision':'original'})
    assert runner.failed_round_record(tmp_path)['new_api_calls']==0
    if mutation=='status':write_json(tmp_path/'status.json',{'status':'pilot_incomplete','new_api_calls':0})
    if mutation=='lock':(tmp_path/'pilot.lock').touch()
    if mutation=='ledger':(tmp_path/'usage.sqlite3').touch()
    with pytest.raises(ValueError,match='reconcile'):runner.failed_round_record(tmp_path)


def test_prior_accounting_checks_settlements_and_authorized_total(tmp_path):
    import sqlite3
    roots=[tmp_path/str(i) for i in range(3)]
    paths=[]
    for root,count,cost in zip(roots,[128,182,240],[2.760480,4.055948,4.148082]):
        path=root/'campaign/case-test/single/chain-0/usage.sqlite3'
        path.parent.mkdir(parents=True)
        with sqlite3.connect(path) as db:
            db.execute('CREATE TABLE calls(id INTEGER, committed REAL, completed REAL, input_tokens INTEGER, output_tokens INTEGER)')
            db.executemany('INSERT INTO calls VALUES(?,?,?,?,?)',[(i,cost if i==0 else 0,cost if i==0 else 0,1,1) for i in range(count)])
        paths.append(path)
    result=runner.prior_usage(roots)
    assert result['calls']==550 and result['committed_usd']==10.964510
    with sqlite3.connect(paths[-1]) as db: db.execute('UPDATE calls SET completed=NULL WHERE id=0')
    with pytest.raises(ValueError,match='unsettled'):runner.prior_usage(roots)


def test_diagnostic_reports_eager_failure_even_if_native_is_closer_to_fp64():
    import torch
    from scripts.diagnose_gemm_sum import compare
    actual=torch.tensor([[1.0],[2.0]])
    eager=torch.tensor([[1.1],[2.0]])
    reference=torch.tensor([[1.0],[2.0]],dtype=torch.float64)
    case={'atol':1e-4,'rtol':1e-4}
    result=compare(actual,eager,reference,case,'random')
    assert result['gate_bad_count']==1 and result['native_closer_at_failed_elements']==1
    assert result['failing_elements'][0]['index']==0
    assert result['fp64_bad_count']==0
    # Stress uses the established FP64/eager-error rule; random retains the eager gate.
    assert compare(actual,eager,reference,case,'alternating_sign')['gate_bad_count']==0
