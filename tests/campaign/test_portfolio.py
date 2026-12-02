import json
from pathlib import Path

import pytest

from kernel_study.budget import BudgetExceeded
from kernel_study.campaign import portfolio as p
from kernel_study.records import read_json, write_json


def spec():
    return dict(cases=[4,2], seed=201, revision='a'*40, condition_cap_usd=1,
                prior_committed_usd=71, model='test', endpoint='https://example.invalid',
                input_price=2, output_price=8)


def test_conditions_match_candidate_call_budget_and_role_seeds():
    for condition in p.CONDITIONS:
        chains = p.allocations(condition, 201)
        assert sum(n for _, n in chains) == 6
        assert sum(4*n for _, n in chains) == 24
        assert len(chains) == (3 if 'portfolio' in condition else 1)
        assert len({s+i for s,n in chains for i in range(1,4*n+1)}) == 24
    assert p.allocations('single-portfolio',201)==p.allocations('multi-portfolio',201)


def test_portfolio_enables_the_gpu_workers_shared_counter_mode():
    metrics={'start':{'counter':12}}
    protocol=p.search_protocol(spec(),p.kernelbench.experiment(),metrics)
    assert protocol['feedback_mode']=='timing-and-ncu'
    assert protocol['shared_ncu_metrics']==metrics
    assert protocol['analyst_roofline']


@pytest.mark.parametrize('field,value', [('condition_cap_usd',1.01),('prior_committed_usd',93),
                                       ('prior_committed_usd',float('nan')),
                                       ('input_price',float('nan')),('cases',[4,4])])
def test_registration_rejects_excess_exposure(field,value):
    s=spec();s[field]=value
    with pytest.raises(ValueError):p.validate_registration(s)


def test_chain_allowances_carry_reservations_not_just_settled_spend():
    previous=[dict(budget_committed_usd=.4, estimated_inference_usd=.1,
                   budget=dict(input_tokens=100,output_tokens=20))]
    assert p.remaining(previous,1,500000)==(.6,499880)


def test_token_reservation_blocks_before_request(tmp_path):
    ledger=p.ConditionLedger(tmp_path,'chain-0',2,8,2,8,1,token_allowance=100)
    request=ledger.reserve('analyze',30,20);ledger.settle(request,30,20)
    with pytest.raises(BudgetExceeded,match='token'):
        ledger.reserve('advise',40,20)
    assert ledger.summary()['calls']==1


def test_ambiguous_dollar_reservations_are_not_reused(tmp_path):
    ledger=p.ConditionLedger(tmp_path,'chain-0',2,8,2,8,.1,token_allowance=500000)
    ledger.reserve('analyze',10000,1000)
    with pytest.raises(BudgetExceeded,match='dollar'):
        ledger.reserve('advise',40000,1000)
    assert ledger.summary()['completed_usd']==0
    assert ledger.summary()['committed_usd']>0


def test_unified_selection_replays_all_correct_proposals_and_can_fall_back(tmp_path,monkeypatch):
    chains=[]
    for chain in range(3):
        directory=tmp_path/f'chain-{chain}';directory.mkdir()
        (directory/'baseline.py').write_text('baseline')
        (directory/'candidate_001.py').write_text(f'candidate{chain}')
        chains.append((directory,dict(history=[dict(attempt=1,result=dict(status='ok')),
                                              dict(attempt=2,result=dict(status='compile_error'))])))
    def select(output,case,protocol,interface,start,candidates):
        assert [c['id'] for c in candidates]==[1,3,5]
        assert [Path(c['source']).read_text() for c in candidates]==['candidate0','candidate1','candidate2']
        # Fresh correctness can reject everything, including prior chain finalists.
        return dict(candidate_id=0,source='baseline.py'),[]
    monkeypatch.setattr(p,'select_final',select)
    output=tmp_path/'condition';output.mkdir()
    final,_,history=p.select_condition(output,{}, {},chains)
    assert final['candidate_id']==0 and len(history)==6


def test_incomplete_condition_is_not_reported_as_a_complete_comparison(tmp_path):
    write_json(tmp_path/'experiment.json',dict(registration=spec()))
    p.report(tmp_path)
    report=read_json(tmp_path/'portfolio-report.json')
    assert not report['complete']
    assert len(report['rows'])==8 and len(report['pairs'])==8
    assert all(pair['left_over_right_ms'] is None for pair in report['pairs'])


def test_case_and_chain_reexecution_cannot_reset_budget(tmp_path):
    output=tmp_path/'existing';output.mkdir()
    with pytest.raises(FileExistsError):
        p.run_condition({},'single-chain',201,{},output,spec(),{})


def test_storage_failure_keeps_unresolved_call_in_condition_usage(tmp_path):
    def provider(ledger,directory,**kwargs):
        return ledger
    def interrupted(case,variant,seed,protocol,ledger,directory):
        directory.mkdir()
        ledger.reserve('analyze',100,10)
        raise OSError('simulated write failure after a request')
    output=tmp_path/'run'
    result=p.run_condition({},'multi-portfolio',201,dict(max_output_tokens=100,temperature=.7),
                           output,spec(),{},search_fn=interrupted,provider_factory=provider)
    assert result['status']=='interrupted' and result['committed_usd']>0
    assert len(list(output.glob('chain-*')))==1
    assert result['estimated_usd']==0


def test_completed_chains_share_allowance_and_stop_on_bad_accounting(tmp_path,monkeypatch):
    allowances=[]
    def provider(ledger,directory,**kwargs):
        allowances.append(ledger.allowance)
        return ledger
    def fake_search(case,variant,seed,protocol,ledger,directory):
        directory.mkdir()
        n=ledger.reserve('analyze',100,10);ledger.settle(n,100,10)
        return dict(status='complete', budget_committed_usd=.1,
                    budget=dict(input_tokens=100,output_tokens=10))
    monkeypatch.setattr(p.roles,'integrity_problem',lambda *args: 'bad accounting')
    result=p.run_condition({},'multi-portfolio',201,dict(max_output_tokens=100,temperature=.7),
                           tmp_path/'run',spec(),{},search_fn=fake_search,provider_factory=provider)
    assert result['status']=='interrupted' and allowances==[1]


@pytest.mark.parametrize('token_cap',[500000,1000000])
def test_full_portfolio_decrements_allowance_and_revalidates_joint_finalist(tmp_path,monkeypatch,token_cap):
    allowances=[]
    token_allowances=[]
    def provider(ledger,directory,**kwargs):
        allowances.append(ledger.allowance)
        token_allowances.append(ledger.token_allowance)
        return ledger
    def fake_search(case,variant,seed,protocol,ledger,directory):
        directory.mkdir()
        n=ledger.reserve('analyze',100,10);ledger.settle(n,100,10)
        usage=ledger.summary()
        return dict(status='complete',budget_committed_usd=usage['committed_usd'],
                    budget=dict(input_tokens=100,output_tokens=10),history=[])
    monkeypatch.setattr(p.roles,'integrity_problem',lambda *args: None)
    monkeypatch.setattr(p,'describe_ncu',lambda metrics: metrics)
    monkeypatch.setattr(p,'check_single_evidence',lambda *args: dict(identical=True))
    def select(*args):
        assert len(args[-1])==3
        return dict(candidate_id=0,source='baseline.py',result=dict(paired_speedup=1.03)),[],[]
    monkeypatch.setattr(p,'select_condition',select)
    result=p.run_condition({},'multi-portfolio',201,dict(max_output_tokens=100,temperature=.7),
                           tmp_path/'run',dict(spec(),token_cap_per_condition=token_cap),{},search_fn=fake_search,provider_factory=provider)
    assert result['status']=='complete' and result['speedup']==1
    assert token_allowances==[token_cap,token_cap-110,token_cap-220]
    assert allowances==pytest.approx([1, .99972, .99944])
    assert result['estimated_usd']==pytest.approx(.00084)

