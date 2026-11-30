import copy
import json

import pytest

from kernel_study.agents import local
from kernel_study.campaign import jobs as campaign
from kernel_study.campaign import roles
from kernel_study.judge import select
from kernel_study.providers import Reply
from kernel_study.records import ROOT, read_json, write_json

SOURCE = """import torch
import triton
import triton.language as tl

@triton.jit
def gelu(X, Y, TOTAL: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X+i, i<TOTAL, other=0.)
    tl.store(Y+i, x, i<TOTAL)

def kernel_function(X):
    Y = torch.empty_like(X)
    gelu[(1,)](X, Y, X.numel(), {block})
    return Y
"""


@pytest.fixture
def protocol():
    return dict(read_json(ROOT/'configs/protocol.json'), search_space='native', candidate_cap=2, call_cap=8,
                shared_api_guidance=local.VERSION)


def shared_context():
    return dict(case={'family':'gelu'}, attempt=2, budget={'calls':4}, hardware={'specs':{'sm_count':108}},
                incumbent={'id':1,'source':'incumbent code','result':{'candidate':{'median_ms':1.},'profile':{'ncu':'counters'}}},
                history=[{'attempt':1,'result':{'status':'ok'}}], knowledge_cards=[{'id':'K07'}],
                api_documentation=['triton docs'], starting_module='start code', shared_api_guidance={'rules':[]},
                stage_instructions={s:s+' instruction' for s in local.SCOPES}, previous_proposal={'source':'old'},
                analyze={'analysis':'memory bound'}, advise={'advice':'vectorize loads'},
                measured_result={'result':{'status':'incorrect'}}, proposed_candidate={'source':'new'})


def test_each_role_sees_only_its_own_evidence():
    context = shared_context()
    failed = [{'attempt':1,'result':{'status':'compile_error','error':'arange extent','traceback':'long'}}]
    analyst = local.scoped_view('analyze', context, failed)
    assert analyst['incumbent'].keys() == {'id','result','structure'}
    assert analyst['incumbent']['result'] == context['incumbent']['result']
    assert analyst['incumbent']['structure']['unavailable'].startswith('syntax error')
    assert {'history','knowledge_cards','hardware'} <= analyst.keys()
    assert not {'advise','previous_proposal','starting_module','shared_api_guidance','last_failure'} & analyst.keys()
    assert analyst['stage_instructions'] == {'analyze':'analyze instruction'}

    advisor = local.scoped_view('advise', context, failed)
    assert advisor['incumbent'] == {'id':1,'source':'incumbent code'} and advisor['analyze'] == context['analyze']
    assert 'measured_result' not in advisor and 'previous_proposal' not in advisor

    implementer = local.scoped_view('implement', context, failed)
    assert implementer['incumbent'] == {'id':1,'source':'incumbent code'}
    assert implementer['advise'] == context['advise'] and 'analyze' not in implementer
    assert implementer['last_failure'] == {'attempt':1,'result':{'status':'compile_error','error':'arange extent'}}
    assert not {'history','knowledge_cards'} & implementer.keys()

    reviewer = local.scoped_view('review', context, failed)
    assert reviewer['measured_result'] == context['measured_result'] and 'source' not in reviewer['incumbent']
    assert not {'history','analyze','shared_api_guidance'} & reviewer.keys()
    assert 'last_failure' not in local.scoped_view('implement', context, [{'attempt':1,'result':{'status':'ok'}}])


@pytest.mark.parametrize('variant', ['multi_scoped', 'multi_scoped_knowledge'])
def test_scoped_search_sends_role_views_and_keeps_role_prompts(tmp_path, monkeypatch, public_case, mock_environment, protocol, variant):
    seen = []

    class Provider:
        name, model = 'test', 'test-model'

        def complete(self, system, context, stage, seed):
            seen.append((stage, system, copy.deepcopy(context)))
            if stage == 'implement':
                block = 128 if context['attempt'] == 1 else 64
                return Reply(json.dumps(dict(source=SOURCE.format(block=block), rationale='smaller blocks')), 1, 1, self.model, {})
            return Reply(json.dumps({stage:'text'}), 1, 1, self.model, {})

    def worker(request, directory, label):
        if label == 'candidate_001':
            return dict(status='compile_error', error='arange extent', error_type='CompilationError')
        return dict(status='ok', confirmed=True, paired_speedup=2., candidate={'median_ms':1.}, incumbent={'median_ms':2.},
                    profile={'ncu':'start counters'})
    monkeypatch.setattr(local, 'run_worker', worker)
    monkeypatch.setattr(select, 'run_worker', worker)
    local.search(public_case, variant, 11, protocol, Provider(), tmp_path/'run')

    stages = [stage for stage, _, _ in seen]
    assert stages == ['analyze','advise','implement','review'] * 2
    assert all(system.startswith(local.ROLES[stage]) for stage, system, _ in seen)
    by_attempt = {(c['attempt'], stage): c for stage, _, c in seen}
    assert 'source' not in by_attempt[1,'analyze']['incumbent'] and 'result' in by_attempt[1,'analyze']['incumbent']
    assert 'result' not in by_attempt[1,'implement']['incumbent'] and 'history' not in by_attempt[1,'implement']
    assert by_attempt[2,'implement']['last_failure']['result']['status'] == 'compile_error'
    assert by_attempt[2,'analyze']['history'][0]['result']['status'] == 'compile_error'
    cards = 'knowledge' in variant
    assert ('knowledge_cards' in by_attempt[1,'analyze']) and ('knowledge_cards' not in by_attempt[1,'implement'])
    assert bool(by_attempt[1,'advise']['knowledge_cards']) == cards or not cards
    logged = [json.loads(l) for l in (tmp_path/'run'/'events.jsonl').read_text().splitlines()]
    requests = [e for e in logged if e['event'] == 'model_request']
    assert [r['context'] for r in requests] == [c for _, _, c in seen]


def test_unscoped_variants_keep_the_full_context(tmp_path, monkeypatch, public_case, mock_environment, protocol):
    keys = []

    class Provider:
        name, model = 'test', 'test-model'

        def complete(self, system, context, stage, seed):
            keys.append(set(context))
            answer = dict(source=SOURCE.format(block=128), rationale='r') if stage == 'implement' else {stage:'text'}
            return Reply(json.dumps(answer), 1, 1, self.model, {})
    ok = dict(status='ok', confirmed=False, paired_speedup=1., candidate={'median_ms':1.}, incumbent={'median_ms':1.})
    monkeypatch.setattr(local, 'run_worker', lambda *a: dict(ok))
    monkeypatch.setattr(select, 'run_worker', lambda *a: dict(ok))
    local.search(public_case, 'multi', 11, dict(protocol, candidate_cap=1, call_cap=4), Provider(), tmp_path/'run')
    assert all({'history','incumbent','knowledge_cards','api_documentation'} <= k for k in keys)


def test_registration_adds_scoped_arms_without_changing_existing_schedules():
    base = dict(cases=[4,23], seeds=[44,55], knowledge=False)
    assert roles.schedule(dict(base, scoped=False)) == roles.schedule(base)
    scoped = roles.schedule(dict(base, scoped=True))
    assert len(scoped) == 12 and {a for _, a, _ in scoped} == {'single','multi','multi_scoped'}
    positions = {[a for c, a, s in scoped if (c, s) == pair].index('multi_scoped') for pair in [(4,44),(4,55),(23,55)]}
    assert len(positions) == 3
    assert [(c, a, s) for c, a, s in scoped if a != 'multi_scoped'] == roles.schedule(base)
    assert ('multi','multi_scoped') in roles.comparisons(dict(base, scoped=True))
    both = roles.schedule(dict(base, knowledge=True, scoped=True))
    assert len(both) == 24 and 'multi_scoped_knowledge' in {a for _, a, _ in both}


def test_registration_rejects_a_non_boolean_scope(tmp_path):
    import subprocess
    revision = subprocess.check_output(['git','-C',ROOT,'rev-parse','HEAD'], text=True).strip()
    write_json(tmp_path/'role-study.json', dict(revision=revision, cases=[4], seeds=[44], knowledge=False, scoped='yes'))
    with pytest.raises(ValueError, match='scoped'):
        campaign.campaign_plan('roles', tmp_path)


def test_scoped_evidence_check_requires_counters_only_for_the_analyst(tmp_path):
    evidence = {'metrics':{'k':{'dram':1}}, 'roofline':{'bound':'memory'}}
    specs = {'sm_count':108}
    with_counters = {'incumbent':{'id':0,'result':{'profile':{'ncu':evidence}}},'hardware':{'specs':specs}}
    without = {'incumbent':{'id':0,'source':'code'},'hardware':{'specs':specs}}
    review = {'incumbent':{'id':0,'result':{'candidate':{'median_ms':1.}}},'measured_result':{}}
    lines = [dict(event='request', stage='analyze', messages=[{'role':'user','content':json.dumps(with_counters)}]),
             dict(event='request', stage='implement', messages=[{'role':'user','content':json.dumps(without)}]),
             dict(event='request', stage='review', messages=[{'role':'user','content':json.dumps(review)}])]
    (tmp_path/'model_events.jsonl').write_text('\n'.join(map(json.dumps, lines)))
    assert campaign.evidence_stages('multi_scoped') == ('analyze',)
    assert campaign.check_single_evidence(tmp_path, evidence, specs, ('analyze',))['identical']
    assert not campaign.check_single_evidence(tmp_path, evidence, specs)['identical']
    assert campaign.jobs(campaign.kernelbench.experiment(), 'scoped-smoke') == [(4,'multi_scoped',11)]


def test_the_outline_shows_the_launch_without_the_source():
    outline = local.code_structure((ROOT/'kernel_study/tasks/baselines/matvec.py').read_text())
    (kernel,), (launch,) = outline['kernels'], outline['launches']
    assert kernel['constexpr'] == ['BLOCK_M','BLOCK_K'] and kernel['loops'] == ['tl.range(0, K, BLOCK_K)']
    assert kernel['program_axes'] == [0] and kernel['operations'] == ['sum']
    assert launch['grid'] == "(triton.cdiv(M, meta['BLOCK_M']),)" and launch['grid_names'] == {'M':'A.shape[0]'}
    assert launch['keywords'] == {'BLOCK_M':128,'BLOCK_K':256,'num_warps':4,'num_stages':2}
    assert 'tl.load' not in json.dumps(outline)
    literal = local.code_structure(SOURCE.format(block=64))
    assert literal['launches'][0]['grid'] == '(1,)' and literal['launches'][0]['keywords'] == {}
    assert local.code_structure('def broken(:')['unavailable'].startswith('syntax error')


def test_the_scoped_analyst_reads_the_outline_instruction():
    context = dict(shared_context(), stage_instructions=local.stage_instructions({'analyst_roofline':True}))
    analyst = local.scoped_view('analyze', context)
    assert analyst['stage_instructions']['analyze'] == local.SCOPED_INSTRUCTIONS['analyze'] + ' ' + local.ROOFLINE
    advisor = local.scoped_view('advise', context)
    assert advisor['stage_instructions'] == {'advise':local.SHARED_INSTRUCTIONS['advise']}
    assert local.stage_instructions({}) == local.SHARED_INSTRUCTIONS


@pytest.mark.parametrize('roofline', [False, True])
@pytest.mark.parametrize('variant', ['single', 'multi', 'multi_scoped'])
def test_the_roofline_step_reaches_every_analyst_alike(tmp_path, monkeypatch, public_case, mock_environment, protocol,
                                                         variant, roofline):
    seen = {}

    class Provider:
        name, model = 'test', 'test-model'

        def complete(self, system, context, stage, seed):
            seen[stage] = copy.deepcopy(context)
            answer = dict(source=SOURCE.format(block=128), rationale='r') if stage == 'implement' else {stage:'text'}
            return Reply(json.dumps(answer), 1, 1, self.model, {})
    ok = dict(status='ok', confirmed=False, paired_speedup=1., candidate={'median_ms':1.}, incumbent={'median_ms':1.})
    monkeypatch.setattr(local, 'run_worker', lambda *a: dict(ok))
    monkeypatch.setattr(select, 'run_worker', lambda *a: dict(ok))
    registered = dict(protocol, candidate_cap=1, call_cap=4, **({'analyst_roofline':True} if roofline else {}))
    local.search(public_case, variant, 11, registered, Provider(), tmp_path/'run')
    analyze = seen['analyze']['stage_instructions']['analyze']
    assert analyze.endswith(local.ROOFLINE) == roofline
    assert ('structure' in seen['analyze']['incumbent']) == (variant == 'multi_scoped')
    assert ('source' in seen['analyze']['incumbent']) == (variant != 'multi_scoped')
    if variant == 'multi_scoped':
        assert seen['analyze']['incumbent']['structure']['launches'][0]['kernel'] == 'gelu'


def test_registered_arms_alternate_and_restrict_the_comparisons():
    spec = dict(cases=[4], seeds=[44,55,66], knowledge=False, scoped=True, arms=['multi','multi_scoped'])
    assert roles.schedule(spec) == [(4,'multi',44),(4,'multi_scoped',44),(4,'multi_scoped',55),(4,'multi',55),
                                    (4,'multi',66),(4,'multi_scoped',66)]
    assert roles.comparisons(spec) == [('multi','multi_scoped')]
    unrestricted = {k:v for k,v in spec.items() if k != 'arms'}
    assert len(roles.schedule(unrestricted)) == 9 and len(roles.comparisons(unrestricted)) == 3


@pytest.mark.parametrize('extra, message', [
    ({'arms':['multi']}, 'two distinct arms'),
    ({'arms':['multi','multi','multi_scoped']}, 'two distinct arms'),
    ({'arms':['multi','greedy']}, 'two distinct arms'),
    ({'arms':['multi','multi_scoped'], 'scoped':False}, 'agree'),
    ({'arms':['multi','multi_knowledge']}, 'agree'),
    ({'analyst_roofline':'yes'}, 'roofline'),
])
def test_registration_rejects_inconsistent_arms(tmp_path, extra, message):
    import subprocess
    revision = subprocess.check_output(['git','-C',ROOT,'rev-parse','HEAD'], text=True).strip()
    write_json(tmp_path/'role-study.json', dict(dict(revision=revision, cases=[4], seeds=[44], knowledge=False, scoped=True), **extra))
    with pytest.raises(ValueError, match=message):
        campaign.campaign_plan('roles', tmp_path)


def test_the_evidence_check_reads_actual_scoped_prompts(tmp_path, monkeypatch, public_case, mock_environment, protocol):
    evidence = {'metrics':{'k':{'dram':1}}, 'roofline':{'bound':'memory'}}
    specs = local.kernelbench.experiment()['gpu_specs']

    class Provider:
        name, model = 'test', 'test-model'

        def complete(self, system, context, stage, seed):
            answer = dict(source=SOURCE.format(block=128), rationale='r') if stage == 'implement' else {stage:'text'}
            return Reply(json.dumps(answer), 1, 1, self.model, {})
    ok = dict(status='ok', confirmed=False, paired_speedup=1., candidate={'median_ms':1.}, incumbent={'median_ms':1.},
              profile={'ncu':evidence})
    monkeypatch.setattr(local, 'run_worker', lambda *a: dict(ok))
    monkeypatch.setattr(select, 'run_worker', lambda *a: dict(ok))
    local.search(public_case, 'multi_scoped', 11, dict(protocol, candidate_cap=1, call_cap=4), Provider(), tmp_path/'run')
    lines = []
    for e in map(json.loads, (tmp_path/'run'/'events.jsonl').read_text().splitlines()):
        if e['event'] == 'model_request':
            lines.append(dict(event='request', stage=e['stage'], messages=[{'role':'user','content':json.dumps(e['context'])}]))
    (tmp_path/'model_events.jsonl').write_text('\n'.join(map(json.dumps, lines)))
    report = campaign.check_single_evidence(tmp_path, evidence, specs, campaign.evidence_stages('multi_scoped'))
    assert report['identical'] and report['stages'] == {'analyze':True}
