import copy
import json

import pytest

from kernel_study.agents import ideas, local
from kernel_study.providers import Reply
from kernel_study.records import ROOT, read_json


@pytest.mark.parametrize('independent',[True,False])
def test_only_sequential_second_proposal_sees_first(independent):
    contexts={}
    def call(stage,context):
        contexts[stage]=copy.deepcopy(context)
        return {'selected_idea':1,'implementation_plan':'plan'} if stage=='critic' else {'idea':stage}
    context={'incumbent':{'result':{'counter':1},'source':'code'},'history':[]}
    ideas.plan(call,context,independent)
    assert ('previous_idea' in contexts['idea_b']) is not independent
    assert contexts['idea_a']['incumbent']==contexts['idea_b']['incumbent']
    assert contexts['critic']['ideas']==[{'idea':'idea_a'},{'idea':'idea_b'}]
    assert context['selected_idea']==1 and not context['selection_fallback']


@pytest.mark.parametrize('bad_stage',ideas.STAGES)
@pytest.mark.parametrize('variant',['single-sequential','multi-independent'])
def test_malformed_stage_keeps_all_paid_slots_and_no_retry(tmp_path,monkeypatch,public_case,mock_environment,bad_stage,variant):
    seen=[]
    class Provider:
        name='test';model='test'
        def complete(self,system,context,stage,seed):
            seen.append((stage,copy.deepcopy(context),system))
            if stage==bad_stage:
                return Reply('invalid JSON',1,1,self.model,{'finish_reason':'length'})
            answer={'selected_idea':0,'implementation_plan':'test'} if stage=='critic' else {'idea':'test'}
            if stage=='implement': answer={'source':context['incumbent']['source'],'rationale':'test'}
            return Reply(json.dumps(answer),1,1,self.model,{'finish_reason':'stop'})
    monkeypatch.setattr(local,'run_worker',lambda *a:dict(status='ok',confirmed=False,paired_speedup=1))
    monkeypatch.setattr(local,'select_final',lambda *a:(dict(candidate_id=0,result={'paired_speedup':1}),[]))
    protocol=dict(read_json(ROOT/'configs/protocol.json'),idea_protocol=ideas.VERSION,candidate_cap=1,call_cap=5)
    summary=local.search(public_case,variant,301,protocol,Provider(),tmp_path/'run')
    assert [stage for stage,_,_ in seen]==list(ideas.STAGES)
    assert summary['status']=='complete' and summary['budget']['calls']==5
    assert len(summary['history'])==1
    assert ('previous_idea' in seen[1][1])==(variant=='single-sequential')
    assert all(system.startswith(local.GENERAL) for _,_,system in seen)
    events=[json.loads(line) for line in (tmp_path/'run/events.jsonl').read_text().splitlines()]
    errors=[e for e in events if e['event']=='invalid_stage_response']
    assert len(errors)==1 and errors[0]['stage']==bad_stage
