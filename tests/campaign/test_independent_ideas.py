import json
from functools import partial

import pytest

from kernel_study.agents import ideas,local
from kernel_study.campaign import portfolio as p
from kernel_study.judge import select
from kernel_study.providers import ChatProvider,MeteredChat,Reply


@pytest.mark.parametrize('arm',['single-portfolio','multi-portfolio'])
def test_real_three_chain_runner_keeps_stages_evidence_and_ledgers(tmp_path,monkeypatch,public_case,mock_environment,arm):
    metrics={'kernel':{'counter':1}}
    evidence=dict(metrics=metrics,roofline={'bound':'memory'})
    monkeypatch.setattr(local,'describe_ncu',lambda *a:evidence)
    monkeypatch.setattr(p,'describe_ncu',lambda *a:evidence)
    def worker(request,*args):
        result=dict(status='ok',confirmed=False,paired_speedup=1,
                    candidate={'median_ms':1},incumbent={'median_ms':1})
        if request.get('shared_ncu_metrics'):
            result['profile']={'ncu':evidence}
        return result
    monkeypatch.setattr(local,'run_worker',worker)
    monkeypatch.setattr(select,'run_worker',worker)
    contexts=[]
    def send(self,messages,stage,*args):
        context=json.loads(messages[1]['content']);contexts.append((stage,context))
        answer={'idea':stage}
        if stage=='critic': answer={'selected_idea':0,'implementation_plan':'test'}
        if stage=='implement': answer={'source':context['incumbent']['source'],'rationale':'test'}
        return Reply(json.dumps(answer),1,1,self.model,{'usage':dict(prompt_tokens=1,completion_tokens=1)})
    monkeypatch.setattr(ChatProvider,'send_messages',send)
    spec=dict(condition_cap_usd=1,model='test',endpoint='http://localhost:1',input_price=2,output_price=8)
    protocol=p.search_protocol(spec,p.kernelbench.experiment(),metrics)
    protocol.update(idea_protocol=ideas.VERSION,call_cap=30)
    result=p.run_condition(public_case,arm,301,protocol,tmp_path/'run',spec,metrics,
        provider_factory=partial(MeteredChat,stage_output_caps=ideas.CAPS))
    assert result['status']=='complete' and len(result['chains'])==3
    assert [stage for stage,_ in contexts]==list(ideas.STAGES)*6
    assert all(('previous_idea' in c)==(arm=='single-portfolio') for stage,c in contexts if stage=='idea_b')
    assert sum(u['calls'] for u in result['usage'])==30
    assert sum(u['attempts'] for u in result['usage'])==6
    assert result['committed_usd']==pytest.approx(.0003)
