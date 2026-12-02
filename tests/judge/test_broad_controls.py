from types import SimpleNamespace,ModuleType
import sys

import pytest

from kernel_study.judge.precision import check_precision, compiler_facts
from kernel_study.judge.policy import StaticRejection
from kernel_study.judge.kernel_times import measure


@pytest.mark.parametrize('call',["tl.dot(a,b)","tl.dot(a,b,input_precision='tf32')",
    "tl.dot(a,b,input_precision='ieee',allow_tf32=False)","tl.dot(a,b,c,'ieee')",
    "tl.dot(a,b,input_precision=MODE)","triton.language.dot_scaled(a,b,c,d,e)"])
def test_precision_constraint_closes_implicit_and_override_paths(call):
    with pytest.raises(StaticRejection):check_precision(call,'explicit-ieee-dot-v1')
    check_precision(call,None)  # historical protocols unchanged


def test_explicit_ieee_dot_and_non_dot_sources_allowed():
    check_precision("tl.dot(a,b,input_precision='ieee')",'explicit-ieee-dot-v1')
    check_precision('tl.sum(acc,axis=1)','explicit-ieee-dot-v1')
    with pytest.raises(ValueError):check_precision('x=1','unknown')
    facts=compiler_facts('CompilationError','at 4:3: rows[i]\n ^')
    assert facts['diagnostic'].endswith(' ^') and facts['origin']=='harness_exception'


def test_kernel_timing_records_every_launch_and_keeps_order(monkeypatch):
    clock=[0]
    class Event:
        def __init__(self,**kwargs):pass
        def record(self): self.time=clock[0]
        def elapsed_time(self,end):return end.time-self.time
    class JIT:
        def __init__(self,cost):self.cost=cost
        def run(self):clock[0]+=self.cost
    jit_module=ModuleType('triton.runtime.jit');jit_module.JITFunction=JIT
    monkeypatch.setitem(sys.modules,'triton.runtime.jit',jit_module)
    import torch
    monkeypatch.setattr(torch.cuda,'Event',Event)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    a,b=JIT(3),JIT(1)
    module=SimpleNamespace(a=a,b=b,kernel_function=lambda:a.run() or b.run())
    result=measure(module,[],repeats=3)
    assert [r['kernel'] for r in result['kernels']]==['a','b']
    assert [r['median_ms'] for r in result['kernels']]==[3,1]
    assert result['kernels'][1]['fraction_of_instrumented_launch_time']==.25
