import contextlib
import json
import sys
from types import SimpleNamespace

import pytest

from kernel_study.judge import scoped_ncu
from kernel_study.records import digest,read_json,write_json
from kernel_study.tasks import kernelbench,starts


def request(tmp_path):
    source=tmp_path/'kernel.py'
    source.write_text(starts.start({'family':'gemm_sigmoid_sum'}))
    path=tmp_path/'capture-request.json'
    write_json(path,dict(source=str(source),source_hash=digest(source.read_text()),
                         case={'public_id':56,'level':2},seed=101,capture=scoped_ncu.VERSION))
    return path


def test_command_profiles_explicit_window_without_fixed_launch_guess(tmp_path):
    argv=scoped_ncu.command('ncu',tmp_path/'request.json',tmp_path/'capture.csv','m1,m2')
    assert '--profile-from-start=off' in argv and '--launch-skip=0' in argv
    assert '--target-processes=application-only' in argv
    assert not any(s.startswith('--launch-count') for s in argv)
    assert argv[-3:]==['-m','kernel_study.judge.scoped_ncu',str(tmp_path/'request.json')]


@pytest.mark.parametrize('fail_capture',[False,True])
def test_inputs_and_three_warmups_precede_capture_and_stop_is_guaranteed(tmp_path,monkeypatch,fail_capture):
    order=[]
    tensor=SimpleNamespace(shape=(128,1))
    runtime=SimpleNamespace(cudaProfilerStart=lambda:order.append('start'),cudaProfilerStop=lambda:order.append('stop'))
    fake=SimpleNamespace(no_grad=contextlib.nullcontext,
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace()),cudnn=SimpleNamespace()),
        cuda=SimpleNamespace(synchronize=lambda:order.append('sync'),cudart=lambda:runtime,check_error=lambda result:None))
    monkeypatch.setitem(sys.modules,'torch',fake)
    def inputs(case,seed):
        assert case=={'public_id':56,'level':2} and seed==101
        order.append('inputs')
        return None,[tensor],[tensor]
    def forward(*args):
        order.append('forward')
        if fail_capture and 'start' in order: raise RuntimeError('kernel failed')
        return tensor
    monkeypatch.setattr(kernelbench,'task_inputs',inputs)
    monkeypatch.setattr(starts,'load_native',lambda path:forward)
    path=request(tmp_path)
    if fail_capture:
        with pytest.raises(RuntimeError,match='kernel failed'):scoped_ncu.capture(path)
    else:
        scoped_ncu.capture(path)
    assert order[:6]==['inputs','forward','forward','forward','sync','start']
    assert order[-1]=='stop'
    assert order.count('forward')==4
    events=[json.loads(s)['event'] for s in (tmp_path/'capture-events.jsonl').read_text().splitlines()]
    assert events==['inputs_ready','warmup_complete','capture_started']+([] if fail_capture else ['capture_complete'])


def test_capture_rejects_changed_source_before_cuda_work(tmp_path):
    path=request(tmp_path)
    (tmp_path/'kernel.py').write_text('changed')
    with pytest.raises(ValueError,match='source changed'):scoped_ncu.capture(path)


@pytest.mark.parametrize('complete',[False,True,'timeout'])
def test_collect_strips_credentials_and_rejects_partial_capture(tmp_path,monkeypatch,complete):
    ncu_module=SimpleNamespace(METRICS='metric',load_ncu_metrics=lambda *a,**kw:'parsed',
                               metrics_to_prompt=lambda df:json.dumps({'final_kernel':{'metric':1}}))
    monkeypatch.setitem(sys.modules,'kernel_perf_agent.kernel_opt.profiler.ncu_profiler',ncu_module)
    monkeypatch.setattr(scoped_ncu.shutil,'which',lambda name:'/bin/ncu')
    monkeypatch.setenv('OPENAI_API_KEY','do-not-pass')
    source=tmp_path/'kernel.py'
    source.write_text(starts.start({'family':'gemm_sigmoid_sum'}))
    directory=tmp_path/'capture'
    killed=[]
    monkeypatch.setattr(scoped_ncu.os,'killpg',lambda pid,sig:killed.append((pid,sig)))
    class Proc:
        pid=1234
        def __init__(self,argv,**kw):
            assert 'OPENAI_API_KEY' not in kw['env']
            assert kw['start_new_session']
            events=['inputs_ready','warmup_complete','capture_started']+(['capture_complete'] if complete else [])
            (directory/'capture-events.jsonl').write_text(''.join(json.dumps({'event':e})+'\n' for e in events))
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def wait(self,timeout=None):
            if complete=='timeout' and timeout is not None:
                raise scoped_ncu.subprocess.TimeoutExpired('ncu',timeout)
            return 0
    monkeypatch.setattr(scoped_ncu.subprocess,'Popen',Proc)
    if complete=='timeout':
        with pytest.raises(RuntimeError,match='timed out'):
            scoped_ncu.collect(source,{'level':2,'public_id':56},directory)
        assert killed==[(1234,scoped_ncu.signal.SIGKILL)]
        assert read_json(directory/'process.json')['status']=='timeout'
    elif complete:
        result=scoped_ncu.collect(source,{'level':2,'public_id':56},directory)
        assert result=={'final_kernel':{'metric':1}}
    else:
        with pytest.raises(ValueError,match='window did not complete'):
            scoped_ncu.collect(source,{'level':2,'public_id':56},directory)
