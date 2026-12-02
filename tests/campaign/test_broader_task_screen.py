import copy
import math

import pytest

from kernel_study.records import ROOT, read_json
from kernel_study.tasks import kernelbench, starts
from scripts.run_broader_task_screen import PHASES, assess


def fixture():
    spec = read_json(ROOT / 'configs/broader_task_screen.json')
    plan = kernelbench.experiment()
    case = spec['cases']['l2-14']
    hashes = dict(native='native', upstream='problem')
    report = dict(case=case, protocol=plan['timing'], native_source_hash='native', problem_hash='problem',
                  environment={**{k:plan[k] for k in ('gpu','driver','torch','triton','cuda')}, 'uuid':'gpu-test'},
                  upstream=plan['upstream'])
    reports = {p:copy.deepcopy(report) for p in PHASES}
    reports['smoke']['check'] = {'inputs_unchanged':True}
    reports['preflight'].update(checks={k:{'inputs_unchanged':True} for k in ('native','compile','eager')},
                               timings={k:{'paired_speedup':1.3} for k in ('eager','compile')})
    samples = [(s,'random') for s in plan['final_validation_seeds']]
    samples += [(plan['final_validation_seeds'][0],e) for e in ('zeros','constant','large','negative','alternating_sign')]
    reports['stress']['checks'] = {'native':[dict(seed=s,edge=e,elements=math.prod(case['output_shape']),
                                                 inputs_unchanged=True,reference='eager' if e=='random' else 'fp64')
                                            for s,e in samples]}
    controls = dict(trials=[{'ratios':[1.,1.]} for _ in range(20)], confirmations=0, threshold=1.01)
    reports['calibrate'].update(copy.deepcopy(controls))
    reports['hold']['self'] = copy.deepcopy(controls)
    return case, reports, spec, plan, hashes


def test_screen_uses_headroom_not_agent_results():
    args = fixture()
    assert assess(*args)['eligible']
    for timing in args[1]['preflight']['timings'].values():
        timing['paired_speedup'] = 1.19
    assert not assess(*args)['eligible']


def test_gpu_spelling_matches_existing_device_gate():
    args = fixture()
    for report in args[1].values():
        report['environment']['gpu'] = 'NVIDIA A100-PCIE-40GB'
    assert assess(*args)['eligible']


@pytest.mark.parametrize('field,value', [('gpu','NVIDIA H100 PCIe'), ('driver','other'),
                                        ('torch','other'), ('triton','other'), ('cuda','other')])
def test_gpu_alias_does_not_relax_environment_pins(field, value):
    args = fixture()
    args[1]['hold']['environment'][field] = value
    with pytest.raises(ValueError, match='environment drift'):
        assess(*args)


@pytest.mark.parametrize('failure', ['missing','source','stress','fp64','noise','nan','gpu','timing'])
def test_screen_fails_closed(failure):
    case, reports, spec, plan, hashes = fixture()
    if failure == 'missing': del reports['stress']
    if failure == 'source': reports['hold']['problem_hash'] = 'different'
    if failure == 'stress': reports['stress']['checks']['native'].pop()
    if failure == 'fp64': reports['stress']['checks']['native'][-1]['reference'] = 'eager'
    if failure == 'noise':
        reports['hold']['self']['trials'][0]['ratios'] = [1.1,1.1]
        reports['hold']['self']['trials'][1]['ratios'] = [1.1,1.1]
        reports['hold']['self']['confirmations'] = 2
    if failure == 'nan': reports['preflight']['timings']['compile']['paired_speedup'] = float('nan')
    if failure == 'gpu': reports['hold']['environment']['uuid'] = 'other-gpu'
    if failure == 'timing': reports['hold']['protocol'] = {'improvement_threshold':1.02}
    with pytest.raises(ValueError):
        assess(case,reports,spec,plan,hashes)


def test_level_names_do_not_collide(tmp_path, monkeypatch):
    for level in (1,2):
        folder = tmp_path / f'KernelBench/level{level}'
        folder.mkdir(parents=True)
        (folder/'14_example.py').write_text(f'LEVEL={level}')
    monkeypatch.setattr(kernelbench,'upstream',lambda name:tmp_path)
    assert 'LEVEL=1' == kernelbench.task_path({'public_id':14}).read_text()
    assert 'LEVEL=2' == kernelbench.task_path({'public_id':14,'level':2}).read_text()
    with pytest.raises(ValueError): kernelbench.task_path({'public_id':14,'level':'../../'})


def test_all_new_baselines_pass_host_policy():
    from kernel_study.judge.policy import check_source
    for case in read_json(ROOT/'configs/broader_task_screen.json')['cases'].values():
        check_source(starts.start(case))
        # Generated NCU validation must use the new case, not collide with level-1 IDs.
        generated = kernelbench.test_source(case)
        assert f"case = {case!r}" in generated


def test_screen_keeps_failed_tasks_and_continues_without_credentials(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from kernel_study.records import write_json
    from scripts import run_broader_task_screen as runner
    case, reports, spec, plan, hashes = fixture()
    spec['cases'] = {'failed':case, 'passed':case}
    frozen = dict(spec=spec, plan=plan, revision='test', sources={'failed':hashes,'passed':hashes})
    monkeypatch.setattr(runner,'registration',lambda:frozen)
    monkeypatch.setenv('OPENAI_API_KEY','test-value-must-not-reach-worker')
    output = tmp_path/'out'
    calls = []
    def invoke(argv, **kwargs):
        assert 'OPENAI_API_KEY' not in kwargs['env']
        key, phase = argv[-3], argv[-1]
        calls.append((key,phase))
        if key == 'failed':
            return SimpleNamespace(returncode=1)
        write_json(output/key/(phase+'.json'), reports[phase])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(runner.subprocess,'run',invoke)
    runner.screen(output)
    result = read_json(output/'screen.json')
    assert result['new_api_calls'] == 0
    assert result['eligible_cases'] == ['passed']
    assert len(result['rows']) == 2 and not result['rows'][0]['eligible']
    assert calls == [('failed','smoke'), *[('passed',phase) for phase in PHASES]]
    assert (output/'failed/smoke.failed.json').is_file()
    with pytest.raises(FileExistsError): runner.screen(output)


@pytest.mark.gpu
@pytest.mark.parametrize('family', ['prefix_sum','depthwise_conv','overlap_pool','gemm_sum','gemm_sigmoid_sum'])
def test_new_native_small_irregular_shapes(family):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(927)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    native = starts.load_native(starts.start_path({'family':family}))
    if family == 'prefix_sum':
        args = [torch.randn(5,133,device='cuda')]
        expected = args[0].cumsum(1)
    elif family == 'depthwise_conv':
        args = [torch.randn(2,3,17,19,device='cuda'), torch.randn(3,1,3,3,device='cuda')]
        expected = F.conv2d(*args,groups=3)
    elif family == 'overlap_pool':
        args = [torch.randn(2,3,17,19,device='cuda')]
        expected = F.max_pool2d(args[0],4,stride=1,padding=1)
    else:
        args = [torch.randn(5,131,device='cuda'), torch.randn(137,131,device='cuda')]
        expected = args[0] @ args[1].T
        if family == 'gemm_sigmoid_sum':
            args.append(torch.randn(137,device='cuda'))
            expected = torch.sigmoid(expected+args[2]).sum(1,keepdim=True)
        else:
            expected = (expected/2).sum(1,keepdim=True)*1.5
    from kernel_study.judge.correctness import check_forward
    check_forward(native,args,expected,{'atol':1e-4,'rtol':1e-4})
