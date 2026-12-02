"""Screen new task families without importing providers or making inference calls."""
import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

from kernel_study.records import ROOT, code_hashes, digest, event, normalize_gpu_name, read_json, write_json
from kernel_study.tasks import kernelbench, starts

CONFIG = ROOT / 'configs/broader_task_screen.json'
PHASES = ('smoke', 'preflight', 'stress', 'calibrate', 'hold')


def smoke(family):
    """Exercise masked tails and multi-plane indexing before large workloads."""
    import torch
    import torch.nn.functional as F
    from kernel_study.judge.correctness import check_forward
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
    elif family in ('gemm_sum','gemm_sigmoid_sum'):
        args = [torch.randn(5,131,device='cuda'), torch.randn(137,131,device='cuda')]
        expected = args[0] @ args[1].T
        if family == 'gemm_sigmoid_sum':
            args.append(torch.randn(137,device='cuda'))
            expected = torch.sigmoid(expected+args[2]).sum(1,keepdim=True)
        else:
            expected = (expected/2).sum(1,keepdim=True)*1.5
    else:
        raise ValueError('unregistered smoke family')
    tolerance = 0 if family == 'overlap_pool' else 1e-4
    return check_forward(native,args,expected,{'atol':tolerance,'rtol':tolerance})


def registration():
    spec = read_json(CONFIG)
    plan = kernelbench.experiment()
    if spec['api_budget_usd'] != 0:
        raise ValueError('this runner only permits zero API spending')
    return dict(spec=spec, plan=plan, code_hashes=code_hashes(),
                revision=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                sources={key: dict(native=digest(starts.start(case)),
                                   upstream=digest(kernelbench.task_path(case).read_text()))
                         for key, case in spec['cases'].items()})


def assess(case, reports, spec, plan, hashes):
    """Fail closed on incomplete correctness, stale sources or noisy controls."""
    if set(reports) != set(PHASES):
        raise ValueError('incomplete phases')
    for report in reports.values():
        if report['case'] != case or report['protocol'] != plan['timing']:
            raise ValueError('case or timing drift')
        if report['native_source_hash'] != hashes['native'] or report['problem_hash'] != hashes['upstream']:
            raise ValueError('source drift')
        env = report['environment']
        if (normalize_gpu_name(env['gpu']) != normalize_gpu_name(plan['gpu']) or
                any(env[k] != plan[k] for k in ('driver', 'torch', 'triton', 'cuda'))):
            raise ValueError('environment drift')
        if report['upstream'] != plan['upstream']:
            raise ValueError('upstream drift')
    if len({r['environment']['uuid'] for r in reports.values()}) != 1:
        raise ValueError('GPU changed between phases')
    if not reports['smoke']['check']['inputs_unchanged']:
        raise ValueError('small-shape input mutation')
    if set(reports['preflight']['checks']) != {'native', 'compile', 'eager'}:
        raise ValueError('missing library correctness')
    checks = reports['stress']['checks']['native']
    expected = [(s, 'random') for s in plan['final_validation_seeds']]
    expected += [(plan['final_validation_seeds'][0], e) for e in
                 ['zeros', 'constant', 'large', 'negative', *case.get('extra_stress_edges', [])]]
    if [(c['seed'], c['edge']) for c in checks] != expected:
        raise ValueError('incomplete final-seed or stress validation')
    if any(c['elements'] != math.prod(case['output_shape']) or not c['inputs_unchanged'] or
           (c['edge'] != 'random' and c['reference'] != 'fp64') for c in checks):
        raise ValueError('incomplete elementwise correctness')
    for control in (reports['calibrate'], reports['hold']['self']):
        threshold = plan['timing']['improvement_threshold']
        if len(control['trials']) != 20 or control['threshold'] != threshold:
            raise ValueError('changed self-comparison protocol')
        ratios = [trial['ratios'] for trial in control['trials']]
        if any(len(pair) != 2 or any(not math.isfinite(v) or v <= 0 for v in pair) for pair in ratios):
            raise ValueError('invalid timing trials')
        wins = sum(min(pair) > threshold for pair in ratios)
        if wins != control['confirmations'] or wins > spec['max_self_false_wins_per_20']:
            raise ValueError('unstable self comparison')
    ratios = {k: reports['preflight']['timings'][k]['paired_speedup'] for k in ('eager', 'compile')}
    if any(not math.isfinite(v) or v <= 0 for v in ratios.values()):
        raise ValueError('invalid reference latency')
    headroom = max(ratios.values())
    eligible = headroom >= spec['min_reference_headroom']
    return dict(eligible=eligible, reference_speedup=headroom, reference_ratios=ratios,
                reason='passed all gates' if eligible else 'insufficient library headroom',
                hashes={k:digest(v) for k,v in reports.items()})


def worker(output, key, phase):
    import torch
    from kernel_study.campaign.preflight import check_device, run
    from kernel_study.judge.evaluate import validate
    frozen = read_json(output / 'registration.json')
    if frozen != registration():
        raise ValueError('registration changed before worker')
    plan = frozen['plan']
    case = frozen['spec']['cases'][key]
    directory = output / key
    report = dict(environment=check_device(plan), upstream=plan['upstream'])
    source = directory / 'input.py'
    source.write_text(starts.start(case))
    from kernel_study.judge.policy import check_source
    check_source(source.read_text())
    with torch.no_grad():
        if phase == 'smoke':
            report.update(case=case, protocol=plan['timing'], native_source_hash=digest(source.read_text()),
                          problem_hash=frozen['sources'][key]['upstream'], check=smoke(case['family']))
        elif phase == 'stress':
            # Five fresh random seeds and FP64 edge checks for this new cohort.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.cuda.reset_peak_memory_stats()
            checks, _ = validate(case, source, plan['final_validation_seeds'], True)
            report.update(case=case, protocol=plan['timing'], native_source_hash=digest(source.read_text()),
                          problem_hash=frozen['sources'][key]['upstream'], checks={'native': checks},
                          peak_allocated_bytes=torch.cuda.max_memory_allocated())
        else:
            torch.backends.cudnn.allow_tf32 = False
            report.update(run(case, phase, directory, plan))
    write_json(directory / (phase + '.json'), report)


def screen(output):
    # Atomic directory creation prevents accidental overwrite/re-submission.
    output.mkdir(parents=True, exist_ok=False)
    frozen = registration()
    write_json(output / 'registration.json', frozen)
    journal = output / 'steps.jsonl'
    event(journal, 'screen_registered', revision=frozen['revision'], api_calls=0)
    env = {k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ('API_KEY','TOKEN','SECRET','PASSWORD'))}
    rows = []
    for key, case in frozen['spec']['cases'].items():
        directory = output / key
        directory.mkdir()
        reports = {}
        error = None
        for phase in PHASES:
            event(journal, 'phase_started', case=key, phase=phase)
            try:
                with (directory / (phase + '.stdout.log')).open('w') as out, (directory / (phase + '.stderr.log')).open('w') as err:
                    proc = subprocess.run([sys.executable, '-m', 'scripts.run_broader_task_screen', 'worker',
                                           '--output', str(output), '--case', key, '--phase', phase],
                                          cwd=ROOT, env=env, stdout=out, stderr=err,
                                          timeout=frozen['spec']['phase_timeout_s'])
                if proc.returncode:
                    raise RuntimeError(f'{phase} exited {proc.returncode}; see {key}/{phase}.stderr.log')
                reports[phase] = read_json(directory / (phase + '.json'))
                event(journal, 'phase_finished', case=key, phase=phase)
            except (Exception, KeyboardInterrupt) as exc:
                error = str(exc)
                write_json(directory / (phase + '.failed.json'), dict(error=error, error_type=type(exc).__name__))
                event(journal, 'phase_failed', case=key, phase=phase, error=error)
                if isinstance(exc, KeyboardInterrupt):
                    raise
                break
        try:
            if error:
                raise ValueError(error)
            result = assess(case, reports, frozen['spec'], frozen['plan'], frozen['sources'][key])
        except Exception as exc:
            result = dict(eligible=False, reason=str(exc))
        row = dict(case=key, family=case['family'], **result)
        rows.append(row)
        write_json(output / 'screen.json', dict(status='running', rows=rows, new_api_calls=0, api_cost_usd=0))
        event(journal, 'case_finished', **row)
        print(key, result, flush=True)
    result = dict(status='screened', rows=rows, new_api_calls=0, api_cost_usd=0,
                  eligible_cases=[r['case'] for r in rows if r['eligible']],
                  selection_rule=frozen['spec']['selection_rule'])
    write_json(output / 'screen.json', result)
    event(journal, 'screen_finished', eligible_cases=result['eligible_cases'], api_calls=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('screen', 'worker'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case')
    parser.add_argument('--phase', choices=PHASES)
    args = parser.parse_args()
    if args.command == 'worker':
        if args.case is None or args.phase is None:
            parser.error('worker requires --case and --phase')
        worker(args.output.resolve(), args.case, args.phase)
    else:
        screen(args.output.resolve())


if __name__ == '__main__':
    main()
