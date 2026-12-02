"""Budget-matched chain/independent-restart pilot; no unmetered planning calls."""
import argparse
import fcntl
import math
import shutil
import subprocess
import time
from decimal import Decimal
from pathlib import Path

from ..agents.guidance import VERSION
from ..agents import ideas
from ..agents.local import search
from ..budget import BudgetExceeded, Ledger
from ..judge.evaluate import describe_ncu
from ..judge.select import measure_pair, select_final
from ..providers import MeteredChat
from ..records import ROOT, code_hashes, digest, event, read_json, write_json
from ..tasks import kernelbench, starts
from . import roles
from .jobs import benchmark_problem, check_single_evidence, register
from .preflight import check_device

CONDITIONS = ('single-chain', 'multi-chain', 'single-portfolio', 'multi-portfolio')
CONTRASTS = ((0, 1), (2, 3), (0, 2), (1, 3))


def allocations(condition, seed, chain_attempts=None):
    if condition not in CONDITIONS:
        raise ValueError('unknown condition')
    if chain_attempts is not None:
        if (not condition.endswith('portfolio') or not isinstance(chain_attempts,list) or
                not 1<=len(chain_attempts)<=8 or
                any(type(n) is not int or not 1<=n<=8 for n in chain_attempts) or sum(chain_attempts)>16):
            raise ValueError('invalid registered chain allocation')
        return [(seed * 1000 + i * 100,n) for i,n in enumerate(chain_attempts)]
    count = 3 if condition.endswith('portfolio') else 1
    # The two roles use the same seed schedule. Chains cannot collide in API seeds.
    return [(seed * 1000 + i * 100, 6 // count) for i in range(count)]


def validate_registration(spec):
    if (len(spec['cases']) != 2 or len(set(spec['cases'])) != 2 or
            any(type(c) is not int for c in spec['cases'])):
        raise ValueError('pilot requires two distinct cases')
    if type(spec['seed']) is not int or spec['seed'] <= 0:
        raise ValueError('positive integer seed required')
    if len(spec['revision']) != 40:
        raise ValueError('full revision required')
    dollars = Decimal(str(spec['condition_cap_usd']))
    if not dollars.is_finite() or dollars <= 0 or dollars * 8 > Decimal('8'):
        raise ValueError('eight conditions must fit the approved $8 incremental cap')
    for key in ('input_price', 'output_price'):
        if not math.isfinite(spec[key]) or spec[key] <= 0:
            raise ValueError('positive finite model prices required')
    if (not math.isfinite(spec['prior_committed_usd']) or spec['prior_committed_usd'] < 0
            or spec['prior_committed_usd'] + float(dollars) * 8 > 100):
        raise ValueError('registered exposure exceeds $100 total')
    return spec


class ConditionLedger(Ledger):
    """A per-chain file, with remaining dollars and tokens carried from older chains."""
    def __init__(self, *args, token_allowance, **kwargs):
        super().__init__(*args, **kwargs)
        self.token_allowance = token_allowance

    def reserve(self, stage, inputs, outputs):
        used = self.summary()
        if used['input_tokens'] + used['output_tokens'] + inputs + outputs > self.token_allowance:
            raise BudgetExceeded('condition_token_reservation')
        return super().reserve(stage, inputs, outputs)


def remaining(summaries, dollars, tokens):
    committed = sum((Decimal(str(s['budget_committed_usd'])) for s in summaries), Decimal(0))
    used = sum(s['budget']['input_tokens'] + s['budget']['output_tokens'] for s in summaries)
    return float(Decimal(str(dollars)) - committed), tokens - used


def select_condition(output, case, protocol, chains):
    """Replay all correct proposals in fixed chain/attempt order, for both treatments."""
    shutil.copy2(chains[0][0] / 'baseline.py', output / 'baseline.py')
    candidates, history = [], []
    for directory, summary in chains:
        for h in summary['history']:
            number = len(history) + 1
            row = dict(h, attempt=number, chain=directory.name, chain_attempt=h['attempt'])
            history.append(row)
            if h['result']['status'] == 'ok':
                target = output / f'candidate_{number:03d}.py'
                shutil.copy2(directory / f"candidate_{h['attempt']:03d}.py", target)
                candidates.append(dict(id=number, source=str(target)))
    final, selection = select_final(output, case, protocol, 'native',
                                   dict(id=0, source=str(output / 'baseline.py')), candidates)
    return final, selection, history


def run_condition(case, condition, seed, protocol, output, spec, metrics,
                  search_fn=search, provider_factory=MeteredChat):
    output.mkdir(parents=True, exist_ok=False)
    begin = time.perf_counter()
    journal = output / 'steps.jsonl'
    event(journal, 'condition_started', condition=condition, seed=seed)
    summaries, chains = [], []
    manifest = dict(case=case, condition=condition, seed=seed, protocol=protocol,
                    code_hashes=code_hashes(), registration_hash=digest(spec))
    write_json(output / 'manifest.json', manifest)
    try:
        idea_mode = protocol.get('idea_protocol') == ideas.VERSION
        calls_per_attempt = len(ideas.STAGES) if idea_mode else 4
        schedule = allocations(condition, seed, protocol.get('chain_attempts'))
        if protocol.get('chain_attempts') is not None and (
                protocol['candidate_cap'] != sum(n for _,n in schedule) or
                protocol['call_cap'] != calls_per_attempt * sum(n for _,n in schedule)):
            raise ValueError('chain allocation and condition limits differ')
        for i, (chain_seed, attempts) in enumerate(schedule):
            token_cap = spec.get('token_cap_per_condition', 500000)
            if type(token_cap) is not int or token_cap <= 0:
                raise ValueError('positive integer condition token cap required')
            allowance, token_allowance = remaining(summaries, spec['condition_cap_usd'], token_cap)
            if allowance <= 0 or token_allowance <= 0:
                raise BudgetExceeded('condition_budget_exhausted')
            directory = output / f'chain-{i}'
            p = dict(protocol, candidate_cap=attempts, call_cap=calls_per_attempt * attempts,
                     token_safety_cap=token_allowance, attempt_budget_usd=allowance)
            ledger = ConditionLedger(directory, directory.name, attempts, calls_per_attempt * attempts,
                                     spec['input_price'], spec['output_price'], allowance,
                                     token_allowance=token_allowance)
            provider = provider_factory(ledger, directory, model=spec['model'], endpoint=spec['endpoint'],
                                        input_price=spec['input_price'], output_price=spec['output_price'],
                                        max_output_tokens=p['max_output_tokens'], temperature=p['temperature'])
            variant = ('multi-independent' if condition.startswith('multi') else 'single-sequential') if idea_mode else condition.split('-')[0]
            summary = search_fn(case, variant, chain_seed, p, provider, directory)
            summaries.append(summary)
            chains.append((directory, summary))
            event(journal, 'chain_finished', chain=i, status=summary['status'],
                  committed_usd=summary['budget_committed_usd'])
            problem = (roles.integrity_problem(directory, attempts, ideas.STAGES) if idea_mode
                       else roles.integrity_problem(directory, attempts))
            if problem:
                raise ValueError(problem)
            required = ('idea_a','idea_b','critic','implement') if idea_mode else ('analyze','advise','implement')
            if idea_mode:
                evidence = check_single_evidence(directory,describe_ncu(metrics),
                    kernelbench.experiment()['gpu_specs'],required=required)
            else:
                evidence = check_single_evidence(directory,describe_ncu(metrics),kernelbench.experiment()['gpu_specs'])
            write_json(directory / 'matched-evidence.json', evidence)
            if not evidence['identical']:
                raise ValueError('mismatched shared evidence')
        final, selection, history = select_condition(output, case, protocol, chains)
        result = dict(status='complete' if final else 'final_failed', manifest=manifest,
                      final=final, selection=selection, history=history)
    except Exception as exc:
        event(journal, 'condition_interrupted', error=str(exc), error_type=type(exc).__name__)
        result = dict(status='interrupted', manifest=manifest, error=str(exc), final=None)
    # If a call/serialization failed before a chain summary, retain its reservation too.
    usage = []
    for directory in sorted(output.glob('chain-*')):
        if (directory / 'usage.sqlite3').exists():
            ledger = Ledger(directory, directory.name, 6, 24, spec['input_price'], spec['output_price'], 0)
            usage.append(ledger.summary())
    result.update(chains=[dict(directory=d.name, status=s['status']) for d, s in chains],
                  usage=usage, committed_usd=sum(u['committed_usd'] for u in usage),
                  estimated_usd=sum(u['completed_usd'] for u in usage), wall_seconds=time.perf_counter() - begin)
    if result['final']:
        final = result['final']
        result['speedup'] = final['result']['paired_speedup'] if final['candidate_id'] else 1.
        # Compatibility with the existing direct-pair worker, without treating chain audits as endpoints.
        write_json(output / 'audit.json', dict(status=result['status'], finalist={
            'source':final['source'], 'interface':'native'}))
    write_json(output / 'summary.json', result)
    event(journal, 'condition_finished', status=result['status'], committed_usd=result['committed_usd'])
    return result


def check_preflight(case_id, directory, plan):
    baseline = directory / str(case_id)
    frozen, stress, calibration, hold = [read_json(baseline / f'{name}.json')
                                       for name in ('preflight', 'stress', 'calibrate', 'hold')]
    case = dict(plan['cases'][str(case_id)], id=f'level1_{case_id}')
    problem = kernelbench.task_path(case).read_text()
    source_hash, problem_hash = digest(starts.start(case)), digest(problem)
    for record in (frozen, stress, calibration, hold):
        if (record['native_source_hash'], record['problem_hash']) != (source_hash, problem_hash):
            raise ValueError('preflight source drift')
        env = record['environment']
        if any(env[k] != plan[k] for k in ('torch', 'triton', 'cuda')):
            raise ValueError('preflight runtime drift')
        if (env['gpu'].lower().replace('-',' ') != plan['gpu'].lower().replace('-',' ')
                or env['driver'] != plan['driver']):
            raise ValueError('preflight GPU/driver drift')
        if record.get('protocol', plan['timing']) != plan['timing']:
            raise ValueError('preflight timing drift')
    if not stress['checks'].get('native') or not frozen['checks'].get('native'):
        raise ValueError('missing correctness checks')
    if (len(calibration['trials']) != 20 or len(hold['self']['trials']) != 20
            or calibration['threshold'] != plan['timing']['improvement_threshold']
            or hold['self']['threshold'] != plan['timing']['improvement_threshold']):
        raise ValueError('incomplete or changed self-comparison protocol')
    if calibration['confirmations'] > 1 or hold['self']['confirmations'] > 1:
        raise ValueError('unstable self comparison')
    best_ratio = max(frozen['timings'][k]['paired_speedup'] for k in ('eager', 'compile'))
    return case, best_ratio, {k:digest(r) for k,r in zip(
        ('preflight','stress','calibrate','hold'), (frozen,stress,calibration,hold))}


def screen(preflight, output):
    plan = kernelbench.experiment()
    rows = []
    for key in plan['cases']:
        try:
            _, ratio, hashes = check_preflight(int(key), preflight, plan)
            row = dict(case=int(key), family=plan['cases'][key]['family'], reference_speedup=ratio,
                       eligible=ratio >= 1.2, hashes=hashes,
                       reason='headroom >= 1.2x' if ratio >= 1.2 else 'insufficient measured headroom')
        except Exception as exc:
            row = dict(case=int(key), family=plan['cases'][key]['family'], eligible=False, reason=str(exc))
        rows.append(row)
    write_json(output, dict(status='screened', rows=rows,
                           note='Numerical/timing screen only. Record algorithm directions and freeze shortlist before inference.'))
    return rows


def search_protocol(spec, plan, metrics):
    protocol = dict(read_json(ROOT/'configs/protocol.json'))
    protocol.update(plan['timing'], shared_api_guidance=VERSION, analyst_roofline=True,
                    candidate_cap=6, call_cap=24, token_safety_cap=500000, worker_timeout_s=600,
                    search_space='native', shared_ncu_metrics=metrics, feedback_mode='timing-and-ncu',
                    validation_seeds=plan['validation_seeds'], final_validation_seeds=plan['final_validation_seeds'],
                    model=spec['model'], endpoint=spec['endpoint'],
                    input_usd_per_million=spec['input_price'], output_usd_per_million=spec['output_price'])
    if spec.get('ncu_capture'):
        if spec['ncu_capture']!='cuda-profiler-api-v1':
            raise ValueError('unregistered NCU capture mode')
        protocol['ncu_capture']=spec['ncu_capture']
    for key in ('precision_policy','diagnostic_feedback'):
        if spec.get(key):
            protocol[key]=spec[key]
    return protocol


def run_case(args):
    spec = validate_registration(read_json(args.registration))
    plan = kernelbench.experiment()
    revision = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'], text=True).strip()
    if spec['revision'] != revision or args.case not in spec['cases']:
        raise ValueError('unregistered revision/case')
    selected = spec['task_screen'][str(args.case)]
    if not selected.get('eligible') or len(selected['algorithm_directions']) < 2:
        raise ValueError('freeze two algorithm directions and eligible screen before inference')
    device = check_device(plan)
    case, ratio, hashes = check_preflight(args.case, args.preflight, plan)
    if ratio < 1.2 or hashes != selected['hashes']:
        raise ValueError('task selection evidence changed')
    case['problem'] = benchmark_problem(kernelbench.task_path(case).read_text(), plan['timing']['warmup_ms'])
    case['test'] = kernelbench.test_source(case)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    register(root, 'experiment', dict(registration=spec, code_hashes=code_hashes()))
    pair = root / f'case-{args.case}'
    pair.mkdir(exist_ok=True)
    # Never allow duplicate workers or resubmissions to reset condition allowances.
    with (pair / 'case.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (pair / 'started.json').exists():
            raise ValueError('case already started; inspect existing usage, do not reset its budget')
        write_json(pair / 'started.json', dict(device=device, registration_hash=digest(spec)))
        metrics = roles.starting_metrics(pair, args.preflight / str(args.case) / 'input.py', kernelbench.task_path(case))
        protocol = search_protocol(spec, plan, metrics)
        order = list(CONDITIONS)
        offset = spec['cases'].index(args.case)
        order = order[offset:] + order[:offset]
        write_json(pair / 'schedule.json', dict(order=order, seed=spec['seed']))
        for condition in order:
            result = run_condition(case, condition, spec['seed'], protocol, pair/condition, spec, metrics)
            print(args.case, condition, result['status'], result['estimated_usd'], flush=True)
            # An incomplete condition is preserved; other fixed-allowance conditions may still run.
        for left, right in CONTRASTS:
            measure_pair(pair / (CONDITIONS[left]+'-vs-'+CONDITIONS[right]),
                         pair/CONDITIONS[left], pair/CONDITIONS[right])
        report(root)


def report(root):
    spec = read_json(root/'experiment.json')['registration']
    rows, pairs = [], []
    for case in spec['cases']:
        directory = root/f'case-{case}'
        for condition in CONDITIONS:
            path = directory/condition/'summary.json'
            s = read_json(path) if path.exists() else dict(status='missing')
            rows.append(dict(case=case, condition=condition, **{k:s.get(k) for k in
                ('status','speedup','estimated_usd','committed_usd','wall_seconds')}))
        for left, right in CONTRASTS:
            name = CONDITIONS[left]+'-vs-'+CONDITIONS[right]
            path = directory/name/'direct.result.json'
            r = read_json(path) if path.exists() else {}
            pairs.append(dict(case=case, contrast=name,
                              left_over_right_ms=r['candidate']['median_ms']/r['incumbent']['median_ms']
                              if r.get('status')=='ok' else None))
    complete = all(r['status']=='complete' for r in rows) and all(p['left_over_right_ms'] for p in pairs)
    write_json(root/'portfolio-report.json', dict(complete=bool(complete), rows=rows, pairs=pairs,
        estimated_usd=sum(r['estimated_usd'] or 0 for r in rows),
        caveat='Two development tasks, one seed block. Direct ratios below 1 favor left; no general advantage claim.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    s = commands.add_parser('screen')
    s.add_argument('--preflight',type=Path,required=True); s.add_argument('--output',type=Path,required=True)
    r = commands.add_parser('run')
    r.add_argument('--case',type=int,required=True); r.add_argument('--registration',type=Path,required=True)
    r.add_argument('--preflight',type=Path,required=True); r.add_argument('--output',type=Path,required=True)
    p = commands.add_parser('report'); p.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.command=='screen': screen(args.preflight,args.output)
    elif args.command=='run': run_case(args)
    else: report(args.output)


if __name__=='__main__':
    main()
