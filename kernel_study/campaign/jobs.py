"""Register and run the public comparison one search at a time."""
import json
import math
import os
import random
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from tempfile import mkstemp

from ..agents.guidance import VERSION
from ..agents.kernelagent import benchmark_problem, run_native
from ..agents.local import search
from ..budget import Ledger
from ..judge.select import audit, measure_pair
from ..judge.evaluate import describe_ncu
from ..providers import MeteredChat
from ..records import ROOT, code_hashes, digest, read_json, write_json
from ..tasks import kernelbench, starts
from .preflight import check_device
from . import roles


PAIRED_PHASES = ('matched-smoke','matvec-development','row-qualification','development','holdout','roles')
DEVELOPMENT_SLICES = ('matvec-development','matvec-recheck','row-qualification')


def campaign_plan(phase, output):
    plan = kernelbench.experiment()
    if phase=='roles':
        plan['role_study'] = roles.registration(output,plan)
    return plan


def jobs(plan, phase):
    if phase=='roles':
        return roles.schedule(plan['role_study'])
    if phase=='matvec-recheck':
        return [(4,'single',seed) for seed in plan['development_seeds']]
    if phase=='row-qualification':
        spec = plan['row_qualification']
        return [(case,agent,spec['seed']) for case in spec['cases'] for agent in ('greedy','single')]
    if phase=='matvec-development':
        return [(4,agent,seed) for seed in plan['development_seeds'] for agent in ('greedy','single')]
    if phase=='matched-smoke':
        spec = plan['phases'][phase]
        return [(spec['case'],agent,spec['seed']) for agent in ('greedy','single')]
    standalone = {'smoke':'single', 'multi-smoke':'multi', 'scoped-smoke':'multi_scoped', 'calibration':'greedy'}
    if phase in standalone:
        phase_plan = plan['phases'][phase]
        return [(phase_plan['case'],standalone[phase],phase_plan['seed'])]
    pairs = [(case,seed) for case in plan[phase] for seed in plan[phase+'_seeds']]
    rng = random.Random(20261121)
    rng.shuffle(pairs)
    result = []
    for case,seed in pairs:
        agents = list(plan['agents'])
        rng.shuffle(agents)
        result.extend((case,agent,seed) for agent in agents)
    return result


def phase_budget(plan, phase):
    return plan['phases']['development' if phase in (*DEVELOPMENT_SLICES,'roles') else phase]


def search_budget_usd(plan, phase):
    return phase_budget(plan,phase).get('search_budget_usd',plan['search_budget_usd'])


def check_phase_budget(plan, phase):
    count = len(jobs(plan,phase))
    per_search = Decimal(str(search_budget_usd(plan,phase)))
    remaining = Decimal(str(plan['total_budget_usd'])) - Decimal(str(plan['historical_cost_usd']))
    total = per_search * count
    if not per_search.is_finite() or per_search <= 0:
        raise ValueError('search budget must be a positive finite dollar amount')
    if total > remaining:
        raise ValueError(f'{phase} budget ${total:.2f} exceeds the remaining ${remaining:.2f}')
    return count, per_search, total, remaining


def check_budget(args, parser):
    try:
        count, per_search, total, remaining = check_phase_budget(campaign_plan(args.phase,args.output),args.phase)
    except ValueError as exc:
        parser.error(str(exc))
    print(f'{count} searches at ${per_search:.2f}: ${total:.2f} of ${remaining:.7f} available')


def batch_case(plan, phase, indices):
    schedule = jobs(plan,phase)
    if len(set(indices))!=len(indices) or any(i<0 or i>=len(schedule) for i in indices):
        raise ValueError('job indices must be distinct and within the phase')
    cases = {schedule[i][0] for i in indices}
    if len(cases)!=1:
        raise ValueError('one allocation must run jobs for the same case')
    return cases.pop()


def attempt_path(root, job, retry):
    base = root/job
    if retry:
        prior = base/'summary.json'
        if not prior.exists():
            raise ValueError('the original search has no completed interruption record')
        summary = read_json(prior)
        if (summary['status'],summary.get('stop_reason')) != ('interrupted','transport'):
            raise ValueError('only a transport interruption is eligible for one retry')
    path = root/(job+'-retry1') if retry else base
    if path.exists():
        raise ValueError(f'job directory already exists: {path}')
    return path


def latest_attempt(root, job):
    retry = root/(job+'-retry1')
    return retry if retry.exists() else root/job


def job_name(phase, case, agent, seed):
    return f'{phase}-{case}-{agent}-{seed}'


def measure_finalists(root, phase, case, seed, plan):
    pair = root/'pairs'/f'{phase}-{case}-{seed}'
    contrasts = roles.comparisons(plan['role_study']) if phase=='roles' else [('single','greedy')]
    for left,right in contrasts:
        directory = pair/(left+'-vs-'+right) if phase=='roles' else pair
        sides = [latest_attempt(root,job_name(phase,case,a,seed)) for a in (left,right)]
        measured = measure_pair(directory,*sides)
        if measured is not None and measured['status']!='ok':
            raise ValueError('direct finalist measurement failed; see the paired worker result')


def shared_start_metrics(directory, source):
    sample = read_json(directory/'greedy/round001_ncu_metrics.json')
    if Path(sample['metadata']['kernel_file']).read_text() != source:
        raise ValueError('upstream NCU sample belongs to a different source')
    metrics = sample['metrics']
    (row,) = metrics.values()
    with (directory/'model_events.jsonl').open() as stream:
        request = next((e for e in map(json.loads, stream)
                        if e['event']=='request' and e['stage']=='analysis'), None)
    if not row or not request or not any(str(row) in msg['content'] for msg in request['messages']):
        raise ValueError('upstream analysis prompt does not contain this NCU sample')
    return metrics


def evidence_stages(agent):
    # A scoped specialist team gives the starting counters to its analyst only.
    return ('analyze',) if agent.startswith('multi_scoped') else ('analyze','advise','implement')


def check_single_evidence(directory, evidence, specs, required=('analyze','advise','implement')):
    stages = {}
    with (directory/'model_events.jsonl').open() as stream:
        for request in map(json.loads, stream):
            if request['event'] != 'request':
                continue
            prompt = json.loads(next(m['content'] for m in request['messages'] if m['role']=='user'))
            incumbent = prompt.get('incumbent',{})
            # A scoped reviewer sees the start's timing but not the counters or specs it is checked against.
            if incumbent.get('id',0) != 0 or 'result' not in incumbent or 'hardware' not in prompt:
                continue
            ncu = incumbent['result'].get('profile',{}).get('ncu',{})
            identical = (ncu.get('metrics')==evidence['metrics'] and
                         ncu.get('roofline')==evidence['roofline'] and prompt['hardware']['specs']==specs)
            stage = request['stage']
            stages[stage] = stages.get(stage,True) and identical
    return dict(stages=stages, identical=all(stages.get(stage,False) for stage in required) and all(stages.values()),
                metric_count=sum(len(row) for row in evidence['metrics'].values()), metric_hash=digest(evidence['metrics']))


def register(directory, name, record):
    path = directory/(name+'.json')
    if not path.exists():
        fd, staged = mkstemp(dir=directory, prefix=f'.{name}.')
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump(record, stream, indent=2, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(staged, path)
            except FileExistsError:
                pass
        finally:
            os.unlink(staged)
    previous = read_json(path)
    if any(digest(previous.get(k))!=digest(v) for k,v in record.items() if k!='revision'):
        raise ValueError(f'{name} differs from the registered configuration')


def run_job(args, plan, case_id, agent, seed, retry=False):
    job = job_name(args.phase,case_id,agent,seed)
    output = attempt_path(args.output,job,retry)
    baseline = args.preflight/str(case_id)
    frozen = read_json(baseline/'preflight.json')
    stress = read_json(baseline/'stress.json')
    identity = ('native_source_hash','problem_hash')
    if any(stress[k]!=frozen[k] for k in identity) or not stress['checks'].get('native'):
        raise ValueError('public pressure checks belong to different starts')
    if 'native' not in frozen['checks']:
        raise ValueError('missing native preflight checks')
    register(args.output,f'case-{case_id}-preflight',dict(preflight=digest(frozen),stress=digest(stress)))
    case = dict(plan['cases'][str(case_id)], id=f'level1_{case_id}')
    problem_path = kernelbench.task_path(case)
    case['problem'] = problem_path.read_text()
    case['test'] = kernelbench.test_source(case)
    phase = phase_budget(plan,args.phase)
    cap, calls, rounds = phase['candidate_cap'],phase['call_cap'],phase['rounds']
    allowance = Decimal(str(search_budget_usd(plan,args.phase)))
    if retry:
        prior = read_json(args.output/job/'summary.json')
        allowance -= Decimal(str(prior['budget_committed_usd']))
    protocol = read_json(ROOT/'configs/protocol.json')
    protocol.update(plan['timing'],candidate_cap=cap, call_cap=calls, model=args.model,
                    endpoint=args.endpoint,input_usd_per_million=args.input_price,output_usd_per_million=args.output_price,
                    attempt_budget_usd=float(allowance),
                    worker_timeout_s=600,search_space='native',feedback_mode='timing-and-ncu',
                    full_calibration=args.phase=='calibration',shared_api_guidance=VERSION,validation_seeds=plan['validation_seeds'],
                    final_validation_seeds=plan['final_validation_seeds'])
    registered = plan['role_study'] if args.phase=='roles' else plan['phases'].get(args.phase,{})
    if registered.get('analyst_roofline'):
        protocol['analyst_roofline'] = True
    ledger = Ledger(output,output.name,cap,calls,args.input_price,args.output_price,float(allowance))
    provider = MeteredChat(ledger,output,model=args.model,endpoint=args.endpoint,max_output_tokens=protocol['max_output_tokens'],
                           temperature=protocol['temperature'],input_price=args.input_price,output_price=args.output_price)
    if any(digest(source)!=frozen['native_source_hash'] for source in ((baseline/'input.py').read_text(),starts.start(case))):
        raise ValueError('starting code differs from preflight')
    if digest(case['problem']) != frozen['problem_hash']:
        raise ValueError('problem differs from preflight')
    case['problem'] = benchmark_problem(case['problem'],protocol['warmup_ms'])
    evidence_phase = 'matvec-development' if args.phase in ('matvec-recheck','multi-smoke') else args.phase
    shared_start = evidence_phase in ('matched-smoke','matvec-development','row-qualification') and agent!='greedy'
    if shared_start:
        greedy = latest_attempt(args.output,job_name(evidence_phase,case_id,'greedy',seed))
        protocol['shared_ncu_metrics'] = shared_start_metrics(greedy,(baseline/'input.py').read_text())
    elif args.phase=='roles':
        pair = args.output/'pairs'/f'roles-{case_id}-{seed}'
        protocol['shared_ncu_metrics'] = roles.starting_metrics(pair,baseline/'input.py',problem_path)
    if agent=='greedy':
        result = run_native(case,seed,protocol,provider,output,baseline,rounds)
    else:
        result = search(case,agent,seed,protocol,provider,output)
    audit(output,agent)
    if 'shared_ncu_metrics' in protocol and result['status']=='complete':
        report = check_single_evidence(output,describe_ncu(protocol['shared_ncu_metrics']),plan['gpu_specs'],
                                       evidence_stages(agent))
        write_json(output/'matched-evidence.json',report)
        if not report['identical']:
            raise ValueError('the actual model prompts did not match the registered hardware evidence')
    if args.phase in PAIRED_PHASES:
        measure_finalists(args.output,args.phase,case_id,seed,plan)
    return result


def run_campaign(args, parser):
    plan = campaign_plan(args.phase,args.output)
    try:
        check_phase_budget(plan,args.phase)
    except ValueError as exc:
        parser.error(str(exc))
    schedule = jobs(plan,args.phase)
    if not 0<=args.job<len(schedule): parser.error('job index outside phase')
    if not read_json(args.counters)['counter_access_verified']: parser.error('NCU counters unavailable')
    if not os.environ.get('OPENAI_API_KEY'): parser.error('OPENAI_API_KEY is missing')
    if not args.model or not all(p is not None and math.isfinite(p) and p>0 for p in (args.input_price,args.output_price)):
        parser.error('a pinned model snapshot and positive token prices are required')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    args.preflight = args.preflight.resolve()
    device = check_device(plan)
    upstream = kernelbench.upstream('KernelAgent').resolve()
    os.environ['PYTHONPATH'] = os.pathsep.join([str(ROOT),str(upstream),os.environ.get('PYTHONPATH','')])
    revision = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    if args.phase=='roles' and plan['role_study']['revision']!=revision:
        parser.error('the role study is registered for another commit')
    lock = dict(model=args.model,endpoint=args.endpoint,input_price=args.input_price,output_price=args.output_price,
                gpu=plan['gpu'],driver=device['driver'],upstream=plan['upstream'],configuration=digest(plan))
    phase_lock = dict(revision=revision,code_hashes=code_hashes(),jobs=schedule)
    for name,record in [('experiment',lock),(args.phase+'-protocol',phase_lock)]:
        try:
            register(args.output,name,record)
        except ValueError as exc:
            parser.error(str(exc))
    case_id,agent,seed = schedule[args.job]
    if args.phase in PAIRED_PHASES:
        pair = args.output/'pairs'/f'{args.phase}-{case_id}-{seed}'
        pair.mkdir(parents=True,exist_ok=True)
        try:
            register(pair,'device',dict(uuid=device['uuid'],node=device['node']))
        except ValueError as exc:
            parser.error(str(exc))
    if args.phase in (*DEVELOPMENT_SLICES,'development','holdout'):
        smoke = read_json(latest_attempt(args.output,job_name('smoke',*jobs(plan,'smoke')[0]))/'summary.json')
        if smoke['status']!='complete' or not any(h['result']['status'] in ('ok','incorrect','compile_error') for h in smoke['history']):
            parser.error('the native single smoke must reach GPU evaluation')
        calibration = read_json(latest_attempt(args.output,job_name('calibration',*jobs(plan,'calibration')[0]))/'summary.json')
        if calibration['status']!='complete' or calibration['upstream_rounds']!=plan['phases']['calibration']['rounds']:
            parser.error('matvec calibration incomplete')
    if args.phase=='holdout':
        freeze = read_json(args.output/'strategy_freeze.json')
        if freeze['code_hashes']!=code_hashes(): parser.error('code differs from development freeze')
    sys.path.insert(0,str(upstream))
    result = run_job(args,plan,case_id,agent,seed,retry=args.retry_transport)
    if getattr(args,'auto_retry_transport',False) and (result['status'],result.get('stop_reason'))==('interrupted','transport'):
        print('transport interruption, retrying on the registered device', flush=True)
        result = run_job(args,plan,case_id,agent,seed,retry=True)
    print(result['status'])
    if result['status']!='complete':
        if reason := result.get('stop_reason'):
            print(reason,file=sys.stderr)
        raise SystemExit(2)
