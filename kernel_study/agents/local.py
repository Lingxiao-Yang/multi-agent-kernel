from __future__ import annotations

import json
import os
import time
from pathlib import Path

from ..budget import Budget, LedgerError, interruption
from ..judge.evaluate import describe_ncu, run_worker
from ..judge.select import screen_candidate, select_final
from ..judge.precision import check_precision
from ..judge.policy import StaticRejection
from ..records import ROOT, code_hashes, digest, environment, event, read_json, utcnow, write_json
from ..tasks import kernelbench
from ..tasks.starts import start
from .guidance import CONTRACT, VERSION, guidance, history_context
from .knowledge import select_cards
from .structure import code_structure
from . import ideas

GENERAL = ('You are a general GPU kernel optimizer. Use the supplied evidence to optimize the current incumbent. '
           'Do not invent measurements. All decisions about retention are made by the harness. Return JSON only.')
ROLES = {
    'analyze': 'You are the performance analyst. Rank bottleneck hypotheses using measured evidence and state uncertainty. Return JSON only.',
    'advise': 'You are the hardware advisor. Propose transformations and resource trade-offs from the shared evidence. Return JSON only.',
    'implement': 'You are the kernel implementer. Apply the shared plan to the incumbent. Return JSON only.',
    'review': 'You are the result reviewer. Explain measured outcomes and failures and suggest next directions. You cannot decide retention. Return JSON only.'
}

STAGE_CONTRACTS = {
    'analyze': ('Return a JSON object with an analysis field. Describe the bottleneck hypotheses and supporting '
                'measurements in plain language. Include no source code or pseudocode.'),
    'advise': ('Return a JSON object with an advice field containing at most three short sentences in plain language. '
               'Describe the proposed edits and their trade-offs. Include no source code or pseudocode.'),
    'implement': (CONTRACT + '\nSubmit a module different from the current incumbent. If it already looks optimal, '
                  'try the most promising untested direction supported by the evidence.'),
    'review': ('Return a JSON object with diagnosis, outcome and next_step fields. Refer to the measurements '
               'available for this attempt. Include no source code or pseudocode.'),
}


# ``multi_scoped`` keeps the four role prompts of ``multi`` but gives each role only its own evidence.
# The analyst sees measurements, outcomes and a static outline of the code's kernels and launches
# (grid, block sizes, loops) without the source, the advisor turns the analysis into a plan
# for the current code, the implementer sees the plan, the code and the last failure, and the reviewer
# sees the measured candidate. ``single`` and ``multi`` still receive the full shared context.
SCOPES = {
    'analyze': ('case','attempt','budget','hardware','incumbent.result','incumbent.structure','history','knowledge_cards'),
    'advise': ('case','attempt','budget','hardware','incumbent.source','starting_module','analyze','history',
               'knowledge_cards','shared_api_guidance'),
    'implement': ('case','attempt','budget','hardware','incumbent.source','starting_module','advise',
                  'previous_proposal','last_failure','shared_api_guidance','api_documentation'),
    'review': ('case','attempt','budget','incumbent.result','advise','proposed_candidate','measured_result'),
}


SHARED_INSTRUCTIONS = {
    'analyze':'Inspect the current code and previous failure. Distinguish compiler/API mistakes, output coverage, and numerical errors from performance hypotheses.',
    'advise':'Give a concise implementable plan. If the previous proposal failed, identify the exact repair and verify shape/constexpr/masking invariants before proposing more optimization.',
    'implement':'Return the complete native module and a rationale. Check output coverage, strides and reduction precision. Repairs consume this attempt; no unmeasured speedup claims.',
    'review':'Return concise diagnosis, outcome, and next_step fields. Explain the measured result. Only the implementation stage supplies an executable module.'}

# The shared analyze instruction refers to the code, which the scoped analyst receives only as an outline.
SCOPED_INSTRUCTIONS = {
    'analyze':'Inspect the outline of the current code and the previous failure. Distinguish compiler/API mistakes, output coverage, and numerical errors from performance hypotheses.',
}

# Registered as ``analyst_roofline``. It extends the analyze instruction of every variant alike.
ROOFLINE = ('Before ranking hypotheses, use the case shapes, dtypes and hardware specs to estimate the minimum bytes '
            'the operation must read and write, the floating-point operations it must perform, their ratio '
            '(arithmetic intensity) and the ridge point (peak FLOP/s for the arithmetic the kernel uses divided by '
            'peak memory bandwidth). State whether the operation is memory-bound or compute-bound, give its '
            'lower-bound latency and compare the measured latency with it. State how many programs the launch '
            'grid creates for these shapes and compare that with the SM count. Rank hypotheses only after this; '
            'a change that only raises the compute ceiling cannot speed up a memory-bound operation.')


def stage_instructions(protocol):
    instructions = dict(SHARED_INSTRUCTIONS)
    if protocol.get('analyst_roofline'):
        instructions['analyze'] += ' ' + ROOFLINE
    return instructions


def scoped(variant):
    return variant.startswith('multi_scoped')


def scoped_view(stage, context, history=()):
    """The part of the shared search state that one specialist role receives."""
    view = {}
    for key in SCOPES[stage]:
        if key.startswith('incumbent.'):
            part = key.split('.',1)[1]
            value = code_structure(context['incumbent']['source']) if part == 'structure' else context['incumbent'][part]
            view.setdefault('incumbent',{'id':context['incumbent']['id']})[part] = value
        elif key == 'last_failure':
            if history and history[-1]['result']['status'] != 'ok':
                view[key] = history_context(history[-1:])[0]
        elif key in context:
            view[key] = context[key]
    if stage in context.get('stage_instructions',{}):
        instruction = context['stage_instructions'][stage]
        if stage in SCOPED_INSTRUCTIONS:
            instruction = instruction.replace(SHARED_INSTRUCTIONS[stage], SCOPED_INSTRUCTIONS[stage])
        view['stage_instructions'] = {stage: instruction}
    return view


class ProposalError(ValueError):
    pass


def compact_result(result):
    def clean(value):
        if isinstance(value, dict):
            return {k:clean(v) for k,v in value.items() if k not in ['samples_ms','traceback','validation']}
        if isinstance(value, list):
            return [clean(x) for x in value]
        return value
    return clean(result)


def search(case, variant, seed, protocol, provider, output, drop_role=None, drop_category=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    log = output / 'events.jsonl'
    started = time.perf_counter()
    starting_cost = getattr(provider, 'spent', 0.)
    starting_completed_cost = getattr(provider, 'completed_cost', 0.)
    shared_guidance = None
    if protocol.get('shared_api_guidance'):
        if protocol['shared_api_guidance'] != VERSION:
            raise ValueError('unknown shared API guidance version')
        shared_guidance = guidance(case)
    source_text = start(case)
    case = dict(case)
    if 'problem' not in case:
        case['problem'] = kernelbench.task_path(case).read_text()
    if 'test' not in case:
        case['test'] = kernelbench.test_source(case)
    (output/'problem.py').write_text(case['problem'])
    (output/'test.py').write_text(case['test'])
    base_source = output / 'baseline.py'
    base_source.write_text(source_text, encoding='utf-8')
    budget = Budget(**{k:protocol[k] for k in ['candidate_cap','call_cap','token_safety_cap']})
    manifest = {'started_utc':utcnow(), 'case':case, 'variant':variant, 'seed':seed,
                'provider':provider.name, 'model':provider.model, 'protocol':protocol,
                'protocol_hash':digest(protocol), 'case_hash':digest(case), 'baseline_hash':digest(source_text),
                'knowledge_hash':digest(read_json(ROOT/'knowledge/cards.json')), 'environment':environment(),
                'drop_role':drop_role, 'drop_category':drop_category,
                'scheduler_job_id':os.environ.get('SLURM_JOB_ID'), 'queue_wait_seconds':None,
                'code_hashes':code_hashes()}
    write_json(output/'manifest.json', manifest)
    if shared_guidance:
        write_json(output/'shared_api_guidance.json', shared_guidance)
    event(log, 'run_start', manifest=manifest)
    request = {'case':case,'interface':'native','source':str(base_source),'protocol':protocol,'library':True,'profile':True}
    if 'shared_ncu_metrics' in protocol:
        request['shared_ncu_metrics'] = protocol['shared_ncu_metrics']
    if 'shared_kernel_timings' in protocol:
        request['shared_kernel_timings'] = protocol['shared_kernel_timings']
    history = []
    last_proposal = None
    profile_count = 1
    resolved_model = None
    idea_mode = protocol.get('idea_protocol') == ideas.VERSION
    if protocol.get('idea_protocol') and not idea_mode:
        raise ValueError('unknown idea protocol')
    if idea_mode and variant not in ('single-sequential','multi-independent'):
        raise ValueError('unknown idea information-flow treatment')
    def call(stage, context):
        nonlocal resolved_model
        budget.reserve_call()
        system = GENERAL if idea_mode else ROLES[stage] if variant.startswith('multi') else GENERAL
        if stage == drop_role:
            # Same call slot reassigned to implementer/general reasoning.
            replacement = 'advise' if stage == 'implement' else 'implement'
            system = ROLES[replacement] if variant.startswith('multi') else GENERAL
        prompt = system + '\n' + (ideas.CONTRACTS[stage] if stage in ideas.CONTRACTS else STAGE_CONTRACTS[stage])
        if scoped(variant):
            context = scoped_view(stage, context, history)
        event(log, 'model_request', stage=stage, system=prompt, context=context, budget=budget.snapshot())
        reply = provider.complete(prompt, context, stage, seed + budget.calls)
        budget.charge_tokens(reply.input_tokens, reply.output_tokens)
        event(log, 'model_response', stage=stage, text=reply.text, model=reply.model, metadata=reply.metadata, budget=budget.snapshot())
        if resolved_model is not None and reply.model != resolved_model:
            raise RuntimeError('model_version_changed')
        resolved_model = reply.model
        try:
            answer = json.loads(reply.text)
            if idea_mode and not isinstance(answer,dict):
                raise TypeError('expected a JSON object')
        except (json.JSONDecodeError, TypeError) as exc:
            if idea_mode:
                event(log,'invalid_stage_response',stage=stage,error=str(exc),metadata=reply.metadata)
                return {'response_error':str(exc),'stage':stage}
            raise ProposalError(str(exc)) from exc
        if stage == 'implement' and not isinstance(answer, dict):
            raise ProposalError('implementation must return a JSON object')
        if stage != 'implement' and isinstance(answer, dict):
            answer.pop('source', None)
        return answer
    error = None
    final, selection = None, []
    try:
        base_result = run_worker(request, output, 'baseline')
        event(log, 'baseline', result=base_result)
        if base_result['status'] != 'ok':
            summary = {'status':'baseline_failed','manifest':manifest,'budget':budget.snapshot()}
            write_json(output/'summary.json', summary)
            return summary
        if 'shared_ncu_metrics' in protocol:
            ncu = base_result.get('profile', {}).get('ncu', {})
            metrics = protocol['shared_ncu_metrics']
            # Reject missing or changed shared evidence before reserving any API call.
            if (protocol.get('feedback_mode') != 'timing-and-ncu'
                    or not metrics or ncu.get('metrics') != metrics
                    or 'roofline' not in ncu
                    or ncu['roofline'] != describe_ncu(metrics)['roofline']):
                raise ValueError('shared_ncu_evidence_missing_or_mismatched')
            event(log, 'shared_evidence_verified', metric_hash=digest(metrics))
        incumbent = {'id':0, 'source':str(base_source), 'result':base_result}
        baseline = incumbent
        while not budget.stop_reason():
            budget.reserve_attempt()
            attempt = budget.attempts
            cards = select_cards(case['family'], incumbent['result'].get('profile'), drop_category) if 'knowledge' in variant else []
            context = {'case':case,'attempt':attempt,'incumbent':{'id':incumbent['id'],
                       'source':Path(incumbent['source']).read_text(encoding='utf-8'), 'result':compact_result(incumbent['result'])},
                       'history':history_context(history) if shared_guidance else history,
                       'knowledge_cards':cards, 'hardware':dict(manifest['environment'],specs=kernelbench.experiment()['gpu_specs']),
                       'api_documentation':['https://triton-lang.org/main/python-api/triton.language.html'], 'budget':budget.snapshot()}
            if incumbent['id'] != 0:
                context['starting_module'] = source_text
            candidate = None
            if shared_guidance:
                context['shared_api_guidance'] = shared_guidance
                context['stage_instructions'] = stage_instructions(protocol)
            elif protocol.get('analyst_roofline'):
                context['stage_instructions'] = {'analyze':ROOFLINE}
            if last_proposal is not None:
                context['previous_proposal'] = last_proposal
            if protocol.get('profile_scope_note'):
                context['profile_scope_note'] = protocol['profile_scope_note']
            if protocol.get('precision_policy'):
                context['precision_policy']="Every tl.dot must explicitly specify input_precision='ieee'. No allow_tf32 override or scaled dot. Preserve all other output accuracy requirements."
            if protocol.get('diagnostic_feedback')=='compiler-facts-v1':
                context['compiler_guidance'] = (
                    'Read the exact compiler caret/expression before diagnosing. A reviewer claim is not a compiler fact. '
                    'For a 2D tile acc, tl.sum(acc, axis=1) reduces each row; use tl.where(mask, acc, 0.0) before reducing. '
                    'Store the vector directly: tl.store(out + rows, row_sums, rows < M). '
                    'Do not replace vector reductions with acc[i,j] or rows[i] scalar indexing. '
                    'tl.sum has no mask argument; tl.zeros needs a tuple shape such as (BLOCK,). '
                    'tl.grouped_reduce and tl.shared_memory are not supported APIs. '
                    'Last-kernel counters cannot identify a whole-operation bottleneck; consult kernel timing coverage.')
            try:
                if idea_mode:
                    ideas.plan(call,context,independent=variant=='multi-independent',
                               direction_menu=protocol.get('direction_menu'))
                else:
                    for stage in ['analyze','advise']:
                        context[stage] = call(stage, context)
                candidate = call('implement', context)
                last_proposal = dict(candidate)
                write_json(output / f'proposal_{attempt:03d}.json', candidate)
                text = candidate.get('source')
                if not isinstance(text, str) or not text.strip():
                    raise ProposalError('source_edit_required: submit the complete native module')
                candidate_source = output / f'candidate_{attempt:03d}.py'
                candidate_source.write_text(text, encoding='utf-8')
                if not isinstance(candidate.get('rationale'), str) or not candidate['rationale'].strip():
                    raise ProposalError('provide a rationale for the change')
                candidate['source'] = str(candidate_source)
                candidate['id'], candidate['parent_id'] = attempt, incumbent['id']
                result = screen_candidate(text,source_text,incumbent_source=context['incumbent']['source'])
                if result is None:
                    try:
                        check_precision(text,protocol.get('precision_policy'))
                    except StaticRejection as exc:
                        result=dict(status='static_rejected',error=str(exc),kind='precision_policy')
                if result is None:
                    result = run_worker({'case':case,'interface':'native','source':candidate['source'],
                                         'incumbent_source':incumbent['source'],'protocol':protocol}, output, f'candidate_{attempt:03d}')
                accepted = result['status'] == 'ok' and result['confirmed']
                if accepted:
                    candidate['result'] = result
                    incumbent = candidate
                    if profile_count < protocol['profile_cap']:
                        prof = run_worker({'case':case,'interface':'native','source':candidate['source'],
                                          'protocol':protocol,'profile':True}, output, f'profile_{attempt:03d}')
                        profile_count += 1
                        result['profile'] = prof.get('profile', {'unavailable':prof['status']})
                record = {'attempt':attempt,'parent_id':candidate['parent_id'],'interface':'native',
                          'source_hash':digest(text),'rationale':candidate.get('rationale'), 'accepted':accepted,
                          'previous_failure_attempt':history[-1]['attempt'] if history and history[-1]['result']['status']!='ok' else None,
                          'result':compact_result(result),'cards':[c['id'] for c in cards], 'budget':budget.snapshot()}
            except ProposalError as exc:
                record = {'attempt':attempt,'accepted':False,
                          'result':{'status':'proposal_error','kind':'model_output','error':str(exc)}, 'budget':budget.snapshot()}
            history.append(record)
            event(log, 'candidate', **record)
            if budget.calls < budget.call_cap and budget.tokens < budget.token_safety_cap:
                context['measured_result'] = record
                context['proposed_candidate'] = last_proposal
                record['review'] = call('review', context)
            record['budget_after_review'] = budget.snapshot()
            write_json(output/'state.json', {'incumbent':incumbent,'history':history,'budget':budget.snapshot()})
        candidates = [dict(id=h['attempt'], source=str(output/f"candidate_{h['attempt']:03d}.py"))
                      for h in history if h['result']['status']=='ok']
        final, selection = select_final(output, case, protocol, 'native', baseline, candidates)
    except Exception as exc:
        error = exc
    reason = None
    usage = None
    try:
        reason = interruption(output)
        if hasattr(provider,'ledger'):
            usage = provider.ledger.summary()
    except (LedgerError, OSError, json.JSONDecodeError) as exc:
        if error is None or reason == 'transport':
            error = exc
        reason = None
    if error is not None:
        reason = reason or str(error) or type(error).__name__
        event(log, 'search_error', reason=reason, error=str(error), error_type=type(error).__name__)
    completed_search = reason is None and final is not None
    summary = {'status':'interrupted' if reason else 'complete' if final else 'final_failed', 'manifest':manifest,
               'stop_reason':reason or budget.stop_reason(), 'budget':budget.snapshot(), 'profile_invocations':profile_count,
               'final':final,'history':history,'wall_seconds':time.perf_counter()-started,'resolved_model':resolved_model,
               'scientific_evidence':provider.name == 'llm' and completed_search and resolved_model is not None,
               'estimated_inference_usd':getattr(provider,'completed_cost',0)-starting_completed_cost,
               'budget_committed_usd':getattr(provider,'spent',0)-starting_cost,'selection':selection}
    if usage is not None:
        # The ledger counts implementation requests; malformed planning output can
        # consume a search attempt without reaching that stage. Preserve both.
        summary['budget'].update({k:v for k,v in usage.items() if k != 'attempts'})
        summary['budget']['implementation_calls'] = usage['attempts']
        summary['estimated_inference_usd'] = usage['completed_usd']
        summary['budget_committed_usd'] = usage['committed_usd']
    if final:
        summary['speedup'] = final['result']['paired_speedup']
        # Initial incumbent retained => measured fluctuations don't imply a selected regression.
        if final['candidate_id'] == 0:
            summary['speedup'] = 1.
    write_json(output/'summary.json', summary)
    event(log, 'run_end', status=summary['status'], budget=budget.snapshot())
    return summary
