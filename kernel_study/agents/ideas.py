"""Matched independent versus sequential ideas; identical calls and prompts."""
import copy

VERSION = 'independent-ideas-v1'
STAGES = ('idea_a','idea_b','critic','implement','review')
CAPS = dict(idea_a=768,idea_b=768,critic=768,implement=4096,review=512)
CONTRACTS = {
    'idea_a': 'Return JSON with idea, mechanism, risks, and falsification fields. Propose one implementable algorithm or memory-scheduling change; explain why if only tuning is plausible. No code. At most 180 words.',
    'idea_b': 'Return JSON with idea, mechanism, risks, and falsification fields. Propose one implementable algorithm or memory-scheduling change; explain why if only tuning is plausible. If another proposal is visible, seek a distinct alternative. No code. At most 180 words.',
    'critic': 'Critique BOTH proposals against measured evidence, mathematical accuracy and implementability. Return JSON with selected_idea (0 or 1), criticism, and implementation_plan. Select the more promising valid plan; challenge unsupported claims. No code. At most 180 words.',
}
RULES = (
    'Numerical work, including partial-result reductions and casts, belongs in Triton kernels. '
    'The host wrapper may inspect metadata, allocate outputs/scratch, launch kernels and return outputs. '
    'Do not use host numerical operations to finish a kernel. Preserve the required accuracy; '
    'reduced precision is not justified by performance alone. Use APIs supported by this runtime; '
    'do not invent shared-memory allocation, prefetch or synchronization functions. '
    'A response_error indicates unusable upstream output, not a validated idea. '
    'Inspect measured failures before repeating an approach; no unmeasured speedup claims.'
)


def plan(call, context, independent, direction_menu=None):
    """Two API calls; only sequential control can see its first proposal in call 2."""
    shared = copy.deepcopy(context)
    shared['shared_implementation_rules'] = RULES
    if direction_menu is not None:
        if (not isinstance(direction_menu,list) or len(direction_menu)!=2 or
                any(not isinstance(d,str) or not d.strip() for d in direction_menu) or
                direction_menu[0]==direction_menu[1]):
            raise ValueError('two distinct nonempty algorithm directions required')
        shared['direction_menu'] = copy.deepcopy(direction_menu)
        shared['direction_rule'] = ('Develop the assigned direction, or explain its specific correctness/feasibility obstacle. '
                                    'Use the measured failure history to repair previous attempts. Do not claim an unmeasured win.')
    first_context = copy.deepcopy(shared)
    second_context = copy.deepcopy(shared)
    if direction_menu is not None:
        offset = (context['attempt']-1) % 2
        first_context['assigned_direction'] = direction_menu[offset]
        second_context['assigned_direction'] = direction_menu[1-offset]
    first = call('idea_a',first_context)
    if not independent:
        second_context['previous_idea'] = first
    second = call('idea_b',second_context)
    review_context = dict(shared,ideas=[first,second])
    criticism = call('critic',review_context)
    selected = criticism.get('selected_idea')
    fallback = type(selected) is not int or selected not in (0,1)
    if fallback:
        selected = 0 if 'response_error' not in first else 1
    context.update(shared_implementation_rules=RULES,ideas=[first,second],criticism=criticism,
                   selected_idea=selected,selection_fallback=fallback,
                   advise={'selected_proposal':[first,second][selected],
                           'implementation_plan':criticism.get('implementation_plan',
                               'Critic output invalid; validate the selected proposal against evidence before implementing.')})
    if direction_menu is not None:
        context.update(direction_menu=shared['direction_menu'],direction_rule=shared['direction_rule'])
