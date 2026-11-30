"""A static outline of a submitted module: its Triton kernels and how the wrapper launches them.

The scoped analyst receives this outline instead of the source. It is read from the syntax tree only;
nothing is imported or executed, and values that depend on runtime shapes stay as expressions.
"""
import ast

LIMIT = 240
OPERATIONS = {'dot','sum','max','min','atomic_add','atomic_max','atomic_min','cumsum','reduce','exp','sqrt','rsqrt'}


def text(node):
    value = ast.unparse(node)
    return value if len(value) <= LIMIT else value[:LIMIT] + '...'


def dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f'{dotted(node.value)}.{node.attr}'
    if isinstance(node, ast.Call):
        return dotted(node.func)
    return ''


def is_jit(decorator):
    return dotted(decorator).split('.')[-1] in ('jit', 'autotune', 'heuristics')


def assignments(function):
    """Each simple name bound in a function, with every expression or shape element bound to it."""
    found = {}
    for node in ast.walk(function):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    found.setdefault(target.id, []).append(text(node.value))
                elif isinstance(target, ast.Tuple) and not isinstance(node.value, ast.Tuple):
                    for i, item in enumerate(target.elts):
                        if isinstance(item, ast.Name):
                            found.setdefault(item.id, []).append(f'{text(node.value)}[{i}]')
                elif isinstance(target, ast.Tuple):
                    for item, value in zip(target.elts, node.value.elts):
                        if isinstance(item, ast.Name):
                            found.setdefault(item.id, []).append(text(value))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            found.setdefault(node.target.id, []).append(text(node.value))
    return found


def resolve(node, bound):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and len(bound.get(node.id, ())) == 1:
        value = bound[node.id][0]
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
    return text(node)


def kernel_outline(function):
    outline = {'name': function.name,
               'constexpr': [a.arg for a in function.args.args if a.annotation is not None and
                             dotted(a.annotation).endswith('constexpr')],
               'program_axes': sorted({c.args[0].value for c in ast.walk(function) if isinstance(c, ast.Call)
                                       and dotted(c.func).endswith('program_id') and c.args
                                       and isinstance(c.args[0], ast.Constant)}),
               'loops': [text(n.iter) for n in ast.walk(function) if isinstance(n, ast.For)],
               'operations': sorted({dotted(c.func).split('.')[-1] for c in ast.walk(function) if isinstance(c, ast.Call)
                                     and dotted(c.func).split('.')[-1] in OPERATIONS})}
    for decorator in function.decorator_list:
        if dotted(decorator).endswith('autotune') and isinstance(decorator, ast.Call):
            configs = next((k.value for k in decorator.keywords if k.arg == 'configs'), None)
            if isinstance(configs, (ast.List, ast.Tuple)):
                outline['autotune_configs'] = [text(c) for c in configs.elts][:8]
            elif configs is not None:
                outline['autotune_configs'] = text(configs)
    return outline


def grid_outline(node, function, bound):
    if isinstance(node, ast.Name):
        local = next((f for f in ast.walk(function) if isinstance(f, ast.FunctionDef) and f.name == node.id), None)
        returns = [r.value for r in ast.walk(local) if isinstance(r, ast.Return) and r.value is not None] if local else []
        if len(returns) == 1:
            return text(returns[0])
        if len(bound.get(node.id, ())) == 1:
            return bound[node.id][0]
    if isinstance(node, ast.Lambda):
        return text(node.body)
    return text(node)


def code_structure(source):
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {'unavailable': f'syntax error: {exc.msg}'}
    functions = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    kernels = {f.name: f for f in functions if any(is_jit(d) for d in f.decorator_list)}
    launches = []
    for function in functions:
        if function.name in kernels:
            continue
        bound = assignments(function)
        for call in ast.walk(function):
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Subscript)
                    and dotted(call.func.value) in kernels):
                continue
            grid = grid_outline(call.func.slice, function, bound)
            names = sorted({n.id for n in ast.walk(ast.parse(grid, mode='eval')) if isinstance(n, ast.Name)}
                           if isinstance(grid, str) and _parses(grid) else ())
            launches.append({'in': function.name, 'kernel': dotted(call.func.value), 'grid': grid,
                             'grid_names': {n: bound[n] if len(bound[n]) > 1 else bound[n][0] for n in names if n in bound},
                             'keywords': {k.arg: resolve(k.value, bound) for k in call.keywords if k.arg}})
    return {'kernels': [kernel_outline(kernels[name]) for name in kernels][:8], 'launches': launches[:8],
            'note': 'Static outline of the current module; runtime shapes come from the case.'}


def _parses(expression):
    try:
        ast.parse(expression, mode='eval')
    except SyntaxError:
        return False
    return True
