"""Opt-in, prospectively registered arithmetic constraint for matched studies."""
import ast

from .policy import StaticRejection, dotted

VERSION = 'explicit-ieee-dot-v1'


def check_precision(source, policy):
    if policy is None:
        return
    if policy != VERSION:
        raise ValueError('unknown precision policy')
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        name=dotted(node.func)
        if name in ('tl.dot','triton.language.dot'):
            options={k.arg:k.value for k in node.keywords}
            mode=options.get('input_precision')
            if (len(node.args)>3 or 'allow_tf32' in options or None in options or
                    not isinstance(mode,ast.Constant) or mode.value!='ieee'):
                raise StaticRejection(f'line {node.lineno}: registered precision policy requires '
                                      "tl.dot(..., input_precision='ieee') without allow_tf32")
        if name in ('tl.dot_scaled','triton.language.dot_scaled'):
            raise StaticRejection(f'line {node.lineno}: scaled dot is outside the registered IEEE search space')


def compiler_facts(error_type, error):
    return dict(origin='harness_exception',error_type=error_type,diagnostic=error,
                interpretation='The caret/source excerpt and exception are observations. Review text is a model hypothesis; do not treat it as a verified API restriction.')
