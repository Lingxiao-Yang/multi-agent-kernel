"""Opt-in diagnostic CUDA-event timings of warmed JIT launches, never selection data."""
from contextlib import ExitStack
from functools import wraps
from statistics import median
from unittest.mock import patch


def measure(module, buffers, repeats=3):
    import torch
    from triton.runtime.jit import JITFunction
    for _ in range(3):
        module.kernel_function(*buffers)
    torch.cuda.synchronize()
    launches=[]
    def capture(name,run):
        @wraps(run)
        def tracked(*args,**kwargs):
            start=torch.cuda.Event(enable_timing=True)
            end=torch.cuda.Event(enable_timing=True)
            start.record()
            result=run(*args,**kwargs)
            end.record()
            launches.append((name,start,end))
            return result
        return tracked
    samples=[]
    with ExitStack() as patches:
        for name,jit in vars(module).items():
            if isinstance(jit,JITFunction):
                patches.enter_context(patch.object(jit,'run',capture(name,jit.run)))
        for _ in range(repeats):
            launches.clear()
            module.kernel_function(*buffers)
            torch.cuda.synchronize()
            samples.append([(name,start.elapsed_time(end)) for name,start,end in launches])
    if not samples[0] or any([n for n,_ in s]!=[n for n,_ in samples[0]] for s in samples):
        raise ValueError('missing or unstable JIT launch sequence')
    rows=[dict(launch_index=i,kernel=name,median_ms=median(s[i][1] for s in samples),
               samples_ms=[s[i][1] for s in samples]) for i,(name,_) in enumerate(samples[0])]
    total=sum(r['median_ms'] for r in rows)
    for row in rows:
        row['fraction_of_instrumented_launch_time']=row['median_ms']/total if total else 0
    return dict(kernels=rows,sum_median_ms=total,repeats=repeats,
                caveat='Instrumented warmed JIT launches; CUDA-event intervals can include dispatch gaps. Excludes host allocation/library work. Diagnostic only; use uninstrumented end-to-end paired timings for selection.')
