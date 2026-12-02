"""Capture one warmed native invocation, excluding input creation and JIT work."""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from ..records import ROOT, digest, event, read_json, write_json
from ..tasks import kernelbench, starts
from .policy import check_source

VERSION = 'cuda-profiler-api-v1'


def command(ncu, request, csv, metrics):
    return [ncu,'--csv','--page=raw','--kernel-name-base=demangled',
            '--target-processes=application-only','--replay-mode=kernel',
            '--profile-from-start=off','--launch-skip=0','--metrics='+metrics,
            '--log-file='+str(csv),sys.executable,'-m',
            'kernel_study.judge.scoped_ncu',str(request)]


def collect(source, case, directory, timeout=300):
    from kernel_perf_agent.kernel_opt.profiler.ncu_profiler import METRICS,load_ncu_metrics,metrics_to_prompt
    source=Path(source).resolve()
    directory=Path(directory).resolve()
    directory.mkdir(parents=True,exist_ok=True)
    check_source(source.read_text())
    ncu=shutil.which('ncu')
    if ncu is None:
        raise RuntimeError('ncu executable unavailable')
    request=directory/'capture-request.json'
    write_json(request,dict(source=str(source),case=case,source_hash=digest(source.read_text()),
                           seed=101,capture=VERSION))
    csv=directory/'capture.csv'
    argv=command(ncu,request,csv,METRICS)
    write_json(directory/'command.json',dict(argv=argv,timeout_seconds=timeout,capture=VERSION))
    env={k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ('API_KEY','SECRET','TOKEN','PASSWORD'))}
    started=time.monotonic()
    with (directory/'stdout.log').open('w') as out,(directory/'stderr.log').open('w') as err:
        with subprocess.Popen(argv,cwd=ROOT,env=env,stdout=out,stderr=err,start_new_session=True) as proc:
            try:
                returncode=proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                # Kill the whole profiler process tree, not only the ncu launcher.
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
                write_json(directory/'process.json',dict(status='timeout',seconds=time.monotonic()-started))
                raise RuntimeError(f'scoped NCU timed out after {timeout}s; see {directory}') from None
    write_json(directory/'process.json',dict(status='finished',returncode=returncode,seconds=time.monotonic()-started))
    if returncode!=0:
        raise RuntimeError(f'scoped NCU exited {returncode}; see {directory}/stderr.log')
    events=[json.loads(s) for s in (directory/'capture-events.jsonl').read_text().splitlines()]
    if [e['event'] for e in events]!=['inputs_ready','warmup_complete','capture_started','capture_complete']:
        raise ValueError('NCU capture window did not complete')
    metrics=json.loads(metrics_to_prompt(load_ncu_metrics(csv,select='last')))
    if len(metrics)!=1 or not next(iter(metrics.values())):
        raise ValueError('missing final-kernel NCU metrics')
    write_json(directory/'evidence.json',dict(metrics=metrics,kernel_selection='last',capture=VERSION,
                                            source_hash=digest(source.read_text())))
    return metrics


def capture(request_path):
    import torch
    req=read_json(request_path)
    if req['capture']!=VERSION:
        raise ValueError('unknown capture mode')
    source=Path(req['source'])
    if digest(source.read_text())!=req['source_hash']:
        raise ValueError('capture source changed')
    check_source(source.read_text())
    journal=Path(request_path).with_name('capture-events.jsonl')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with torch.no_grad():
        model,inputs,buffers=kernelbench.task_inputs(req['case'],req['seed'])
        fn=starts.load_native(source)
        event(journal,'inputs_ready',buffer_shapes=[list(x.shape) for x in buffers])
        for _ in range(3):
            value=fn(*buffers)
            del value
        torch.cuda.synchronize()
        event(journal,'warmup_complete')
        runtime=torch.cuda.cudart()
        torch.cuda.check_error(runtime.cudaProfilerStart())
        try:
            event(journal,'capture_started')
            value=fn(*buffers)
            torch.cuda.synchronize()
        finally:
            torch.cuda.check_error(runtime.cudaProfilerStop())
        event(journal,'capture_complete',output_shape=list(value.shape))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request',type=Path)
    capture(parser.parse_args().request)
