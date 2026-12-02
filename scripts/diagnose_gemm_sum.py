"""Zero-inference full-shape numerical diagnosis; does not qualify or select a task."""
import argparse
import os
import subprocess
from pathlib import Path

from kernel_study.campaign.preflight import check_device
from kernel_study.judge.correctness import fp64_chunks, stress_input
from kernel_study.judge.policy import check_source
from kernel_study.records import ROOT, code_hashes, digest, event, read_json, write_json
from kernel_study.tasks import kernelbench, starts


def compare(actual,eager,reference,case,edge):
    import torch
    a,b,r=actual.double(),eager.double(),reference
    eager_error=(b-r).abs()
    native_error=(a-r).abs()
    # Match the existing random-sample checker (FP32 isclose) exactly.
    eager_bad=~torch.isclose(actual.float(),eager.float(),atol=case['atol'],rtol=case['rtol'],equal_nan=False)
    fp64_allowed=eager_error+case['atol']+case['rtol']*r.abs()
    fp64_bad=~(torch.isfinite(a)&torch.isfinite(b)&torch.isfinite(r)&(native_error<=fp64_allowed))
    failed=eager_bad if edge=='random' else fp64_bad
    indices=failed.flatten().nonzero().flatten()
    details=[]
    for i in indices[:32].tolist():
        av,bv,rv=(float(t.flatten()[i]) for t in (a,b,r))
        details.append(dict(index=i,native=av,eager=bv,fp64=rv,
                            native_fp64_error=float(native_error.flatten()[i]),
                            eager_fp64_error=float(eager_error.flatten()[i]),
                            eager_tolerance=case['atol']+case['rtol']*abs(bv),
                            fp64_tolerance=float(fp64_allowed.flatten()[i])))
    return dict(elements=actual.numel(),registered_gate='eager' if edge=='random' else 'fp64',
                gate_bad_count=int(failed.sum()),eager_bad_count=int(eager_bad.sum()),fp64_bad_count=int(fp64_bad.sum()),
                max_native_eager_error=float((a-b).abs().max()),max_native_fp64_error=float(native_error.max()),
                max_eager_fp64_error=float(eager_error.max()),
                native_closer_at_failed_elements=int((failed&(native_error<eager_error)).sum()),
                failing_elements=details,failing_elements_truncated=len(indices)>32)


def run(output):
    import torch
    if os.getenv('OPENAI_API_KEY'):
        raise ValueError('diagnosis must not receive API credentials')
    output.mkdir(parents=True,exist_ok=False)
    plan=kernelbench.experiment()
    case=read_json(ROOT/'configs/broader_task_screen.json')['cases']['l2-14']
    device=check_device(plan)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    source=starts.start(case)
    needle='tl.sum(v / 2, 0) * 1.5'
    assert source.count(needle)==1
    variants={'original':source,'fp64_output_reduction':source.replace(needle,'tl.sum(v.to(tl.float64) / 2, 0) * 1.5')}
    functions={}
    for name,text in variants.items():
        check_source(text)
        path=output/(name+'.py')
        path.write_text(text)
        functions[name]=starts.load_native(path)
    registration=dict(case=case,plan=plan,device=device,new_api_calls=0,code_hashes=code_hashes(),
        revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        sources={k:digest(v) for k,v in variants.items()},upstream_source=digest(kernelbench.task_path(case).read_text()),
        note='Only final reduction arithmetic changes in the diagnostic variant. GEMM stays IEEE FP32. No tolerance changes or automatic qualification.')
    write_json(output/'registration.json',registration)
    journal=output/'steps.jsonl'
    event(journal,'diagnosis_started',new_api_calls=0)
    seeds=plan['final_validation_seeds']
    samples=[(s,'random') for s in seeds]+[(seeds[0],e) for e in ['zeros','constant','large','negative',*case['extra_stress_edges']]]
    rows=[]
    with torch.no_grad():
        for seed,edge in samples:
            model,inputs,buffers=kernelbench.task_inputs(case,seed)
            if edge!='random': stress_input(inputs[0],edge)
            eager=model(*inputs)
            reference=torch.cat([value for _,value in fp64_chunks(model,inputs)],dim=0)
            snapshots=[x.clone() for x in buffers]
            for name,fn in functions.items():
                try:
                    actual=fn(*buffers)
                    torch.cuda.synchronize()
                    assert actual.shape==eager.shape and actual.dtype==eager.dtype and actual.device==eager.device
                    assert all(torch.equal(x,b) for x,b in zip(buffers,snapshots)), 'input mutation'
                    row=dict(variant=name,seed=seed,edge=edge,status='measured',**compare(actual,eager,reference,case,edge))
                    del actual
                except Exception as exc:
                    row=dict(variant=name,seed=seed,edge=edge,status='error',error=str(exc))
                rows.append(row)
                write_json(output/'partial.json',dict(rows=rows,new_api_calls=0))
                event(journal,'sample_finished',variant=name,seed=seed,edge=edge,status=row['status'],bad=row.get('gate_bad_count'))
            del model,inputs,buffers,eager,reference,snapshots
    summary={name:all(r['status']=='measured' and r['gate_bad_count']==0 for r in rows if r['variant']==name) for name in variants}
    write_json(output/'diagnosis.json',dict(rows=rows,all_registered_numeric_checks_passed=summary,new_api_calls=0,
               note='Diagnostic only. Even a passing variant requires fresh full preflight/noise qualification before use in an agent comparison.'))
    event(journal,'diagnosis_finished',numeric_pass=summary,new_api_calls=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    run(parser.parse_args().output.resolve())
