"""Fixed two orientations, each with two timing rounds, for both endpoints."""
from pathlib import Path

from .evaluate import run_worker
from ..records import digest, read_json, write_json


def summarize(results,threshold):
    ratios=[]
    for orientation,result in enumerate(results):
        if result.get('status')!='ok' or 'confirmation' not in result:
            return dict(status='incomplete',ratios=ratios,winner=None)
        for sample in (result,result['confirmation']):
            ratio=sample['candidate']['median_ms']/sample['incumbent']['median_ms']
            ratios.append(ratio if orientation==0 else 1/ratio)
    if len(results)!=2:
        return dict(status='incomplete',ratios=ratios,winner=None)
    winner='left' if max(ratios)<1/threshold else 'right' if min(ratios)>threshold else 'unresolved'
    return dict(status='ok',left_over_right_ratios=ratios,winner=winner,
                threshold=threshold,note='Four within-allocation timing rounds, not four independent searches.')


def measure(directory,case,protocol,left,right):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=False)
    left,right=Path(left).resolve(),Path(right).resolve()
    write_json(directory/'sources.json',dict(left=str(left),right=str(right),
               left_hash=digest(left.read_text()),right_hash=digest(right.read_text())))
    results=[]
    for index,(candidate,incumbent) in enumerate(((left,right),(right,left))):
        results.append(run_worker(dict(case=case,protocol=protocol,interface='native',final=True,
            compare_compile=False,source=str(candidate),incumbent_source=str(incumbent),
            force_confirmation=True),directory,f'orientation_{index}'))
    summary=summarize(results,protocol['improvement_threshold'])
    write_json(directory/'summary.json',summary)
    return summary
