from pathlib import Path
from kernel_study.judge.policy import check_source

check_source(Path(__file__).with_name('kernel.py').read_text())

import torch
from kernel import kernel_function
from kernel_study.tasks import kernelbench
from kernel_study.judge.correctness import check_forward

def test_kernel():
    plan = kernelbench.experiment()
    case = {'level': 1, 'public_id': 42, 'family': 'overlap_pool', 'output_shape': [32, 64, 511, 511], 'dtype': 'float32', 'atol': 0, 'rtol': 0, 'extra_stress_edges': ['alternating_sign'], 'algorithm_directions': ['direct two-dimensional sliding-window reduction', 'separable horizontal and vertical max reductions']}
    with torch.no_grad():
        model, inputs, buffers = kernelbench.task_inputs(case, plan['validation_seeds'][0])
        check_forward(kernel_function, buffers, model(*inputs), case)
    return True

if __name__ == '__main__':
    test_kernel()
    print('PASS')
