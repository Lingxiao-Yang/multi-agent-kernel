from pathlib import Path
from kernel_study.judge.policy import check_source

check_source(Path(__file__).with_name('kernel.py').read_text())

import torch
from kernel import kernel_function
from kernel_study.tasks import kernelbench
from kernel_study.judge.correctness import check_forward

def test_kernel():
    plan = kernelbench.experiment()
    case = {'level': 2, 'public_id': 56, 'family': 'gemm_sigmoid_sum', 'output_shape': [128, 1], 'dtype': 'float32', 'atol': 0.0001, 'rtol': 0.0001, 'parameter_names': ['linear.weight', 'linear.bias'], 'extra_stress_edges': ['alternating_sign'], 'algorithm_directions': ['GEMM with fused nonlinear epilogue then row reduction', 'tile-local output partial sums followed by a separate merge, avoiding a full intermediate matrix']}
    with torch.no_grad():
        model, inputs, buffers = kernelbench.task_inputs(case, plan['validation_seeds'][0])
        check_forward(kernel_function, buffers, model(*inputs), case)
    return True

if __name__ == '__main__':
    test_kernel()
    print('PASS')
