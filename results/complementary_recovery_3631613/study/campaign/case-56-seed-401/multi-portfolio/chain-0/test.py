from pathlib import Path
from kernel_study.judge.policy import check_source

check_source(Path(__file__).with_name('kernel.py').read_text())

import torch
from kernel import kernel_function
from kernel_study.tasks import kernelbench
from kernel_study.judge.correctness import check_forward

def test_kernel():
    plan = kernelbench.experiment()
    case = {'level': 2, 'public_id': 56, 'family': 'gemm_sigmoid_sum', 'output_shape': [128, 1], 'dtype': 'float32', 'atol': 0.0001, 'rtol': 0.0001, 'parameter_names': ['linear.weight', 'linear.bias'], 'extra_stress_edges': ['alternating_sign'], 'algorithm_directions': ['GEMM with fused nonlinear epilogue then row reduction', 'tile-local output partial sums followed by a separate merge, avoiding a full intermediate matrix'], 'id': 'level2_56', 'problem': 'import torch\nimport torch.nn as nn\n\nclass Model(nn.Module):\n    """\n    Simple model that performs a matrix multiplication, applies sigmoid, and sums the result.\n    """\n    def __init__(self, input_size, hidden_size):\n        super(Model, self).__init__()\n        self.linear = nn.Linear(input_size, hidden_size)\n\n    def forward(self, x):\n        """\n        Args:\n            x: Input tensor of shape (batch_size, input_size).\n\n        Returns:\n            Output tensor of shape (batch_size, 1).\n        """\n        x = self.linear(x)\n        x = torch.sigmoid(x)\n        x = torch.sum(x, dim=1, keepdim=True)\n        return x\n\nbatch_size = 128\ninput_size = 32768\nhidden_size = 32768\n\ndef get_inputs():\n    return [torch.rand(batch_size, input_size)]\n\ndef get_init_inputs():\n    return [input_size, hidden_size]\n\n\ndef get_benchmark_config():\n    return {\'warmup\': 2610}\n'}
    with torch.no_grad():
        model, inputs, buffers = kernelbench.task_inputs(case, plan['validation_seeds'][0])
        check_forward(kernel_function, buffers, model(*inputs), case)
    return True

if __name__ == '__main__':
    test_kernel()
    print('PASS')
