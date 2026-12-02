from pathlib import Path
from kernel_study.judge.policy import check_source

check_source(Path(__file__).with_name('kernel.py').read_text())

import torch
from kernel import kernel_function
from kernel_study.tasks import kernelbench
from kernel_study.judge.correctness import check_forward

def test_kernel():
    plan = kernelbench.experiment()
    case = {'level': 1, 'public_id': 89, 'family': 'prefix_sum', 'output_shape': [32768, 32768], 'dtype': 'float32', 'atol': 0.0001, 'rtol': 0.0001, 'extra_stress_edges': ['alternating_sign'], 'algorithm_directions': ['one program per row with a parallel scan', 'hierarchical block scans with a separate carry propagation pass'], 'id': 'l1-89', 'problem': 'import torch\nimport torch.nn as nn\n\nclass Model(nn.Module):\n    """\n    A simple model that performs a cumulative sum (prefix sum) operation along a specified dimension.\n\n    Parameters:\n        dim (int): The dimension along which to perform the scan operation.\n    """\n\n    def __init__(self, dim):\n        """\n        Initialize the Scan model.\n\n        Args:\n            dim (int): The dimension along which to perform the cumulative sum.\n        """\n        super(Model, self).__init__()\n        self.dim = dim\n\n    def forward(self, x):\n        """\n        Forward pass for the Scan model, computing the cumulative sum along the specified dimension.\n\n        Args:\n            x (torch.Tensor): Input tensor of shape (batch_size, *input_shape), where `*input_shape` \n                              can vary depending on the use case.\n\n        Returns:\n            torch.Tensor: Tensor of the same shape as `x` after applying cumulative sum along `dim`.\n        """\n        return torch.cumsum(x, dim=self.dim)\n\n# Define input dimensions and parameters\nbatch_size = 32768\ninput_shape = (32768,)\ndim = 1\n\ndef get_inputs():\n    """\n    Generates random inputs for testing the Scan model.\n\n    Returns:\n        list: A list containing a single randomly generated tensor with shape \n              (batch_size, *input_shape).\n    """\n    return [torch.rand(batch_size, *input_shape)]\n\ndef get_init_inputs():\n    """\n    Returns the initialization parameters for the Scan model.\n\n    Returns:\n        list: A list containing the `dim` parameter for model initialization.\n    """\n    return [dim]\n\n\ndef get_benchmark_config():\n    return {\'warmup\': 2610}\n'}
    with torch.no_grad():
        model, inputs, buffers = kernelbench.task_inputs(case, plan['validation_seeds'][0])
        check_forward(kernel_function, buffers, model(*inputs), case)
    return True

if __name__ == '__main__':
    test_kernel()
    print('PASS')
