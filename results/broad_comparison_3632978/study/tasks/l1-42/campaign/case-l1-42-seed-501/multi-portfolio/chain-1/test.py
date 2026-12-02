from pathlib import Path
from kernel_study.judge.policy import check_source

check_source(Path(__file__).with_name('kernel.py').read_text())

import torch
from kernel import kernel_function
from kernel_study.tasks import kernelbench
from kernel_study.judge.correctness import check_forward

def test_kernel():
    plan = kernelbench.experiment()
    case = {'level': 1, 'public_id': 42, 'family': 'overlap_pool', 'output_shape': [32, 64, 511, 511], 'dtype': 'float32', 'atol': 0, 'rtol': 0, 'extra_stress_edges': ['alternating_sign'], 'algorithm_directions': ['direct two-dimensional sliding-window reduction', 'separable horizontal and vertical max reductions'], 'id': 'l1-42', 'problem': 'import torch\nimport torch.nn as nn\n\nclass Model(nn.Module):\n    """\n    Simple model that performs Max Pooling 2D.\n    """\n    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):\n        """\n        Initializes the Max Pooling 2D layer.\n\n        Args:\n            kernel_size (int): Size of the pooling window.\n            stride (int): Stride of the pooling window.\n            padding (int): Padding to be applied before pooling.\n            dilation (int): Spacing between kernel elements.\n        """\n        super(Model, self).__init__()\n        self.maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation)\n\n    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        """\n        Applies Max Pooling 2D to the input tensor.\n\n        Args:\n            x (torch.Tensor): Input tensor of shape (batch_size, channels, height, width).\n\n        Returns:\n            torch.Tensor: Output tensor after Max Pooling 2D, shape (batch_size, channels, pooled_height, pooled_width).\n        """\n        return self.maxpool(x)\n\nbatch_size = 32\nchannels = 64\nheight = 512\nwidth = 512\nkernel_size = 4\nstride = 1\npadding = 1\ndilation = 1\n\ndef get_inputs():\n    x = torch.rand(batch_size, channels, height, width)\n    return [x]\n\ndef get_init_inputs():\n    return [kernel_size, stride, padding, dilation]\n\n\ndef get_benchmark_config():\n    return {\'warmup\': 2610}\n'}
    with torch.no_grad():
        model, inputs, buffers = kernelbench.task_inputs(case, plan['validation_seeds'][0])
        check_forward(kernel_function, buffers, model(*inputs), case)
    return True

if __name__ == '__main__':
    test_kernel()
    print('PASS')
