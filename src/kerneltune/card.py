"""The GPU side: one layer with random weights, run through Humming's own public calls."""
import json
from concurrent.futures import ThreadPoolExecutor

import torch
from humming.config import ComputeConfig, TuningConfig
from humming.kernel.humming import HummingKernel
from humming.layer import HummingLayer
from humming.tune import get_heuristics_config
from humming.utils.smem import fits_device_smem


class Card:
    def __init__(self, n, k, weight, group, inputs, input_group, compilers=8):
        torch.manual_seed(0)
        self.name, self.compilers = torch.cuda.get_device_name(), compilers
        given = {"dtype": inputs}
        if inputs.startswith("int"):
            given.update({"group_size": input_group, "quant_mode": "dynamic_group"} if input_group else {"quant_mode": "dynamic_token"})
        self.layer = HummingLayer(n, k, {"dtype": weight, **({"group_size": group} if group else {})}, given, torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        with torch.no_grad():
            self.layer.load_from_unquantized(torch.randn(n, k, dtype=self.layer.torch_dtype))
        self.layer.cuda()
        self.layer.transform()
        self.config, self.k = self.layer.humming_config, k
        self.cold = torch.zeros(64 << 20, dtype=torch.float32, device="cuda")  # larger than any last-level cache: in a model, weights come from memory

    def default(self):
        return get_heuristics_config(self.config)

    def rows(self, rows):
        self.x = torch.randn(rows, self.k, dtype=self.layer.torch_dtype, device="cuda")
        self.right = self.run(None).float()

    @torch.inference_mode()
    def run(self, layout):
        return self.layer(self.x, tuning_config=layout)

    def usable(self, layouts):
        def ready(layout):
            try:
                if self.config.shape_n % layout["block_shape"][1] or not fits_device_smem(self.config, ComputeConfig(), TuningConfig(**layout)):
                    return False
                HummingKernel.prepare_kernels(self.config.to_str(), None, json.dumps(layout), 0)
                return True
            except Exception:  # Humming refuses combinations its kernels do not have; that is an answer
                return False
        with ThreadPoolExecutor(self.compilers) as pool:
            layouts = [c for c, ok in zip(layouts, pool.map(ready, layouts)) if ok]
        return [c for c in layouts if (self.run(c).float() - self.right).norm() <= 5e-3 * self.right.norm()]  # a fast wrong answer is no answer

    def measure(self, layouts, times):
        marks = [[] for _ in layouts]
        for turn in range(times + 1):
            for one, layout in zip(marks, layouts):
                self.cold.add_(1)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                self.run(layout)
                end.record()
                if turn:  # the first turn loads the kernel
                    one.append((start, end))
            torch.cuda.synchronize()
        return [[a.elapsed_time(b) * 1000 for a, b in one] for one in marks]
