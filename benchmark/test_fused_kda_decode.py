# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Kimi K3 decode BF16 benchmark against the native vLLM CUDA interface."""

from pathlib import Path

import pytest
import torch

import flaggems_vllm
from flaggems_vllm import fused_kda_decode

from . import base

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "nvidia", reason="NVIDIA CUDA implementation"
)


class KdaDecodeBenchmark(base.Benchmark):
    DEFAULT_SHAPE_FILES = str(Path(__file__).with_name("core_shapes.yaml"))

    def get_input_iter(self, dtype):
        for batch, heads, norm in self.shapes:
            torch.manual_seed(42)
            dim = heads * 128

            def rand(shape, dt=dtype):
                return (torch.randn(shape, device=self.device) * 0.1).to(dt)

            yield (
                rand((batch, 3 * dim)),
                rand((3, 4, dim), torch.float32),
                None,
                rand((batch + 1, 3 * dim, 3)),
                rand((1, batch, heads, 128)),
                rand((1, batch, heads)),
                rand((heads,), torch.float32),
                rand((dim,), torch.float32),
                torch.arange(1, batch + 1, device=self.device, dtype=torch.int32),
                rand((batch + 1, heads, 128, 128), torch.float32),
                {
                    "out": torch.empty(
                        (1, batch, heads, 128), device=self.device, dtype=dtype
                    ),
                    "lower_bound": -5.0,
                    "output_gate": rand((batch, heads, 128)) if norm else None,
                    "norm_weight": (
                        torch.ones(128, device=self.device) if norm else None
                    ),
                },
            )


@pytest.mark.fused_kda_decode
def test_fused_kda_decode():
    from vllm._custom_ops import fused_kda_decode as baseline

    KdaDecodeBenchmark(
        op_name="fused_kda_decode",
        torch_op=baseline,
        gems_op=fused_kda_decode,
        dtypes=[torch.bfloat16],
    ).run()
