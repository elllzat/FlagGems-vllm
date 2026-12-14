# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Numerical checks of KDA decode output and both in-place state updates."""

import pytest
import torch
import torch.nn.functional as F

import flaggems_vllm
from flaggems_vllm import fused_kda_decode

from .conftest import QUICK_MODE

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "nvidia", reason="NVIDIA CUDA implementation"
)


def make_inputs(batch=2, heads=12, sd=False, norm=True, bias=True, padded=False):
    torch.manual_seed(42)
    device = flaggems_vllm.device
    dim = heads * 128

    def rand(shape, dtype=torch.bfloat16):
        return (torch.randn(shape, device=device) * 0.1).to(dtype)

    slots = batch + 2
    cache = (
        rand((slots, 3, 3 * dim)).transpose(1, 2) if sd else rand((slots, 3 * dim, 3))
    )
    state = rand((slots, heads, 128, 128), torch.float32)
    if padded:
        padded_cache = torch.empty_strided(
            cache.shape,
            (cache.stride(0) + 128, *cache.stride()[1:]),
            dtype=cache.dtype,
            device=device,
        )
        padded_cache.copy_(cache)
        cache = padded_cache
        padded_state = torch.empty_strided(
            state.shape,
            (state.stride(0) + 128, *state.stride()[1:]),
            dtype=state.dtype,
            device=device,
        )
        padded_state.copy_(state)
        state = padded_state
    return dict(
        x=rand((batch, 3 * dim)),
        weight=rand((3, 4, dim), torch.float32),
        bias=rand((3 * dim,), torch.float32) if bias else None,
        conv_state=cache,
        raw_g=rand((1, batch, heads, 128)),
        raw_beta=rand((1, batch, heads)),
        A_log=rand((heads,), torch.float32),
        dt_bias=rand((dim,), torch.float32),
        state_indices=torch.arange(1, batch + 1, device=device, dtype=torch.int32),
        state=state,
        output_gate=rand((batch, heads, 128)) if norm else None,
        norm_weight=rand((128,), torch.float32) if norm else None,
    )


def reference(args):
    # Independent CPU formula, preserving FP32 convolution intermediates.
    a = {
        k: v.cpu().clone() if isinstance(v, torch.Tensor) else v
        for k, v in args.items()
    }
    batch, channels = a["x"].shape
    heads = channels // (3 * 128)
    result = torch.empty((1, batch, heads, 128), dtype=torch.bfloat16)
    for b in range(batch):
        slot = int(a["state_indices"][b])
        previous = a["conv_state"][slot].clone()
        samples = torch.cat((previous.float(), a["x"][b].float()[:, None]), -1)
        w = a["weight"].permute(0, 2, 1).reshape(channels, 4)
        conv = (samples * w).sum(-1)
        if a["bias"] is not None:
            conv += a["bias"]
        q, k, v = F.silu(conv).reshape(3, heads, 128).unbind(0)
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * (128**-0.5)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        g = a["raw_g"][0, b].float() + a["dt_bias"].view(heads, 128)
        scale = a["A_log"].exp()[:, None]
        bound = a.get("lower_bound")
        gate = (
            bound * torch.sigmoid(scale * g)
            if bound is not None
            else -scale * F.softplus(g)
        )
        beta = a["raw_beta"][0, b].float().sigmoid()
        h = a["state"][slot] * gate.exp()[:, None, :]
        delta = (v - (h * k[:, None, :]).sum(-1)) * beta[:, None]
        h += delta[:, :, None] * k[:, None, :]
        y = (h * q[:, None, :]).sum(-1)
        if a["output_gate"] is not None:
            og = (
                a["output_gate"][0, b]
                if a["output_gate"].ndim == 4
                else a["output_gate"][b]
            )
            y *= torch.rsqrt((y * y).mean(-1, keepdim=True) + a.get("norm_eps", 1e-5))
            y *= a["norm_weight"] * og.float().sigmoid()
        result[0, b] = y
        a["state"][slot] = h
        a["conv_state"][slot, :, 0] = previous[:, 1]
        a["conv_state"][slot, :, 1] = previous[:, 2]
        a["conv_state"][slot, :, 2] = a["x"][b]
    return result, a["conv_state"], a["state"]


def check(args):
    expected, cache, state = reference(args)
    actual = fused_kda_decode(**args)
    assert actual.shape == expected.shape and actual.dtype == torch.bfloat16
    if args.get("out") is not None:
        assert actual is args["out"]
    torch.testing.assert_close(
        actual.cpu(), expected, rtol=1e-2, atol=2e-4, equal_nan=True
    )
    torch.testing.assert_close(args["conv_state"].cpu(), cache, rtol=0, atol=0)
    torch.testing.assert_close(args["state"].cpu(), state, rtol=2e-4, atol=2e-5)


@pytest.mark.fused_kda_decode
@pytest.mark.parametrize("heads", [12, 96] if QUICK_MODE else [12, 24, 48, 96])
@pytest.mark.parametrize("sd", [False, True])
@pytest.mark.parametrize(
    "norm,bias,bound",
    [
        (False, False, None),
        (True, True, None),
        (True, False, -5.0),
        (False, True, -5.0),
    ],
)
def test_fused_kda_decode(heads, sd, norm, bias, bound):
    args = make_inputs(2, heads, sd, norm, bias)
    check(dict(args, lower_bound=bound))


@pytest.mark.fused_kda_decode
@pytest.mark.parametrize("batch", [1, 3] if QUICK_MODE else [1, 3, 17])
@pytest.mark.parametrize("bound", [None, -2.0, 0.0])
def test_strided_rows_and_output(batch, bound):
    args = make_inputs(batch)
    dim = args["raw_g"].shape[2] * 128
    projected = torch.empty(
        (batch, 5 * dim + args["raw_g"].shape[2]),
        dtype=args["x"].dtype,
        device=args["x"].device,
    )
    projected[:, : 3 * dim].copy_(args["x"])
    projected[:, 4 * dim : 5 * dim].copy_(args["output_gate"].view(batch, dim))
    projected[:, 5 * dim :].copy_(args["raw_beta"][0])
    args["x"] = projected[:, : 3 * dim]
    args["output_gate"] = projected[:, 4 * dim : 5 * dim].view_as(args["raw_g"])
    args["raw_beta"] = projected[:, 5 * dim :].view_as(args["raw_beta"])
    args["out"] = torch.empty_like(args["raw_g"])
    check(dict(args, lower_bound=bound, norm_eps=1e-4))


@pytest.mark.fused_kda_decode
@pytest.mark.parametrize("bound", [None, -5.0])
def test_recurrent_steps_and_zero_slot(bound):
    args = make_inputs(2, sd=True, padded=True)
    args["state_indices"].copy_(torch.tensor([0, 2], device=args["x"].device))
    for _ in range(3):
        check(dict(args, lower_bound=bound))
        args["x"].mul_(0.5)


@pytest.mark.fused_kda_decode
def test_softplus_small_values_and_threshold():
    args = make_inputs(1, norm=False, bias=False)
    args["A_log"].fill_(30.0)
    args["dt_bias"].zero_()
    values = torch.tensor(
        [-30.0, 0.0, 19.875, 20.0, 20.125, 30.0], device=args["x"].device
    )
    args["raw_g"].copy_(
        values.repeat((args["raw_g"].numel() + 5) // 6)[: args["raw_g"].numel()].view(
            args["raw_g"].shape
        )
    )
    check(args)


@pytest.mark.fused_kda_decode
@pytest.mark.parametrize("eps", [0.0, 1e-5, float("inf")])
def test_zero_vectors_and_norm_epsilon(eps):
    args = make_inputs(1, bias=False)
    for name in ("x", "weight", "conv_state", "state"):
        args[name].zero_()
    check(dict(args, norm_eps=eps))


@pytest.mark.fused_kda_decode
@pytest.mark.parametrize("batch,heads", [(8, 96), (32, 24), (21, 48), (22, 48)])
@pytest.mark.parametrize("norm,bound", [(False, None), (True, -5.0)])
def test_dispatch_boundary_and_value_tiles(batch, heads, norm, bound):
    args = make_inputs(batch, heads, sd=True, norm=norm, bias=False, padded=True)
    check(dict(args, lower_bound=bound))


@pytest.mark.fused_kda_decode
@pytest.mark.parametrize("batch,heads", [(2, 12), (21, 48), (22, 48)])
@pytest.mark.parametrize("norm,bound", [(False, None), (True, -5.0)])
def test_graph_recurrent_steps(batch, heads, norm, bound):
    args = make_inputs(batch, heads, norm=norm, bias=False)
    # Slow decay keeps missing/extra updates observable across Graph replays.
    args["raw_g"].fill_(-4.0)
    args["dt_bias"].zero_()
    args["raw_beta"].fill_(-2.0)
    args["state_indices"][-1] = batch + 1
    args["lower_bound"] = bound
    args["out"] = torch.empty_like(args["raw_g"])
    reference_args = {
        name: value.cpu().clone() if isinstance(value, torch.Tensor) else value
        for name, value in args.items()
    }
    cache = args["conv_state"].clone()
    state = args["state"].clone()
    # Finish compilation/tuning, then restore the single-step initial caches.
    fused_kda_decode(**args)
    args["conv_state"].copy_(cache)
    args["state"].copy_(state)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(3):
            fused_kda_decode(**args)
    for _ in range(2):
        for _ in range(3):
            expected, ref_cache, ref_state = reference(reference_args)
            reference_args["conv_state"] = ref_cache
            reference_args["state"] = ref_state
        graph.replay()
        torch.testing.assert_close(args["out"].cpu(), expected, rtol=1e-2, atol=2e-4)
        torch.testing.assert_close(args["conv_state"].cpu(), ref_cache, rtol=0, atol=0)
        torch.testing.assert_close(args["state"].cpu(), ref_state, rtol=2e-4, atol=2e-5)
