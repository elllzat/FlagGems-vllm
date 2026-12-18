# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""GPU KDA decode: convolution, gated delta update and optional output norm.

Aligns vllm._custom_ops.fused_kda_decode. The convolution and recurrent caches
are updated in place. Active rows must use distinct, valid state indices.
"""

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner, tl_extra_shim

_IS_HYGON = tl.constexpr(runtime.device.vendor_name == "hygon")
_IS_THEAD = tl.constexpr(runtime.device.vendor_name == "thead")

try:
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

    _HAS_PDL = runtime.device.vendor_name == "nvidia"
except ImportError:
    gdc_launch_dependents = gdc_wait = None
    _HAS_PDL = False


@triton.jit
def _conv_step(
    X,
    W,
    BIAS,
    CACHE,
    row,
    slot,
    head,
    PLANE: tl.constexpr,
    H: tl.constexpr,
    X_ROW: tl.constexpr,
    CS_SLOT: tl.constexpr,
    CS_CHANNEL: tl.constexpr,
    CS_TAP: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    d = tl.arange(0, 128)
    channel = head * 128 + d
    packed_channel = PLANE * H * 128 + channel
    p = CACHE + slot * CS_SLOT + packed_channel * CS_CHANNEL
    old0 = tl.load(p)
    old1 = tl.load(p + CS_TAP)
    old2 = tl.load(p + 2 * CS_TAP)
    value = tl.load(X + row * X_ROW + packed_channel)
    weight = W + PLANE * 4 * H * 128 + channel
    if HAS_BIAS:
        acc = tl.load(BIAS + packed_channel)
    else:
        acc = tl.full((128,), 0.0, tl.float32)
    acc += old0.to(tl.float32) * tl.load(weight)
    acc += old1.to(tl.float32) * tl.load(weight + H * 128)
    acc += old2.to(tl.float32) * tl.load(weight + 2 * H * 128)
    acc += value.to(tl.float32) * tl.load(weight + 3 * H * 128)
    return acc / (1.0 + tl.exp(-acc)), old1, old2, value


@triton.jit
def _commit_conv_cache(
    CACHE,
    slot,
    head,
    old1,
    old2,
    value,
    PLANE: tl.constexpr,
    H: tl.constexpr,
    CS_SLOT: tl.constexpr,
    CS_CHANNEL: tl.constexpr,
    CS_TAP: tl.constexpr,
):
    channel = (PLANE * H + head) * 128 + tl.arange(0, 128)
    p = CACHE + slot * CS_SLOT + channel * CS_CHANNEL
    tl.store(p, old1)
    tl.store(p + CS_TAP, old2)
    tl.store(p + 2 * CS_TAP, value)


@triton.jit
def _state_chunk(p, q, k, v, decay, beta, V_BASE: tl.constexpr, BV: tl.constexpr):
    keys = tl.arange(0, 128)
    values = V_BASE + tl.arange(0, BV)
    offsets = values[:, None] * 128 + keys[None, :]
    h = tl.load(p + offsets) * decay[None, :]
    delta = (v - tl.sum(h * k[None, :], 1)) * beta
    if _IS_THEAD:
        # On ZW810E, reusing the updated tile avoids a separate K-Q
        # reduction and shortens the lifetime of the original state.
        updated = h + delta[:, None] * k[None, :]
        tl.store(p + offsets, updated)
        return tl.sum(updated * q[None, :], 1)
    # Project the decayed state before adding the rank-one correction:
    # (h + delta[:, None] * k) @ q == h @ q + delta * (k @ q).
    # This removes the state-update-to-output dependency and avoids keeping
    # a second full state tile live for the output reduction.
    result = tl.sum(h * q[None, :], 1) + delta * tl.sum(k * q, 0)
    tl.store(p + offsets, h + delta[:, None] * k[None, :])
    return result


@triton.jit
def _join_value_rows(a, b):
    # join interleaves columns; transpose before flattening to retain V order.
    return tl.reshape(tl.trans(tl.join(a, b)), (2 * a.shape[0],))


@triton.jit
def _split_value_rows(v):
    return tl.split(tl.trans(tl.reshape(v, (2, v.shape[0] // 2))))


@triton.jit
def _decode_vectors(
    x,
    weight,
    bias,
    conv_state,
    raw_g,
    A_log,
    dt_bias,
    row,
    slot,
    head,
    H: tl.constexpr,
    X_ROW: tl.constexpr,
    CS_SLOT: tl.constexpr,
    CS_CHANNEL: tl.constexpr,
    CS_TAP: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BOUNDED: tl.constexpr,
    LOWER_BOUND: tl.constexpr,
):
    # Resolve gate inputs before the in-place convolution cache writes.
    d = tl.arange(0, 128)
    g = tl.load(raw_g + (row * H + head) * 128 + d).to(tl.float32)
    g += tl.load(dt_bias + head * 128 + d)
    a = tl.exp(tl.load(A_log + head))
    if BOUNDED:
        gate = LOWER_BOUND / (1.0 + tl.exp(-a * g))
    else:
        gate = -a * tl.where(g > 20.0, g, tl_extra_shim.log1p(tl.exp(g)))
    decay = tl.exp(gate)
    q, q1, q2, qnew = _conv_step(
        x,
        weight,
        bias,
        conv_state,
        row,
        slot,
        head,
        0,
        H,
        X_ROW,
        CS_SLOT,
        CS_CHANNEL,
        CS_TAP,
        HAS_BIAS,
    )
    k, k1, k2, knew = _conv_step(
        x,
        weight,
        bias,
        conv_state,
        row,
        slot,
        head,
        1,
        H,
        X_ROW,
        CS_SLOT,
        CS_CHANNEL,
        CS_TAP,
        HAS_BIAS,
    )
    v, v1, v2, vnew = _conv_step(
        x,
        weight,
        bias,
        conv_state,
        row,
        slot,
        head,
        2,
        H,
        X_ROW,
        CS_SLOT,
        CS_CHANNEL,
        CS_TAP,
        HAS_BIAS,
    )
    # Read all three old convolution planes before any replicated warp
    # shifts the cache. One CTA barrier protects the entire Q/K/V update.
    tl.debug_barrier()
    _commit_conv_cache(
        conv_state,
        slot,
        head,
        q1,
        q2,
        qnew,
        0,
        H,
        CS_SLOT,
        CS_CHANNEL,
        CS_TAP,
    )
    _commit_conv_cache(
        conv_state,
        slot,
        head,
        k1,
        k2,
        knew,
        1,
        H,
        CS_SLOT,
        CS_CHANNEL,
        CS_TAP,
    )
    _commit_conv_cache(
        conv_state,
        slot,
        head,
        v1,
        v2,
        vnew,
        2,
        H,
        CS_SLOT,
        CS_CHANNEL,
        CS_TAP,
    )
    q *= tl.rsqrt(tl.sum(q * q, -1, keep_dims=True) + 1.0e-6) * 0.08838834764831845
    k *= tl.rsqrt(tl.sum(k * k, -1, keep_dims=True) + 1.0e-6)
    return q, k, v, decay


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("fused_kda_decode"),
    key=[
        "H",
        "B_BUCKET",
        "HAS_BIAS",
        "BOUNDED",
        "OUTPUT_NORM",
        "CS_CHANNEL",
        "launch_pdl",
        "EARLY_PDL",
    ],
    restore_value=["conv_state", "state"],
    use_cuda_graph=True,
    rep=20,
)
@triton.jit
def _fused_kda_decode_kernel(
    x,
    weight,
    bias,
    conv_state,
    raw_g,
    raw_beta,
    A_log,
    dt_bias,
    state_indices,
    state,
    out,
    output_gate,
    norm_weight,
    H: tl.constexpr,
    B_BUCKET: tl.constexpr,
    X_ROW: tl.constexpr,
    BETA_ROW: tl.constexpr,
    GATE_ROW: tl.constexpr,
    CS_SLOT: tl.constexpr,
    CS_CHANNEL: tl.constexpr,
    CS_TAP: tl.constexpr,
    STATE_SLOT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BOUNDED: tl.constexpr,
    LOWER_BOUND: tl.constexpr,
    OUTPUT_NORM: tl.constexpr,
    NORM_EPS: tl.constexpr,
    BV: tl.constexpr,
    launch_pdl: tl.constexpr,
    EARLY_PDL: tl.constexpr,
):
    if launch_pdl:
        # Wait for the preceding kernel's writes; only launch scheduling may
        # overlap. Signal early so its dependent kernel can start its prologue.
        gdc_wait()
        if EARLY_PDL:
            gdc_launch_dependents()
    if _IS_THEAD:
        head = tl.program_id(0)
        row = tl.program_id(1).to(tl.int64)
    else:
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
    slot = tl.load(state_indices + row).to(tl.int64)
    d = tl.arange(0, 128)
    beta = tl.load(raw_beta + row * BETA_ROW + head).to(tl.float32)
    beta = 1.0 / (1.0 + tl.exp(-beta))
    if OUTPUT_NORM:
        # Resolve independent normalization parameters while the state tile
        # is still being processed, rather than after its output reduction.
        output_scale = tl.load(norm_weight + d)
        og = tl.load(output_gate + row * GATE_ROW + head * 128 + d).to(tl.float32)
        output_scale /= 1.0 + tl.exp(-og)
    q, k, v, decay = _decode_vectors(
        x,
        weight,
        bias,
        conv_state,
        raw_g,
        A_log,
        dt_bias,
        row,
        slot,
        head,
        H,
        X_ROW,
        CS_SLOT,
        CS_CHANNEL,
        CS_TAP,
        HAS_BIAS,
        BOUNDED,
        LOWER_BOUND,
    )
    p = state + slot * STATE_SLOT + head * 128 * 128
    # Keep only BV value rows live: a full FP32 128x128 state consumes 64 KiB
    # before reduction temporaries and limits register occupancy on SM90.
    if BV == 128:
        result = _state_chunk(p, q, k, v, decay, beta, 0, 128)
    elif BV == 64:
        v0, v1 = _split_value_rows(v)
        r0 = _state_chunk(p, q, k, v0, decay, beta, 0, 64)
        r1 = _state_chunk(p, q, k, v1, decay, beta, 64, 64)
        result = _join_value_rows(r0, r1)
    else:
        v01, v23 = _split_value_rows(v)
        v0, v1 = _split_value_rows(v01)
        v2, v3 = _split_value_rows(v23)
        r0 = _state_chunk(p, q, k, v0, decay, beta, 0, 32)
        r1 = _state_chunk(p, q, k, v1, decay, beta, 32, 32)
        r2 = _state_chunk(p, q, k, v2, decay, beta, 64, 32)
        r3 = _state_chunk(p, q, k, v3, decay, beta, 96, 32)
        result = _join_value_rows(_join_value_rows(r0, r1), _join_value_rows(r2, r3))
    if launch_pdl and not EARLY_PDL:
        # Avoid admitting waiting grids during the register-heavy state phase
        # when several programs share each SM; overlap the output epilogue.
        gdc_launch_dependents()
    if OUTPUT_NORM:
        result *= tl.rsqrt(tl.sum(result * result, 0) / 128.0 + NORM_EPS)
        result *= output_scale
    tl.store(out + (row * H + head) * 128 + d, result)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("fused_kda_decode_prepare"),
    key=["H", "B_BUCKET", "HAS_BIAS", "BOUNDED", "CS_CHANNEL", "launch_pdl"],
    restore_value=["conv_state"],
    use_cuda_graph=True,
    rep=20,
)
@triton.jit
def _prepare_decode_kernel(
    x,
    weight,
    bias,
    conv_state,
    raw_g,
    A_log,
    dt_bias,
    state_indices,
    vectors,
    H: tl.constexpr,
    B_BUCKET: tl.constexpr,
    X_ROW: tl.constexpr,
    CS_SLOT: tl.constexpr,
    CS_CHANNEL: tl.constexpr,
    CS_TAP: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BOUNDED: tl.constexpr,
    LOWER_BOUND: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    if launch_pdl:
        # Wait for the preceding kernel's writes; only launch scheduling may
        # overlap. Signal early so its dependent kernel can start its prologue.
        gdc_wait()
        gdc_launch_dependents()
    # Every supported H is divisible by all HEAD_TILE candidates (1/2/4).
    task = tl.program_id(0).to(tl.int64) * HEAD_TILE + tl.arange(0, HEAD_TILE)
    row, head = (task // H)[:, None], (task % H)[:, None]
    slot = tl.load(state_indices + row).to(tl.int64)
    q, k, v, decay = _decode_vectors(
        x,
        weight,
        bias,
        conv_state,
        raw_g,
        A_log,
        dt_bias,
        row,
        slot,
        head,
        H,
        X_ROW,
        CS_SLOT,
        CS_CHANNEL,
        CS_TAP,
        HAS_BIAS,
        BOUNDED,
        LOWER_BOUND,
    )
    d = tl.arange(0, 128)
    p = vectors + task[:, None] * 512 + d[None, :]
    tl.store(p, q)
    tl.store(p + 128, k)
    tl.store(p + 256, v)
    tl.store(p + 384, decay)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("fused_kda_decode_update"),
    key=["H", "B_BUCKET", "OUTPUT_NORM", "launch_pdl"],
    restore_value=["state"],
    use_cuda_graph=True,
    rep=20,
)
@triton.jit
def _update_decode_kernel(
    vectors,
    raw_beta,
    state_indices,
    state,
    result,
    H: tl.constexpr,
    B_BUCKET: tl.constexpr,
    BETA_ROW: tl.constexpr,
    STATE_SLOT: tl.constexpr,
    STATE_CACHE: tl.constexpr,
    OUTPUT_NORM: tl.constexpr,
    BV: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    if launch_pdl:
        # Wait for the preceding kernel's writes; only launch scheduling may
        # overlap. Signal early so its dependent kernel can start its prologue.
        gdc_wait()
        gdc_launch_dependents()
    task = tl.program_id(1).to(tl.int64)
    row, head = task // H, task % H
    slot = tl.load(state_indices + row).to(tl.int64)
    keys = tl.arange(0, 128)
    values = tl.program_id(0) * BV + tl.arange(0, BV)
    p = vectors + task * 512
    q = tl.load(p + keys)
    k = tl.load(p + 128 + keys)
    v = tl.load(p + 256 + values)
    decay = tl.load(p + 384 + keys)
    beta = tl.load(raw_beta + row * BETA_ROW + head).to(tl.float32)
    beta = 1.0 / (1.0 + tl.exp(-beta))
    state_p = state + slot * STATE_SLOT + head * 16384
    offsets = values[:, None] * 128 + keys[None, :]
    # Only NVIDIA requests L1 bypass for streaming recurrent state.
    h = tl.load(state_p + offsets, cache_modifier=STATE_CACHE) * decay[None, :]
    delta = (v - tl.sum(h * k[None, :], 1)) * beta
    updated = h + delta[:, None] * k[None, :]
    if _IS_HYGON:
        # A direct projection saves a separate reduction across the K axis.
        y = tl.sum(updated * q[None, :], 1)
    else:
        y = tl.sum(h * q[None, :], 1) + delta * tl.sum(k * q, 0)
    tl.store(state_p + offsets, updated)
    tl.store(result + task * 128 + values, y)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("fused_kda_decode_output"),
    key=["H", "B_BUCKET", "launch_pdl"],
    use_cuda_graph=True,
    rep=20,
)
@triton.jit
def _output_decode_kernel(
    result,
    output_gate,
    norm_weight,
    out,
    H: tl.constexpr,
    B_BUCKET: tl.constexpr,
    GATE_ROW: tl.constexpr,
    NORM_EPS: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    if launch_pdl:
        # Wait for the preceding kernel's writes; only launch scheduling may
        # overlap. Signal early so its dependent kernel can start its prologue.
        gdc_wait()
        gdc_launch_dependents()
    # Every supported H is divisible by all HEAD_TILE candidates (1/2/4).
    task = tl.program_id(0).to(tl.int64) * HEAD_TILE + tl.arange(0, HEAD_TILE)
    row, head = (task // H)[:, None], (task % H)[:, None]
    d = tl.arange(0, 128)[None, :]
    y = tl.load(result + task[:, None] * 128 + d)
    y *= tl.rsqrt(tl.sum(y * y, -1, keep_dims=True) / 128.0 + NORM_EPS)
    y *= tl.load(norm_weight + d)
    gate = tl.load(output_gate + row * GATE_ROW + head * 128 + d).to(tl.float32)
    y /= 1.0 + tl.exp(-gate)
    tl.store(out + task[:, None] * 128 + d, y)


def fused_kda_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_state: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor | None = None,
    lower_bound: float | None = None,
    output_gate: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-5,
) -> torch.Tensor:
    """Update convolution and V-first recurrent caches for one token per row.

    BF16 x/raw_g/raw_beta/conv_state; FP32 weights, bias, A_log, dt_bias,
    recurrent state and norm weight. H is 12/24/48/96, D=128, conv width=4.
    Supports SD/DS convolution caches, padded slot strides and strided x rows.
    Returns BF16 [1,B,H,128], using out when supplied. Forward/inference only.
    """
    if x.device.type not in ("cuda", "musa") or x.device.type != runtime.device.name:
        raise NotImplementedError("fused_kda_decode requires the active GPU backend")
    if x.ndim != 2 or x.shape[1] % (3 * 128):
        raise ValueError("x must have shape [B,3*H*128]")
    B, channels = x.shape
    H = channels // (3 * 128)
    if B < 1 or H not in (12, 24, 48, 96):
        raise ValueError("requires B>0 and H in {12,24,48,96}")
    norm = output_gate is not None
    if norm != (norm_weight is not None):
        raise ValueError("output_gate and norm_weight must be supplied together")
    if norm and not norm_eps >= 0:
        raise ValueError("norm_eps must be non-negative")
    if out is None:
        out = torch.empty((1, B, H, 128), dtype=x.dtype, device=x.device)
    bf16 = (x, conv_state, raw_g, raw_beta, out, output_gate)
    fp32 = (weight, bias, A_log, dt_bias, state, norm_weight)
    for tensors, dtype in ((bf16, torch.bfloat16), (fp32, torch.float32)):
        for t in tensors:
            if t is not None and (t.device != x.device or t.dtype != dtype):
                raise ValueError(f"all {dtype} inputs must reside on {x.device}")
    shapes = (
        (weight, (3, 4, H * 128)),
        (raw_g, (1, B, H, 128)),
        (raw_beta, (1, B, H)),
        (out, (1, B, H, 128)),
    )
    if any(tuple(t.shape) != shape for t, shape in shapes):
        raise ValueError("weight, gates or output have incompatible shapes")
    if conv_state.ndim != 3 or tuple(conv_state.shape[1:]) != (channels, 3):
        raise ValueError("conv_state must have shape [slots,3*H*128,3]")
    if state.ndim != 4 or tuple(state.shape[1:]) != (H, 128, 128):
        raise ValueError("state must have shape [slots,H,128,128]")
    if (
        state_indices.device != x.device
        or state_indices.dtype != torch.int32
        or state_indices.numel() != B
        or not state_indices.is_contiguous()
    ):
        raise ValueError("state_indices must be contiguous int32 with B elements")
    if A_log.numel() != H or dt_bias.numel() != H * 128:
        raise ValueError("A_log/dt_bias sizes must match H")
    if bias is not None and bias.numel() != channels:
        raise ValueError("bias must have 3*H*128 elements")
    if any(not t.is_contiguous() for t in (weight, raw_g, A_log, dt_bias, out)):
        raise NotImplementedError("weights, gate parameters and out must be contiguous")
    if bias is not None and not bias.is_contiguous():
        raise NotImplementedError("bias must be contiguous")
    if x.stride(1) != 1 or raw_beta.stride(2) != 1:
        raise NotImplementedError("x channels and beta heads must be contiguous")
    if (conv_state.stride(1), conv_state.stride(2)) not in (
        (1, channels),
        (3, 1),
    ) or conv_state.stride(0) < channels * 3:
        raise NotImplementedError("conv_state must have SD or DS cache layout")
    if state.stride(0) < H * 128 * 128 or tuple(state.stride()[1:]) != (
        128 * 128,
        128,
        1,
    ):
        raise NotImplementedError("state slots must have contiguous V,K contents")
    if norm:
        if tuple(output_gate.shape) not in ((B, H, 128), (1, B, H, 128)) or tuple(
            output_gate.stride()[-2:]
        ) != (128, 1):
            raise ValueError("output_gate must have contiguous H,D rows")
        if norm_weight.numel() != 128 or not norm_weight.is_contiguous():
            raise ValueError("norm_weight must have 128 contiguous FP32 elements")
    pdl = early_pdl = False
    if _HAS_PDL:
        properties = runtime.torch_device_fn.get_device_properties(x.device)
        pdl = properties.major >= 9
        early_pdl = pdl and B * H <= properties.multi_processor_count
    with runtime.torch_device_fn.device(x.device):
        # At B=1, H=12 a head-only grid leaves most compute units idle on
        # C550 and BW1000. BV=8 gives 192 independent state tiles.
        # The preparation stage commits the convolution cache once per head.
        vendor = runtime.device.vendor_name
        if vendor in ("metax", "hygon") or (vendor != "thead" and B * H >= 1024):
            vectors = torch.empty((B, H, 4, 128), device=x.device, dtype=torch.float32)
            result = (
                torch.empty((B, H, 128), device=x.device, dtype=torch.float32)
                if norm
                else out
            )
            bucket = triton.next_power_of_2(B)
            _prepare_decode_kernel[lambda meta: (B * H // meta["HEAD_TILE"],)](
                x,
                weight,
                bias,
                conv_state,
                raw_g,
                A_log,
                dt_bias,
                state_indices,
                vectors,
                H,
                bucket,
                x.stride(0),
                conv_state.stride(0),
                conv_state.stride(1),
                conv_state.stride(2),
                bias is not None,
                lower_bound is not None,
                0.0 if lower_bound is None else lower_bound,
                launch_pdl=pdl,
            )
            _update_decode_kernel[lambda meta: (128 // meta["BV"], B * H)](
                vectors,
                raw_beta,
                state_indices,
                state,
                result,
                H,
                bucket,
                raw_beta.stride(1),
                state.stride(0),
                ".cg" if runtime.device.vendor_name == "nvidia" else "",
                norm,
                launch_pdl=pdl,
            )
            if norm:
                _output_decode_kernel[lambda meta: (B * H // meta["HEAD_TILE"],)](
                    result,
                    output_gate,
                    norm_weight,
                    out,
                    H,
                    bucket,
                    output_gate.stride(-3),
                    norm_eps,
                    launch_pdl=pdl,
                )
            return out
        # Group adjacent heads of a cache slot on ZW810E. Iterating slots
        # first strides by H * 64 KiB and scatters concurrent state reads.
        grid = (H, B) if vendor == "thead" else (B, H)
        _fused_kda_decode_kernel[grid](
            x,
            weight,
            bias,
            conv_state,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            state_indices,
            state,
            out,
            output_gate,
            norm_weight,
            H,
            triton.next_power_of_2(B),
            x.stride(0),
            raw_beta.stride(1),
            output_gate.stride(-3) if norm else 0,
            conv_state.stride(0),
            conv_state.stride(1),
            conv_state.stride(2),
            state.stride(0),
            bias is not None,
            lower_bound is not None,
            0.0 if lower_bound is None else lower_bound,
            norm,
            norm_eps,
            launch_pdl=pdl,
            EARLY_PDL=early_pdl,
        )
    return out
