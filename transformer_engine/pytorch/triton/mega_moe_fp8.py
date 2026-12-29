# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Block-scaled E4M3 projections for expert-sorted BF16 rows."""

import torch
import triton
import triton.language as tl


def _quantize(values, scale_format, *, weight=False):
    """Return E4M3 values and one inverse scale per 1x128 or 128x128 block."""
    rows, width = values.shape
    height = 128 if weight else 1
    blocks = values.float().reshape(rows // height, height, width // 128, 128)
    scale = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-12) / 448.0
    if scale_format == "ue8m0":
        # Round upward even just above a power of two.
        fraction, exponent = torch.frexp(scale)
        encoded = (exponent + 126 + (fraction > 0.5).int()).to(torch.uint8)
        scale = torch.exp2(encoded.float() - 127)
    elif scale_format == "bf16":
        encoded = scale.bfloat16()
        scale = encoded.float()
    else:
        raise ValueError("Expected ue8m0 or bf16 scales")
    data = (blocks / scale[:, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return data.reshape(rows, width), encoded


@triton.jit
def _projection(
    X,
    W,
    XS,
    WS,
    Ends,
    Y,
    E: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    UE: tl.constexpr,
    M: tl.constexpr,
):
    # Expert e owns tiles [floor(start/M)+e, floor(end/M)+e+1).
    # The spare tile per expert avoids any CPU read of variable route counts.
    tile = tl.program_id(0)
    experts = tl.arange(0, tl.constexpr(triton.next_power_of_2(E)))
    ends = tl.load(Ends + experts + 1, experts < E, other=0)
    expert = tl.sum(((experts < E) & (tile > ends // M + experts)).to(tl.int32), 0)
    start = tl.load(Ends + expert)
    end = tl.load(Ends + expert + 1)
    row = (tile - expert) * M + tl.arange(0, M)
    valid = (row >= start) & (row < end)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    acc = tl.full((M, 128), 0, tl.float32)
    for block in range(K // 128):
        k = block * 128 + tl.arange(0, 128)
        a = tl.load(X + row[:, None] * K + k[None, :], valid[:, None], other=0.0)
        b = tl.load(W + (expert * N + col[:, None]) * K + k[None, :])
        sx = tl.load(XS + row * (K // 128) + block, valid, other=0).to(tl.float32)
        sw = tl.load(WS + (expert * (N // 128) + tl.program_id(1)) * (K // 128) + block).to(
            tl.float32
        )
        if UE:
            sx = tl.exp2(sx - 127.0)
            sw = tl.exp2(sw - 127.0)
        acc += tl.dot(a, tl.trans(b)) * (sx * sw)[:, None]
    tl.store(Y + row[:, None] * N + col[None, :], acc, valid[:, None])


def project(x, weights, offsets, scale_format):
    """Quantize both operands and accumulate scaled K-block products in FP32."""
    rows, width = x.shape
    n = weights[0].size(0)
    out = x.new_empty((rows, n))
    if rows:
        data, xs = _quantize(x, scale_format)
        w, ws = _quantize(torch.cat(weights), scale_format, weight=True)
        grid = (rows // 64 + len(weights), n // 128)
        _projection[grid](
            data, w, xs, ws, offsets, out, len(weights), n, width, scale_format == "ue8m0", 64
        )
    return out


@triton.jit
def _weight_grad(
    X, DY, XS, DS, Ends, DW, N: tl.constexpr, K: tl.constexpr, UE: tl.constexpr, B: tl.constexpr
):
    # The reduction runs over tokens. Apply both token scales before summing.
    expert = tl.program_id(0)
    i = tl.program_id(1) * B + tl.arange(0, B)
    j = tl.program_id(2) * B + tl.arange(0, B)
    start = tl.load(Ends + expert)
    end = tl.load(Ends + expert + 1)
    acc = tl.full((B, B), 0, tl.float32)
    for token in range(start, end):
        a = tl.load(DY + token * N + i).to(tl.float32)
        b = tl.load(X + token * K + j).to(tl.float32)
        ds = tl.load(DS + token * (N // 128) + tl.program_id(1) // (128 // B)).to(tl.float32)
        xs = tl.load(XS + token * (K // 128) + tl.program_id(2) // (128 // B)).to(tl.float32)
        if UE:
            ds = tl.exp2(ds - 127.0)
            xs = tl.exp2(xs - 127.0)
        acc += (a[:, None] * b[None, :]) * (ds * xs)
    tl.store(DW + (expert * N + i[:, None]) * K + j[None, :], acc)


def gradients(x, dy, weights, offsets, scale_format):
    """Reuse quantized output gradients for dgrad and per-token wgrad."""
    n, k = weights[0].shape
    dw = x.new_zeros((len(weights), n, k))
    dx = torch.empty_like(x)
    if x.shape[0]:
        data, xs = _quantize(x, scale_format)
        grad, ds = _quantize(dy, scale_format)
        transposed = torch.cat([w.T for w in weights])
        w, ws = _quantize(transposed, scale_format, weight=True)
        ue = scale_format == "ue8m0"
        grid = (x.size(0) // 64 + len(weights), k // 128)
        _projection[grid](grad, w, ds, ws, offsets, dx, len(weights), k, n, ue, 64)
        _weight_grad[(len(weights), n // 64, k // 64)](
            data, grad, xs, ds, offsets, dw, n, k, ue, 64
        )
    return dx, dw.unbind()
