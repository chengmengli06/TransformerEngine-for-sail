# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Compare expert tiles with independently dequantized operands."""

import os

import pytest
import torch

from transformer_engine.pytorch.triton.mega_moe_fp8 import _quantize, project


@pytest.mark.parametrize("fmt", ["ue8m0", "bf16"])
def test_projection(fmt):
    """Exercise empty experts, shared tile boundaries and distinct token scales."""
    if not torch.cuda.is_available() and os.getenv("TRITON_INTERPRET") != "1":
        pytest.skip("Requires an FP8 device or the Triton interpreter")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(131, 256, device=device, dtype=torch.bfloat16)
    x[0].zero_()
    x[1] *= 32
    weights = [torch.randn(128, 256, device=device, dtype=x.dtype) for _ in range(3)]
    offsets = torch.tensor([0, 65, 65, 131], device=device)
    actual = project(x, weights, offsets, fmt)

    def unpack(values, weight=False):
        q, scales = _quantize(values, fmt, weight=weight)
        assert scales.dtype == (torch.uint8 if fmt == "ue8m0" else torch.bfloat16)
        if not weight:
            assert scales.shape == (131, 2)
            assert scales[1, 0] != scales[0, 0]
        s = 2.0 ** (scales.float() - 127) if fmt == "ue8m0" else scales.float()
        return q.float() * s.repeat_interleave(128 if weight else 1, 0).repeat_interleave(128, 1)

    a = unpack(x)
    expected = torch.cat([a[:65] @ unpack(weights[0], True).T, a[65:] @ unpack(weights[2], True).T])
    torch.testing.assert_close(actual.float(), expected, atol=0.02, rtol=0.008)


@pytest.mark.parametrize("fmt", ["ue8m0", "bf16"])
@pytest.mark.parametrize("n,k", [(256, 128), (128, 256)])
def test_gradients(fmt, n, k):
    """Check both FC orientations against explicit per-token dequantization."""
    from transformer_engine.pytorch.triton.mega_moe_fp8 import gradients

    if not torch.cuda.is_available() and os.getenv("TRITON_INTERPRET") != "1":
        pytest.skip("Requires an FP8 device or the Triton interpreter")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(93)
    x = torch.randn(7, k, device=device, dtype=torch.bfloat16)
    dy = torch.randn(7, n, device=device, dtype=torch.bfloat16)
    x[1] *= 64
    dy[3] *= 16
    weights = [torch.randn(n, k, device=device, dtype=x.dtype) for _ in range(3)]
    offsets = torch.tensor([0, 3, 3, 7], device=device)
    dx, dw = gradients(x, dy, weights, offsets, fmt)

    def decode(v, weight=False):
        q, s = _quantize(v, fmt, weight=weight)
        scale = torch.exp2(s.float() - 127) if fmt == "ue8m0" else s.float()
        return q.float() * scale.repeat_interleave(128 if weight else 1, 0).repeat_interleave(
            128, 1
        )

    for i, (start, end) in enumerate([(0, 3), (3, 3), (3, 7)]):
        g = decode(dy[start:end])
        expected_dx = g @ decode(weights[i], True)
        expected_dw = g.T @ decode(x[start:end])
        torch.testing.assert_close(dx[start:end].float(), expected_dx, atol=0.02, rtol=0.008)
        torch.testing.assert_close(dw[i].float(), expected_dw, atol=0.02, rtol=0.008)
