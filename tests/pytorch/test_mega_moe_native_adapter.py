# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Check the native training adapter without starting distributed workers."""

import pytest
import torch

from transformer_engine.pytorch._mega_moe_ppu.direct_pipelined import _expert_weight_gradients


def _bank():
    linear = torch.nn.Module()
    linear.num_gemms = 2
    linear.weight0 = torch.nn.Parameter(torch.zeros(8, 4))
    linear.weight1 = torch.nn.Parameter(torch.ones(8, 4))
    return linear


def test_routed_entry_passes_experts_and_gate(monkeypatch):
    """The caller supplies routing and keeps ownership of expert parameters."""
    from unittest.mock import Mock

    from transformer_engine.pytorch import mega_moe
    from transformer_engine.pytorch._mega_moe_ppu import direct_pipelined

    monkeypatch.setenv("MEGA_MOE_PCCL_ZERO_CTA", "1")
    launch = Mock()
    monkeypatch.setattr(direct_pipelined.DirectPipelinedExperts, "apply", launch)
    tokens = Mock(ndim=2, dtype=torch.bfloat16, is_cuda=True, device=torch.device("cpu"))
    tokens.size.return_value = 4
    ids = torch.zeros(4, 2, dtype=torch.int64)
    probs = torch.ones_like(ids, dtype=torch.float32)
    group, schedule, gate = object(), object(), object()
    weights = tuple(_bank().parameters())
    args = dict(ep_group=group, capacity=8, schedule=schedule, weight_gate=gate)
    result = mega_moe.zero_cta_mega_moe(tokens, ids, probs, weights[:1], weights[1:], **args)
    assert result is launch.return_value
    launch.assert_called_once_with(tokens, ids, probs, group, 8, 2, 1, schedule, gate, *weights)
    with pytest.raises(ValueError, match="positive even"):
        mega_moe.zero_cta_mega_moe(
            tokens, ids, probs, weights[:1], weights[1:], **{**args, "capacity": 7}
        )
    with pytest.raises(ValueError, match="shape"):
        mega_moe.zero_cta_mega_moe(tokens, ids, probs[:, :1], weights[:1], weights[1:], **args)
    assert launch.call_count == 1


def test_native_main_grad_contract(monkeypatch):
    """Run the installed GroupedLinear contract when TE has no dummy helper."""
    from transformer_engine.pytorch.module import base

    monkeypatch.delattr(base, "get_dummy_wgrad", raising=False)
    parameters = list(_bank().parameters())
    for weight in parameters:
        weight.grad_added_to_main_grad = False
        weight.main_grad = torch.ones_like(weight, dtype=torch.float32)
    assert _expert_weight_gradients(parameters) == [None, None]
    for weight in parameters:
        assert weight.grad_added_to_main_grad
        assert torch.all(weight.main_grad == 1)
