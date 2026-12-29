# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Check the native training adapter without starting distributed workers."""


import pytest
import torch

from transformer_engine.pytorch._mega_moe_ppu import megatron
from transformer_engine.pytorch._mega_moe_ppu.direct_pipelined import _expert_weight_gradients


def _bank():
    linear = torch.nn.Module()
    linear.num_gemms = 2
    linear.weight0 = torch.nn.Parameter(torch.zeros(8, 4))
    linear.weight1 = torch.nn.Parameter(torch.ones(8, 4))
    return linear


def test_native_parameters_survive_conversion():
    """The main-gradient destinations must be the original parameters."""
    source = _bank()
    bank = megatron.ExpertWeightBank(source)
    assert all(x is y for x, y in zip(bank(), source.parameters(), strict=True))
    source.register_parameter("bias0", torch.nn.Parameter(torch.zeros(8)))
    with pytest.raises(ValueError, match="bias-free"):
        megatron.ExpertWeightBank(source)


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
