# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Test Zero-CTA admission on the host and real payloads via a 32-rank torchrun."""

import os
from unittest.mock import Mock, patch

import pytest

import torch
import torch.distributed as dist

from transformer_engine.pytorch import _mega_moe_routing as routing
from transformer_engine.pytorch import _mega_moe_zero_cta as transport
from transformer_engine.pytorch.mega_moe import zero_cta_transport


def test_zero_cta_public_import():
    """The public MegaMoE module exposes the transport context manager."""
    assert zero_cta_transport is transport.zero_cta_transport


def test_zero_cta_group_admission(monkeypatch):
    """A remote overflow must also disable ranks with no local tokens."""
    group = Mock()
    window = Mock(capacity=2)
    monkeypatch.setitem(transport._active, group, window)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 32)
    ids = torch.empty((0, 2), dtype=torch.int64)
    x = torch.empty((0, 128), dtype=torch.bfloat16)
    busiest = 2

    def metadata(dst, src, group):
        dst.copy_(src)
        dst[-1, -1] = busiest

    monkeypatch.setattr(dist, "all_to_all_single", metadata)
    plan, _, fields = routing.make_route_plan(x, ids, 2, group)
    assert plan.window is window
    assert not fields
    busiest = 3
    plan, _, fields = routing.make_route_plan(x, ids, 2, group)
    assert plan.window is None
    assert not fields
    # Peer inference uses a different metadata schema.
    busiest = 12
    plan, _, fields = routing.make_route_plan(x, ids, 2, group, (11, 12))
    assert plan.window is None
    assert fields == [[11, 12]] * 32


def test_zero_cta_keeps_scalar_routes_on_process_group():
    window = transport._Window(None, 2, 128, torch.device("cpu"))
    assert not window.exchange(torch.ones(2, dtype=torch.bfloat16), None, [], [])
    assert not window.exchange(torch.ones(2, 128, dtype=torch.float16), None, [], [])
    assert not window.exchange(torch.ones(2, 64, dtype=torch.bfloat16), None, [], [])


def test_zero_cta_default_has_no_extra_metadata(monkeypatch):
    group = Mock()
    monkeypatch.setattr(dist, "get_world_size", lambda group: 32)

    def metadata(dst, src, group):
        assert src.shape == (32, 5)
        dst.copy_(src)

    monkeypatch.setattr(dist, "all_to_all_single", metadata)
    x = torch.empty((2, 128), dtype=torch.bfloat16)
    plan, _, _ = routing.make_route_plan(x, torch.tensor([[1], [3]]), 1, group)
    assert plan.window is None
    with pytest.raises(ValueError, match="expert IDs"):
        routing.make_route_plan(x, torch.tensor([[32], [2]]), 1, group)


def test_zero_cta_rejects_unsupported_group_before_loading_native():
    group = Mock()
    group.size.return_value = 8
    with pytest.raises(ValueError, match="EP32"):
        with transport.zero_cta_transport(group, hidden_size=2048, rows_per_peer=16):
            pytest.fail("EP8 must not register a new communicator")


def test_zero_cta_reverse_splits():
    window = Mock()
    plan = routing._RoutePlan(Mock(), [2, 0, 1], [0, 2, 0], torch.tensor([3, 1, 2]), 2, 2, window)

    def copy(src, dst, send, receive):
        assert src.is_contiguous()
        assert send == [0, 2, 0] and receive == [2, 0, 1]
        dst.copy_(torch.tensor([[4], [2], [3]]))
        return True

    window.exchange.side_effect = copy
    result = routing.return_routes(torch.zeros(2, 1), plan)
    assert result.flatten().tolist() == [0, 2, 3, 4]


def _distributed():
    import transformer_engine.pytorch as te

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    group = dist.group.WORLD
    assert group.size() == 32
    rank = group.rank()
    torch.manual_seed(185 + rank)
    hidden = 2048

    def sample(*shape):
        return torch.randn(*shape, device="cuda").mul_(0.025).bfloat16().requires_grad_()

    def check(ids, expect_transport, fmt=None):
        x = sample(ids.size(0), hidden)
        dy = torch.randn_like(x)
        p = torch.rand(ids.shape, device=x.device, requires_grad=True)
        w1 = [sample(1024, hidden)]
        w2 = [sample(hidden, 512)]

        def step():
            if fmt is None:
                y = te.bf16_mega_moe(x, ids, p, w1, w2, ep_group=group)
            else:
                y = te.fp8_mega_moe(x, ids, p, w1, w2, ep_group=group, scale_format=fmt)
            return (y, *torch.autograd.grad(y, (x, p, *w1, *w2), dy))

        ref = step()
        with transport.zero_cta_transport(group, hidden_size=hidden, rows_per_peer=16):
            window = transport._active[group]
            with patch.object(window, "exchange", wraps=window.exchange) as exchange:
                actual = step()
                copies = sum(call.args[0].ndim == 2 for call in exchange.call_args_list)
                assert copies == (4 if expect_transport else 0), (rank, copies)
        for received, expected in zip(actual, ref, strict=True):
            torch.testing.assert_close(received, expected, rtol=0, atol=0)

    try:
        # Variable splits, duplicate slots, no outgoing routes from one rank.
        ids = torch.arange(128, device="cuda", dtype=torch.int32).reshape(64, 2) % 32
        ids[::2, 1] = ids[::2, 0]
        ids[1::5, 0] = -1
        if rank == 1:
            ids.fill_(-1)
        check(ids, True)
        for fmt in ("ue8m0", "bf16"):
            check(ids, True, fmt)
        if rank == 0:
            ids.fill_(0)
        check(ids, False)
        check(ids.fill_(-1), True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _distributed()
