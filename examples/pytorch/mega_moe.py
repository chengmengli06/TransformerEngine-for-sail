# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run one BF16 or FP8 MegaMoE forward and backward with optional EP32 Zero-CTA."""

import argparse
import os
from contextlib import nullcontext

import torch
import torch.distributed as dist

from transformer_engine.pytorch.mega_moe import bf16_mega_moe, fp8_mega_moe, zero_cta_transport


def main():
    """Use the entire torchrun world as the expert-parallel group."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zero-cta", action="store_true", help="Require 32 PPUs in one LSA team")
    parser.add_argument("--fp8-scales", choices=("ue8m0", "bf16"))
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    group = dist.group.WORLD
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(1234 + group.rank())
    tokens, hidden, intermediate, top_k = 2048, 2048, 512, 2
    local_experts = 8

    def parameter(rows, cols):
        values = torch.randn(rows, cols, device=device, dtype=torch.bfloat16)
        return torch.nn.Parameter(values * (cols**-0.5))

    # Rank r owns global experts 8*r through 8*r+7. FC1 stacks gate above up.
    fc1 = [parameter(2 * intermediate, hidden) for _ in range(local_experts)]
    fc2 = [parameter(hidden, intermediate) for _ in range(local_experts)]
    router = parameter(group.size() * local_experts, hidden)
    transport = nullcontext()
    if args.zero_cta:
        # Even if every route targets one rank, a sender produces at most T*K rows.
        transport = zero_cta_transport(group, hidden_size=hidden, rows_per_peer=tokens * top_k)

    # In training, put the entire step loop inside this context to reuse the window.
    with transport:
        x = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16, requires_grad=True)
        scores, ids = torch.nn.functional.linear(x, router).float().topk(top_k, dim=-1)
        weights = scores.softmax(dim=-1)
        inputs = (x, ids.int(), weights, fc1, fc2)
        if args.fp8_scales:
            y = fp8_mega_moe(*inputs, ep_group=group, scale_format=args.fp8_scales)
        else:
            y = bf16_mega_moe(*inputs, ep_group=group)
        loss = y.float().square().mean()
        loss.backward()
        assert y.shape == x.shape and x.grad is not None and router.grad is not None
        assert all(w.grad is not None for w in fc1 + fc2)
        if group.rank() == 0:
            print(f"EP{group.size()} zero_cta={args.zero_cta} loss={loss.item():.6f}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
