"""Fuse shared gate multiplication/adjoints after native rounded sigmoid."""
from functools import lru_cache
from pathlib import Path
from collections import Counter
import os
import torch
from torch.autograd.function import once_differentiable
CALLS=Counter()

@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load
    return load(name='mega_shared_gate_join_dx_cuda',sources=[str(Path(__file__).parent/'csrc/shared_gate.cu')],extra_cuda_cflags=['-O3','--fmad=false','-no-simt'],verbose=False)

class SharedGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,g):
        x=x.contiguous();g=g.contiguous();ctx.save_for_backward(x,g)
        return extension().forward(x,g)
    @staticmethod
    @once_differentiable
    def backward(ctx,dy):
        x,g=ctx.saved_tensors
        return tuple(extension().backward(x,g,dy.contiguous()))

def multiply(x,g):return SharedGate.apply(x,g)

class SharedGateProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, relay=None):
        ctx.save_for_backward(x, weight)
        ctx.relay = relay is not None
        return torch.nn.functional.linear(x, weight)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        flat_grad = grad.reshape(-1, 1).contiguous()
        dx = extension().projection_input_grad(weight, flat_grad).view_as(x) if ctx.needs_input_grad[0] else None
        dw = flat_grad.T @ x.reshape(-1, x.size(-1)) if ctx.needs_input_grad[1] else None
        if ctx.relay:
            return dx, dw, grad
        return dx, dw


class SharedGateInputJoin(torch.autograd.Function):
    """Join the shared FC1 and gate input gradients with the original BF16 rounding."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(weight)
        relay = x.new_empty(()).expand((*x.shape[:-1], 1))
        return x, relay

    @staticmethod
    @once_differentiable
    def backward(ctx, dx, dlogits):
        if dlogits is None:
            return dx, None
        (weight,) = ctx.saved_tensors
        flat_logits = dlogits.reshape(-1, 1).contiguous()
        residual = dx.reshape(-1, weight.size(1)).contiguous() if dx is not None else None
        output = extension().projection_input_grad(weight, flat_logits, residual)
        return output.view(*dlogits.shape[:-1], weight.size(1)), None


def vector_projection_supported(x, weight):
    return (x.is_cuda and x.is_contiguous() and x.dtype == weight.dtype == torch.bfloat16
            and weight.is_contiguous() and weight.shape == (1, x.size(-1))
            and x.size(-1) % 8 == 0 and weight.data_ptr() % 16 == 0)


def apply_gate(expert, hidden_states, output, relay=None):
    weight = expert.gate_weight
    if relay is not None:
        logits = SharedGateProjection.apply(hidden_states.detach(), weight, relay)
    elif os.environ.get("MEGA_MOE_SHARED_GATE_VECTOR_DX") == "1" and vector_projection_supported(hidden_states, weight):
        logits = SharedGateProjection.apply(hidden_states, weight)
    else:
        logits = torch.nn.functional.linear(hidden_states, weight)
    score = torch.nn.functional.sigmoid(logits)
    CALLS["forward"] += 1
    return multiply(output, score)


def install():
    from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
    original=SharedExpertMLP.forward
    def forward(self,hidden_states):
        if not self.use_shared_expert_gate:return original(self,hidden_states)
        assert not self.config.moe_shared_expert_overlap
        relay = None
        x = hidden_states
        if (os.environ.get("MEGA_MOE_SHARED_GATE_JOIN_DX") == "1" and x.requires_grad
                and vector_projection_supported(x, self.gate_weight)):
            x, relay = SharedGateInputJoin.apply(x, self.gate_weight)
        output,_=super(SharedExpertMLP,self).forward(x)
        return apply_gate(self, hidden_states, output, relay)
    SharedExpertMLP.forward=forward
    return lambda:setattr(SharedExpertMLP,'forward',original)
