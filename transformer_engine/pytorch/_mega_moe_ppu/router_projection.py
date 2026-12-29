"""Prepare the native FP32 router wgrad operand during expert backward."""

from functools import lru_cache
from collections import Counter
import os

import torch

CALLS = Counter()


@lru_cache(None)
def _cast_stream(device):
    return torch.cuda.Stream(device=device)


@lru_cache(None)
def _weight_stream(device):
    return torch.cuda.Stream(device=device)


def router_input_gradient_dtype():
    if (os.environ.get("MEGA_MOE_ROUTER_DX_BF16") == "1"
            and os.environ.get("MEGA_MOE_ROUTER_GRAD_OPERANDS") == "bf16"):
        return torch.bfloat16
    return torch.float32


class RouterProjection:
    def __init__(self, hidden):
        self.hidden = hidden
        self.gradient_precision = os.environ.get("MEGA_MOE_ROUTER_GRAD_OPERANDS", "fp32")
        if self.gradient_precision not in ("fp32", "bf16", "split"):
            raise ValueError("Invalid router gradient GEMM operand precision")
        self.input_gradient_dtype = router_input_gradient_dtype()
        self.residual_join = None
        self.operand = None
        self.ready = None

    @property
    def needs_fp32_input(self):
        return self.gradient_precision == "fp32"

    def prepare(self):
        if not self.needs_fp32_input:
            return
        stream = _cast_stream(self.hidden.device)
        # The caller has already established the input-side dependency for the
        # layer. Main also orders the previous use of this graph's resources.
        stream.wait_stream(torch.cuda.current_stream(self.hidden.device))
        with torch.cuda.stream(stream):
            self.operand = self.hidden.view(-1, self.hidden.shape[-1]).float()
            self.ready = torch.cuda.Event()
            self.ready.record(stream)

    def allocate_for_dispatch(self):
        value = self.hidden.view(-1, self.hidden.shape[-1])
        self.operand = torch.empty_like(value, dtype=torch.float32)
        self.ready = None
        return value, self.operand

    def cast_during_copy(self, inputs, producer):
        from .blockscale_fp8 import extension

        side = _cast_stream(self.hidden.device)
        side.wait_event(producer.record_event())
        with torch.cuda.stream(side):
            extension().router_cast_fp32(*inputs)
            self.ready = side.record_event()
        for value in inputs:
            value.record_stream(side)

    def fp32_input(self):
        if self.operand is None:
            return self.hidden.view(-1, self.hidden.shape[-1]).float()
        main = torch.cuda.current_stream(self.hidden.device)
        if self.ready is not None:
            main.wait_event(self.ready)
            self.operand.record_stream(main)
        return self.operand


class PrecastRouterProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, state, router_relay):
        from megatron.core.transformer.moe.moe_utils import te_general_gemm

        ctx.save_for_backward(hidden, weight)
        ctx.state = state
        ctx.use_relay = router_relay is not None
        logits = te_general_gemm(
            weight, hidden.view(-1, hidden.shape[-1]), torch.float32, layout="TN",
        )[0]
        return logits.view(*hidden.shape[:-1], -1)

    @staticmethod
    def backward(ctx, grad_output):
        from megatron.core.transformer.moe.moe_utils import te_general_gemm

        hidden, weight = ctx.saved_tensors
        grad = grad_output.view(-1, grad_output.shape[-1])
        if not ctx.state.needs_fp32_input:
            rounded = grad.to(torch.bfloat16)
            operand = hidden.view(-1, hidden.shape[-1])
            join = ctx.state.residual_join
            if join is not None and ctx.use_relay and ctx.state.gradient_precision == "bf16":
                if join.residual is not None:
                    from transformer_engine.pytorch.cpp_extensions import general_gemm

                    early_dw = os.environ.get("MEGA_MOE_ROUTER_DW_BEFORE_RESIDUAL") == "1"
                    if not early_dw:
                        residual_out = join.take_residual()
                    dw = te_general_gemm(operand, rounded, torch.float32, layout="NT", grad=True)[0].to(weight.dtype)
                    if early_dw:
                        residual_out = join.take_residual()
                    general_gemm(weight, rounded, torch.bfloat16, layout="NN", grad=True,
                                 out=residual_out, accumulate=True)
                    join.record_final(residual_out)
                    CALLS["residual_applied"] += 1
                    return None, dw, None, None
                join.use_router_epilogue = False
                CALLS["residual_fallback"] += 1
            parallel = (ctx.state.gradient_precision == "bf16"
                        and os.environ.get("MEGA_MOE_ROUTER_PARALLEL_BF16_GRAD") == "1")
            if parallel:
                main = torch.cuda.current_stream(grad.device)
                side = _weight_stream(grad.device)
                side.wait_event(main.record_event())
                with torch.cuda.stream(side):
                    dw = te_general_gemm(operand, rounded, torch.float32, layout="NT", grad=True)[0].to(weight.dtype)
                    dw_ready = side.record_event()
                rounded.record_stream(side)
                operand.record_stream(side)
                dx = te_general_gemm(weight, rounded, ctx.state.input_gradient_dtype, layout="NN", grad=True)[0]
                main.wait_event(dw_ready)
                dw.record_stream(main)
            else:
                dx = te_general_gemm(weight, rounded, ctx.state.input_gradient_dtype, layout="NN", grad=True)[0]
                dw = te_general_gemm(operand, rounded, torch.float32, layout="NT", grad=True)[0]
            if ctx.state.gradient_precision == "split":
                from transformer_engine.pytorch.cpp_extensions import general_gemm

                residual = (grad - rounded.float()).bfloat16()
                general_gemm(weight, residual, torch.float32, layout="NN", grad=True, out=dx, accumulate=True)
                general_gemm(operand, residual, torch.float32, layout="NT", grad=True, out=dw, accumulate=True)
            dw = dw.to(weight.dtype)
        elif os.environ.get("MEGA_MOE_ROUTER_PARALLEL_PROJECTIONS") == "1":
            main = torch.cuda.current_stream(grad.device)
            side = _weight_stream(grad.device)
            operand = ctx.state.fp32_input()
            side.wait_event(main.record_event())
            dx = te_general_gemm(weight.float(), grad, torch.float32, layout="NN", grad=True)[0]
            with torch.cuda.stream(side):
                dw = te_general_gemm(operand, grad, torch.float32, layout="NT", grad=True)[0].to(weight.dtype)
                complete = side.record_event()
            grad.record_stream(side)
            operand.record_stream(side)
            main.wait_event(complete)
            dw.record_stream(main)
        else:
            dx = te_general_gemm(weight.float(), grad, torch.float32, layout="NN", grad=True)[0]
            dw = te_general_gemm(ctx.state.fp32_input(), grad, torch.float32, layout="NT", grad=True)[0].to(weight.dtype)
        if ctx.use_relay:
            return None, dw, None, dx.view_as(hidden)
        return dx.to(hidden.dtype).view_as(hidden), dw, None, None


def supported(router, hidden):
    from megatron.core.transformer.moe.moe_utils import te_general_gemm

    return (
        te_general_gemm is not None and router.config.moe_router_dtype == "fp32"
        and router.bias is None and router.weight.is_cuda and hidden.is_contiguous()
        and hidden.dtype == router.weight.dtype == torch.bfloat16
        and os.environ.get("MEGATRON_FORCE_TORCH_ROUTER_GATING", "0") != "1"
    )
