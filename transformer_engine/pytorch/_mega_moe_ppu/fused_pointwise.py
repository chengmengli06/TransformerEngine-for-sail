"""Opt-in BF16 weighted SwiGLU backward and forward recomputation in one pass."""
from functools import lru_cache
from pathlib import Path
import torch
from torch.autograd.function import once_differentiable


@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load
    ppu = torch.cuda.get_device_name().startswith(('ZW-M890', 'PPU-ZW'))
    return load(name='mega_moe_fused_pointwise_cuda',
                sources=[str(Path(__file__).parent / 'csrc/fused_pointwise.cu')],
                extra_cuda_cflags=['-O3', '--use_fast_math'] + (['-no-simt'] if ppu else []),
                verbose=False)


def backward_recompute(dh, z, p):
    return extension().backward_recompute(dh, z, p)



def _join_gradients(shared, routed, router):
    present = [grad for grad in (shared, routed, router) if grad is not None]
    if len(present) == 3 and all(grad.is_contiguous() and grad.data_ptr() % 16 == 0 for grad in present):
        return extension().join_input_gradients(*present)
    result = None
    for grad in present:
        grad = grad.to(torch.bfloat16)
        result = grad if result is None else result + grad
    return result


class JoinInputGradients(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        ctx.set_materialize_grads(False)
        return value, value, value

    @staticmethod
    def backward(ctx, shared, routed, router):
        return _join_gradients(shared, routed, router)


@lru_cache(None)
def _residual_stream(device):
    return torch.cuda.Stream(device=device)


class SharedInputGradientForRouter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, join):
        ctx.join = join
        return value

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        ctx.join.record_shared(gradient)
        return gradient, None


class DeferredRoutedInputGradient:
    def __init__(self, mode):
        self.mode = mode
        self.payload = None
        self.local_return = False
        self.use_router_epilogue = False
        self.shared = None
        self.residual = None
        self.final = None

    def record_shared(self, gradient):
        if self.use_router_epilogue:
            self.shared = (gradient, torch.cuda.current_stream(gradient.device).record_event())
            self.prepare_residual()

    def record_routed(self, packet, positions, workspace, ready, local_return=False):
        self.payload = (packet, positions, workspace, ready)
        self.local_return = local_return
        if self.use_router_epilogue:
            self.prepare_residual()

    def prepare_residual(self):
        if self.payload is None or self.shared is None or self.residual is not None:
            return
        from .fixed_routing import extension as routing

        packet, positions, _, ready = self.payload
        shared, shared_ready = self.shared
        stream = _residual_stream(packet.device)
        stream.wait_event(ready)
        stream.wait_event(shared_ready)
        with torch.cuda.stream(stream):
            residual = routing().sum_with_shared(packet, positions, shared.reshape(-1, shared.size(-1)).contiguous())
            self.residual = (residual, stream.record_event())
        for tensor in (packet, positions, shared):
            tensor.record_stream(stream)

    def take_residual(self):
        if self.residual is None:
            return None
        residual, ready = self.residual
        stream = torch.cuda.current_stream(residual.device)
        stream.wait_event(ready)
        residual.record_stream(stream)
        return residual

    def record_final(self, tensor):
        self.final = (tensor, torch.cuda.current_stream(tensor.device).record_event())

    def finish(self, shared, router):
        from .fixed_routing import extension as routing

        packet, positions, workspace, ready = self.payload
        main = torch.cuda.current_stream(packet.device)
        if self.final is not None:
            result, final_ready = self.final
            main.wait_event(final_ready)
            result.record_stream(main)
            workspace.reusable = main.record_event(workspace.reusable)
            self.payload = self.final = self.residual = self.shared = None
            return result.view_as(shared)
        if self.residual is not None:
            # A prepared residual can have speculatively read the packet
            # even if the router fell back before seeing its ready event.
            main.wait_event(self.residual[1])
        self.residual = self.shared = None
        main.wait_event(ready)
        alias = ()
        if self.local_return:
            outgoing = workspace.outgoing
            rank, peers = workspace.group.rank(), workspace.group.size()
            if shared is None or router is None or shared.size(-1) != 2048:
                # Support the generic join if an input ends up with no gradient.
                workspace.incoming[:, rank].copy_(outgoing[:, rank], non_blocking=True)
            else:
                alias = (outgoing.view_as(packet), rank, peers)
        if shared is None or router is None:
            value = shared if shared is not None else router
            routed, _ = routing().sum(packet, positions, value.size(-1), with_probability=False)
            result = _join_gradients(shared, routed.view_as(value), router)
        else:
            hidden = shared.shape[-1]
            result = routing().sum_with_input_gradients(
                packet, positions, shared.reshape(-1, hidden).contiguous(),
                router.reshape(-1, hidden).contiguous(), *alias,
            ).view_as(shared)
        workspace.reusable = main.record_event(workspace.reusable)
        self.payload = None
        self.local_return = False
        return result


class JoinInputGradientsWithFP32Router(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, deferred=None):
        ctx.deferred = deferred
        ctx.set_materialize_grads(False)
        # Only gradient metadata is used. A scalar-backed view carries the
        # correct shape and dtype without allocating a full activation buffer.
        from .router_projection import router_input_gradient_dtype

        relay = torch.empty((), dtype=router_input_gradient_dtype(), device=value.device).expand(value.shape)
        return value, value, value, relay

    @staticmethod
    def backward(ctx, shared, routed, router, fp32_router):
        if fp32_router is not None:
            assert router is None
            router = fp32_router
        if ctx.deferred is not None and ctx.deferred.payload is not None:
            assert routed is None
            gradient = ctx.deferred.finish(shared, router)
        else:
            gradient = _join_gradients(shared, routed, router)
        return (gradient, None) if len(ctx.needs_input_grad) == 2 else gradient
