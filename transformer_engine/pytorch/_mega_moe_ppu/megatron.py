"""Opt-in qualification adapter for maintained MCore BF16, TP1 MoE training.

Uses the native router/shared expert and preserves Parameter identity and DDP
module pre-hooks. No production default or installed Megatron source changes.
"""
from collections import Counter
from functools import lru_cache
import os
from types import MethodType

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from .cuda_routing import CudaPackRoute

CALLS = Counter()


class ExpertWeightBank(nn.Module):
    """Calling this module executes MCore's parameter-gather pre-hook."""
    def __init__(self, linear):
        super().__init__()
        parameters = list(linear.named_parameters(recurse=False))
        if any(not name.startswith("weight") for name, _ in parameters):
            raise ValueError("MegaMoE qualification supports bias-free expert linears")
        self.num_gemms = linear.num_gemms
        if [name for name, _ in parameters] != [f"weight{i}" for i in range(self.num_gemms)]:
            raise ValueError("Expected maintained TE per-expert weight names")
        for name, parameter in parameters:
            self.register_parameter(name, parameter)
        self.fuse_wgrad_accumulation = True

    def forward(self):
        # Legacy observer key counts bank calls; this mode does not pack weights.
        CALLS['weight_pack']+=1
        return tuple(self.parameters())

@lru_cache(None)
def _shared_stream(device):return torch.cuda.Stream(device=device)


@lru_cache(None)
def _router_stream(device):
    return torch.cuda.Stream(device=device)


def _pack_routes(config, probs, mapping):
    if config.num_moe_experts == 256 and config.moe_router_topk == 8 and probs.dtype == torch.float32:
        return CudaPackRoute.apply(probs.reshape(-1, 256), mapping.reshape(-1, 256))
    return torch.topk(probs, config.moe_router_topk, dim=-1)

def _shared_fc1_and_activation(expert, hidden_states):
    from megatron.core.transformer.mlp import apply_module, bias_swiglu_impl
    from torch.nn import functional as F

    config = expert.config
    if (
        not config.gated_linear_unit or not config.bias_activation_fusion
        or config.use_te_activation_func or expert.activation_func != F.silu
        or config.add_bias_linear or config.fp8 or config.fp4 or config.cpu_offloading
        or hidden_states.dtype != torch.bfloat16
    ):
        raise ValueError("Split shared forward requires native bias-free BF16 SwiGLU")
    intermediate, bias = apply_module(expert.linear_fc1)(hidden_states)
    return bias_swiglu_impl(intermediate, bias, config.activation_func_fp8_input_store, False)


def _shared_fc2_and_gate(expert, intermediate, hidden_states):
    from megatron.core.transformer.mlp import apply_module

    shared, _ = apply_module(expert.linear_fc2)(intermediate)
    if expert.use_shared_expert_gate:
        from .shared_gate import apply_gate

        shared = apply_gate(expert, hidden_states, shared)
    return shared


class _FusedSharedCombine(torch.autograd.Function):
    """The CUDA combine has already added shared. Both branches receive dY."""

    @staticmethod
    def forward(ctx, combined, shared):
        return combined

    @staticmethod
    def backward(ctx, gradient):
        return gradient, gradient


def _forward(self, hidden_states, intermediate_tensors=None, padding_mask=None):
    if intermediate_tensors is not None:
        raise ValueError("Partial MoE execution is not qualified for MegaMoE")
    if padding_mask is not None:
        padding_mask = padding_mask.transpose(0, 1).bool()
    shared_input = routed_input = router_input = hidden_states
    router_relay = None
    deferred_input = None
    join_mode = os.environ.get("MEGA_MOE_JOIN_INPUT_GRADS")
    if (
        join_mode in ("1", "fp32")
        and self.use_shared_expert and hidden_states.dtype == torch.bfloat16
        and hidden_states.requires_grad and hidden_states.numel() % 8 == 0
    ):
        if join_mode == "fp32":
            from .fused_pointwise import DeferredRoutedInputGradient, JoinInputGradientsWithFP32Router

            deferred_mode = os.environ.get("MEGA_MOE_FUSE_ROUTED_INPUT_GRADIENT")
            if deferred_mode:
                if deferred_mode not in ("early_dp", "midpoint_dp"):
                    raise ValueError("Invalid fused input-gradient probability schedule")
                deferred_input = DeferredRoutedInputGradient(deferred_mode)
                deferred_input.use_router_epilogue = os.environ.get("MEGA_MOE_ROUTER_RESIDUAL_EPILOGUE") == "1"
            shared_input, routed_input, router_input, router_relay = (
                JoinInputGradientsWithFP32Router.apply(hidden_states, deferred_input)
            )
        else:
            from .fused_pointwise import JoinInputGradients

            shared_input, routed_input, router_input = JoinInputGradients.apply(hidden_states)
    asynchronous=os.environ.get('MEGA_MOE_ASYNC_SHARED','0')=='1'
    schedule = None
    placement = "tail"
    shared_first = []
    if asynchronous and os.environ.get("MEGA_MOE_SHARED_ZERO_CTA_OVERLAP") == "1":
        if os.environ.get("MEGA_MOE_TRANSPORT") != "fixed_direct_pipeline":
            raise ValueError("Shared overlap requires the Zero-CTA direct pipeline")
        from .direct_pipelined import SharedOverlapSchedule

        schedule = SharedOverlapSchedule()
        schedule.deferred_input = deferred_input
        placement = os.environ.get("MEGA_MOE_SHARED_FORWARD_PLACEMENT", "tail")
        if placement not in ("tail", "dispatch", "split"):
            raise ValueError("Shared forward placement must be tail, dispatch, or split")
        if placement == "split" and (self.shared_experts_recompute or self.shared_expert_overlap):
            raise ValueError("Split shared placement requires a separately executed shared expert")
    fuse_shared_combine = os.environ.get("MEGA_MOE_FUSED_SHARED_COMBINE") == "1"
    if fuse_shared_combine and (schedule is None or placement != "dispatch" or not self.use_shared_expert):
        raise ValueError("Fused shared combine requires the shared expert scheduled at dispatch")
    defer_shared = asynchronous and (
        schedule is not None or os.environ.get("MEGA_MOE_EARLY_SHARED_BACKWARD") == "1"
    )
    main=torch.cuda.current_stream(hidden_states.device)
    if asynchronous:
        stream=_shared_stream(hidden_states.device);stream.wait_stream(main)
        if os.environ.get('MEGA_MOE_SHARED_EXPLICIT_JOINS','0')!='1':hidden_states.record_stream(stream)
        if not defer_shared:
            with torch.cuda.stream(stream):
                shared = self.shared_experts_compute(shared_input)
        elif placement != "tail":
            grad_enabled = torch.is_grad_enabled()

            def launch_first_shared():
                stream.wait_stream(main)
                with torch.cuda.stream(stream), torch.set_grad_enabled(grad_enabled):
                    if placement == "dispatch":
                        shared_value = shared_input
                        if deferred_input is not None and deferred_input.use_router_epilogue:
                            from .fused_pointwise import SharedInputGradientForRouter

                            shared_value = SharedInputGradientForRouter.apply(shared_input, deferred_input)
                        delayed_wgrad = os.environ.get("MEGA_MOE_DELAY_SHARED_WGRAD")
                        if delayed_wgrad and grad_enabled:
                            from .shared_wgrad import DelayedSharedWeightGradients

                            schedule.delayed_shared_wgrad = DelayedSharedWeightGradients(
                                self.shared_experts, stream, delayed_wgrad,
                            )
                            with schedule.delayed_shared_wgrad.installed():
                                shared = self.shared_experts_compute(shared_value)
                        else:
                            shared = self.shared_experts_compute(shared_value)
                        shared_first.append(shared)
                        if fuse_shared_combine:
                            ready = torch.cuda.Event()
                            ready.record(stream)
                            schedule.shared_for_sum = (shared, ready)
                    else:
                        shared_first.append(_shared_fc1_and_activation(self.shared_experts, shared_input))

            if os.environ.get("MEGA_MOE_LIVE_SHARED_PLACEMENT") == "shared_counts":
                schedule.on_count_wait = launch_first_shared
            else:
                schedule.on_first_dispatch = launch_first_shared
    else:
        shared = self.shared_experts_compute(shared_input)
    weight_gate = None
    if os.environ.get("MEGA_MOE_SIDE_STREAM_WGRAD") == "1":
        if os.environ.get("MEGA_MOE_TRANSPORT") != "fixed_direct_pipeline":
            raise ValueError("Side-stream wgrad requires the direct pipeline")
        from .direct_pipelined import expert_weight_gate

        # Autograd prioritizes newer forward nodes. Create this before routing
        # so router backward can enqueue before expert AccumulateGrad joins.
        weight_gate = expert_weight_gate(
            (*self.experts.linear_fc1.parameters(), *self.experts.linear_fc2.parameters()),
        )
    deferred_aux = None
    defer_aux_submission = False
    router_on_side = os.environ.get("MEGA_MOE_ROUTER_STREAM") == "1"
    side_routes = None
    defer_loss = os.environ.get("MEGA_MOE_DEFER_AUX_LOSS") == "1"
    precast_mode = os.environ.get("MEGA_MOE_PRECAST_ROUTER_BACKWARD", "0")
    projection_stages = {"1": "dispatch", "forward": "forward_return", "return": "backward_return", "fused": "fused_dispatch"}
    precast_projection = precast_mode in projection_stages
    if (defer_loss or precast_projection) and schedule is not None and padding_mask is None:
        from .deferred_aux_loss import DeferredAuxLoss

        deferred_aux = DeferredAuxLoss(self.router, defer_loss, precast_projection, router_relay)
        if router_on_side:
            router_stream = _router_stream(router_input.device)
            router_stream.wait_event(main.record_event())
            router_input.record_stream(router_stream)
            if router_relay is not None:
                router_relay.record_stream(router_stream)
            with torch.cuda.stream(router_stream):
                probs, mapping = deferred_aux.route(self.route, router_input)
                side_routes = _pack_routes(self.config, probs, mapping)
            main.wait_event(router_stream.record_event())
            for value in side_routes:
                value.record_stream(main)
        else:
            probs, mapping = deferred_aux.route(self.route, router_input)
        schedule.router_projection = deferred_aux.projection
        if schedule.router_projection is not None and deferred_input is not None and deferred_input.use_router_epilogue:
            schedule.router_projection.residual_join = deferred_input
        schedule.router_projection_stage = projection_stages.get(precast_mode)
        aux_placement = os.environ.get("MEGA_MOE_AUX_LAUNCH")
        defer_aux_submission = defer_loss and aux_placement == "late"
        if defer_loss and aux_placement == "after_dispatch":
            schedule.on_dispatch_enqueued = deferred_aux.launch
        elif defer_loss and not defer_aux_submission:
            launch_shared = schedule.on_first_dispatch
            shared_first_submission = aux_placement == "shared_first"

            def launch_aux_and_shared():
                if shared_first_submission and launch_shared is not None:
                    launch_shared()
                deferred_aux.launch()
                if not shared_first_submission and launch_shared is not None:
                    launch_shared()

            schedule.on_first_dispatch = launch_aux_and_shared
    else:
        probs, mapping = self.route(router_input, padding_mask)
    if padding_mask is not None:
        raise ValueError("Variable route counts for padding are not qualified")
    probabilities, indices = _pack_routes(self.config, probs, mapping) if side_routes is None else side_routes
    w1 = self.experts.linear_fc1()
    w2 = self.experts.linear_fc2()
    from .direct_pipelined import DirectPipelinedExperts

    capacity = int(os.environ["MEGA_MOE_PEER_CAPACITY"])
    expert_input = routed_input.reshape(-1, hidden_states.shape[-1])
    if (
        schedule is not None and weight_gate is not None
        and os.environ.get("MEGA_MOE_EARLY_ROUTER_GRAD") == "1"
    ):
        from .direct_pipelined import relay_expert_input

        expert_input = relay_expert_input(expert_input)
        schedule.early_probability = True
    output = DirectPipelinedExperts.apply(
        expert_input, indices.reshape(-1, indices.shape[-1]),
        probabilities.reshape(-1, probabilities.shape[-1]), self.ep_group, capacity,
        2, len(w1), schedule, weight_gate, *w1, *w2,
    )
    if defer_aux_submission:
        deferred_aux.launch()
    output = output.reshape_as(hidden_states)
    if defer_shared:
        # The side stream already waits only for the layer input. Submitting
        # this branch last lets autograd enqueue its backward before routed work.
        if placement == "dispatch":
            (shared,) = shared_first
        else:
            with torch.cuda.stream(stream):
                if schedule is not None:
                    stream.wait_event(schedule.final_fc2_ready)
                if placement == "split":
                    (intermediate,) = shared_first
                    shared = _shared_fc2_and_gate(self.shared_experts, intermediate, shared_input)
                else:
                    shared = self.shared_experts_compute(shared_input)
    if shared is not None:
        if asynchronous:
            if not fuse_shared_combine:
                main.wait_stream(stream)
            # The shared stream joins main before its next forward allocation;
            # autograd also joins producer streams before backward consumers.
            if os.environ.get('MEGA_MOE_SHARED_EXPLICIT_JOINS','0')!='1':shared.record_stream(main)
        if fuse_shared_combine:
            output = _FusedSharedCombine.apply(output, shared)
        else:
            output = output + shared
    if deferred_aux is not None:
        output = deferred_aux.attach(output)
    if schedule is not None and shared is not None and output.requires_grad:
        output.register_hook(schedule.start_backward_dispatch)
    CALLS["moe"] += 1
    return output, None


def convert_layer(layer, mode=None):
    """Install the two-chunk expert path and return the layer restoration hook."""
    if mode not in (None, "full") or os.environ.get("MEGA_MOE_TRANSPORT") != "fixed_direct_pipeline":
        raise ValueError("This adapter requires full-layer fixed_direct_pipeline")
    config = layer.config
    if (config.tensor_model_parallel_size != 1 or config.expert_tensor_parallel_size != 1
            or config.add_bias_linear or config.fp8 or config.fp4
            or config.overlap_dispatch_backward_with_experts_wgrad
            or config.moe_shared_expert_overlap or config.overlap_moe_expert_parallel_comm
            or config.moe_expert_capacity_factor is not None or config.moe_latent_size
            or layer.moe_layer_recompute or config.moe_apply_probs_on_input):
        raise ValueError("Unsupported MegaMoE qualification configuration")
    old_fc1, old_fc2 = layer.experts.linear_fc1, layer.experts.linear_fc2
    target = layer
    previous_forward = target.__dict__.get("forward")
    had_forward = "forward" in target.__dict__
    first, second = ExpertWeightBank(old_fc1), ExpertWeightBank(old_fc2)
    layer.experts.linear_fc1, layer.experts.linear_fc2 = first, second
    target.forward = MethodType(_forward, target)

    restore_router = None
    if (
        os.environ.get("MEGA_MOE_DEFER_AUX_LOSS") == "1"
        or os.environ.get("MEGA_MOE_PRECAST_ROUTER_BACKWARD") in ("1", "forward", "return", "fused")
    ):
        from .deferred_aux_loss import install as install_deferred_aux

        try:
            restore_router = install_deferred_aux(layer.router)
        except Exception:
            layer.experts.linear_fc1, layer.experts.linear_fc2 = old_fc1, old_fc2
            if had_forward:
                target.forward = previous_forward
            else:
                del target.forward
            raise

    def restore():
        if restore_router is not None:
            restore_router()
        layer.experts.linear_fc1, layer.experts.linear_fc2 = old_fc1, old_fc2
        if had_forward:
            target.forward = previous_forward
        else:
            del target.forward
    return restore
