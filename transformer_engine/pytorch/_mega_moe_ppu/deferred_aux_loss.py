"""Schedule the native Megatron local Switch loss alongside expert exchange."""

from contextvars import ContextVar
from functools import lru_cache
from types import MethodType

import torch


_active = ContextVar("mega_moe_deferred_aux", default=None)


@lru_cache(None)
def _stream(device):
    return torch.cuda.Stream(device=device)


class _AttachAuxLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, anchor):
        return output

    @staticmethod
    def backward(ctx, grad_output):
        # Native MoEAuxLossAutoScaler ignores the gradient of its dummy input
        # for auxiliary scaling. A scalar zero still executes that branch.
        return grad_output, grad_output.new_zeros((), dtype=torch.float32)


class DeferredAuxLoss:
    def __init__(self, router, defer_loss=False, precast_projection=False, router_relay=None):
        self.router = router
        self.defer_loss = defer_loss
        self.precast_projection = precast_projection
        self.router_relay = router_relay
        self.projection = None
        self.logits = None

    def route(self, route, hidden_states):
        token = _active.set(self)
        try:
            return route(hidden_states, None)
        finally:
            _active.reset(token)

    def launch(self):
        if self.logits is None:
            return
        from megatron.core.transformer.moe.moe_utils import compute_routing_scores_for_aux_loss

        logits, router = self.logits, self.router
        self.stream = _stream(logits.device)
        self.stream.wait_event(self.logits_ready)
        with torch.cuda.stream(self.stream), torch.enable_grad():
            mapping, scores = compute_routing_scores_for_aux_loss(
                logits, router.topk, router.score_function,
                fused=router.config.moe_router_fusion, padding_mask=None,
            )
            self.anchor = router._apply_aux_loss(
                logits.new_zeros(()), scores, mapping, with_padding_mask=False,
            )

    def attach(self, output):
        if self.logits is None:
            return output
        # Join before returning so the metrics update and side-stream reads of
        # main-stream logits are complete before the caller can reuse storage.
        torch.cuda.current_stream(output.device).wait_stream(self.stream)
        return _AttachAuxLoss.apply(output, self.anchor)


def install(router):
    from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function
    from megatron.core.transformer.moe.router import TopKRouter

    if type(router) is not TopKRouter:
        return lambda: None
    original = router.routing
    original_gating = router.gating
    had_override = "routing" in router.__dict__
    had_gating_override = "gating" in router.__dict__

    def gating(self, hidden):
        deferred = _active.get()
        if (deferred is None or deferred.router is not self or not deferred.precast_projection
                or not torch.is_grad_enabled()):
            return original_gating(hidden)
        from .router_projection import PrecastRouterProjection, RouterProjection, supported

        if not supported(self, hidden):
            return original_gating(hidden)
        deferred.projection = RouterProjection(hidden)
        relay = deferred.router_relay if self.config.moe_input_jitter_eps is None else None
        return PrecastRouterProjection.apply(hidden, self.weight, deferred.projection, relay)

    def routing(self, logits, padding_mask=None, cached_prefix_params=None):
        deferred = _active.get()
        config = self.config
        if (
            deferred is None or deferred.router is not self or not deferred.defer_loss or padding_mask is not None
            or cached_prefix_params is not None or not self.training or not torch.is_grad_enabled()
            or not self.get_aux_loss_coeff("aux_loss") > 0
            or self.get_aux_loss_coeff("seq_aux_loss") != 0
            or self.get_aux_loss_coeff("global_aux_loss") != 0
            or self.tp_cp_group.size() != 1 or config.moe_expert_capacity_factor is not None
            or self.enable_expert_bias or self.routing_type == "sinkhorn" or logits.dtype != torch.float32
        ):
            return original(logits, padding_mask, cached_prefix_params)
        logits = self.apply_z_loss(logits.view(-1, config.num_moe_experts), padding_mask=None)
        deferred.logits = logits
        deferred.logits_ready = torch.cuda.Event()
        deferred.logits_ready.record()
        return topk_routing_with_score_function(
            logits, self.topk, use_pre_softmax=config.moe_router_pre_softmax,
            num_groups=config.moe_router_num_groups, group_topk=config.moe_router_group_topk,
            scaling_factor=config.moe_router_topk_scaling_factor,
            score_function=self.score_function, expert_bias=self.expert_bias,
            fused=config.moe_router_fusion, router_replay=self.router_replay,
        )

    router.routing = MethodType(routing, router)
    router.gating = MethodType(gating, router)

    def restore():
        if had_override:
            router.routing = original
        else:
            del router.routing
        if had_gating_override:
            router.gating = original_gating
        else:
            del router.gating

    return restore
