"""Experiment with the existing TE shared-expert weight-gradient queue."""

from contextlib import contextmanager

import torch


class DelayedSharedWeightGradients:
    def __init__(self, expert, stream, mode):
        from transformer_engine.pytorch.module._common import WeightGradStore
        from transformer_engine.pytorch.module.base import TransformerEngineBaseModule

        which, when = mode.split("/")
        if which not in ("fc1", "fc2", "both") or when not in ("first", "last", "first_pointwise", "last_pointwise"):
            raise ValueError("Invalid shared weight-gradient placement")
        self.first = when.startswith("first")
        self.after_pointwise = when.endswith("_pointwise")
        self.stream = stream
        self.ready = None
        self.execute = TransformerEngineBaseModule.backward_dw
        linears = {"fc1": expert.linear_fc1, "fc2": expert.linear_fc2}
        selected = tuple(linears.values()) if which == "both" else (linears[which],)
        self.stores = {
            linear: WeightGradStore(delay_wgrad_compute=True) for linear in selected
        }
        for linear in self.stores:
            if (not isinstance(linear, TransformerEngineBaseModule)
                    or not linear.fuse_wgrad_accumulation or linear.use_bias
                    or linear.wgrad_store.delay_wgrad_compute()
                    or linear.wgrad_accumulation_and_reduce_hooks):
                raise ValueError("Shared wgrad screening requires eager bias-free TE with FP32 main grads")

    @contextmanager
    def installed(self):
        original = {linear: linear.wgrad_store for linear in self.stores}
        for linear, store in self.stores.items():
            linear.wgrad_store = store
        try:
            yield
        finally:
            for linear, store in original.items():
                linear.wgrad_store = store

    def launch(self, chunk, chunks, producer, *, pointwise=False):
        target = 0 if self.first else chunks - 1
        if chunk != target or pointwise != self.after_pointwise:
            return
        self.stream.wait_event(producer.record_event())
        with self.installed(), torch.cuda.stream(self.stream):
            # Queue order follows shared FC2 then FC1 in autograd.
            for linear in reversed(self.stores):
                self.execute(linear)
            self.ready = self.stream.record_event()
