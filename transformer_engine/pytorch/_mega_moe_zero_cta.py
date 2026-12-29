# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Optional registered receive window for the eager EP32 MegaMoE fallback."""

import threading
from contextlib import contextmanager

import torch
import torch.distributed as dist


_active = {}


def _select_window(window, counts):
    """Counts are already host-visible. Include the busiest sender on every rank."""
    if window is None or any(row[-1] > window.capacity for row in counts):
        return None
    return window


class _Window:
    """Own a PCCL-registered GPU receive buffer with one slot per sender.

    Each slot holds up to capacity routed rows. The native adapter reuses
    this storage across exchanges until the transport context closes.
    """

    def __init__(self, native, capacity, hidden, device):
        self.native = native
        self.capacity = capacity
        self.hidden = hidden
        self.device = device
        self.lock = threading.Lock()
        self.done = torch.cuda.Event()

    def exchange(self, values, output, send, receive):
        """Handle only the 2D hidden-state packets, leaving scalars to the process group."""
        if values.ndim != 2 or values.dtype != torch.bfloat16 or values.size(1) != self.hidden:
            return False
        with self.lock, torch.cuda.device(self.device):
            if self.native is None:
                raise RuntimeError("Keep the Zero-CTA window open through backward")
            if values.device != self.device:
                raise ValueError("Zero-CTA requires the EP group's original device")
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(self.done)
            self.native.exchange(values, output, send, receive, stream.cuda_stream)
            self.done.record(stream)
        return True

    def close(self, group):
        with self.lock, torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            dist.barrier(group=group)
            self.native.close()
            self.native = None


@contextmanager
def zero_cta_transport(group, *, hidden_size, rows_per_peer):
    """Use one symmetric BF16 receive window for eager EP32 MegaMoE training.

    Enter collectively on a single LSA team after setting the local device.
    The context must span both forward and backward. All ranks must issue the
    same operations in the same order. See benchmarks/gemm/README.md for
    building the optional PPU extension and selecting a per-peer capacity.
    """
    if group is None or group.size() != 32 or group in _active:
        raise ValueError("Expected an inactive EP32 process group")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Zero-CTA transport requires eager execution")
    device = torch.device("cuda", torch.cuda.current_device())
    config = torch.tensor([hidden_size, rows_per_peer], device=device, dtype=torch.int64)
    configs = config.new_empty((group.size(), 2))
    dist.all_gather_into_tensor(configs.view(-1), config, group=group)
    if (
        not torch.equal(configs, config.expand_as(configs))
        or min(hidden_size, rows_per_peer) <= 0
        or hidden_size % 128
    ):
        raise ValueError("Zero-CTA requires equal positive sizes and hidden_size divisible by 128")

    # Report a missing extension before peers enter the native communicator.
    try:
        from transformer_engine import _te_pccl_zero_cta as pccl
    except ImportError:
        pccl = None
    missing = config.new_tensor([int(pccl is None)])
    dist.all_reduce(missing, group=group)
    if missing.item():
        raise ImportError(
            "Reinstall TE with hgcc on PATH and PCCL_HOME pointing to the PCCL device SDK"
        )

    key = [None]
    if group.rank() == 0:
        try:
            key[0] = pccl.unique_id()
        except RuntimeError as exc:
            key[0] = str(exc)
    dist.broadcast_object_list(key, src=dist.get_global_rank(group, 0), group=group, device=device)
    if not isinstance(key[0], bytes):
        raise RuntimeError(f"Failed to create the PCCL unique ID: {key[0]}")
    native = pccl.Window(key[0], group.rank(), group.size(), hidden_size, rows_per_peer)
    window = _Window(native, rows_per_peer, hidden_size, device)
    _active[group] = window
    try:
        yield
    finally:
        del _active[group]
        window.close(group)
