"""Stream ownership, cached expert pointers and grouped expert GEMMs."""

from functools import lru_cache
import os

import torch
import torch.distributed as dist


@lru_cache(None)
def comm_stream(device):
    return torch.cuda.Stream(device=device)


def enqueue(output, input, group, stream, ready=None):
    with torch.cuda.stream(stream):
        if ready is not None:
            stream.wait_event(ready)
        dist.all_to_all_single(output, input, group=group)
        done = torch.cuda.Event()
        done.record(stream)
    return done


def expert_wgrad(dy, x, rows, out, pointers, accumulate):
    import deep_gemm as dg
    from .occupancy import wgrad_config

    config = wgrad_config(
        dy.shape[1], x.shape[1], os.environ.get("MEGA_MOE_WGRAD_PRESET", "default")
    )
    with torch.cuda.device(x.device):
        torch.cuda.current_blas_handle()
        dg.k_grouped_bf16_wgrad(dy, x, out, rows, Dtab=pointers, accumulate=accumulate, **config)


@lru_cache(maxsize=512)
def _stable_pointer_table(device, stream, addresses):
    # The stream is part of the key so consumers share ordering with the
    # first upload. The addresses, rather than tensor identity, detect
    # replaced parameter and main-gradient storage.
    return torch.tensor(addresses, device="cpu", dtype=torch.int64).to(device, non_blocking=True)


def pointers(values, cache=False):
    device = values[0].device
    if cache:
        addresses = tuple(value.data_ptr() for value in values)
        return _stable_pointer_table(
            device, torch.cuda.current_stream(device).cuda_stream, addresses
        )
    return torch.tensor([x.data_ptr() for x in values], device="cpu", dtype=torch.int64).to(
        device, non_blocking=True
    )


def poison_tail(x, rows):
    if os.environ.get("MEGA_MOE_POISON_FIXED_TAIL") == "1":
        x.masked_fill_(
            (torch.arange(x.shape[0], device=x.device) >= rows[-1])[:, None], float("nan")
        )
    return x


def gemm(x, w, rows, tiles, pointers, transpose=False):
    import deep_gemm as dg

    n, k = (w.shape[2], w.shape[1]) if transpose else w.shape[1:]
    out = torch.empty((x.shape[0], n), device=x.device, dtype=x.dtype)
    from .occupancy import gemm_config

    config = gemm_config(n, k, transpose, os.environ.get("MEGA_MOE_GEMM_PRESET", "default"))
    if (n, k, transpose) == (1024, 2048, False) and os.environ.get(
        "MEGA_MOE_FC1_CONTINUOUS"
    ) == "1":
        config["cont"] = True
    with torch.cuda.device(x.device):
        torch.cuda.current_blas_handle()
        dg.m_grouped_bf16_nt_cute_free(
            x, w[0], out, rows, tiles, Wtab=pointers, trans_b=transpose, **config
        )
    return out
