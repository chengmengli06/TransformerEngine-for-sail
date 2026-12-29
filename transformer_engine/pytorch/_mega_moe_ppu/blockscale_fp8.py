"""Native PPU FP8 expert math for the live-slot pipeline."""

import os
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import torch

BLOCK_SIZE = 128


def enabled():
    value = os.environ.get("MEGA_MOE_FP8_BLOCK_SIZE")
    if value is None:
        return False
    if value != str(BLOCK_SIZE):
        raise ValueError(f"Live-slot FP8 requires block size {BLOCK_SIZE}")
    return True


@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load

    paired = os.environ.get("MEGA_MOE_FP8_PAIRED_DECODE") == "1"
    flags = ["-O3", "-no-simt"]
    if paired:
        flags.append("-DMEGA_MOE_PAIRED_FP8_DECODE")
    return load(
        name="mega_moe_blockscale_fp8_reblock_compact_dp_paired_cuda" if paired else "mega_moe_blockscale_fp8_reblock_compact_dp_cuda",
        sources=[str(Path(__file__).parent / "csrc/blockscale_fp8.cu")],
        extra_cuda_cflags=flags,
        verbose=False,
    )


def weights(table, weight, both=False, packed_scales=False):
    return extension().weights(
        table, *weight.shape, both,
        both and os.environ.get("MEGA_MOE_FP8_WEIGHT_CAST_AIU") == "1",
        both and os.environ.get("MEGA_MOE_FP8_WEIGHT_CAST_VECTOR") == "1",
        packed_scales=packed_scales,
    )


def transpose_weights(pair):
    q, scales = pair
    # Transposing a square quantization tile preserves its scale and FP8 values.
    q = extension().transposed_weights(q)
    return q, scales.transpose(1, 2).contiguous()


def linear(x, weight, rows, mapping, probabilities=None):
    return matmul(extension().rows(x, rows, probabilities), weight, rows, mapping)


def fc2_config(rows, experts, n, k):
    if (n, k) == (2048, 512) and rows >= experts * 1024:
        from deep_gemm import get_num_sms
        from deep_gemm.jit_kernels.gemm_fp8 import get_smem_config

        return (get_num_sms(), 64, 128, 128, 32, 64, 2,
                get_smem_config(2, k, 64, 128, 128))
    return None


def matmul(activations, weight, rows, mapping, packed_activation_scales=None):
    import deep_gemm

    x, scales = activations
    if x.size(0) and scales.stride(0) == 0:
        from .panel_projection import matmul as project_common_panels

        return project_common_panels(
            x, scales[0] if packed_activation_scales is None else packed_activation_scales, *weight, rows.diff(),
        )
    if packed_activation_scales is not None or weight[1].dtype == torch.uint8:
        raise ValueError("Packed projection scales require a broadcast activation scale")
    experts, n, k = weight[0].shape
    output = x.new_empty((x.size(0), n), dtype=torch.bfloat16)
    config = fc2_config(x.size(0), experts, n, k)
    deep_gemm.m_grouped_fp8_gemm_nt_nopad(
        tuple(activations), tuple(weight), output, mapping, rows.diff(), configs=config,
    )
    return output


@lru_cache(None)
def _scale_table(device):
    with torch.cuda.device(device):
        table = extension().wgrad_scale_table(torch.empty(0, device=device))
        ready = torch.cuda.current_stream(device).record_event()
    return table, ready


def token_wgrad_repack_options():
    policy = os.environ.get("MEGA_MOE_FP8_TOKEN_WGRAD_REPACK")
    if policy not in (None, "scratch", "ue8m0"):
        raise ValueError("Unknown per-token FP8 weight-gradient repack policy")
    if policy == "ue8m0" and os.environ.get("MEGA_MOE_FP8_TOKEN_SCALE_FORMAT") != "ue8m0":
        raise ValueError("The power-of-two repack requires UE8M0 token scales")
    return dict(reuse_fp8_staging=policy is not None, power_of_two_input=policy == "ue8m0")


def _pack_options(reference):
    threads = int(os.environ.get("MEGA_MOE_FP8_WGRAD_PACK_THREADS", "512"))
    table = None
    if os.environ.get("MEGA_MOE_FP8_WGRAD_PACK_LUT") == "1":
        table, ready = _scale_table(reference.device)
        torch.cuda.current_stream(reference.device).wait_event(ready)
    return dict(threads=threads, scale_table=table)


def pack_first(first, next_rows, next_capacity):
    return extension().wgrad_tiles(list(first[:4]), [], first[4], next_rows,
                                   second_capacity=next_capacity, phase=1, **_pack_options(first[0]))


def ue8m0_weight_gradient_enabled():
    return os.environ.get("MEGA_MOE_FP8_WGRAD_UE8M0") == "1"


def compact_wgrad_scale_format():
    bf16 = os.environ.get("MEGA_MOE_FP8_WGRAD_BF16_SCALES") == "1"
    ue8m0 = ue8m0_weight_gradient_enabled()
    if bf16 and ue8m0:
        raise ValueError("Choose BF16 or UE8M0 scale storage")
    return 2 if bf16 else int(ue8m0)


def packed_panel_scale(scales, scale_format):
    if scale_format == 2:
        return scales.to(torch.bfloat16)
    return extension().pack_panel_scales_ue8m0(scales)


def shared_panel_scale(x, group):
    import torch.distributed as dist

    scale_format = compact_wgrad_scale_format()
    maxima = extension().wire_panel_max(x, int(os.environ.get("MEGA_MOE_FP8_WIRE_MAX_SCHEDULE", "0")))
    if group.size() == 8 and maxima.numel() <= 32 and os.environ.get("MEGA_MOE_FP8_SYMMETRIC_PANEL_MAX") == "1":
        from .pccl_zero_cta import reduce_panel_scales

        return reduce_panel_scales(maxima, group, power_of_two=scale_format == 1, bf16=scale_format == 2)
    dist.all_reduce(maxima, op=dist.ReduceOp.MAX, group=group)
    scales = maxima.clamp_min_(1e-10).div_(448.0)
    if scale_format == 1:
        return extension().round_shared_scales_ue8m0(scales)
    return scales.to(torch.bfloat16).float() if scale_format == 2 else scales


@lru_cache(None)
def _dz_pack_stream(device):
    return torch.cuda.Stream(device=device)


def launch_weight_gradient(a, sa, b, sb, table, offsets, m, n, scale_rows, stream, factor_b_scale=False):
    from .blockscale_wgrad import kernel

    vendor_schedule = os.environ.get("MEGA_MOE_FP8_WGRAD_VENDOR_SCHEDULE") == "1"
    packed_scales = sa.dtype == torch.uint8
    bf16_scales = sa.dtype == torch.bfloat16
    if sa.dtype != sb.dtype:
        raise ValueError("Expert wgrad operands must use the same scale format")
    prefetch_main_grad = (
        packed_scales and os.environ.get("MEGA_MOE_FP8_UE8M0_PREFETCH_MAIN_GRAD") == "1"
        or bf16_scales and os.environ.get("MEGA_MOE_FP8_BF16_SCALES_PREFETCH_MAIN_GRAD", "1") == "1"
    )
    resident_ctas = int(os.environ.get("MEGA_MOE_FP8_WGRAD_RESIDENT_CTAS", "0"))
    resident_projection = os.environ.get("MEGA_MOE_FP8_WGRAD_RESIDENT_PROJECTION")
    if resident_projection is not None:
        supported = {"w1": (1024, 2048), "w2": (2048, 512)}
        if resident_projection not in supported:
            raise ValueError("Unknown resident FP8 weight-gradient projection")
        if (m, n) != supported[resident_projection]:
            resident_ctas = 0
    launch = kernel(stages=5 if vendor_schedule else 4, vendor_schedule=vendor_schedule,
                    a_scale_rows=scale_rows, factor_b_scale=factor_b_scale, ue8m0=packed_scales,
                    fused_ue8m0_scales=packed_scales and os.environ.get("MEGA_MOE_FP8_FUSE_UE8M0_SCALES") == "1",
                    prefetch_main_grad=prefetch_main_grad, bf16_scales=bf16_scales, resident_ctas=resident_ctas,
                    merge_scale_runs=(packed_scales or bf16_scales) and os.environ.get("MEGA_MOE_FP8_MERGE_SCALE_RUNS") == "1")
    status = launch(a, sa, b, sb, table, offsets, table.numel(), m, n, stream)
    if status:
        raise RuntimeError(f"Native blockscale FP8 wgrad launch failed: {status}")


def accumulate(segments, table1, table2, packed=None, compressed=None, panel_scales=(), packed_x=(),
               combine_ready=None, second_projection_first=False, compressed_dz=(),
               packed_dy=(), packed_dy_ready=None, fc2_queued=False, staged_dz=(), dz_parts=(),
               compact_dz=False, inline_dz_threads=0, bf16_fc2=False, dense_bf16_dy=False):

    first = segments[0]
    second = segments[1] if len(segments) == 2 else None
    options = _pack_options(first[0])
    if panel_scales:
        options["threads"] = 256
    compact_dy = len(packed_x) == 5 and os.environ.get("MEGA_MOE_FP8_WGRAD_COMPACT_DY_SCALES") == "1"
    stream = torch.cuda.current_stream(first[0].device)
    dz_side = None
    packed_dz, dz_ready = staged_dz if staged_dz else ((), None)
    if (compressed_dz and not staged_dz and second_projection_first and not fc2_queued
            and os.environ.get("MEGA_MOE_FP8_OVERLAP_DZ_W2") == "1"):
        dz_side = _dz_pack_stream(first[0].device)
        dz_side.wait_stream(stream)
    first_operands = list(first[:4])
    second_operands = list(second[:4]) if second is not None else []
    parallel_fc1_pack = (
        bf16_fc2 and second_projection_first and packed is None
        and os.environ.get("MEGA_MOE_FP8_OVERLAP_BF16_FC2_PACK") == "1"
    )
    pack_stream = _dz_pack_stream(first[0].device) if parallel_fc1_pack else None
    if pack_stream is not None:
        pack_stream.wait_stream(stream)
    if bf16_fc2:
        if second is None or len(packed_x) != 3 or any((panel_scales, compact_dz, compressed_dz, staged_dz, packed_dy)):
            raise ValueError("BF16 FC2 weight gradients require two segments with prepacked X and BF16 dZ")
        from .segmented_wgrad import accumulate as accumulate_bf16

        first_operands[2] = first_operands[2][:0]
        second_operands[2] = second_operands[2][:0]
        if second_projection_first:
            accumulate_bf16(segments, table1, table2, fc2_only=True)
            if combine_ready is not None:
                combine_ready.record(stream)
    with torch.cuda.stream(pack_stream) if pack_stream is not None else nullcontext():
        offsets, a1, sa1, b1, sb1, *second_pack = extension().wgrad_tiles(
            first_operands, second_operands,
            first[4], second[4] if second is not None else None,
            packed=[] if packed is None else packed, phase=0 if packed is None else 2,
            compressed=[] if compressed is None else compressed, separate=compressed is not None,
            aiu=compressed is not None and os.environ.get("MEGA_MOE_FP8_WGRAD_PACK_AIU") == "1",
            prefetch_scales=compressed is not None and os.environ.get("MEGA_MOE_FP8_WGRAD_PACK_PREFETCH_SCALES") == "1",
            aiu_bf16=compressed is not None and os.environ.get("MEGA_MOE_FP8_WGRAD_PACK_AIU_BF16") == "1",
            store_words=int(os.environ.get("MEGA_MOE_FP8_WGRAD_STORE_WORDS", "1")) if compressed is not None else 1,
            panel_scales=list(panel_scales), packed_x=list(packed_x), compact_dy=compact_dy,
            reuse_dz_staging=compressed is not None and os.environ.get("MEGA_MOE_FP8_REUSE_DZ_STAGING") == "1",
            compressed_dz=list(compressed_dz),
            direct_dz=os.environ.get("MEGA_MOE_FP8_COMPRESSED_DZ_WGRAD") == "direct",
            dz_stream=0 if dz_side is None else dz_side.cuda_stream,
            packed_dy=list(packed_dy), packed_dz=list(packed_dz), compact_dz=compact_dz,
            inline_dz_threads=inline_dz_threads,
            dz_peak_mode=int(os.environ.get("MEGA_MOE_FP8_COMPACT_DZ_BLOCK_PEAK", "0")) if inline_dz_threads else 0,
            packed_scales={torch.uint8: 1, torch.bfloat16: 2}.get(packed_x[2].dtype, 0) if packed_x else 0,
            first_projection_only=bf16_fc2, dense_bf16_dy=dense_bf16_dy and not bf16_fc2,
            **token_wgrad_repack_options(), **options,
        )
    if pack_stream is not None:
        for tensor in (*first, *second, *(compressed or ()), *packed_x, options["scale_table"]):
            if tensor is not None:
                tensor.record_stream(pack_stream)
        stream.wait_stream(pack_stream)
        for tensor in (offsets, a1, sa1, b1, sb1):
            tensor.record_stream(stream)
    if dz_side is not None:
        for tensor in (*compressed_dz, first[4], second[4], offsets, a1, sa1):
            tensor.record_stream(dz_side)
        dz_ready = dz_side.record_event()
    for tensor in packed_dz:
        tensor.record_stream(stream)
    if bf16_fc2:
        launch_weight_gradient(a1, sa1, b1, sb1, table1, offsets, first[0].size(1), first[1].size(1), 1, stream)
        if not second_projection_first:
            if combine_ready is not None:
                combine_ready.record(stream)
            accumulate_bf16(segments, table1, table2, fc2_only=True)
        return
    a2, sa2, b2, sb2 = second_pack
    projections = (
        (a1, sa1, b1, sb1, table1, first[0].size(1), first[1].size(1), 128 if compact_dz else 1),
        (a2, sa2, b2, sb2, table2, first[2].size(1), first[3].size(1), 128 if compact_dy else 1),
    )
    if second_projection_first:
        projections = projections[::-1]
    fc2_index = 0 if second_projection_first else 1
    factor_fc1 = not compact_dz and bool(panel_scales and packed_x) and os.environ.get("MEGA_MOE_FP8_FACTOR_FC1_X_SCALE") == "1"
    for index, (a, sa, b, sb, table, m, n, scale_rows) in enumerate(projections):
        if index != fc2_index or not fc2_queued:
            if packed_dy_ready is not None and index == fc2_index:
                stream.wait_event(packed_dy_ready)
            if index != fc2_index and dz_parts:
                for begin, end, ready in dz_parts:
                    stream.wait_event(ready)
                    launch_weight_gradient(a, sa, b, sb, table[begin:end], offsets[begin:end + 1],
                                           m, n, scale_rows, stream, factor_b_scale=factor_fc1)
            else:
                if index != fc2_index and dz_ready is not None:
                    stream.wait_event(dz_ready)
                launch_weight_gradient(a, sa, b, sb, table, offsets, m, n, scale_rows, stream,
                                       factor_b_scale=factor_fc1 and index != fc2_index)
        if index == 0 and combine_ready is not None:
            combine_ready.record(stream)
