"""Native blockscale-128 projection with one activation scale per feature panel."""

import ctypes
import fcntl
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import torch


COLLECTIVE = Path("cutlass/gemm/collective")
PROMOTION = COLLECTIVE / "ppu_promotion_with_scale_accumulation.hpp"
MAINLOOP = COLLECTIVE / "ppu_mma_aiu_multistage_with_scale.hpp"
GEMM = Path("deep_gemm/impls/fp8_gemm.cuh")
SCHEDULER_FLAGS = (
    "-ppu-patch-fence-ppu=false", "-wno-loop-miss-transform", "-ppu-simt-branch=false",
    "-ppu-fix-uninit=true", "-ppu-cg-to-kp1=true", "-ppu-blksync-nb-schedule-boundary=true",
    "-ppu-adjust-tsm-valu-war=13", "-ppu-reassign-subregs=true",
    "-ppu-pref-fma-reuse=true", "-ppu-pref-mma-reuse=true",
)


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected native FP8 header structure around {old!r}")
    return source.replace(old, new)


def generated_headers(root, ue8m0=False, bf16_scales=False, static_groups=None):
    sdk = root / "actlize_v1.0.0"
    promotion = (sdk / PROMOTION).read_text()
    marker = "  /// scale (multiply_add) the residue results"
    promotion = replace_once(promotion, marker, """  template<class EngineScale, class LayoutScale>
  CUTLASS_DEVICE
  void scale_with_common_left(const cute::Tensor<EngineScale, LayoutScale>& right,
                              ElementAccumulator left) {
    static_assert(size(LayoutAccum{}) == size(LayoutScale{}));
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size(accum_); ++i) {
      accum_(i) += accum_temp_(i) * (left * right(i));
    }
  }

""" + marker)
    mainloop = (sdk / MAINLOOP).read_text()
    start = mainloop.index("      if constexpr (IsAiuLoadSFA)", mainloop.index("auto copy_to_tsm"))
    end = mainloop.index("      if constexpr (IsAiuLoadSFB)", start)
    mainloop = mainloop[:start] + mainloop[end:]
    mainloop = replace_once(mainloop, "      copy(tCsSFA(_,_,_,make_coord(_0{}, _0{})), tCrSFA);\n", "")
    mainloop = replace_once(mainloop, "    auto preprocess_scale = [&]() {",
                             "    int scale_panel = 0;\n    auto preprocess_scale = [&]() {")
    start = mainloop.index("      if constexpr (ScaleMsPerTile", mainloop.index("auto preprocess_scale"))
    end = mainloop.index("    };", start)
    mainloop = mainloop[:start] + mainloop[end:]
    start = mainloop.index("      // Block scale the accumulators", mainloop.index("auto process_scale_and_copy"))
    end = mainloop.index("      copy(tCsSFB", start)
    mainloop = mainloop[:start] + """      if constexpr (ScaleNsPerTile == 1) {
        accumulation.scale(mainloop_params.ptr_scale_A[scale_panel++] * tCrSFB(_0{}));
      } else {
        accumulation.scale_with_common_left(tCrSFB, mainloop_params.ptr_scale_A[scale_panel++]);
      }

""" + mainloop[end:]
    mainloop = replace_once(mainloop, "      copy(tCsSFA(_,_,_,make_coord(k_idx, k_pipe_read)), tCrSFA);\n", "")
    gemm = (root / GEMM).read_text()
    pointer = "reinterpret_cast<const ElementScale*>(params.mainloop.ptr_scale_A) + offset_scalea;"
    if gemm.count(pointer) != 2:
        raise ValueError("Expected the common scale pointer in both FP8 scheduler specializations")
    gemm = gemm.replace(pointer, "reinterpret_cast<const ElementScale*>(params.mainloop.ptr_scale_A);")
    if ue8m0 or bf16_scales:
        mainloop = replace_once(mainloop, "return cute::make_tuple(gA, gB, gSFA, gSFB);",
                                "return cute::make_tuple(gA, gB, gSFA, gSFB, n_coord);")
        start = mainloop.index("      if constexpr (IsAiuLoadSFB)", mainloop.index("auto copy_to_tsm"))
        end = mainloop.index("    };", start)
        mainloop = mainloop[:start] + mainloop[end:]
        mainloop = replace_once(mainloop, "  struct SharedStorage\n  {",
                                "  struct SharedStorage\n  {\n    CUTE_ALIGNAS(128) cute::array<float, 128> combined_scale;")
        marker = "    auto copy_to_tsm ="
        mainloop = replace_once(mainloop, marker, """    static_assert(ScaleNsPerTile <= 4);
    const int scale_count = int(shape<1,1>(mainloop_params.layout_SFB));
    const auto combined_panel_scale = [&](int lane, int k_index) {
      const auto& layout = mainloop_params.layout_SFB;
      const int panel = int(get<4>(load_inputs)) * ScaleNsPerTile + lane;
      if (panel >= int(shape<0,1>(layout)) || k_index >= scale_count) return 0.f;
      const auto* a = reinterpret_cast<const uint8_t*>(mainloop_params.ptr_scale_A);
      const auto* b = reinterpret_cast<const uint8_t*>(mainloop_params.ptr_scale_B);
      const int64_t index = int64_t(panel) * int(stride<0,1>(layout)) +
                            int64_t(k_index) * int(stride<1,1>(layout));
      const unsigned lhs = a[k_index], rhs = b[index];
      const int sum = int(lhs) + int(rhs) - 127;
      if (lhs > 0 && lhs < 255 && rhs > 0 && rhs < 255 && sum > 0 && sum < 255)
        return __uint_as_float(unsigned(sum) << 23);
      const auto decode = [](unsigned e) {
        return __uint_as_float(e == 0 ? 0x00400000u : e == 255 ? 0x7fc00000u : e << 23);
      };
      return decode(lhs) * decode(rhs);
    };
    if (warp_idx == 1) {
      for (int i = thread_idx % 32; i < ScaleNsPerTile * scale_count; i += 32)
        storage.combined_scale[i] = combined_panel_scale(i / scale_count, i % scale_count);
    }
""" + marker)
        if bf16_scales:
            mainloop = mainloop.replace("reinterpret_cast<const uint8_t*>", "reinterpret_cast<const uint16_t*>")
            start_product = mainloop.index("      const int sum = int(lhs) + int(rhs) - 127;")
            end_product = mainloop.index("    };\n    if (warp_idx", start_product)
            mainloop = (mainloop[:start_product] +
                        "      return __uint_as_float(lhs << 16) * __uint_as_float(rhs << 16);\n" +
                        mainloop[end_product:])
        start = mainloop.index("    auto sfb_n_stride =")
        end = mainloop.index("    Tensor tCsSFA", start)
        mainloop = mainloop[:start] + """    const auto scale_layout = make_layout(
        make_shape(get<0>(TileShape{}), make_shape(Int<ScaleGranularityN>{}, Int<ScaleNsPerTile>{}), scale_count),
        make_stride(_0{}, make_stride(_0{}, scale_count), _1{}));
    Tensor sSFA_copy = make_tensor(cute::make_smem_ptr(storage.smem_SFA.data()), layout_sSFA_copy);
    Tensor sSFB_copy = make_tensor(cute::make_smem_ptr(storage.combined_scale.data()), scale_layout);
""" + mainloop[end:]
        mainloop = replace_once(mainloop, "copy(tCsSFB(_,_,_,make_coord(_0{}, _0{})), tCrSFB);",
                                "copy(tCsSFB(_,_,_,_0{}), tCrSFB);")
        mainloop = replace_once(mainloop, "copy(tCsSFB(_,_,_,make_coord(k_idx, k_pipe_read)), tCrSFB);",
                                "copy(tCsSFB(_,_,_,min(++scale_step, scale_count - 1)), tCrSFB);")
        mainloop = replace_once(mainloop, "    int scale_panel = 0;", "    int scale_step = 0;")
        mainloop = replace_once(mainloop, "mainloop_params.ptr_scale_A[scale_panel++] * tCrSFB(_0{})",
                                "tCrSFB(_0{})")
        mainloop = replace_once(mainloop,
                                "accumulation.scale_with_common_left(tCrSFB, mainloop_params.ptr_scale_A[scale_panel++]);",
                                "accumulation.scale_with_common_left(tCrSFB, 1.f);")
        if static_groups is not None:
            # A sentinel lets the last unused scale prefetch follow the same
            # register schedule as every interior iteration.
            mainloop = replace_once(mainloop, "const int scale_count = int(shape<1,1>(mainloop_params.layout_SFB));",
                                    f"constexpr int scale_count = {static_groups};")
            mainloop = replace_once(mainloop, "i < ScaleNsPerTile * scale_count; i += 32",
                                    "i < ScaleNsPerTile * (scale_count + 1); i += 32")
            mainloop = replace_once(mainloop, "combined_panel_scale(i / scale_count, i % scale_count)",
                                    "combined_panel_scale(i / (scale_count + 1), i % (scale_count + 1))")
            mainloop = replace_once(mainloop, "make_stride(_0{}, scale_count), _1{}));",
                                    "make_stride(_0{}, scale_count + 1), _1{}));")
            mainloop = replace_once(mainloop, "min(++scale_step, scale_count - 1)", "++scale_step")
        weight_pointer = "reinterpret_cast<const ElementScale*>(params.mainloop.ptr_scale_B) + offset_b / 128 / 128;"
        if gemm.count(weight_pointer) != 2:
            raise ValueError("Unexpected grouped FP8 weight scale pointer")
        scale_type = "uint16_t" if bf16_scales else "uint8_t"
        gemm = gemm.replace(weight_pointer, f"""reinterpret_cast<const ElementScale*>(
            reinterpret_cast<const {scale_type}*>(params.mainloop.ptr_scale_B) + offset_b / 128 / 128);""")
    return {PROMOTION: promotion, MAINLOOP: mainloop, GEMM: gemm}


@lru_cache(None)
def native_projection(root, out, n, k, experts, config, *, common, ue8m0=False,
                      bf16_scales=False, static_table=False):
    sms, bm, bn, bk, wm, wn, stages, smem = config
    if ue8m0 and bf16_scales:
        raise ValueError("Select only one compact projection scale format")
    if (ue8m0 or bf16_scales) and (not common or bn % 128 or k > 4096):
        raise ValueError("Packed projection requires broadcast activation scales and complete 128-wide weight panels")
    if k <= 512 or bk != 128:
        raise ValueError("The prototype only covers K>512 with 128-wide reduction tiles")
    source = f"""
#include <{GEMM}>
using Gemm = deep_gemm::Fp8Gemm<{n},{k},{bm},{bn},{bk},{wm},{wn},
    {smem[2]},{smem[1]},{experts},{stages},GemmType::GroupedNoPad>;

extern "C" int launch(void* activation, void* lhs_scale, void* weight, void* rhs_scale,
                      void* output, void* counts, void* tiles, int rows, void* stream) {{
    Gemm::run(static_cast<__ppu_bfloat16*>(output), static_cast<__hg_fp8_e4m3*>(activation),
              static_cast<__hg_fp8_e4m3*>(weight), static_cast<float*>(lhs_scale),
              static_cast<float*>(rhs_scale), static_cast<int*>(counts), static_cast<int*>(tiles),
              rows, (rows + {experts} - 1) / {experts}, static_cast<hggcStream_t>(stream), {sms}, {smem[0]});
    return hggcGetLastError();
}}
"""
    if static_table and (not (ue8m0 or bf16_scales) or k > 2048 or k % 128):
        raise ValueError("Static projection scales require compact formats and supported reduction panels")
    overlays = generated_headers(root, ue8m0=ue8m0, bf16_scales=bf16_scales,
                                 static_groups=k // 128 if static_table else None) if common else {}
    digest = hashlib.sha256()
    for content in (source, str(root), *(overlays.values()), *SCHEDULER_FLAGS):
        digest.update(content.encode())
    compiler = Path("/usr/local/PPU_SDK/bin/hgcc")
    digest.update(str(compiler.resolve()).encode())
    digest.update(compiler.stat().st_mtime_ns.to_bytes(8, "little"))
    directory = out / digest.hexdigest()[:16]
    directory.mkdir(parents=True, exist_ok=True)
    binary = directory / "projection.so"
    with (directory / "compile.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not binary.exists():
            with tempfile.TemporaryDirectory(prefix="build-", dir=directory) as workdir:
                work = Path(workdir)
                path = work / "projection.cu"
                path.write_text(source)
                include = work / "include"
                for name, content in overlays.items():
                    header = include / name
                    header.parent.mkdir(parents=True, exist_ok=True)
                    header.write_text(content)
                command = [str(compiler), str(path), "-shared", "-x", "hg", "-arch=ppu_15",
                           "-std=c++17", "-DUSE_HGGC", "-DUSE_CLANG", "-DUSE_ACWRAPPER", "-O3", "-DNDEBUG",
                           "-Xcompiler", "-fPIC", "-ftemplate-depth=8192", "-I" + str(include),
                           "-I" + str(root), "-I" + str(root / "actlize_v1.0.0")]
                for flag in SCHEDULER_FLAGS:
                    command.extend(["-Xllvm", flag])
                temp = work / binary.name
                log_path = work / "compile.log"
                with log_path.open("w") as log:
                    completed = subprocess.run([*command, "-o", str(temp)], stdout=log, stderr=subprocess.STDOUT)
                if completed.returncode:
                    failure = directory / f"compile-{work.name}.log"
                    log_path.replace(failure)
                    raise RuntimeError(f"FP8 projection compilation failed. See {failure}")
                log_path.replace(directory / "compile.log")
                temp.replace(binary)
    library = ctypes.CDLL(str(binary))
    launch = library.launch
    launch.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int, ctypes.c_void_p]
    launch.restype = ctypes.c_int

    def run(activation, lhs_scale, weight, rhs_scale, output, counts, tiles):
        if ue8m0 and (lhs_scale.dtype != torch.uint8 or rhs_scale.dtype != torch.uint8):
            raise ValueError("Packed projection expects UE8M0 bytes")
        if bf16_scales and (lhs_scale.dtype != torch.bfloat16 or rhs_scale.dtype != torch.bfloat16):
            raise ValueError("Packed projection expects BF16 scales")
        arguments = (activation, lhs_scale, weight, rhs_scale, output, counts, tiles)
        status = launch(*(tensor.data_ptr() for tensor in arguments), activation.size(0),
                        torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"FP8 projection launch returned {status}")

    return run



def matmul(activation, scale, weight, weight_scale, counts):
    import deep_gemm
    from deep_gemm.jit_kernels.m_grouped_gemm_fp8 import GemmType, get_best_configs

    rows, k = activation.shape
    experts, n, _ = weight.shape
    result = activation.new_empty((rows, n), dtype=torch.bfloat16)
    if not rows:
        return result
    config = get_best_configs((rows + experts - 1) // experts, n, k, experts,
                              deep_gemm.get_num_sms(), gemm_type=GemmType.GroupedNoPad)
    selected = os.environ.get("MEGA_MOE_FP8_PANEL_PROJECTION_STAGES")
    if selected == "3" and config[1:7] == (192, 256, 128, 48, 64, 4):
        from deep_gemm.jit_kernels.gemm_fp8 import get_smem_config

        config = (*config[:6], 3, get_smem_config(3, k, config[1], config[2], config[3]))
    config = (*config[:-1], tuple(config[-1]))
    block_m = config[1]
    blocks = experts + (rows + block_m - experts) // block_m
    tiles = torch.empty(blocks * 4, device=counts.device, dtype=torch.int32)
    root = Path(deep_gemm.__file__).resolve().parent / "include"
    cache = Path(os.environ.get("MEGA_MOE_FP8_CACHE", Path.home() / ".cache/mega_moe_fp8"))
    if scale.dtype != weight_scale.dtype:
        raise ValueError("Projection scale formats must match")
    bf16_scales = scale.dtype == torch.bfloat16
    static_table = (
        bf16_scales and n in (512, 1024) and k == 2048
        and os.environ.get("MEGA_MOE_FP8_BF16_STATIC_PROJECTION") == "1"
    )
    run = native_projection(root, cache.resolve(), n, k, experts, config, common=True,
                            ue8m0=scale.dtype == torch.uint8, bf16_scales=bf16_scales, static_table=static_table)
    run(activation, scale, weight, weight_scale, result, counts, tiles)
    return result
