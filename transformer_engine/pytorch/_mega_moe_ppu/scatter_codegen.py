"""Derive a scatter epilogue from the exact installed optimized DeepGEMM header."""
import hashlib
BASE_SHA='4b1bcfe5e6fadca9ffc26be449ebfd2b31a45cfe7726e0d598b7ac8ef2e13f67'

def render(text):
    if hashlib.sha256(text.encode()).hexdigest()!=BASE_SHA:raise ValueError('Unexpected optimized DeepGEMM grouped header')
    text=text.replace('  int stagger;  // cycles','  int const* D_rows;\n  int D_stride;\n  int stagger;  // cycles',1)
    begin=text.index('  static __device__ __forceinline__ void store(char* stage')
    end=text.index('\n};',begin)
    block=text[begin:end]
    old='float const (&acc)[kMmasM][kMmasN][8]) {'
    assert block.count(old)==1
    block=block.replace(old,'float const (&acc)[kMmasM][kMmasN][8], int const* row_map, int base_row, int d_stride) {')
    old='D + int64_t(row_base + r) * ldd + col0 + rd_vec * 8'
    assert block.count(old)==1
    block=block.replace(old,'D + int64_t(row_map[base_row + row_base + r]) * d_stride + col0 + rd_vec * 8')
    text=text[:begin]+block+text[end:]
    begin=text.index('} else if constexpr (EpiMode == 1) {')
    end=text.index('} else {',begin)
    block=text[begin:end]
    old='lane, p.D + int64_t(tile.row0) * p.N, p.N, tile.rows, accum);'
    assert block.count(old)==1
    block=block.replace(old,'lane, p.D, p.N, tile.rows, accum, p.D_rows, tile.row0, p.D_stride);')
    return text[:begin]+block+text[end:]
