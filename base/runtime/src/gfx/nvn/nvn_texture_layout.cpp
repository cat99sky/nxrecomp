// SPDX-License-Identifier: GPL-3.0-or-later
// Texture storage layout (family texture). Rules, from the builder:
//   * dimensions per target: 1D has height 1; arrays and cube arrays take their layer count from the depth field (cube = 6
//     faces, cube array = depth in faces); 3D has depth slices and one layer; 2D, rectangle and multisample have depth 1.
//   * levels = min(builder levels, floor(log2(largest dimension)) + 1), at least 1; multisample textures have one level.
//   * block-linear: tegra::compute_layout with GOB block height from the packaged layout (byte 0 as a log2, as smo-recomp
//     nvn_gl.c texb_layout / tex_layout does, only when it is 0..4) or else the console's rule for the level-0 block rows
//     (console_block_height: 1.5 times the rows, thresholds 16/32/64/128; the layout of the game's own TXTR data).
//     Automatic 3D layouts use a power-of-two depth capped at 16 GOBs.
//   * storage = layer stride * layers * samples. The layer stride is the untrimmed size of a layer: tegra trims the last
//     level of a 3D texture, but the game's buffers are the untrimmed size (47 of 47 3D textures checked, SURVEY section 3).
//   * alignment = 512 bytes for normal block-linear storage, 64 KiB for sparse and hardware-compressible kinds.
//   * texel buffer (NVN_TEXTURE_TARGET_BUFFER): width elements of the format in one row, never tiled, one level; storage = width * bytes.
//   * pitch-linear (NVN_TEXTURE_FLAGS_LINEAR): one level, pitch = builder stride, or the row size rounded up to 32 when the
//     stride is 0; storage = pitch * rows * depth * layers * samples; alignment 32 (128 for a linear render target).
// The rules are cross-checked in tests/gfx/test_nvn_texture.cpp against an independent GOB formula, tegra::compute_layout,
// and the survey's GPU buffer sizes. smo-recomp runtime/gfx/nvn_gl.c and tex_decode.h (GPL-3.0) were read for the packaged
// layout byte; Wonder docs/nvn/TILING.md (MIT) and runtime/src/nvn/nvn_texture_layout.cpp for the level and alignment rules.
// No code was copied.
#include "nvn_texture_layout.h"
#include "nxrt/log.h"

#include <algorithm>

#include <nvn/nvn.h>

namespace nxrt::nvn::be {
namespace {

uint64_t div_up(uint64_t a, uint64_t b) { return (a + b - 1) / b; }
uint64_t align_up(uint64_t a, uint64_t b) { return div_up(a, b) * b; }

// NVN1 rules adapted from seedds/nxnative 1897afa1bd5baba63e245ee06938b3d4dd9d1f7b,
// dm/gfx/nvn/nvn_tex.c (compressible_of, nvn_tex_storage_class, nvn_tex_layout,
// nvn_tex_data_size) and hle_nvn.c (pool tail handling). See LICENSE.nxnative.
bool is_depth_stencil(int f) { return f >= NVN_FORMAT_STENCIL8 && f <= NVN_FORMAT_DEPTH32F_STENCIL8; }

bool compressible(const TextureBuilderInfo& b, const FormatInfo* fmt) {
    if (!(b.flags & NVN_TEXTURE_FLAGS_COMPRESSIBLE) || !fmt || !fmt->bytes ||
        (b.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)) || b.target == NVN_TEXTURE_TARGET_BUFFER)
        return false;
    return is_depth_stencil(b.format) ||
           (fmt->block_w == 1 && fmt->block_h == 1 && (fmt->bytes == 4 || fmt->bytes == 8 || fmt->bytes == 16));
}

}  // namespace

int texture_storage_class(const TextureBuilderInfo& b) {
    if (b.target == NVN_TEXTURE_TARGET_BUFFER || (b.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)))
        return 0x100;
    const auto* fmt = format_info(b.format);
    if (!compressible(b, fmt)) return 0x1fe;
    const int ms = b.samples >= 8 ? 3 : b.samples >= 4 ? 2 : b.samples >= 2 ? 1 : 0;
    if (is_depth_stencil(b.format)) return 0x120 + (b.format - NVN_FORMAT_STENCIL8) * 4 + ms;
    return 0x140 + (fmt->bytes & 0x1f) * 4 + ms;
}

// Block height in GOBs of a 2D/array texture's level 0 when the game gives no packaged layout. The game copies TXTR data that was tiled
// for the console, so the rule has to be the console's (tegra_swizzle block_height_mip0, the rule retrotool tiles with): 1.5 times the
// block rows picks 1, 2, 4, 8 or 16 GOBs at 16, 32, 64 and 128. The smaller "smallest height that covers the rows" rule of
// tegra::default_gob_blocks_y gives the same storage size for every game texture but scrambles the texels of 263 of them (a
// 36x36 BC7 button icon has 9 block rows: 1 GOB here, 2 there, and the icon comes out as a broken half circle).
uint32_t console_block_height(uint32_t block_rows) {
    const uint32_t hh = block_rows + block_rows / 2;
    return hh >= 128 ? 16 : hh >= 64 ? 8 : hh >= 32 ? 4 : hh >= 16 ? 2 : 1;
}


uint64_t levels_for_storage_range(const TextureBuilderInfo& b, uint64_t off, uint64_t len) {
    return levels_for_storage_range(compute_texture_layout(b), off, len);
}

uint64_t levels_for_storage_range(const TexLayout& L, uint64_t off, uint64_t len) {
    if (!L.valid || !L.block_linear || L.levels == 0 || L.levels > 64) return ~0ull;   // no per-level layout: the caller copies every level
    const uint64_t end = off + len;
    uint64_t mask = 0;
    for (uint32_t i = 0; i < L.levels; ++i) {
        const tegra::LevelLayout& lv = L.layout.levels[i];
        for (uint32_t l = 0; l < L.layers; ++l) {
            const uint64_t lo = lv.tiled_offset + static_cast<uint64_t>(l) * L.layout.tiled_layer_stride;
            if (lo < end && lo + lv.tiled_size > off) { mask |= 1ull << i; break; }
        }
    }
    return mask;
}

bool sparse_tile_shape(int nvn_target, const FormatInfo* fmt, int out[3]) {
    if (!fmt || fmt->aspect != kAspectColor || fmt->bytes == 0) return false;
    if (nvn_target == NVN_TEXTURE_TARGET_BUFFER || nvn_target == NVN_TEXTURE_TARGET_2D_MULTISAMPLE || nvn_target == NVN_TEXTURE_TARGET_2D_MULTISAMPLE_ARRAY)
        return false;
    int w = 0, h = 0, d = 1;
    if (nvn_target == NVN_TEXTURE_TARGET_3D) {
        switch (fmt->bytes) {
            case 1: w = 64; h = 32; d = 32; break;
            case 2: w = 32; h = 32; d = 32; break;
            case 4: w = 32; h = 32; d = 16; break;
            case 8: w = 32; h = 16; d = 16; break;
            case 16: w = 16; h = 16; d = 16; break;
            default: return false;
        }
    } else {
        switch (fmt->bytes) {
            case 1: w = 256; h = 256; break;
            case 2: w = 256; h = 128; break;
            case 4: w = 128; h = 128; break;
            case 8: w = 128; h = 64; break;
            case 16: w = 64; h = 64; break;
            default: return false;
        }
    }
    out[0] = w * fmt->block_w;
    out[1] = h * fmt->block_h;
    out[2] = d;
    return true;
}

TexLayout compute_texture_layout(const TextureBuilderInfo& b) {
    TexLayout out;
    out.fmt = format_info(b.format);
    if (!out.fmt) return out;
    if (b.width <= 0 || b.height <= 0) return out;

    uint32_t w = static_cast<uint32_t>(b.width), h = static_cast<uint32_t>(b.height), d = 1, layers = 1;
    bool is3d = false, multisample = false, texel_buffer = false;
    const uint32_t depth_field = b.depth > 0 ? static_cast<uint32_t>(b.depth) : 0;
    switch (b.target) {
        case NVN_TEXTURE_TARGET_1D:
            h = 1;
            break;
        case NVN_TEXTURE_TARGET_2D:
        case NVN_TEXTURE_TARGET_RECTANGLE:
            break;
        case NVN_TEXTURE_TARGET_2D_MULTISAMPLE:
            multisample = true;
            break;
        case NVN_TEXTURE_TARGET_1D_ARRAY:
            layers = h;
            h = 1;
            break;
        case NVN_TEXTURE_TARGET_2D_ARRAY:
            if (!depth_field) return out;
            layers = depth_field;
            break;
        case NVN_TEXTURE_TARGET_2D_MULTISAMPLE_ARRAY:
            if (!depth_field) return out;
            multisample = true;
            layers = depth_field;
            break;
        case NVN_TEXTURE_TARGET_CUBEMAP:
            layers = 6;
            break;
        case NVN_TEXTURE_TARGET_CUBEMAP_ARRAY:
            if (!depth_field) return out;
            layers = depth_field;
            break;
        case NVN_TEXTURE_TARGET_3D:
            if (!depth_field) return out;
            is3d = true;
            d = depth_field;
            break;
        case NVN_TEXTURE_TARGET_BUFFER:   // a texel buffer: width elements in a row of buffer memory, no tiling, one level
            h = 1;
            texel_buffer = true;
            break;
        default:   // unknown targets have no texture layout
            return out;
    }

    const uint32_t maxdim = is3d ? std::max({w, h, d}) : std::max(w, h);
    uint32_t top = 1;
    while ((maxdim >> top) != 0) ++top;
    const uint32_t levels = multisample ? 1 : std::min<uint32_t>(static_cast<uint32_t>(std::max(1, b.levels)), top);
    const uint64_t samples = static_cast<uint64_t>(std::max(1, b.samples));

    const uint32_t bw = out.fmt->block_w, bh = out.fmt->block_h, bpb = out.fmt->bytes;
    const uint64_t blocks_x = div_up(w, bw), blocks_y = div_up(h, bh);
    out.levels = levels;
    out.layers = layers;

    out.block_linear = !(b.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)) && !texel_buffer;
    if (texel_buffer) {
        out.levels = 1;
        out.pitch = blocks_x * bpb;
        out.storage_size = out.pitch;
        out.alignment = bpb == 12 ? 4 : bpb;
        out.valid = true;
        return out;
    }
    if (!out.block_linear) {
        if (b.stride < 0 || (b.stride > 0 && static_cast<uint64_t>(b.stride) < blocks_x * bpb)) return out;
        out.levels = 1;
        out.alignment = (b.flags & NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET) ? 128 : 32;
        out.pitch = b.stride > 0 ? static_cast<uint64_t>(b.stride) : align_up(blocks_x * bpb, out.alignment);
        out.storage_size = out.pitch * h * d * layers * samples;
        out.valid = true;
        return out;
    }

    tegra::TextureDesc& ds = out.desc;
    ds.width = w;
    ds.height = h;
    ds.depth = d;
    ds.levels = levels;
    ds.layers = layers;
    ds.block_w = bw;
    ds.block_h = bh;
    ds.bytes_per_block = bpb;
    ds.linear_stride_align = 1;
    int tile[3] = {0, 0, 0};
    if (b.has_packaged_layout) {
        const unsigned gy = b.packaged_layout[0] & 15, gz = b.packaged_layout[0] >> 4;
        if (gy > 5 || gz > 5) return out;
        ds.gob_blocks_y = 1u << gy;
        ds.gob_blocks_z = is3d ? 1u << gz : 1;
        const unsigned width = b.packaged_layout[1] & 15;
        ds.packaged_width_gobs = width ? 1u << width : 0;
    } else if (is3d && (b.flags & NVN_TEXTURE_FLAGS_SPARSE) && sparse_tile_shape(b.target, out.fmt, tile) && tile[2] <= 16 && tile[1] / static_cast<int>(bh) >= 8) {
        // A sparse volume is cut into 64 KiB tiles; a tile is whole GOB blocks, so the block shape is the tile's: rows of GOBs of its height, as deep
        // as the tile (the lighting probe volumes of the game: 2 GOBs high, 16 deep for 8 and 16 byte blocks)
        ds.gob_blocks_y = static_cast<uint32_t>(tile[1] / static_cast<int>(bh)) / 8;
        ds.gob_blocks_z = static_cast<uint32_t>(tile[2]);
    } else if (is3d) {
        ds.gob_blocks_y = 1;
        const uint64_t z = d + uint64_t(d) / 2;
        ds.gob_blocks_z = z >= 16 ? 16 : z >= 8 ? 8 : z >= 4 ? 4 : z >= 2 ? 2 : 1;
    } else {
        uint32_t gy = console_block_height(static_cast<uint32_t>(blocks_y));
        // A sparse 2D texture is cut into 64 KiB tiles: a level that reaches a whole tile takes the tile's GOB width
        // as its physical row pitch and the tile's height as its block height (nxnative, t_sparse_layout.c: 384x384
        // DXT5 sparse is 32 GOB columns / 0x40000, plain is 24 / 0x30000); a level smaller than a tile keeps the
        // automatic block height. The layout test test_nvn_sparse_2d.cpp has the 15 recorded streamed sizes.
        if ((b.flags & NVN_TEXTURE_FLAGS_SPARSE) && !b.has_packaged_layout &&
            sparse_tile_shape(b.target, out.fmt, tile) && b.target != NVN_TEXTURE_TARGET_1D && b.target != NVN_TEXTURE_TARGET_1D_ARRAY) {
            ds.sparse_tile_width_gobs = (static_cast<uint32_t>(tile[0]) / bw) * bpb / 64;
        }
        ds.gob_blocks_y = gy;
        ds.gob_blocks_z = 1;
    }
    out.layout = tegra::compute_layout(ds);
    if (!out.layout.valid || out.layout.levels.empty()) return out;

    if ((b.flags & NVN_TEXTURE_FLAGS_MINIMAL_LAYOUT) && !(b.flags & NVN_TEXTURE_FLAGS_SPARSE) && !b.has_packaged_layout &&
        (ds.gob_blocks_y > 1 || ds.gob_blocks_z > 1)) {
        auto minimal = ds;
        minimal.gob_blocks_y = minimal.gob_blocks_z = 1;
        auto candidate = tegra::compute_layout(minimal);
        if (candidate.valid && candidate.tiled_layer_stride != out.layout.tiled_layer_stride) {
            ds = minimal;
            out.layout = std::move(candidate);
        }
    }
    out.storage_size = out.layout.tiled_layer_stride * layers * samples;
    out.alignment = 512;
    if (b.flags & NVN_TEXTURE_FLAGS_SPARSE) {   // whole 64 KiB tiles
        out.storage_size = align_up(out.storage_size, 0x10000);
        out.alignment = std::max<uint64_t>(out.alignment, 0x10000);
    }
    // Only round the entire allocation. Layer addresses and CPU-visible bytes
    // (including the reflection LUT fingerprints) must exclude trailing padding.
    if (compressible(b, out.fmt)) {
        out.alignment = 0x10000;
        out.tail_padding = align_up(out.storage_size, out.alignment) - out.storage_size;
        out.storage_size += out.tail_padding;
    }
    out.valid = true;
    return out;
}

}  // namespace nxrt::nvn::be
