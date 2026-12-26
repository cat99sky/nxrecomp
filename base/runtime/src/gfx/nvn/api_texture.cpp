// SPDX-License-Identifier: GPL-3.0-or-later
// NVNtexture entry points (family texture, S4d): initialize and finalize, getters, the storage queries of the builder,
// and texel access (WriteTexels, ReadTexels, Flush, Invalidate). A texture is a host object (be::Texture) bound to its guest
// object; its storage is the game's memory inside a pool (be::MemoryPool::base + offset), in the block-linear layout of
// nvn_texture_layout.cpp. Texel access untiles the selected level into a scratch buffer, copies the region and tiles the
// level back (tegra::untile_level / tile_level). Correct first, not fast.
// Not implemented here (no NVN signature in sigs.txt, so skipped): nvnTextureBuilderGetDevice,
// nvnTextureBuilderGetPackagedTextureLayout, nvnTextureBuilderGetRawStorageClass, nvnTextureGetRawStorageClass.
// Debug labels are accepted and dropped (be::Texture has no label field).
// Packaged layout handling: smo-recomp runtime/gfx/nvn_gl.c (GPL-3.0), layout/defaults checked, no code copied.
#include <algorithm>
#include <atomic>
#include <cstring>
#include <vector>

#include "nxrt/log.h"

#include "nvn_core.h"
#include "nvn_gpu.h"
#include "nvn_impl.h"
#include "nvn_texture_layout.h"
#include "nxrt/gauge.h"

namespace nxrt::nvn {
namespace {

using be::MemoryPool;
using be::Texture;
using be::TexLayout;
namespace gpu = be::gpu;

std::atomic<uint32_t> g_texture_id{1};   // texture ids when the builder names no device

// Texture counts (nxrt/gauge.h). A texture is live from its Initialize to its Finalize; created counts every texture object ever made.
nxrt::GaugeCounter g_textures("nvn.textures");
nxrt::GaugeCounter g_textures_created("nvn.textures_created");

Texture* tex_of(const void* guest) { return be::host_of<Texture>(guest); }

uint64_t div_up(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

uint32_t next_texture_id(const NVNdevice* device) {
    if (be::Device* d = be::host_of<be::Device>(device)) return d->next_texture_id.fetch_add(1);
    return g_texture_id.fetch_add(1);
}

bool select_level_layer(const TexLayout& L, const NVNtextureView* view, uint32_t& level, uint32_t& layer) {
    int lvl = 0, lay = 0;
    if (view) {
        const TextureViewInfo v = decode(view);
        if (v.has_levels) lvl = v.min_level;
        if (v.has_layers) lay = v.min_layer;
    }
    if (lvl < 0 || lay < 0 || static_cast<uint32_t>(lvl) >= L.levels || static_cast<uint32_t>(lay) >= L.layers) return false;
    level = static_cast<uint32_t>(lvl);
    layer = static_cast<uint32_t>(lay);
    return true;
}

uint64_t linear_layer_bytes(const TextureBuilderInfo& b, const TexLayout& L) {
    const uint64_t rows = b.target == NVN_TEXTURE_TARGET_1D_ARRAY ? 1 : b.height;
    const uint64_t depth = b.target == NVN_TEXTURE_TARGET_3D ? static_cast<uint64_t>(b.depth) : 1;
    return L.pitch * rows * depth;
}

struct Target {
    Texture* t = nullptr;
    TexLayout L;
    uint32_t level = 0, layer = 0;
    bool ok = false;
    bool is3d() const { return t && t->b.target == NVN_TEXTURE_TARGET_3D; }
};

Target resolve(const NVNtexture* texture, const NVNtextureView* view) {
    Target r;
    r.t = tex_of(texture);
    if (!r.t || !r.t->mem) return r;
    r.L = be::compute_texture_layout(r.t->b);
    if (!r.L.valid) return r;
    r.ok = select_level_layer(r.L, view, r.level, r.layer);
    return r;
}

// The region lies inside the selected level, and a compressed texture's region starts on a block boundary. The z range is
// relative to the view for array and cube faces.
bool region_ok(const Target& r, const NVNcopyRegion& g) {
    const TextureBuilderInfo& b = r.t->b;
    const uint64_t lw = std::max<uint32_t>(1u, static_cast<uint32_t>(b.width) >> r.level);
    const uint64_t lh = b.target == NVN_TEXTURE_TARGET_1D_ARRAY ? 1u : std::max<uint32_t>(1u, static_cast<uint32_t>(b.height) >> r.level);
    if (g.xoffset < 0 || g.yoffset < 0 || g.width <= 0 || g.height <= 0) return false;
    if (static_cast<uint64_t>(g.xoffset) + static_cast<uint64_t>(g.width) > lw) return false;
    if (static_cast<uint64_t>(g.yoffset) + static_cast<uint64_t>(g.height) > lh) return false;
    if (g.xoffset % r.L.fmt->block_w || g.yoffset % r.L.fmt->block_h) return false;
    const uint64_t slices = r.is3d() ? std::max<uint32_t>(1, b.depth >> r.level) : r.L.layers - r.layer;
    return g.zoffset >= 0 && g.depth > 0 && uint64_t(g.zoffset) + uint64_t(g.depth) <= slices;
}

void tight_strides(const Target& r, const NVNcopyRegion& g, int64_t& row, int64_t& image) {
    row = static_cast<int64_t>(div_up(g.width, r.L.fmt->block_w)) * r.L.fmt->bytes;
    image = row * static_cast<int64_t>(div_up(g.height, r.L.fmt->block_h));
}

void write_block_linear(const Target& r, const NVNcopyRegion& g, const uint8_t* src, int64_t row, int64_t image) {
    const tegra::LevelLayout& lv = r.L.layout.levels[r.level];
    const uint32_t bw = r.L.fmt->block_w, bh = r.L.fmt->block_h, bpb = r.L.fmt->bytes;
    const uint32_t bx0 = static_cast<uint32_t>(g.xoffset / bw), by0 = static_cast<uint32_t>(g.yoffset / bh);
    const uint32_t nbx = static_cast<uint32_t>(div_up(g.width, bw)), nby = static_cast<uint32_t>(div_up(g.height, bh));
    const uint32_t z0 = r.is3d() ? static_cast<uint32_t>(g.zoffset) : 0, nz = r.is3d() ? static_cast<uint32_t>(g.depth) : 1;
    uint8_t* tiled = r.t->mem + r.layer * r.L.layout.tiled_layer_stride + lv.tiled_offset;
    // Write only the blocks in the supplied rectangle. Retiling the entire mip
    // dirties unrelated guest pages and can invalidate GPU-resident neighbours.
    for (uint32_t z = 0; z < nz; ++z)
        for (uint32_t y = 0; y < nby; ++y) {
            const uint8_t* row_data = src + int64_t(z) * image + int64_t(y) * row;
            for (uint32_t x = 0; x < nbx; ++x) {
                if (16 % bpb == 0) {
                    const auto dest = tegra::tiled_address(lv, bpb, bx0 + x, by0 + y, z0 + z);
                    std::memcpy(tiled + dest, row_data + x * bpb, bpb);
                } else {
                    for (uint32_t byte = 0; byte < bpb; ++byte)
                        tiled[tegra::tiled_address(lv, bpb, bx0 + x, by0 + y, z0 + z, byte)] = row_data[x * bpb + byte];
                }
            }
        }
}

void read_block_linear(const Target& r, const NVNcopyRegion& g, uint8_t* dst, int64_t row, int64_t image) {
    const tegra::LevelLayout& lv = r.L.layout.levels[r.level];
    const uint32_t bw = r.L.fmt->block_w, bh = r.L.fmt->block_h, bpb = r.L.fmt->bytes;
    const uint32_t bx0 = static_cast<uint32_t>(g.xoffset / bw), by0 = static_cast<uint32_t>(g.yoffset / bh);
    const uint32_t nbx = static_cast<uint32_t>(div_up(g.width, bw)), nby = static_cast<uint32_t>(div_up(g.height, bh));
    const uint32_t z0 = r.is3d() ? static_cast<uint32_t>(g.zoffset) : 0, nz = r.is3d() ? static_cast<uint32_t>(g.depth) : 1;
    const uint64_t slice = static_cast<uint64_t>(lv.linear_row_stride) * lv.blocks_y;

    const uint8_t* tiled = r.t->mem + r.layer * r.L.layout.tiled_layer_stride + lv.tiled_offset;
    std::vector<uint8_t> lin(lv.linear_slice_size);
    tegra::untile_level(r.L.desc, lv, tiled, lin.data());
    for (uint32_t z = 0; z < nz; ++z)
        for (uint32_t y = 0; y < nby; ++y) {
            const uint8_t* s = lin.data() + (z0 + z) * slice + static_cast<uint64_t>(by0 + y) * lv.linear_row_stride + uint64_t(bx0) * bpb;
            uint8_t* d = dst + static_cast<int64_t>(z) * image + static_cast<int64_t>(y) * row;
            std::memcpy(d, s, static_cast<size_t>(nbx) * bpb);
        }
}

void write_linear(const Target& r, const NVNcopyRegion& g, const uint8_t* src, int64_t row, int64_t image) {
    const TextureBuilderInfo& b = r.t->b;
    const uint64_t bpb = r.L.fmt->bytes, pitch = r.L.pitch;
    const uint64_t rows = div_up(static_cast<uint64_t>(b.height), r.L.fmt->block_h);
    const uint32_t bw = r.L.fmt->block_w, bh = r.L.fmt->block_h;
    const uint64_t bx0 = static_cast<uint64_t>(g.xoffset) / bw, by0 = static_cast<uint64_t>(g.yoffset) / bh;
    const uint64_t nbx = div_up(g.width, bw), nby = div_up(g.height, bh);
    const uint32_t z0 = r.is3d() ? static_cast<uint32_t>(g.zoffset) : 0, nz = r.is3d() ? static_cast<uint32_t>(g.depth) : 1;
    uint8_t* base = r.t->mem + r.layer * linear_layer_bytes(b, r.L);
    for (uint32_t z = 0; z < nz; ++z)
        for (uint32_t y = 0; y < nby; ++y) {
            uint8_t* d = base + (z0 + z) * rows * pitch + (by0 + y) * pitch + bx0 * bpb;
            std::memcpy(d, src + static_cast<int64_t>(z) * image + static_cast<int64_t>(y) * row, nbx * bpb);
        }
}

void read_linear(const Target& r, const NVNcopyRegion& g, uint8_t* dst, int64_t row, int64_t image) {
    const TextureBuilderInfo& b = r.t->b;
    const uint64_t bpb = r.L.fmt->bytes, pitch = r.L.pitch;
    const uint64_t rows = div_up(static_cast<uint64_t>(b.height), r.L.fmt->block_h);
    const uint32_t bw = r.L.fmt->block_w, bh = r.L.fmt->block_h;
    const uint64_t bx0 = static_cast<uint64_t>(g.xoffset) / bw, by0 = static_cast<uint64_t>(g.yoffset) / bh;
    const uint64_t nbx = div_up(g.width, bw), nby = div_up(g.height, bh);
    const uint32_t z0 = r.is3d() ? static_cast<uint32_t>(g.zoffset) : 0, nz = r.is3d() ? static_cast<uint32_t>(g.depth) : 1;
    const uint8_t* base = r.t->mem + r.layer * linear_layer_bytes(b, r.L);
    for (uint32_t z = 0; z < nz; ++z)
        for (uint32_t y = 0; y < nby; ++y) {
            const uint8_t* s = base + (z0 + z) * rows * pitch + (by0 + y) * pitch + bx0 * bpb;
            std::memcpy(dst + static_cast<int64_t>(z) * image + static_cast<int64_t>(y) * row, s, nbx * bpb);
        }
}

template<class Fn>
void texel_slices(const Target& r, const NVNcopyRegion& g, int64_t image, Fn transfer) {
    if (r.is3d()) {
        transfer(r, g, int64_t{0});
        return;
    }
    Target slice = r;
    NVNcopyRegion rect = g;
    rect.zoffset = 0;
    rect.depth = 1;
    for (int z = 0; z < g.depth; ++z) {
        slice.layer = r.layer + g.zoffset + z;
        transfer(slice, rect, z * image);
    }
}

void write_texels(const Target& r, const NVNcopyRegion& g, const uint8_t* src, int64_t row, int64_t image) {
    gpu::preserve_texture_level(r.t, r.level);
    texel_slices(r, g, image, [&](const Target& slice, const NVNcopyRegion& rect, int64_t offset) {
        if (r.L.block_linear) {
            write_block_linear(slice, rect, src + offset, row, image);
            const auto& lv = r.L.layout.levels[r.level];
            texture_note_cpu_write(r.t, slice.layer * r.L.layout.tiled_layer_stride + lv.tiled_offset, lv.tiled_size);
        } else {
            write_linear(slice, rect, src + offset, row, image);
            const auto len = linear_layer_bytes(r.t->b, r.L);
            texture_note_cpu_write(r.t, slice.layer * len, len);
        }
    });
    be::tev(r.t, "write_texels");
    be::tx_mark("tx.write", r.t);
    r.t->cpu_dirty.store(true);
    gpu::mark_texture_cpu_dirty(r.t);
}

void read_texels(const Target& r, const NVNcopyRegion& g, uint8_t* dst, int64_t row, int64_t image) {
    gpu::preserve_texture_level(r.t, r.level);
    texel_slices(r, g, image, [&](const Target& slice, const NVNcopyRegion& rect, int64_t offset) {
        if (r.L.block_linear) read_block_linear(slice, rect, dst + offset, row, image);
        else read_linear(slice, rect, dst + offset, row, image);
    });
}

NVNboolean nvnTextureInitialize(NVNtexture* texture, const NVNtextureBuilder* builder) {
    if (!texture || !builder) return 0;
    const TextureBuilderInfo info = decode(builder);
    const TexLayout L = be::compute_texture_layout(info);
    if (!L.valid) return 0;
    MemoryPool* pool = be::host_of<MemoryPool>(info.pool);
    if (!pool) return 0;
    uint64_t allocation = L.storage_size;
    if (!pool->is_virtual) {
        if (info.offset < 0 || static_cast<uint64_t>(info.offset) > pool->size) return 0;
        const uint64_t available = pool->size - static_cast<uint64_t>(info.offset);
        if (available < L.data_size()) return 0;
        if (available < allocation) allocation = L.data_size();
    }

    Texture* t = new Texture();
    t->b = info;
    t->fmt = L.fmt;
    t->mem = (pool->base && !pool->is_virtual) ? pool->base + info.offset : nullptr;
    if (pool->is_virtual) {
        t->vpool = be::Ref<MemoryPool>::share(pool);
        t->voffset = static_cast<uint64_t>(std::max<ptrdiff_t>(0, info.offset));
    }
    t->storage_size = L.data_size();
    t->allocation_size = allocation;
    t->block_linear = L.block_linear;
    t->block_height_gobs = L.block_linear ? L.layout.levels[0].gob_blocks_y : 0;
    t->is_display = (info.flags & NVN_TEXTURE_FLAGS_DISPLAY) != 0;
    t->cpu_coherent = t->mem && (pool->flags & NVN_MEMORY_POOL_FLAGS_CPU_UNCACHED) && !(pool->flags & NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS);
    t->levels = L.levels;
    t->layers = L.layers;
    t->id = next_texture_id(info.device);
    g_textures_created.add(1);
    const bool was_live = tex_of(texture) != nullptr;

    if (Texture* old = tex_of(texture)) {
        be::texture_registry_remove(old);
        be::texture_registry_remove_virtual(old);
        old->destroyed.store(true);
        gpu::release_texture_gpu(old);
    }
    be::bind_guest(texture, t);
    if (!was_live) g_textures.add(1);
    be::texture_registry_add(t);
    be::texture_registry_add_virtual(t);
    be::tev(t, "init", static_cast<uint64_t>(info.offset), t->storage_size);
    be::tx_mark("tx.init", t);
    be::g_tex_scan_epoch.fetch_add(1, std::memory_order_relaxed);
    return 1;
}

void nvnTextureFinalize(NVNtexture* texture) {
    Texture* t = tex_of(texture);
    if (!t) return;
    be::tev(t, "finalize");
    t->destroyed.store(true);
    gpu::release_texture_gpu(t);
    be::texture_registry_remove(t);
    be::texture_registry_remove_virtual(t);
    g_textures.sub(1);
    be::unbind_guest(texture);
}

void nvnTextureSetDebugLabel(NVNtexture* texture, const char* label) {
    (void)texture;
    (void)label;
}

size_t nvnTextureGetZCullStorageSize(const NVNtexture* texture) {
    (void)texture;
    return 0;
}

NVNstorageClass nvnTextureGetStorageClass(const NVNtexture* texture) {
    const auto* t = tex_of(texture);
    return t ? be::texture_storage_class(t->b) : 0;
}

ptrdiff_t nvnTextureGetViewOffset(const NVNtexture* texture, const NVNtextureView* view) {
    Texture* t = tex_of(texture);
    if (!t) return 0;
    const TexLayout L = be::compute_texture_layout(t->b);
    if (!L.valid) return 0;
    uint32_t level = 0, layer = 0;
    if (!select_level_layer(L, view, level, layer)) {
        // Fix (2026-11-24, Yoshi): a per-level size table is built by differencing the view offsets of
        // consecutive levels, so the caller asks for ONE LEVEL PAST THE LAST to get the end of the
        // texture. Returning 0 there made the last table entry 0 - offset(last level) = -0xA00, which
        // UE4's pool allocator aligned up to 4 GiB (BinnedAllocFromOS) and then asserted. The end
        // offset is well defined: the levels before it sum to the texture's storage size.
        // level == levels, layer 0: the texture's end. Any other rejected pair keeps answering 0.
        int lvl = 0, lay = 0;
        if (view) {
            const TextureViewInfo v = decode(view);
            if (v.has_levels) lvl = v.min_level;
            if (v.has_layers) lay = v.min_layer;
        }
        if (lvl == static_cast<int>(L.levels) && lay == 0 && L.layers >= 1) {
            static int logged = 0;
            if (logged++ < 8)
                NXLOG_I("nvn", "GetViewOffset level==levels (%u): returning the texture end %llu",
                        L.levels, (unsigned long long)L.data_size());
            return static_cast<ptrdiff_t>(L.data_size());
        }
        return 0;
    }
    if (!L.block_linear) return static_cast<ptrdiff_t>(layer * linear_layer_bytes(t->b, L));
    return static_cast<ptrdiff_t>(L.layout.levels[level].tiled_offset + layer * L.layout.tiled_layer_stride);
}

NVNtextureFlags nvnTextureGetFlags(const NVNtexture* texture) {
    Texture* t = tex_of(texture);
    return static_cast<NVNtextureFlags>(t ? t->b.flags : 0);
}

NVNtextureTarget nvnTextureGetTarget(const NVNtexture* texture) {
    Texture* t = tex_of(texture);
    return static_cast<NVNtextureTarget>(t ? t->b.target : 0);
}

int nvnTextureGetWidth(const NVNtexture* texture) {
    Texture* t = tex_of(texture);
    return t ? t->b.width : 0;
}

int nvnTextureGetHeight(const NVNtexture* texture) {
    Texture* t = tex_of(texture);
    return t ? t->b.height : 0;
}

int nvnTextureGetDepth(const NVNtexture* texture) {
    Texture* t = tex_of(texture);
    return t ? t->b.depth : 0;
}

int nvnTextureGetLevels(const NVNtexture* texture) {
    Texture* t = tex_of(texture);
    return t ? static_cast<int>(t->levels) : 0;
}

NVNformat nvnTextureGetFormat(const NVNtexture* texture) {
    Texture* t = tex_of(texture);
    return static_cast<NVNformat>(t ? t->b.format : 0);
}

int nvnTextureGetSamples(const NVNtexture* texture) {
    Texture* t = tex_of(texture);
    return t ? t->b.samples : 0;
}

void nvnTextureGetSwizzle(const NVNtexture* texture, NVNtextureSwizzle* r, NVNtextureSwizzle* g, NVNtextureSwizzle* bl,
                          NVNtextureSwizzle* a) {
    Texture* t = tex_of(texture);
    const int s[4] = {t ? t->b.swizzle[0] : 0, t ? t->b.swizzle[1] : 0, t ? t->b.swizzle[2] : 0, t ? t->b.swizzle[3] : 0};
    if (r) *r = static_cast<NVNtextureSwizzle>(s[0]);
    if (g) *g = static_cast<NVNtextureSwizzle>(s[1]);
    if (bl) *bl = static_cast<NVNtextureSwizzle>(s[2]);
    if (a) *a = static_cast<NVNtextureSwizzle>(s[3]);
}

NVNtextureDepthStencilMode nvnTextureGetDepthStencilMode(const NVNtexture* texture) {
    Texture* t = tex_of(texture);
    return static_cast<NVNtextureDepthStencilMode>(t ? t->b.depth_stencil_mode : 0);
}

ptrdiff_t nvnTextureGetStride(const NVNtexture* texture) {
    Texture* t = tex_of(texture);
    return t ? t->b.stride : 0;
}

NVNtextureAddress nvnTextureGetTextureAddress(const NVNtexture* texture) {
    Texture* t = tex_of(texture);
    if (!t) return 0;
    const MemoryPool* pool = be::host_of<MemoryPool>(t->b.pool);
    return pool ? pool->gpu_base + static_cast<uint64_t>(t->b.offset) : 0;
}

void fill_sparse_layout(const TextureBuilderInfo& b, NVNtextureSparseTileLayout* layout) {
    if (!layout) return;
    std::memset(layout, 0, sizeof *layout);
    int shape[3];
    if (!be::sparse_tile_shape(b.target, format_info(b.format), shape)) return;
    layout->tileWidth = shape[0];
    layout->tileHeight = shape[1];
    layout->tileDepth = shape[2];
}

void nvnTextureGetSparseTileLayout(const NVNtexture* texture, NVNtextureSparseTileLayout* layout) {
    const Texture* t = tex_of(texture);
    if (!t) {
        if (layout) std::memset(layout, 0, sizeof *layout);
        return;
    }
    fill_sparse_layout(t->b, layout);
}

void nvnTextureWriteTexels(const NVNtexture* texture, const NVNtextureView* view, const NVNcopyRegion* region, const void* data) {
    if (!region || !data) return;
    const Target r = resolve(texture, view);
    if (!r.ok || !region_ok(r, *region)) return;
    int64_t row = 0, image = 0;
    tight_strides(r, *region, row, image);
    write_texels(r, *region, static_cast<const uint8_t*>(data), row, image);
}

void nvnTextureWriteTexelsStrided(const NVNtexture* texture, const NVNtextureView* view, const NVNcopyRegion* region, const void* data,
                                  ptrdiff_t row_stride, ptrdiff_t image_stride) {
    if (!region || !data) return;
    const Target r = resolve(texture, view);
    if (!r.ok || !region_ok(r, *region)) return;
    int64_t tight_row, tight_image;
    tight_strides(r, *region, tight_row, tight_image);
    if (!row_stride) row_stride = tight_row;
    if (!image_stride) image_stride = row_stride * static_cast<int64_t>(div_up(region->height, r.L.fmt->block_h));
    write_texels(r, *region, static_cast<const uint8_t*>(data), row_stride, image_stride);
}

void nvnTextureReadTexels(const NVNtexture* texture, const NVNtextureView* view, const NVNcopyRegion* region, void* out) {
    if (!region || !out) return;
    const Target r = resolve(texture, view);
    if (!r.ok || !region_ok(r, *region)) return;
    int64_t row = 0, image = 0;
    tight_strides(r, *region, row, image);
    read_texels(r, *region, static_cast<uint8_t*>(out), row, image);
}

void nvnTextureReadTexelsStrided(const NVNtexture* texture, const NVNtextureView* view, const NVNcopyRegion* region, void* out,
                                 ptrdiff_t row_stride, ptrdiff_t image_stride) {
    if (!region || !out) return;
    const Target r = resolve(texture, view);
    if (!r.ok || !region_ok(r, *region)) return;
    int64_t tight_row, tight_image;
    tight_strides(r, *region, tight_row, tight_image);
    if (!row_stride) row_stride = tight_row;
    if (!image_stride) image_stride = row_stride * static_cast<int64_t>(div_up(region->height, r.L.fmt->block_h));
    read_texels(r, *region, static_cast<uint8_t*>(out), row_stride, image_stride);
}

// Flush: the CPU wrote the storage, so the GPU image is uploaded again before its next use (the whole texture; the region is
// not narrowed). Invalidate: the GPU may have written the storage, so it is read back into the storage now.
void nvnTextureFlushTexels(const NVNtexture* texture, const NVNtextureView* view, const NVNcopyRegion* region) {
    (void)view;
    (void)region;
    Texture* t = tex_of(texture);
    if (!t || !t->mem) return;
    be::tev(t, "flush_texels");
    be::tx_mark("tx.flushtx", t);
    t->cpu_dirty.store(true);
    texture_note_cpu_write_all(t, false);
    gpu::mark_texture_cpu_dirty(t);
}

void nvnTextureInvalidateTexels(const NVNtexture* texture, const NVNtextureView* view, const NVNcopyRegion* region) {
    (void)view;
    (void)region;
    Texture* t = tex_of(texture);
    if (!t || !t->mem) return;
    gpu::download_texture(t);
}

const NVNmemoryPool* nvnTextureGetMemoryPool(const NVNtexture* texture) {
    Texture* t = tex_of(texture);
    return t ? t->b.pool : nullptr;
}

ptrdiff_t nvnTextureGetMemoryOffset(const NVNtexture* texture) {
    Texture* t = tex_of(texture);
    return t ? t->b.offset : 0;
}

int nvnTextureGetStorageSize(const NVNtexture* texture) {
    Texture* t = tex_of(texture);
    // Diagnostic (2026-11-24): the first queries of a texture's storage size, so a 0 (which the game would
    // turn into a negative "remaining" per-level size) is visible instead of inferred.
    if (t) {
        static int logged = 0;
        if (logged++ < 12)
            NXLOG_I("nvn", "TextureGetStorageSize -> %llu (levels %u, %ux%u)", (unsigned long long)t->allocation_size,
                    t->b.levels, t->b.width, t->b.height);
    }
    return t ? static_cast<int>(t->allocation_size) : 0;
}

// Same host object, or the same storage (address and size) with the same description and channel mapping. Layout libraries
// (agl) rebuild a capture texture on the same storage with a new swizzle and replace its registered descriptor only when this
// reports a difference; ignoring the swizzle kept the old mapping and drew those captures black (found by seedds/nxnative,
// docs/reference/rendering.md).
NVNboolean nvnTextureCompare(const NVNtexture* a, const NVNtexture* b) {
    Texture* x = tex_of(a);
    Texture* y = tex_of(b);
    if (!x || !y) return a == b ? 1 : 0;
    if (x == y) return 1;
    if (!x->mem || x->mem != y->mem || x->storage_size != y->storage_size) return 0;
    const TextureBuilderInfo& p = x->b;
    const TextureBuilderInfo& q = y->b;
    return (p.format == q.format && p.target == q.target && p.width == q.width && p.height == q.height && p.depth == q.depth &&
            p.levels == q.levels && p.samples == q.samples && p.depth_stencil_mode == q.depth_stencil_mode &&
            std::equal(p.swizzle, p.swizzle + 4, q.swizzle)) ? 1 : 0;
}

uint64_t nvnTextureGetDebugID(const NVNtexture* texture) {
    Texture* t = tex_of(texture);
    return t ? t->id : 0;
}

size_t nvnTextureBuilderGetStorageSize(const NVNtextureBuilder* builder) {
    if (!builder) return 0;
    const auto b = decode(builder);
    const TexLayout L = be::compute_texture_layout(b);
    // Diagnostic (2026-11-24): a storage size of 0 here makes the game's per-level size table underflow
    // (Yoshi: table[0..4] = 0x200 each, table[5] = 0xfffff600 = -5*0x200, so the entries sum to 0 mod 2^32,
    // which is what "remaining = total - used" gives when total is 0). Log the descriptor of every 0.
    if (!L.valid || L.storage_size == 0) {
        static int logged = 0;
        if (logged++ < 20) {
            NXLOG_W("nvn", "TextureBuilderGetStorageSize -> 0 (valid %d): target %d format %d %ux%ux%u levels %u samples %u",
                    L.valid ? 1 : 0, static_cast<int>(b.target), static_cast<int>(b.format),
                    b.width, b.height, b.depth, b.levels, b.samples);
        }
        return 0;
    }
    return static_cast<size_t>(L.storage_size);
}

size_t nvnTextureBuilderGetStorageAlignment(const NVNtextureBuilder* builder) {
    if (!builder) return 0;
    const TexLayout L = be::compute_texture_layout(decode(builder));
    return L.valid ? static_cast<size_t>(L.alignment) : 0;
}

NVNstorageClass nvnTextureBuilderGetStorageClass(const NVNtextureBuilder* builder) {
    return builder ? be::texture_storage_class(decode(builder)) : 0;
}

void nvnTextureBuilderGetSparseTileLayout(const NVNtextureBuilder* builder, NVNtextureSparseTileLayout* layout) {
    if (!builder) {
        if (layout) std::memset(layout, 0, sizeof *layout);
        return;
    }
    fill_sparse_layout(decode(builder), layout);
}

size_t nvnTextureBuilderGetZCullStorageSize(const NVNtextureBuilder* builder) {
    (void)builder;
    return 0;
}

}  // namespace

void register_api_texture() {
    NVN_REG(nvnTextureInitialize);
    NVN_REG(nvnTextureFinalize);
    NVN_REG(nvnTextureSetDebugLabel);
    NVN_REG(nvnTextureGetZCullStorageSize);
    NVN_REG(nvnTextureGetStorageClass);
    NVN_REG(nvnTextureGetViewOffset);
    NVN_REG(nvnTextureGetFlags);
    NVN_REG(nvnTextureGetTarget);
    NVN_REG(nvnTextureGetWidth);
    NVN_REG(nvnTextureGetHeight);
    NVN_REG(nvnTextureGetDepth);
    NVN_REG(nvnTextureGetLevels);
    NVN_REG(nvnTextureGetFormat);
    NVN_REG(nvnTextureGetSamples);
    NVN_REG(nvnTextureGetSwizzle);
    NVN_REG(nvnTextureGetDepthStencilMode);
    NVN_REG(nvnTextureGetStride);
    NVN_REG(nvnTextureGetTextureAddress);
    NVN_REG(nvnTextureGetSparseTileLayout);
    NVN_REG(nvnTextureWriteTexels);
    NVN_REG(nvnTextureWriteTexelsStrided);
    NVN_REG(nvnTextureReadTexels);
    NVN_REG(nvnTextureReadTexelsStrided);
    NVN_REG(nvnTextureFlushTexels);
    NVN_REG(nvnTextureInvalidateTexels);
    NVN_REG(nvnTextureGetMemoryPool);
    NVN_REG(nvnTextureGetMemoryOffset);
    NVN_REG(nvnTextureGetStorageSize);
    NVN_REG(nvnTextureCompare);
    NVN_REG(nvnTextureGetDebugID);
    NVN_REG(nvnTextureBuilderGetStorageSize);
    NVN_REG(nvnTextureBuilderGetStorageAlignment);
    NVN_REG(nvnTextureBuilderGetStorageClass);
    NVN_REG(nvnTextureBuilderGetSparseTileLayout);
    NVN_REG(nvnTextureBuilderGetZCullStorageSize);
}

}  // namespace nxrt::nvn

