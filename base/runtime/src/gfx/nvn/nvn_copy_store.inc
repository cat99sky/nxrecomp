// SPDX-License-Identifier: GPL-3.0-or-later
// Vulkan equivalent of nxnative 1897afa1 dm/gfx/nvn/nvn_mtl.m gsb_geom,
// gsb_store_buf, gsb_store and gsb_swz. A buffer upload can reuse the source
// bytes directly. For blits or aliases, sample the copied destination instead.
// The tiled storage is a buffer
// imported by nvn_gpu_pool, not a second CPU download of the image.
namespace {
struct CopyStoreParams {
    uint32_t at, words, dst_base, src_base;
    uint32_t x0, row_bytes, y0, rows;
    uint32_t z0, slices, row_gobs, block_rows;
    uint32_t gy, gz, pitch, src_pitch, src_slice;
};
struct CopyStorePipeline {
    VkDescriptorSetLayout sets{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    bool tried = false;
    void destroy() {
        if (pipeline) vkDestroyPipeline(vkdev(), pipeline, nullptr);
        if (layout) vkDestroyPipelineLayout(vkdev(), layout, nullptr);
        if (sets) vkDestroyDescriptorSetLayout(vkdev(), sets, nullptr);
        *this = {};
    }
    bool ready() {
        if (tried) return pipeline != VK_NULL_HANDLE;
        tried = true;
        const VkDescriptorSetLayoutBinding bindings[] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
        };
        VkDescriptorSetLayoutCreateInfo ds{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ds.bindingCount = 2;
        ds.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(vkdev(), &ds, nullptr, &sets) != VK_SUCCESS) return false;
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CopyStoreParams)};
        VkPipelineLayoutCreateInfo lc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        lc.setLayoutCount = lc.pushConstantRangeCount = 1;
        lc.pSetLayouts = &sets;
        lc.pPushConstantRanges = &range;
        if (vkCreatePipelineLayout(vkdev(), &lc, nullptr, &layout) != VK_SUCCESS) return false;
        static const uint32_t code[] = {
#include "nvn_copy_store_spv.inc"
        };
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = sizeof(code);
        sm.pCode = code;
        VkShaderModule module{};
        if (vkCreateShaderModule(vkdev(), &sm, nullptr, &module) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = module;
        ci.stage.pName = "main";
        ci.layout = layout;
        const VkResult result = vkCreateComputePipelines(vkdev(), VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline);
        vkDestroyShaderModule(vkdev(), module, nullptr);
        return result == VK_SUCCESS;
    }
};
CopyStorePipeline store_pipeline;
}  // namespace

bool tex_store_copy(Texture* t, Frame& f, const VkImageSubresourceLayers& sub, VkOffset3D offset, VkExtent3D extent,
                    const StoreSource* source) {
    TexGpu* g = t ? t->gpu : nullptr;
    if (!g || g->failed || g->depth || g->transcoded || !t->fmt || g->format != t->fmt->vk ||
        t->b.samples > 1 || !(g->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) || sub.mipLevel >= g->levels ||
        !sub.layerCount || sub.baseArrayLayer >= g->layers || sub.layerCount > g->layers - sub.baseArrayLayer ||
        !extent.width || !extent.height || !extent.depth || offset.x < 0 || offset.y < 0 || offset.z < 0) return false;
    // Only guest-backed textures. No scratch allocation for unmapped destinations.
    std::vector<VSeg> segments;
    if (t->vpool) {
        if (!virtual_segments(*t, segments) || segments.empty()) return false;
    } else if (t->mem && (t->b.pool || t->cpu_coherent)) {
        segments.push_back({0, t->mem, t->storage_size, {}});
    } else return false;
    const auto L = compute_texture_layout(t->b);
    if (!L.valid || L.layers != g->layers || sub.mipLevel >= L.levels) return false;
    const auto base = level_extent(g->base, sub.mipLevel);
    const uint32_t bw = t->fmt->block_w, bh = t->fmt->block_h, bpb = t->fmt->bytes;
    if (uint64_t(offset.x) + extent.width > base.width || uint64_t(offset.y) + extent.height > base.height ||
        uint64_t(offset.z) + extent.depth > base.depth || offset.x % bw || offset.y % bh) return false;
    const auto& limits = device().properties().limits;
    const uint64_t stride = L.block_linear ? L.layout.tiled_layer_stride : L.data_size() / L.layers;
    const auto* lv = L.block_linear ? &L.layout.levels[sub.mipLevel] : nullptr;
    const uint64_t span = lv ? lv->tiled_size : stride;
    if (span > UINT32_MAX || (!lv && base.depth != 1)) return false;
    CopyStoreParams p{};
    p.x0 = uint32_t(offset.x) / bw * bpb;
    p.y0 = uint32_t(offset.y) / bh;
    p.z0 = uint32_t(offset.z);
    p.row_bytes = uint32_t(div_up(extent.width, bw) * bpb);
    p.rows = uint32_t(div_up(extent.height, bh));
    p.slices = extent.depth;
    if (lv) {
        p.gy = lv->gob_blocks_y;
        p.gz = lv->gob_blocks_z;
        p.row_gobs = uint32_t(lv->tiled_row_gobs);
        p.block_rows = uint32_t(div_up(lv->blocks_y, p.gy * 8));
    } else p.pitch = uint32_t(L.pitch);
    const uint64_t layer_bytes = uint64_t(p.row_bytes) * p.rows * p.slices;
    const uint64_t bytes = (layer_bytes * sub.layerCount + 3) & ~3ull;
    if (!bytes || bytes > limits.maxStorageBufferRange || !store_pipeline.ready()) return false;
    // Each coordinate's contribution in tiled_address is monotone. Bound
    // the dispatch by the two corner words, even across sparse page holes.
    const auto address_of = [&](uint32_t x, uint32_t y, uint32_t z) -> uint64_t {
        return lv ? tegra::tiled_address(*lv, 1, x, y, z, 0) : uint64_t(y) * p.pitch + x;
    };
    const uint64_t first = address_of(p.x0, p.y0, p.z0) & ~3ull;
    const uint64_t last = (address_of(p.x0 + p.row_bytes - 1, p.y0 + p.rows - 1, p.z0 + p.slices - 1) + 4) & ~3ull;
    if (first >= last || last > span) return false;
    const uint64_t alignment = std::max<uint64_t>(4, limits.minStorageBufferOffsetAlignment);
    VkDescriptorBufferInfo input{};
    uint32_t bias = 0;
    if (source && source->ref.ok && source->bytes <= limits.maxStorageBufferRange &&
        source->row_stride <= UINT32_MAX && source->image_stride <= UINT32_MAX) {
        const uint64_t pad = source->ref.offset % alignment;
        const uint64_t size = (pad + source->bytes + 3) & ~3ull;
        const uint64_t src = source->address - pad;
        // A source overlapping even a later destination layer needs a snapshot.
        // Include the partial first/last word read by the byte-mask shader.
        bool alias = false;
        for (const auto& seg : segments) {
            const uint64_t dst = reinterpret_cast<uint64_t>(seg.ptr);
            if (src < dst + seg.len && dst < src + size) { alias = true; break; }
        }
        if (!alias && size <= limits.maxStorageBufferRange && size - pad <= source->ref.avail) {
            input = {source->ref.buffer, source->ref.offset - pad, size};
            bias = uint32_t(pad);
        }
    }
    const bool direct = input.buffer != VK_NULL_HANDLE;
    p.src_pitch = direct ? uint32_t(source->row_stride) : p.row_bytes;
    p.src_slice = direct ? uint32_t(source->image_stride) : p.row_bytes * p.rows;
    gfx::Buffer tmp;
    bool recorded = false;
    uint64_t dispatched = 0;
    for (uint32_t i = 0; i < sub.layerCount; ++i) {
        const uint64_t begin = (sub.baseArrayLayer + i) * stride + (lv ? lv->tiled_offset : 0);
        p.src_base = bias + i * p.src_slice;
        for (const auto& s : segments) {
            const uint64_t lo = std::max(s.at, begin + first), hi = std::min(s.at + s.len, begin + last);
            if (lo >= hi || ((lo | hi) & 3)) continue;
            const auto address = reinterpret_cast<uint64_t>(s.ptr + (lo - s.at));
            const auto br = resolve_buffer(address, hi - lo);
            if (!br.ok || (br.offset & 3)) continue;
            const auto pad = br.offset % alignment;
            if (pad + hi - lo > limits.maxStorageBufferRange) continue;
            const VkDescriptorSet set = f.alloc_set(store_pipeline.sets);
            if (!set) continue;
            if (!recorded && !direct) {
                if (device().create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                           gfx::MemoryUse::GpuOnly, &tmp, "NVN copy store") != VK_SUCCESS) return false;
                f.adopt_staging(tmp);
                VkBufferImageCopy r{};
                r.imageSubresource = sub;
                r.imageOffset = offset;
                r.imageExtent = extent;
                const auto old = g->layout;
                move_layout(f, *g, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                vkCmdCopyImageToBuffer(f.cb, g->img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, tmp.buffer, 1, &r);
                move_layout(f, *g, old);
                input = {tmp.buffer, 0, bytes};
            }
            if (!recorded) {
                memory_barrier(f.cb);
                vkCmdBindPipeline(f.cb, VK_PIPELINE_BIND_POINT_COMPUTE, store_pipeline.pipeline);
                recorded = true;
            }
            const VkDescriptorBufferInfo info[] = {input, {br.buffer, br.offset - pad, pad + hi - lo}};
            VkWriteDescriptorSet writes[2]{};
            for (uint32_t j = 0; j < 2; ++j) {
                writes[j].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[j].dstSet = set;
                writes[j].dstBinding = j;
                writes[j].descriptorCount = 1;
                writes[j].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[j].pBufferInfo = &info[j];
            }
            vkUpdateDescriptorSets(vkdev(), 2, writes, 0, nullptr);
            vkCmdBindDescriptorSets(f.cb, VK_PIPELINE_BIND_POINT_COMPUTE, store_pipeline.layout, 0, 1, &set, 0, nullptr);
            const uint64_t step = uint64_t(limits.maxComputeWorkGroupCount[0]) * 128 * 4;
            for (uint64_t at = lo; at < hi; at += step) {
                p.at = uint32_t(at - begin);
                p.words = uint32_t(std::min(step, hi - at) / 4);
                dispatched += p.words;
                p.dst_base = uint32_t((pad + at - lo) / 4);
                vkCmdPushConstants(f.cb, store_pipeline.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p);
                vkCmdDispatch(f.cb, (p.words + 127) / 128, 1, 1);
            }
            note_gpu_write(address, hi - lo, kWriteImageCopy);
            if (s.keep) f.defer([keep = s.keep] {});
        }
    }
    if (recorded) {
        (direct ? counters().store_direct : counters().store_staged).fetch_add(1, std::memory_order_relaxed);
        counters().store_words.fetch_add(dispatched, std::memory_order_relaxed);
        // Make the physical pages visible to later pool reads and host reads after the fence.
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(f.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
    }
    return recorded;
}
