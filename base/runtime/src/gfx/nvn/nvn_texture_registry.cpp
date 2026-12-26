// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

#include "nxrt/config.h"
#include "nxrt/ftrace.h"
#include "nxrt/gauge.h"
#include "nvn_debug.h"
#include "nvn_texdata.h"
#include "nvn_texture_layout.h"
#include "nxrt/log.h"
#include "nvn_format.h"
#include "nvn_gpu.h"

namespace nxrt::nvn::be {
namespace {
std::mutex g_mu;
std::multimap<uint64_t, Texture*> g_by_start;   // storage start -> texture
std::vector<Texture*> g_virtual;                // sparse textures
}  // namespace

void texture_registry_add(Texture* t) {
    if (!t || !t->mem) return;
    std::lock_guard<std::mutex> lk(g_mu);
    g_by_start.emplace(reinterpret_cast<uint64_t>(t->mem), t);
}

void texture_registry_remove(Texture* t) {
    if (!t || !t->mem) return;
    std::lock_guard<std::mutex> lk(g_mu);
    auto r = g_by_start.equal_range(reinterpret_cast<uint64_t>(t->mem));
    for (auto it = r.first; it != r.second; ++it)
        if (it->second == t) { g_by_start.erase(it); break; }
}

void tx_mark(const char* what, const Texture* t) {
    if (t && ft::on()) ft::mark(what, t->id);
}

void tev(const Texture* t, const char* what, uint64_t a, uint64_t b) {
    if (!debug_on() || !debug_tex_events(t)) return;   // [nvn] trace_tex_events (nvn_debug.h)
    NXLOG_I("nvn.tev", "t%u %s mem %p size %llu: %llx %llx", t->id, what, static_cast<const void*>(t->mem), static_cast<unsigned long long>(t->storage_size),
            static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
}

void texture_registry_add_virtual(Texture* t) {
    if (!t || !t->vpool) return;
    std::lock_guard<std::mutex> lk(g_mu);
    g_virtual.push_back(t);
}

void texture_registry_remove_virtual(Texture* t) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_virtual.erase(std::remove(g_virtual.begin(), g_virtual.end(), t), g_virtual.end());
}

// Resolve the same byte ranges for compaction and upload. Each array face has
// its own mip chain; a page can span the end of one and the start of the next.
void texture_written_levels(const Texture& t, const std::vector<Texture::Write>& writes, uint64_t* masks, uint32_t layers) {
    if (!layers || writes.empty()) return;
    const auto L = compute_texture_layout(t.b);
    const uint64_t stride = !L.valid ? 0 : L.block_linear ? L.layout.tiled_layer_stride : L.data_size() / layers;
    for (const auto& w : writes) {
        if (!w.precise) continue;
        if (w.levels) {
            if (w.layer < layers) masks[w.layer] |= w.levels;
            continue;
        }
        if (!stride || L.layers != layers || L.levels > 64) {
            std::fill_n(masks, layers, ~0ull);
            return;
        }
        for (uint64_t layer = w.lo / stride; layer < layers && layer * stride < w.hi; ++layer) {
            if (!L.block_linear) { masks[layer] |= 1; continue; }
            const uint64_t base = layer * stride;
            for (uint32_t i = 0; i < L.levels; ++i) {
                const auto& lv = L.layout.levels[i];
                const uint64_t start = base + lv.tiled_offset;
                if (start < w.hi && start + lv.tiled_size > w.lo) masks[layer] |= uint64_t{1} << i;
            }
        }
    }
}

void texture_note_cpu_write(Texture* t, uint64_t off, uint64_t len, bool precise) {
    // Broad flushes are already signalled by mark_texture_cpu_dirty. Only actual
    // CPU writes may replace a GPU-owned mip, so only those need byte ranges.
    if (!t || !len || !precise) return;
    if (off >= t->storage_size) { texture_note_cpu_write_all(t, precise); return; }
    if (len > t->storage_size - off) len = t->storage_size - off;
    std::lock_guard<std::mutex> lk(t->dirty_mu);
    t->writes.push_back({off, off + len, true, ++t->write_seq});
    if (t->writes.size() > 128ull + (t->layers > 1 ? t->layers : 0)) {
        // Use the same mip selection as tex_ensure_current. A burst of small
        // writes must never grant permission to upload an untouched GPU mip.
        std::vector<uint64_t> masks(t->layers);
        texture_written_levels(*t, t->writes, masks.data(), t->layers);
        t->writes.clear();
        for (uint32_t layer = 0; layer < t->layers; ++layer)
            if (masks[layer]) t->writes.push_back({0, 0, true, t->write_seq, masks[layer], layer});
    }
}

void texture_note_cpu_write_all(Texture* t, bool precise) {
    if (!t) return;
    std::lock_guard<std::mutex> lk(t->dirty_mu);
    if (precise) t->writes_all_precise = true;                  // the CPU wrote all of it: the strongest evidence
    else if (!t->writes_all) t->writes_all_precise = false;     // a flushed range can never make the evidence precise
    t->writes_all = true;
    t->writes_all_id = ++t->write_seq;
    if (precise) t->writes.clear();        // a broad flush must preserve evidence of earlier real writes
}

void texture_take_cpu_writes(Texture* t, std::vector<Texture::Write>& out, bool* all, bool* all_precise, uint64_t* mark) {
    out.clear();
    if (all) *all = true;
    if (all_precise) *all_precise = true;
    if (mark) *mark = 0;
    if (!t) return;
    std::lock_guard<std::mutex> lk(t->dirty_mu);
    if (all) *all = t->writes_all;
    if (all_precise) *all_precise = t->writes_all && t->writes_all_precise;
    if (mark) *mark = t->write_seq;
    out = t->writes;
}

void texture_clear_cpu_writes(Texture* t, uint64_t mark) {
    if (!t) return;
    std::lock_guard<std::mutex> lk(t->dirty_mu);
    if (t->writes_all && t->writes_all_id <= mark) {            // the whole-storage write this snapshot took is consumed
        t->writes_all = false;
        t->writes_all_precise = true;
        t->writes_all_id = 0;
    }
    t->writes.erase(std::remove_if(t->writes.begin(), t->writes.end(), [mark](const Texture::Write& w) { return w.id <= mark; }), t->writes.end());
}

namespace {
void mark_dirty_list(std::vector<Ref<Texture>>& hit, uint64_t a, uint64_t b) {
    for (auto& t : hit) {
        tev(t.get(), "cpu_wrote", a, b - a);
        t->cpu_dirty.store(true);
        const uint64_t start = std::max(a, t->voffset);
        const uint64_t end = std::min(b, t->voffset + t->storage_size);
        if (end > start) texture_note_cpu_write(t.get(), start - t->voffset, end - start, true);
        gpu::mark_texture_cpu_dirty(t.get());
    }
}
}  // namespace

void virtual_textures_remapped(const MemoryPool* vpool, uint64_t voff, uint64_t size) {
    std::vector<Ref<Texture>> hit;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        for (Texture* t : g_virtual)
            if (t->vpool.get() == vpool && t->voffset < voff + size && t->voffset + t->storage_size > voff) { t->ref(); hit.emplace_back(t); }
    }
    mark_dirty_list(hit, voff, voff + size);
}

// The mapped pieces of a sparse texture's range, in map order. The physical pools are kept alive by the references, so the copy or the hash can run
// without the pool's lock (several textures of one virtual pool are prepared at the same time by the background workers).
bool virtual_segments(const Texture& t, std::vector<VSeg>& out) {
    MemoryPool* vp = t.vpool.get();
    if (!vp || !t.storage_size) return false;
    const uint64_t t0 = t.voffset, t1 = t.voffset + t.storage_size;
    std::lock_guard<std::mutex> lk(vp->vmu);
    for (const MemoryPool::VirtualMap& m : vp->vmaps) {
        const uint64_t a = std::max(t0, m.voff), b = std::min(t1, m.voff + m.size);
        if (a >= b || !m.phys || !m.phys->base) continue;
        const int64_t src = m.poff + static_cast<int64_t>(a - m.voff);
        if (src < 0 || static_cast<uint64_t>(src) + (b - a) > m.phys->size) continue;
        out.push_back({a - t0, m.phys->base + src, b - a, m.phys});
    }
    return true;
}
bool texture_gather_virtual(const Texture& t, std::vector<uint8_t>& out) {
    std::vector<VSeg> segs;
    if (!virtual_segments(t, segs)) return false;
    out.assign(static_cast<size_t>(t.storage_size), 0);
    for (const VSeg& s : segs) std::memcpy(out.data() + s.at, s.ptr, static_cast<size_t>(s.len));
    return true;
}

const uint8_t* texture_virtual_direct(const Texture& t, Ref<MemoryPool>& keep) {
    std::vector<VSeg> segs;
    if (!virtual_segments(t, segs) || segs.empty()) return nullptr;
    // a later map over the same range wins in the gather; the direct pointer is only used when the range is one piece
    if (segs.size() != 1 || segs[0].at != 0 || segs[0].len != t.storage_size) return nullptr;
    keep = segs[0].keep;
    return segs[0].ptr;
}

bool texture_hash_virtual(const Texture& t, uint64_t& hash) {
    MemoryPool* vp = t.vpool.get();
    if (!vp || !t.storage_size) return false;
    std::vector<VSeg> segs;
    if (!virtual_segments(t, segs)) return false;
    uint64_t h = 0x9E3779B97F4A7C15ull ^ t.storage_size;
    for (const VSeg& s : segs) h = hash_bytes(s.ptr, static_cast<size_t>(s.len)) ^ (h * 0xC2B2AE3D27D4EB4Full + s.at);   // the position of the segment is part of the hash
    hash = h;
    return true;
}

void textures_cpu_wrote(const void* lo, uint64_t size, bool precise, bool (*ignore_page_hit)(Texture*)) {
    const uint64_t a = reinterpret_cast<uint64_t>(lo), b = a + size;
    // Each hit carries the part of the texture's storage the write reached: the upload copies only that part of a texture whose other
    // levels the GPU wrote (tex_ensure_current). A sparse texture's storage is reached through the mappings of its virtual pool.
    struct Hit { Ref<Texture> t; uint64_t off, len; };
    std::vector<Hit> hit;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        for (Texture* t : g_virtual) {
            MemoryPool* vp = t->vpool.get();
            if (!vp) continue;
            const uint64_t t0 = t->voffset, t1 = t->voffset + t->storage_size;
            std::lock_guard<std::mutex> vl(vp->vmu);
            for (const MemoryPool::VirtualMap& m : vp->vmaps) {
                if (!m.phys || !m.phys->base) continue;
                const uint64_t pa = reinterpret_cast<uint64_t>(m.phys->base) + static_cast<uint64_t>(m.poff), pb = pa + m.size;
                if (pa >= b || pb <= a) continue;
                uint64_t v0 = m.voff + (std::max(a, pa) - pa), v1 = m.voff + (std::min(b, pb) - pa);
                v0 = std::max(v0, t0);
                v1 = std::min(v1, t1);
                if (v0 >= v1) continue;
                hit.push_back({Ref<Texture>::share(t), v0 - t0, v1 - v0});
            }
        }
        // textures start at or before b; a texture can start before a and reach into the range, so scan back a bounded amount
        auto it = g_by_start.upper_bound(b - 1);
        while (it != g_by_start.begin()) {
            --it;
            Texture* t = it->second;
            const uint64_t ts = it->first, te = ts + std::max<uint64_t>(t->storage_size, 1);
            if (te > a && ts < b) {
                const uint64_t w0 = std::max(a, ts), w1 = std::min(b, te);
                hit.push_back({Ref<Texture>::share(t), w0 - ts, w1 - w0});
            } else if (ts + (64ull << 20) < a) {
                break;   // textures are far smaller than 64 MiB
            }
        }
    }
    for (Hit& h : hit) {
        Texture* t = h.t.get();
        // Only page notifications from the render thread supply a filter. Explicit writes always win.
        if (ignore_page_hit && ignore_page_hit(t)) continue;
        tx_mark("tx.flush", t);
        tev(t, "cpu_wrote", reinterpret_cast<uint64_t>(lo), size);
        t->cpu_dirty.store(true);
        texture_note_cpu_write(t, h.off, h.len, precise);
        gpu::mark_texture_cpu_dirty(t);
    }
}

void texture_registry_detach_gpu() {
    std::lock_guard<std::mutex> lk(g_mu);
    for (auto& kv : g_by_start) kv.second->gpu = nullptr;
    for (Texture* t : g_virtual) t->gpu = nullptr;
}

Ref<Texture> texture_registry_find_alias(const Texture* t) {
    if (!t || !t->mem || t->is_display) return Ref<Texture>();
    std::lock_guard<std::mutex> lk(g_mu);
    auto r = g_by_start.equal_range(reinterpret_cast<uint64_t>(t->mem));
    for (auto it = r.first; it != r.second; ++it) {
        Texture* o = it->second;
        if (o == t || o->destroyed.load() || !o->gpu) continue;
        if (o->storage_size != t->storage_size || o->levels != t->levels || o->layers != t->layers || o->fmt != t->fmt || o->block_linear != t->block_linear ||
            o->block_height_gobs != t->block_height_gobs || o->b.target != t->b.target || o->b.width != t->b.width || o->b.height != t->b.height ||
            o->b.depth != t->b.depth || o->b.samples != t->b.samples)
            continue;
        o->ref();
        return Ref<Texture>(o);
    }
    return Ref<Texture>();
}

void textures_mark_bc7_candidates_dirty() {
    std::vector<Ref<Texture>> hit;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        for (auto& kv : g_by_start) {
            Texture* t = kv.second;
            if (t->destroyed.load()) continue;
            const bool small_bc7 = t->fmt && t->fmt->vk == VK_FORMAT_BC7_SRGB_BLOCK && t->levels == 1 && t->layers == 1 && t->b.width <= 128 && t->b.height <= 128 &&
                                   t->b.samples <= 1;
            if (!small_bc7 && !tex_upload_patch_candidate(*t)) continue;
            t->ref();
            hit.emplace_back(t);
        }
    }
    for (auto& t : hit) {
        t->cpu_dirty.store(true);
        gpu::mark_texture_cpu_dirty(t.get());
    }
}

std::vector<Ref<Texture>> texture_registry_collect(bool (*pred)(const Texture& t, void* user), void* user) {
    std::vector<Ref<Texture>> hit;
    std::lock_guard<std::mutex> lk(g_mu);
    for (auto& kv : g_by_start) {
        Texture* t = kv.second;
        if (t->destroyed.load() || !pred(*t, user)) continue;
        t->ref();
        hit.emplace_back(t);
    }
    return hit;
}

std::atomic<uint64_t> g_tex_scan_epoch{1};
std::atomic<bool> g_tex_prep_on{false};

void textures_note_bound(TexturePool* tp, const uint64_t* handles, int count) {
    if (!tp || !handles || count <= 0 || !g_tex_prep_on.load(std::memory_order_relaxed) || !gpu::active()) return;
    thread_local uint64_t t_epoch = 0;
    thread_local uint64_t t_seen[256];
    const uint64_t ep = g_tex_scan_epoch.load(std::memory_order_relaxed);
    if (ep != t_epoch) {
        std::memset(t_seen, 0, sizeof t_seen);
        t_epoch = ep;
    }
    std::shared_lock<std::shared_mutex> lk(tp->lock, std::defer_lock);
    for (int i = 0; i < count; ++i) {
        const uint64_t key = handles[i] * 0x9E3779B97F4A7C15ull ^ reinterpret_cast<uint64_t>(tp);
        uint64_t& slot = t_seen[(key >> 56) & 255];
        if (slot == key) continue;                         // looked at since the last bump: nothing new can be waiting behind it
        slot = key;
        if (!lk.owns_lock()) lk.lock();
        const uint32_t tid = handle_texture_id(handles[i]);
        if (static_cast<int>(tid) >= tp->count || tid >= tp->entries.size()) continue;
        const TexturePool::Entry& e = tp->entries[tid];
        if (e.used && e.tex) gpu::texture_bound(e.tex.get());
    }
}

size_t texture_registry_size() {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_by_start.size();
}

namespace {
// Gauges (nxrt/gauge.h). The callbacks take g_mu; they are removed before the maps they read are destroyed.
struct RegistryGauges {
    RegistryGauges() {
        nxrt::gauge_register("nvn.texture_registry", [] { return static_cast<int64_t>(texture_registry_size()); });
        nxrt::gauge_register("nvn.texture_registry.virtual", [] {
            std::lock_guard<std::mutex> lk(g_mu);
            return static_cast<int64_t>(g_virtual.size());
        });
    }
    ~RegistryGauges() {
        nxrt::gauge_unregister("nvn.texture_registry");
        nxrt::gauge_unregister("nvn.texture_registry.virtual");
    }
};
RegistryGauges g_registry_gauges;
}  // namespace

}  // namespace nxrt::nvn::be
