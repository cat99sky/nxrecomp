// SPDX-License-Identifier: GPL-3.0-or-later
#include "nvn_buffer_fetch.h"
#include "nxrt/game/spirv_module.h"
#include <algorithm>
#include <map>
#include <unordered_map>
#include <unordered_set>

namespace nxrt::nvn::be {
using namespace nxrt::spirv;
namespace {
constexpr uint32_t ImageFetch = 95, Image = 100, CompositeExtract = 81, SampledBuffer = 46;
using Words = std::vector<uint32_t>;
void emit(Words& out, uint32_t op, std::initializer_list<uint32_t> args) {
    out.push_back((uint32_t(args.size() + 1) << 16) | op);
    out.insert(out.end(), args);
}
}

// Maxwell integer fetches may refer to a texture buffer or an image. Specialize
// only direct, read-only fetches. Leave shaders with filtering, offsets or other
// image operations to the normal translator.
bool specialize_buffer_fetches(const Words& in, uint32_t set, const Words& bindings, Words& out) {
    if (in.size() < 5 || bindings.empty()) return false;
    std::unordered_map<uint32_t, uint32_t> sets, slots, scalar, coord_scalar;
    std::unordered_map<uint32_t, uint32_t> sampled_type, pointed_type, image_scalar;
    std::map<uint32_t, uint32_t> buffer_type, pointer_type;
    std::unordered_map<uint32_t, uint32_t> vars, loads, images;
    bool capable = false;
    for (size_t i = 5; i < in.size();) {
        const uint32_t* w = in.data() + i;
        const unsigned n = w[0] >> 16, op = w[0] & 65535;
        if (!n || n > in.size() - i) return false;
        if (op == OpCapability && w[1] == SampledBuffer) capable = true;
        if (op == OpDecorate && n == 4) {
            if (w[2] == 34) sets[w[1]] = w[3];
            if (w[2] == 33) slots[w[1]] = w[3];
        }
        if (op == OpTypeVector) scalar[w[1]] = w[2];
        if (op == OpTypeImage && n == 9 && w[4] == 0 && w[5] == 0 && w[6] == 0 && w[7] == 1 && w[8] == 0) {
            if (w[3] == 1) image_scalar[w[1]] = w[2];
            if (w[3] == 5) buffer_type[w[2]] = w[1];
        }
        if (op == OpTypeSampledImage) sampled_type[w[1]] = w[2];
        if (op == OpTypePointer && w[2] == 0) {
            pointed_type[w[1]] = w[3];
            pointer_type[w[3]] = w[1];
        }
        if (op == OpVariable && w[3] == 0 && sets.count(w[2]) && sets[w[2]] == set && slots.count(w[2]) &&
            std::find(bindings.begin(), bindings.end(), slots[w[2]]) != bindings.end()) {
            const auto image = sampled_type[pointed_type[w[1]]];
            if (!image_scalar.count(image)) return false;
            vars[w[2]] = image_scalar[image];
        }
        if (op == OpLoad && vars.count(w[3])) loads[w[2]] = vars.at(w[3]);
        if (op == Image && loads.count(w[3])) images[w[2]] = loads.at(w[3]);
        if (n >= 3 && scalar.count(w[1])) coord_scalar[w[2]] = scalar.at(w[1]);
        i += n;
    }
    if (vars.size() != bindings.size() || images.empty()) return false;
    Words result(in.begin(), in.begin() + 5);
    if (!capable) emit(result, OpCapability, {SampledBuffer});
    uint32_t next = in[3];
    bool functions = false, found = false;
    for (size_t i = 5; i < in.size();) {
        const uint32_t* w = in.data() + i;
        const unsigned n = w[0] >> 16, op = w[0] & 65535;
        i += n;
        if (!functions && op == OpFunction) {
            for (auto [var, type] : vars) {
                if (!buffer_type.count(type)) {
                    buffer_type[type] = next++;
                    emit(result, OpTypeImage, {buffer_type[type], type, 5, 0, 0, 0, 1, 0});
                }
                const auto img = buffer_type[type];
                if (!pointer_type.count(img)) {
                    pointer_type[img] = next++;
                    emit(result, OpTypePointer, {pointer_type[img], 0, img});
                }
                emit(result, OpVariable, {pointer_type[img], var, 0});
            }
            functions = true;
        }
        if (op == OpVariable && vars.count(w[2])) continue;
        if (op == OpLoad && loads.count(w[2])) {
            if (n != 4) return false;
            emit(result, OpLoad, {buffer_type.at(loads.at(w[2])), w[2], w[3]});
        } else if (op == Image && images.count(w[2])) {
            emit(result, OpCopyObject, {buffer_type.at(images.at(w[2])), w[2], w[3]});
        } else if (op == ImageFetch && images.count(w[3])) {
            if (!(n == 5 || (n == 7 && w[5] == 2)) || !coord_scalar.count(w[4])) return false;
            const auto x = next++;
            emit(result, CompositeExtract, {coord_scalar.at(w[4]), x, w[4], 0});
            emit(result, ImageFetch, {w[1], w[2], w[3], x});
            found = true;
        } else {
            if (functions) {
                for (unsigned j = 1; j < n; ++j) {
                    // These operands are literal instruction numbers or indices, not IDs.
                    if ((op == OpExtInst && j == 4) || (op == CompositeExtract && j >= 4) ||
                        (op == OpVectorShuffle && j >= 5)) continue;
                    if (vars.count(w[j]) || loads.count(w[j]) || images.count(w[j])) return false;
                }
            }
            result.insert(result.end(), w, w + n);
        }
    }
    if (!found) return false;
    result[3] = next;
    out = std::move(result);
    return true;
}
} // namespace nxrt::nvn::be
