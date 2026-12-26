// SPDX-License-Identifier: GPL-3.0-or-later
#include "nvn_texture_layout.h"
#include "test_framework.h"

NXTEST_GROUP(gfx_nvn_sparse_2d)

using namespace nxrt::nvn;

namespace {
TextureBuilderInfo builder(int w, int h, int format) {
    TextureBuilderInfo b;
    b.target = NVN_TEXTURE_TARGET_2D;
    b.flags = NVN_TEXTURE_FLAGS_SPARSE;
    b.width = w;
    b.height = h;
    b.depth = 1;
    b.format = format;
    return b;
}
}  // namespace

NXTEST(single_level_storage) {
    // Sizes of the streamed levels in Yoshi's Crafted World 1.0.1,
    // recorded in nxnative dm/gfx/tests/t_sparse_layout.c at 5dfc86a.
    constexpr int bc3 = NVN_FORMAT_RGBA_DXT5_SRGB, bc1 = NVN_FORMAT_RGB_DXT1_SRGB, bgra = NVN_FORMAT_BGRA8_SRGB;
    const struct { int w, h, format; uint64_t bytes; } cases[] = {
        {384, 384, bc3, 0x40000}, {384, 384, bc1, 0x20000}, {960, 384, bc3, 0x80000},
        {480, 480, bc3, 0x40000}, {900, 420, bc3, 0x80000}, {1920, 912, bc3, 0x200000},
        {1920, 864, bc3, 0x200000}, {1440, 480, bc3, 0xc0000}, {840, 448, bc3, 0x80000},
        {840, 840, bc3, 0x100000}, {1350, 270, bgra, 0x210000}, {240, 270, bgra, 0x60000},
        {720, 270, bgra, 0x120000}, {1080, 174, bgra, 0x120000}, {2010, 390, bgra, 0x400000},
    };
    for (auto c : cases) {
        const auto l = be::compute_texture_layout(builder(c.w, c.h, c.format));
        REQUIRE(l.valid);
        CHECK_EQ(l.storage_size, c.bytes);
    }
    auto b = builder(384, 384, bc3);
    b.flags = 0;
    const auto plain = be::compute_texture_layout(b);
    REQUIRE(plain.valid);
    CHECK_EQ(plain.layout.levels[0].tiled_row_gobs, 24u);
    CHECK_EQ(plain.storage_size, 0x30000u);
}

NXTEST(padded_rows_and_mip_tail) {
    auto b = builder(384, 384, NVN_FORMAT_RGBA_DXT5_SRGB);
    b.target = NVN_TEXTURE_TARGET_2D_ARRAY;
    b.depth = b.levels = 2;
    const auto l = be::compute_texture_layout(b);
    REQUIRE(l.valid && l.layout.levels.size() == 2);
    const auto& base = l.layout.levels[0];
    const auto& tail = l.layout.levels[1];
    CHECK_EQ(base.tiled_row_gobs, 32u);
    CHECK_EQ(base.tiled_size, 0x40000u);
    CHECK_EQ(tail.tiled_offset, 0x40000u);
    CHECK_EQ(tail.tiled_row_gobs, 12u);
    CHECK_EQ(l.layout.tiled_layer_stride, 0x50000u);
    CHECK_EQ(l.storage_size, 0xa0000u);

    // First byte of block row 64, at the second vertical 8-GOB block.
    CHECK_EQ(tegra::tiled_address(base, 16, 0, 64, 0), 0x20000u);
    std::vector<uint8_t> linear(l.layout.linear_size), tiled(l.storage_size), output(linear.size());
    linear[64 * base.linear_row_stride] = 0x31;
    linear[tail.linear_offset + tail.linear_slice_size] = 0xa7;
    REQUIRE(tegra::tile(l.desc, l.layout, linear.data(), tiled.data()));
    CHECK_EQ(tiled[0x18000], 0u);   // padding after the first 24 GOB columns
    CHECK_EQ(tiled[0x20000], 0x31u);
    CHECK_EQ(tiled[0x90000], 0xa7u);  // layer 1, level 1
    tiled[0x20000] = 0xbe;
    REQUIRE(tegra::untile(l.desc, l.layout, tiled.data(), output.data()));
    linear[64 * base.linear_row_stride] = 0xbe;
    CHECK(output == linear);
}

NXTEST(sub_tile_base_keeps_automatic_height) {
    // Width in bytes must reach one tile before rounding up to whole GOBs.
    const auto l = be::compute_texture_layout(builder(252, 384, NVN_FORMAT_RGBA_DXT5_SRGB));
    REQUIRE(l.valid);
    CHECK_EQ(l.layout.levels[0].tiled_row_gobs, 16u);
    CHECK_EQ(l.layout.levels[0].gob_blocks_y, 16u);
}
