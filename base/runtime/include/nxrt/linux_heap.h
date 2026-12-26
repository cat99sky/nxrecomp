// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "nxrt/os/mem.h"

namespace nxrt::mem {
using DmaHeapAllocator = bool (*)(uint64_t size, os::mem::Section* section);
void set_dma_heap_allocator(DmaHeapAllocator allocator);
// Returns a caller-owned duplicate, or -1 for the ordinary memfd heap.
int duplicate_dma_heap(uint64_t* size, uint64_t* generation);
}
