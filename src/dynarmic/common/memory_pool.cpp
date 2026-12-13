/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/common/memory_pool.h"

#include <cstdlib>

namespace Dynarmic::Common {

namespace {

// Keep one primary slab per thread so translating successive blocks avoids
// allocating and freeing a 24 KiB buffer on every basic block.
struct ThreadSlabCache {
    char* ptr = nullptr;
    size_t bytes = 0;

    ~ThreadSlabCache() {
        std::free(ptr);
    }

    char* Take(size_t needed) {
        if (ptr && bytes == needed) {
            char* out = ptr;
            ptr = nullptr;
            bytes = 0;
            return out;
        }
        return static_cast<char*>(std::malloc(needed));
    }

    void Put(char* slab, size_t size) {
        if (!slab) {
            return;
        }
        if (!ptr) {
            ptr = slab;
            bytes = size;
            return;
        }
        std::free(slab);
    }
};

thread_local ThreadSlabCache thread_slab_cache;

}  // namespace

Pool::Pool(size_t object_size, size_t initial_pool_size)
        : object_size(object_size), slab_size(initial_pool_size) {
    AllocateNewSlab();
}

Pool::Pool(Pool&& other) noexcept
        : object_size(other.object_size)
        , slab_size(other.slab_size)
        , current_slab(other.current_slab)
        , current_ptr(other.current_ptr)
        , remaining(other.remaining)
        , slabs(std::move(other.slabs)) {
    other.current_slab = nullptr;
    other.current_ptr = nullptr;
    other.remaining = 0;
    other.slabs.clear();
}

Pool& Pool::operator=(Pool&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    thread_slab_cache.Put(current_slab, object_size * slab_size);
    for (char* slab : slabs) {
        std::free(slab);
    }
    object_size = other.object_size;
    slab_size = other.slab_size;
    current_slab = other.current_slab;
    current_ptr = other.current_ptr;
    remaining = other.remaining;
    slabs = std::move(other.slabs);
    other.current_slab = nullptr;
    other.current_ptr = nullptr;
    other.remaining = 0;
    other.slabs.clear();
    return *this;
}

Pool::~Pool() {
    thread_slab_cache.Put(current_slab, object_size * slab_size);

    for (char* slab : slabs) {
        std::free(slab);
    }
}

void* Pool::Alloc() {
    if (remaining == 0) {
        slabs.push_back(current_slab);
        AllocateNewSlab();
    }

    void* ret = static_cast<void*>(current_ptr);
    current_ptr += object_size;
    remaining--;

    return ret;
}

void Pool::AllocateNewSlab() {
    current_slab = thread_slab_cache.Take(object_size * slab_size);
    current_ptr = current_slab;
    remaining = slab_size;
}

}  // namespace Dynarmic::Common
