// SPDX-FileCopyrightText: Copyright (c) 2024 merryhime <https://mary.rs>
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <memory>
#if !defined(__APPLE__)
#    include <mutex>
#endif
#include <new>

#include "oaknut/code_block.hpp"

#if defined(__APPLE__)
#    include "oaknut/dual_code_block.hpp"
#endif

namespace oaknut {

class ConfigurableCodeBlock {
public:
    // The environment must be configured before Dynarmic is loaded because
    // some code blocks are constructed during static initialization. On Apple
    // hosts, a nonzero DYNARMIC_DUAL_MAPPED value opts into separate RW and RX
    // aliases, while "0" opts out. Other hosts retain single mapping.
    explicit ConfigurableCodeBlock(std::size_t size) {
#if defined(__APPLE__)
        const std::size_t allocation_size = round_page(size);
        const char* const dual_mapping =
            std::getenv("DYNARMIC_DUAL_MAPPED");
        bool use_dual_mapping = dual_mapping != nullptr &&
            dual_mapping[0] != '\0' &&
            std::strcmp(dual_mapping, "0") != 0;
        if (dual_mapping == nullptr)
            use_dual_mapping = detail::RequiresDualMapping();
        if (use_dual_mapping) {
            m_dual_code = std::make_unique<DualCodeBlock>(allocation_size);
            return;
        }
        m_single_code = std::make_unique<CodeBlock>(allocation_size);
#else
        m_single_code = std::make_unique<CodeBlock>(size);
#endif
    }

    ~ConfigurableCodeBlock() = default;

    ConfigurableCodeBlock(const ConfigurableCodeBlock&) = delete;
    ConfigurableCodeBlock& operator=(const ConfigurableCodeBlock&) = delete;
    ConfigurableCodeBlock(ConfigurableCodeBlock&&) = delete;
    ConfigurableCodeBlock& operator=(ConfigurableCodeBlock&&) = delete;

    bool is_dual_mapped() const
    {
#if defined(__APPLE__)
        return static_cast<bool>(m_dual_code);
#else
        return false;
#endif
    }

    void protect()
    {
        if (m_single_code) {
            m_single_code->protect();
        }
    }

    void unprotect()
    {
        if (m_single_code) {
            m_single_code->unprotect();
        }
    }

    /// Pointer to executable memory (permissions: R-X while protected).
    std::uint32_t* xptr() const
    {
#if defined(__APPLE__)
        if (m_dual_code) {
            return m_dual_code->xptr();
        }
#endif
        return m_single_code->ptr();
    }

    /// Pointer to writable memory (permissions: RW- while unprotected).
    std::uint32_t* wptr() const
    {
#if defined(__APPLE__)
        if (m_dual_code) {
            return m_dual_code->wptr();
        }
#endif
        return m_single_code->ptr();
    }

    /// Invalidate should be used with executable memory pointers.
    void invalidate(std::uint32_t* mem, std::size_t size)
    {
#if defined(__APPLE__)
        if (m_dual_code) {
            m_dual_code->invalidate(mem, size);
            return;
        }
#endif
        m_single_code->invalidate(mem, size);
    }

    void invalidate_all()
    {
#if defined(__APPLE__)
        if (m_dual_code) {
            m_dual_code->invalidate_all();
            return;
        }
#endif
        m_single_code->invalidate_all();
    }

private:
    std::unique_ptr<CodeBlock> m_single_code;
#if defined(__APPLE__)
    std::unique_ptr<DualCodeBlock> m_dual_code;
#endif
};

/// Shared, single-allocation executable slab partitioned into fixed 256 KiB
/// chunks. One slab is <= 128 MiB so ARM64 B/BL (+/-128 MiB) reaches any
/// chunk within the slab without veneers and `wptr - xptr` is constant.
/// On iOS 26/27 TXM devices, preparing one slab costs a single brk #0xf00d
/// trap instead of preparing dozens of separate per-thread caches.
class CodeSlab {
public:
    static constexpr std::size_t kChunkSize = 256 * 1024;
    static constexpr std::size_t kMaxSlabSize = 128 * 1024 * 1024;
    static constexpr std::size_t kMaxChunks = kMaxSlabSize / kChunkSize;
    static constexpr std::uint32_t kInvalidChunk = UINT32_MAX;

    struct Chunk {
        std::uint32_t* wptr = nullptr;
        std::uint32_t* xptr = nullptr;
        std::uint32_t index = kInvalidChunk;
    };

    struct Stats {
        std::size_t slab_bytes = 0;
        std::size_t total_chunks = 0;
        std::size_t free_chunks = 0;
        std::size_t reserved_floor_chunks = 0;
        std::size_t peak_used_chunks = 0;
        std::size_t exhausted_allocations = 0;
    };

    explicit CodeSlab(std::size_t size, std::size_t reserved_floor_chunks = 0)
        : m_size(NormalizeSize(size))
        , m_backing(m_size)
        , m_total_chunks(m_size / kChunkSize)
        , m_free_chunks(m_total_chunks)
        , m_reserved_floor_chunks(std::min(reserved_floor_chunks, m_total_chunks / 4))
    {
#if defined(__APPLE__) && TARGET_OS_IPHONE
        // On TARGET_OS_IPHONE, single-mapped CodeBlock toggles permissions via
        // whole-region mprotect(RW/RX), which is unsafe to share across threads.
        if (!m_backing.is_dual_mapped())
            throw std::bad_alloc{};
#endif
        m_free_bits.fill(0);
        for (std::size_t i = 0; i < m_total_chunks; ++i) {
            m_free_bits[i / 64] |= (std::uint64_t{1} << (i % 64));
        }
    }

    ~CodeSlab() = default;

    CodeSlab(const CodeSlab&) = delete;
    CodeSlab& operator=(const CodeSlab&) = delete;
    CodeSlab(CodeSlab&&) = delete;
    CodeSlab& operator=(CodeSlab&&) = delete;

    Chunk AllocateChunk(bool is_initial = false)
    {
        Lock();
        if (m_free_chunks == 0 || (!is_initial && m_free_chunks <= m_reserved_floor_chunks)) {
            ++m_exhausted_allocations;
            Unlock();
            return {};
        }
        std::uint32_t index = kInvalidChunk;
        for (std::size_t word = 0; word < m_free_bits.size(); ++word) {
            const std::uint64_t bits = m_free_bits[word];
            if (bits == 0)
                continue;
            const unsigned bit = static_cast<unsigned>(__builtin_ctzll(bits));
            m_free_bits[word] &= ~(std::uint64_t{1} << bit);
            --m_free_chunks;
            const std::size_t used = m_total_chunks - m_free_chunks;
            if (used > m_peak_used_chunks)
                m_peak_used_chunks = used;
            index = static_cast<std::uint32_t>(word * 64 + bit);
            break;
        }
        Unlock();
        if (index == kInvalidChunk)
            return {};
        return ChunkAt(index);
    }

    /// Allocates `count` contiguous chunks when available, returning the first
    /// chunk index or kInvalidChunk.
    std::uint32_t AllocateContiguous(std::size_t count, bool is_initial = false)
    {
        if (count == 0 || count > m_total_chunks)
            return kInvalidChunk;
        Lock();
        const std::size_t floor = is_initial ? 0 : m_reserved_floor_chunks;
        if (m_free_chunks < count + floor) {
            ++m_exhausted_allocations;
            Unlock();
            return kInvalidChunk;
        }
        std::size_t run_start = 0;
        std::size_t run_len = 0;
        for (std::size_t i = 0; i < m_total_chunks; ++i) {
            if ((m_free_bits[i / 64] & (std::uint64_t{1} << (i % 64))) != 0) {
                if (run_len == 0)
                    run_start = i;
                if (++run_len == count) {
                    for (std::size_t j = run_start; j < run_start + count; ++j) {
                        m_free_bits[j / 64] &= ~(std::uint64_t{1} << (j % 64));
                    }
                    m_free_chunks -= count;
                    const std::size_t used = m_total_chunks - m_free_chunks;
                    if (used > m_peak_used_chunks)
                        m_peak_used_chunks = used;
                    Unlock();
                    return static_cast<std::uint32_t>(run_start);
                }
            } else {
                run_len = 0;
            }
        }
        ++m_exhausted_allocations;
        Unlock();
        return kInvalidChunk;
    }

    Chunk ChunkAt(std::uint32_t index) const
    {
        if (index >= m_total_chunks)
            return {};
        const std::size_t word_offset = (static_cast<std::size_t>(index) * kChunkSize) / sizeof(std::uint32_t);
        return {m_backing.wptr() + word_offset, m_backing.xptr() + word_offset, index};
    }

    void FreeChunk(std::uint32_t index)
    {
        if (index >= m_total_chunks)
            return;
        Lock();
        const std::uint64_t mask = std::uint64_t{1} << (index % 64);
        if ((m_free_bits[index / 64] & mask) == 0) {
            m_free_bits[index / 64] |= mask;
            ++m_free_chunks;
        }
        Unlock();
    }

    Stats GetStats() const
    {
        Lock();
        const Stats stats{m_size, m_total_chunks, m_free_chunks, m_reserved_floor_chunks,
                          m_peak_used_chunks, m_exhausted_allocations};
        Unlock();
        return stats;
    }

    std::size_t size() const { return m_size; }
    std::uint32_t* xptr() const { return m_backing.xptr(); }
    std::uint32_t* wptr() const { return m_backing.wptr(); }
    bool is_dual_mapped() const { return m_backing.is_dual_mapped(); }
    void protect() { m_backing.protect(); }
    void unprotect() { m_backing.unprotect(); }
    void invalidate(std::uint32_t* mem, std::size_t bytes) { m_backing.invalidate(mem, bytes); }
    void invalidate_all() { m_backing.invalidate_all(); }

private:
    static std::size_t NormalizeSize(std::size_t size)
    {
        if (size == 0)
            size = kChunkSize;
        size = ((size + kChunkSize - 1) / kChunkSize) * kChunkSize;
        if (size > kMaxSlabSize)
            throw std::bad_alloc{};
        return size;
    }

    void Lock() const
    {
#if defined(__APPLE__)
        os_unfair_lock_lock(&m_lock);
#else
        m_lock.lock();
#endif
    }

    void Unlock() const
    {
#if defined(__APPLE__)
        os_unfair_lock_unlock(&m_lock);
#else
        m_lock.unlock();
#endif
    }

    const std::size_t m_size;
    ConfigurableCodeBlock m_backing;
    const std::size_t m_total_chunks;
    std::size_t m_free_chunks;
    const std::size_t m_reserved_floor_chunks;
    std::size_t m_peak_used_chunks = 0;
    std::size_t m_exhausted_allocations = 0;
    std::array<std::uint64_t, kMaxChunks / 64> m_free_bits{};
#if defined(__APPLE__)
    mutable os_unfair_lock m_lock = OS_UNFAIR_LOCK_INIT;
#else
    mutable std::mutex m_lock;
#endif
};

}  // namespace oaknut
