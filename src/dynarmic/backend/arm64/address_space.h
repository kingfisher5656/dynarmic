/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <mcl/stdint.hpp>
#include <oaknut/configurable_code_block.hpp>
#include <oaknut/oaknut.hpp>
#include <tsl/robin_map.h>
#include <tsl/robin_set.h>

#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/backend/arm64/fastmem.h"
#include "dynarmic/interface/halt_reason.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/location_descriptor.h"

namespace Dynarmic::Backend::Arm64 {

class AddressSpace {
public:
    explicit AddressSpace(size_t code_cache_size, bool register_exception_handler = true,
                          std::shared_ptr<oaknut::CodeSlab> code_slab = {}, size_t max_slab_bytes = 0);
    virtual ~AddressSpace();

    virtual IR::Block GenerateIR(IR::LocationDescriptor) const = 0;

    CodePtr Get(IR::LocationDescriptor descriptor);

    // Returns "most likely" LocationDescriptor assocated with the emitted code at that location
    std::optional<IR::LocationDescriptor> ReverseGetLocation(CodePtr host_pc);

    // Returns "most likely" entry_point associated with the emitted code at that location
    CodePtr ReverseGetEntryPoint(CodePtr host_pc);

    CodePtr GetOrEmit(IR::LocationDescriptor descriptor);

    void InvalidateBasicBlocks(const tsl::robin_set<IR::LocationDescriptor>& descriptors);

    virtual void ClearCache();

    enum class ClearCause : u8 {
        None,
        SlabPerJitCap,
        SlabExhausted,
        NonSlabFull,
    };

    /// True once the code cache is nearly full. The owner must call ClearCache
    /// between runs: clearing during a run would leave return stack buffer
    /// entries on the host stack pointing at code that is then overwritten.
    bool ClearCacheRequested() const { return clear_cache_requested; }
    ClearCause LastClearCause() const { return last_clear_cause; }
    size_t OwnedChunkCount() const { return chunks.size(); }
    size_t MaxChunkCount() const { return max_chunks; }
    size_t TotalUsedBytes() const;
    size_t TotalCapacityBytes() const;

    /// Where to ask the current run to end (HaltReason::CacheInvalidation) when a clear is needed.
    void SetHaltReason(volatile u32* ptr) { halt_reason = ptr; }

    void DumpDisassembly() const;

protected:
    virtual EmitConfig GetEmitConfig() = 0;
    virtual void RegisterNewBasicBlock(IR::LocationDescriptor start, IR::LocationDescriptor end) = 0;

    void ProtectCodeMemory() {
#if defined(DYNARMIC_ENABLE_NO_EXECUTE_SUPPORT) || defined(__APPLE__) || defined(__OpenBSD__)
        if (slab) {
            slab->protect();
        } else {
            mem_owned->protect();
        }
#endif
    }

    void UnprotectCodeMemory() {
#if defined(DYNARMIC_ENABLE_NO_EXECUTE_SUPPORT) || defined(__APPLE__) || defined(__OpenBSD__)
        if (slab) {
            slab->unprotect();
        } else {
            mem_owned->unprotect();
        }
#endif
    }

    u32* CodeBaseX() const {
        return slab ? slab->xptr() : mem_owned->xptr();
    }

    u32* CodeBaseW() const {
        return slab ? slab->wptr() : mem_owned->wptr();
    }

    u32* Chunk0Xptr() const {
        return slab ? chunks[0].xptr : mem_owned->xptr();
    }

    void InvalidateCode(u32* ptr, size_t size) {
        if (slab) {
            slab->invalidate(ptr, size);
        } else {
            mem_owned->invalidate(ptr, size);
        }
    }

    bool SameChunk(CodePtr a, CodePtr b) const {
        if (!slab) {
            return true;
        }
        const auto base = reinterpret_cast<uintptr_t>(slab->xptr());
        const auto pa = reinterpret_cast<uintptr_t>(a);
        const auto pb = reinterpret_cast<uintptr_t>(b);
        return (pa - base) / oaknut::CodeSlab::kChunkSize == (pb - base) / oaknut::CodeSlab::kChunkSize;
    }

    size_t GetRemainingSize() const;
    bool TryAllocateNewChunk(ClearCause* fail_cause = nullptr);
    void RequestClearIfNearlyFull();
    // Zero preserves the traditional unbounded emitter and 2 MiB reserve.
    static constexpr size_t compact_block_limit = 64 * 1024;
    // Slab mode rolls over to a fresh 256 KiB chunk once <= 16 KiB remains
    // (recovering ~94-97% of chunk capacity while keeping 4x margin for any
    // single A32 instruction if no fresh chunk is available).
    static constexpr size_t slab_chunk_rollover_reserve = 16 * 1024;
    size_t compact_reserve = 0;
    size_t emit_write_limit = 0;
    bool clear_cache_requested = false;
    ClearCause last_clear_cause = ClearCause::None;
    volatile u32* halt_reason = nullptr;
    u32* emit_start_xptr = nullptr;
    virtual CodePtr Compile(IR::LocationDescriptor descriptor);
    EmittedBlockInfo Emit(IR::Block ir_block);
    void BeginEmit();
    void Publish(IR::LocationDescriptor start, IR::LocationDescriptor end, const EmittedBlockInfo& block_info);
    void RegisterEntry(IR::LocationDescriptor start, CodePtr entry, std::ptrdiff_t flags_offset);
    void LinkPrelude(CodePtr entry, std::span<const Relocation> relocations);
    void LinkTargetBlock(CodePtr entry, IR::LocationDescriptor target, std::span<const BlockRelocation> links);
    void LinkBlockLinks(const CodePtr entry_point, const CodePtr target_ptr, std::span<const BlockRelocation> block_relocations_list);
    void RelinkForDescriptor(IR::LocationDescriptor target_descriptor, CodePtr target_ptr, CodePtr* flush_begin = nullptr, CodePtr flush_end = nullptr);

    FakeCall FastmemCallback(u64 host_pc);

    const size_t code_cache_size;
    std::shared_ptr<oaknut::CodeSlab> slab;
    std::optional<oaknut::ConfigurableCodeBlock> mem_owned;
    oaknut::CodeGenerator code;

    // A IR::LocationDescriptor will have one current CodePtr.
    // However, there can be multiple other CodePtrs which are older, previously invalidated blocks.
    tsl::robin_map<IR::LocationDescriptor, CodePtr> block_entries;
    // Emission only appends within each contiguous buffer/chunk. Invalidations
    // leave old host PCs addressable until the code buffer is reset.
    using ReverseEntry = std::pair<CodePtr, IR::LocationDescriptor>;
    std::vector<ReverseEntry> reverse_block_entries;
    struct OwnedChunk {
        std::uint32_t index = oaknut::CodeSlab::kInvalidChunk;
        u32* wptr = nullptr;
        u32* xptr = nullptr;
        size_t used_bytes = 0;
        std::vector<ReverseEntry> reverse_entries;
    };
    std::vector<OwnedChunk> chunks;
    std::array<std::int16_t, oaknut::CodeSlab::kMaxChunks> slab_chunk_to_owned{};
    size_t current_chunk = 0;
    size_t max_chunks = 0;
    size_t used_in_completed_chunks = 0;
    const ReverseEntry* ReverseLookup(CodePtr host_pc) const;
    // Relinking only needs the incoming patch sites, relative to the
    // address space. All sites survive until the code buffer is reset.
    tsl::robin_map<IR::LocationDescriptor, std::vector<BlockRelocation>> block_references;
    tsl::robin_map<CodePtr, std::ptrdiff_t> flags_entry_offsets;
    tsl::robin_map<CodePtr, FastmemPatchInfo> fastmem_patches;

    // Direct-mapped cache of block_entries, read by the dispatcher's inline
    // fast path (indirect branches that miss the return stack buffer).
    // Empty slots hold an odd descriptor, which no guest location has.
    struct FastDispatchEntry {
        u64 location_descriptor;
        CodePtr code_ptr;
    };
    static constexpr size_t fast_dispatch_table_bits = 14;
    static constexpr u64 fast_dispatch_empty = 1;
    std::vector<FastDispatchEntry> fast_dispatch_table;
    static size_t FastDispatchIndex(u64 descriptor) {
        return (descriptor >> 1) & ((size_t{1} << fast_dispatch_table_bits) - 1);
    }
    void AllocateFastDispatchTable();
    void ClearFastDispatchTable();

    ExceptionHandler exception_handler;
    FastmemManager fastmem_manager;

    struct PreludeInfo {
        std::ptrdiff_t end_of_prelude;

        using RunCodeFuncType = HaltReason (*)(CodePtr entry_point, void* jit_state, volatile u32* halt_reason);
        RunCodeFuncType run_code;
        RunCodeFuncType step_code;
        void* return_to_dispatcher;
        void* return_from_run_code;

        void* read_memory_8;
        void* read_memory_16;
        void* read_memory_32;
        void* read_memory_64;
        void* read_memory_128;
        void* wrapped_read_memory_8;
        void* wrapped_read_memory_16;
        void* wrapped_read_memory_32;
        void* wrapped_read_memory_64;
        void* wrapped_read_memory_128;
        void* exclusive_read_memory_8;
        void* exclusive_read_memory_16;
        void* exclusive_read_memory_32;
        void* exclusive_read_memory_64;
        void* exclusive_read_memory_128;
        void* write_memory_8;
        void* write_memory_16;
        void* write_memory_32;
        void* write_memory_64;
        void* write_memory_128;
        void* wrapped_write_memory_8;
        void* wrapped_write_memory_16;
        void* wrapped_write_memory_32;
        void* wrapped_write_memory_64;
        void* wrapped_write_memory_128;
        void* exclusive_write_memory_8;
        void* exclusive_write_memory_16;
        void* exclusive_write_memory_32;
        void* exclusive_write_memory_64;
        void* exclusive_write_memory_128;
        void* inline_exclusive_read_fallback_8;
        void* inline_exclusive_read_fallback_16;
        void* inline_exclusive_read_fallback_32;
        void* inline_exclusive_read_fallback_64;
        void* inline_exclusive_write_fallback_8;
        void* inline_exclusive_write_fallback_16;
        void* inline_exclusive_write_fallback_32;
        void* inline_exclusive_write_fallback_64;

        void* call_svc;
        void* exception_raised;
        void* dc_raised;
        void* ic_raised;
        void* isb_raised;

        void* get_cntpct;
        void* add_ticks;
        void* get_ticks_remaining;
    } prelude_info;
};

}  // namespace Dynarmic::Backend::Arm64
