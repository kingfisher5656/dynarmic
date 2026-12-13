/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <algorithm>
#include <cstdio>
#include <mach/mach_time.h>

#include <mcl/bit_cast.hpp>

#include "dynarmic/backend/arm64/a64_address_space.h"
#include "dynarmic/backend/arm64/a64_jitstate.h"
#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/devirtualize.h"
#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/backend/arm64/stack_layout.h"
#include "dynarmic/common/atomic.h"
#include "dynarmic/common/cast_util.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/llvm_disassemble.h"
#include "dynarmic/interface/exclusive_monitor.h"

namespace Dynarmic::Backend::Arm64 {

AddressSpace::AddressSpace(size_t code_cache_size, bool register_exception_handler,
                           std::shared_ptr<oaknut::CodeSlab> code_slab, size_t max_slab_bytes)
        : code_cache_size(code_slab ? code_slab->size() : code_cache_size)
        , slab(std::move(code_slab))
        , mem_owned(slab ? std::nullopt : std::optional<oaknut::ConfigurableCodeBlock>{std::in_place, code_cache_size})
        , code(CodeBaseW(), CodeBaseX())
        , fastmem_manager(exception_handler) {
    ASSERT_MSG(this->code_cache_size <= 128 * 1024 * 1024, "code_cache_size > 128 MiB not currently supported");

    slab_chunk_to_owned.fill(-1);
    if (slab) {
        ASSERT_MSG(!register_exception_handler, "Slab code cache does not support exception handler fastmem");
        const auto ch = slab->AllocateChunk(/*is_initial=*/true);
        if (ch.index == oaknut::CodeSlab::kInvalidChunk) {
            throw std::bad_alloc{};
        }
        const size_t limit_bytes = max_slab_bytes ? std::min(max_slab_bytes, slab->size()) : std::min(code_cache_size, slab->size());
        max_chunks = std::max<size_t>(1, (limit_bytes + oaknut::CodeSlab::kChunkSize - 1) / oaknut::CodeSlab::kChunkSize);
        slab_chunk_to_owned[ch.index] = 0;
        chunks.push_back(OwnedChunk{ch.index, ch.wptr, ch.xptr, 0, {}});
        current_chunk = 0;
        code.set_xptr(ch.xptr);
    } else if (register_exception_handler) {
        exception_handler.Register(*mem_owned, code_cache_size);
        exception_handler.SetFastmemCallback([this](u64 host_pc) {
            return FastmemCallback(host_pc);
        });
    }
}

AddressSpace::~AddressSpace() {
    if (slab) {
        for (const auto& ch : chunks) {
            slab->FreeChunk(ch.index);
        }
    }
}

CodePtr AddressSpace::Get(IR::LocationDescriptor descriptor) {
    if (const auto iter = block_entries.find(descriptor); iter != block_entries.end()) {
        return iter->second;
    }
    return nullptr;
}

const AddressSpace::ReverseEntry* AddressSpace::ReverseLookup(CodePtr host_pc) const {
    if (slab) {
        const auto base = reinterpret_cast<uintptr_t>(slab->xptr());
        const auto pc = reinterpret_cast<uintptr_t>(host_pc);
        if (pc < base || pc - base >= slab->size()) {
            return nullptr;
        }
        const size_t chunk_index = (pc - base) / oaknut::CodeSlab::kChunkSize;
        const std::int16_t owned = slab_chunk_to_owned[chunk_index];
        if (owned < 0) {
            return nullptr;
        }
        const auto& ch = chunks[static_cast<size_t>(owned)];
        const size_t ch_used = (static_cast<size_t>(owned) == current_chunk)
            ? static_cast<size_t>(code.xptr<CodePtr>() - reinterpret_cast<CodePtr>(ch.xptr))
            : ch.used_bytes;
        if (host_pc >= reinterpret_cast<CodePtr>(ch.xptr) + ch_used) {
            return nullptr;
        }
        const auto& entries = ch.reverse_entries;
        auto it = std::upper_bound(entries.begin(), entries.end(), host_pc,
                                   [](CodePtr target_pc, const ReverseEntry& e) { return std::less<CodePtr>{}(target_pc, e.first); });
        return it == entries.begin() ? nullptr : &*std::prev(it);
    }
    auto it = std::upper_bound(reverse_block_entries.begin(), reverse_block_entries.end(), host_pc,
                               [](CodePtr pc, const ReverseEntry& e) { return std::less<CodePtr>{}(pc, e.first); });
    return it == reverse_block_entries.begin() ? nullptr : &*std::prev(it);
}

std::optional<IR::LocationDescriptor> AddressSpace::ReverseGetLocation(CodePtr host_pc) {
    if (const auto* entry = ReverseLookup(host_pc)) {
        return entry->second;
    }
    return std::nullopt;
}

CodePtr AddressSpace::ReverseGetEntryPoint(CodePtr host_pc) {
    const auto* entry = ReverseLookup(host_pc);
    return entry ? entry->first : nullptr;
}

void AddressSpace::InvalidateBasicBlocks(const tsl::robin_set<IR::LocationDescriptor>& descriptors) {
    if (descriptors.empty()) {
        return;
    }
    UnprotectCodeMemory();

    for (const auto& descriptor : descriptors) {
        const auto iter = block_entries.find(descriptor);
        if (iter == block_entries.end()) {
            continue;
        }

        // Unlink before removal because InvalidateBasicBlocks can be called within a fastmem callback,
        // and the currently executing block may have references to itself which need to be unlinked.
        RelinkForDescriptor(descriptor, nullptr);

        if (!fast_dispatch_table.empty()) {
            FastDispatchEntry& entry = fast_dispatch_table[FastDispatchIndex(descriptor.Value())];
            if (entry.location_descriptor == descriptor.Value()) {
                entry = {fast_dispatch_empty, nullptr};
            }
        }

        block_entries.erase(iter);
    }

    ProtectCodeMemory();
}

void AddressSpace::ClearCache() {
    clear_cache_requested = false;
    last_clear_cause = ClearCause::None;
    block_entries.clear();
    reverse_block_entries.clear();
    flags_entry_offsets.clear();
    fastmem_patches.clear();
    block_references.clear();
    ClearFastDispatchTable();
    code.set_write_end(nullptr);
    if (slab) {
        for (size_t i = 1; i < chunks.size(); ++i) {
            slab_chunk_to_owned[chunks[i].index] = -1;
            slab->FreeChunk(chunks[i].index);
        }
        chunks.resize(1);
        chunks[0].reverse_entries.clear();
        chunks[0].used_bytes = static_cast<size_t>(prelude_info.end_of_prelude);
        current_chunk = 0;
        used_in_completed_chunks = 0;
        code.set_xptr(reinterpret_cast<u32*>(reinterpret_cast<CodePtr>(chunks[0].xptr) + prelude_info.end_of_prelude));
    } else {
        code.set_offset(prelude_info.end_of_prelude);
    }
}

void AddressSpace::AllocateFastDispatchTable() {
    fast_dispatch_table.assign(size_t{1} << fast_dispatch_table_bits, FastDispatchEntry{fast_dispatch_empty, nullptr});
}

void AddressSpace::ClearFastDispatchTable() {
    std::fill(fast_dispatch_table.begin(), fast_dispatch_table.end(), FastDispatchEntry{fast_dispatch_empty, nullptr});
}

void AddressSpace::DumpDisassembly() const {
    if (slab) {
        for (size_t i = 0; i < chunks.size(); ++i) {
            const auto& ch = chunks[i];
            const size_t used = (i == current_chunk)
                ? static_cast<size_t>(code.xptr<CodePtr>() - reinterpret_cast<CodePtr>(ch.xptr))
                : ch.used_bytes;
            const u32* end = ch.xptr + used / sizeof(u32);
            for (u32* ptr = ch.xptr; ptr < end; ptr++) {
                std::printf("%s", Common::DisassembleAArch64(*ptr, mcl::bit_cast<u64>(ptr)).c_str());
            }
        }
        return;
    }
    for (u32* ptr = CodeBaseX(); ptr < code.xptr<u32*>(); ptr++) {
        std::printf("%s", Common::DisassembleAArch64(*ptr, mcl::bit_cast<u64>(ptr)).c_str());
    }
}

size_t AddressSpace::GetRemainingSize() const {
    if (slab) {
        const size_t used_in_current = static_cast<size_t>(code.xptr<CodePtr>() - reinterpret_cast<CodePtr>(chunks[current_chunk].xptr));
        return oaknut::CodeSlab::kChunkSize - used_in_current;
    }
    return code_cache_size - static_cast<size_t>(code.offset());
}

size_t AddressSpace::TotalUsedBytes() const {
    if (slab) {
        const size_t used_in_current = static_cast<size_t>(code.xptr<CodePtr>() - reinterpret_cast<CodePtr>(chunks[current_chunk].xptr));
        return used_in_completed_chunks + used_in_current;
    }
    return static_cast<size_t>(code.offset());
}

size_t AddressSpace::TotalCapacityBytes() const {
    if (slab) {
        return max_chunks * oaknut::CodeSlab::kChunkSize;
    }
    return code_cache_size;
}

bool AddressSpace::TryAllocateNewChunk(ClearCause* fail_cause) {
    if (!slab) {
        return false;
    }
    if (chunks.size() >= max_chunks) {
        if (fail_cause) {
            *fail_cause = ClearCause::SlabPerJitCap;
        }
        return false;
    }
    const auto ch = slab->AllocateChunk(/*is_initial=*/false);
    if (ch.index == oaknut::CodeSlab::kInvalidChunk) {
        if (fail_cause) {
            *fail_cause = ClearCause::SlabExhausted;
        }
        return false;
    }
    auto& prev = chunks[current_chunk];
    prev.used_bytes = static_cast<size_t>(code.xptr<CodePtr>() - reinterpret_cast<CodePtr>(prev.xptr));
    used_in_completed_chunks += prev.used_bytes;
    slab_chunk_to_owned[ch.index] = static_cast<std::int16_t>(chunks.size());
    chunks.push_back(OwnedChunk{ch.index, ch.wptr, ch.xptr, 0, {}});
    current_chunk = chunks.size() - 1;
    code.set_write_end(nullptr);
    code.set_xptr(ch.xptr);
    return true;
}

extern "C" __attribute__((weak)) void LC32ProfileAddCompile(std::uint64_t ticks);
extern "C" __attribute__((weak)) void LC32ProfileNoteCodeCache(std::uint64_t used, std::uint64_t size);
extern "C" __attribute__((weak)) int LC32ProfileActive;

CodePtr AddressSpace::GetOrEmit(IR::LocationDescriptor descriptor) {
    if (CodePtr block_entry = Get(descriptor)) {
        return block_entry;
    }

    // Host-side profiling hook (LiveExec32 LC32_PROFILE): time translation.
    const bool profile = &LC32ProfileActive != nullptr && LC32ProfileActive &&
                         &LC32ProfileAddCompile != nullptr;
    const std::uint64_t start = profile ? mach_absolute_time() : 0;
    const auto entry = Compile(descriptor);
    if (profile) {
        LC32ProfileAddCompile(mach_absolute_time() - start);
        if (&LC32ProfileNoteCodeCache != nullptr) {
            LC32ProfileNoteCodeCache(TotalUsedBytes(), TotalCapacityBytes());
        }
    }
    return entry;
}

CodePtr AddressSpace::Compile(IR::LocationDescriptor descriptor) {
    return Emit(GenerateIR(descriptor)).entry_point;
}

EmittedBlockInfo AddressSpace::Emit(IR::Block block) {
    const auto start = block.Location();
    const auto end = block.EndLocation();
    BeginEmit();
    auto info = EmitArm64(code, std::move(block), GetEmitConfig(), fastmem_manager);
    Publish(start, end, info);
    return info;
}

void AddressSpace::BeginEmit() {
    // Emit runs inside the dispatcher, in the middle of a run. Clearing here
    // would leave the run's return stack buffer holding pointers into code
    // that new blocks then overwrite, so the guest would resume in an
    // unrelated block. RequestClearIfNearlyFull (below) has the cache cleared
    // between runs instead; this is only a last resort.
    if (slab) {
        if (GetRemainingSize() < slab_chunk_rollover_reserve && !TryAllocateNewChunk()) {
            std::fprintf(stderr, "dynarmic: slab code cache full during a run; clearing now\n");
            ClearCache();
        }
        const size_t remaining = GetRemainingSize();
        ASSERT(remaining >= slab_chunk_rollover_reserve);
        emit_write_limit = std::min(compact_block_limit, remaining);
        emit_start_xptr = code.xptr<u32*>();
        code.set_write_end(code.wptr<u32*>() + emit_write_limit / sizeof(u32));
    } else if (compact_reserve) {
        // Never rewind a live worker cache. Bound each new block even on
        // an empty cache so it fits after a clear and makes forward progress.
        // Cached templates are independently bounded to less than 64 KiB.
        ASSERT(GetRemainingSize() >= compact_reserve);
        emit_write_limit = compact_block_limit;
        emit_start_xptr = code.xptr<u32*>();
        code.set_write_end(code.wptr<u32*>() + compact_block_limit / sizeof(u32));
    } else {
        if (GetRemainingSize() < 1024 * 1024) {
            std::fprintf(stderr, "dynarmic: code cache full during a run; clearing now\n");
            ClearCache();
        }
        emit_write_limit = 0;
        emit_start_xptr = code.xptr<u32*>();
    }

    UnprotectCodeMemory();
}

void AddressSpace::RegisterEntry(IR::LocationDescriptor start, CodePtr entry, std::ptrdiff_t flags_offset) {
    if (flags_offset != 0) {
        flags_entry_offsets.emplace(entry, flags_offset);
    }

    ASSERT(block_entries.insert({start, entry}).second);
    if (slab) {
        auto& ch = chunks[current_chunk];
        ASSERT(ch.reverse_entries.empty() || ch.reverse_entries.back().first < entry);
        ch.reverse_entries.emplace_back(entry, start);
        ch.used_bytes = static_cast<size_t>(code.xptr<CodePtr>() - reinterpret_cast<CodePtr>(ch.xptr));
    } else {
        ASSERT(reverse_block_entries.empty() || reverse_block_entries.back().first < entry);
        reverse_block_entries.emplace_back(entry, start);
    }
}

void AddressSpace::Publish(IR::LocationDescriptor start, IR::LocationDescriptor end, const EmittedBlockInfo& block_info) {
    code.set_write_end(nullptr);
    const auto entry = block_info.entry_point;
    for (const auto& [offset, patch] : block_info.fastmem_patch_info) {
        fastmem_patches.emplace(entry + offset, patch);
    }
    RegisterEntry(start, entry, block_info.flags_entry_offset);
    LinkPrelude(entry, block_info.relocations);
    for (const auto& [target, link] : block_info.block_relocations) {
        LinkTargetBlock(entry, target, {&link, 1});
    }
    // Keep the single-block path's cache maintenance local to each patch.
    // Extending the flush backwards slowed cold compilation on ARM64.
    RelinkForDescriptor(start, entry);
    InvalidateCode(reinterpret_cast<u32*>(entry), block_info.size);
    ProtectCodeMemory();

    RegisterNewBasicBlock(start, end);
    RequestClearIfNearlyFull();
}

void AddressSpace::RequestClearIfNearlyFull() {
    if (slab) {
        chunks[current_chunk].used_bytes =
            static_cast<size_t>(code.xptr<CodePtr>() - reinterpret_cast<CodePtr>(chunks[current_chunk].xptr));
        if (GetRemainingSize() >= slab_chunk_rollover_reserve) {
            return;
        }
        ClearCause fail_cause = ClearCause::None;
        if (TryAllocateNewChunk(&fail_cause)) {
            return;
        }
        if (clear_cache_requested) {
            return;
        }
        last_clear_cause = fail_cause;
        clear_cache_requested = true;
        if (halt_reason) {
            Atomic::Or(halt_reason, static_cast<u32>(HaltReason::CacheInvalidation));
        }
        return;
    }
    const size_t run_reserve = compact_reserve ? compact_reserve : size_t{2} * 1024 * 1024;
    const size_t reserve = halt_reason ? run_reserve : std::min<size_t>(code_cache_size / 4, 16 * 1024 * 1024);
    if (clear_cache_requested || GetRemainingSize() >= reserve) {
        return;
    }
    last_clear_cause = ClearCause::NonSlabFull;
    clear_cache_requested = true;
    // New blocks are only reached through the dispatcher, which checks this first: the run
    // ends before another block is emitted, so the reserve only has to hold one block.
    if (halt_reason) {
        Atomic::Or(halt_reason, static_cast<u32>(HaltReason::CacheInvalidation));
    }
}

void AddressSpace::LinkPrelude(CodePtr entry, std::span<const Relocation> relocations) {
    using namespace oaknut;
    using namespace oaknut::util;

    for (auto [ptr_offset, target] : relocations) {
        CodeGenerator c{CodeBaseW(), CodeBaseX()};
        c.set_xptr(reinterpret_cast<u32*>(entry + ptr_offset));

        switch (target) {
        case LinkTarget::ReturnToDispatcher:
            c.B(prelude_info.return_to_dispatcher);
            break;
        case LinkTarget::ReturnFromRunCode:
            c.B(prelude_info.return_from_run_code);
            break;
        case LinkTarget::ReadMemory8:
            c.BL(prelude_info.read_memory_8);
            break;
        case LinkTarget::ReadMemory16:
            c.BL(prelude_info.read_memory_16);
            break;
        case LinkTarget::ReadMemory32:
            c.BL(prelude_info.read_memory_32);
            break;
        case LinkTarget::ReadMemory64:
            c.BL(prelude_info.read_memory_64);
            break;
        case LinkTarget::ReadMemory128:
            c.BL(prelude_info.read_memory_128);
            break;
        case LinkTarget::WrappedReadMemory8:
            c.BL(prelude_info.wrapped_read_memory_8);
            break;
        case LinkTarget::WrappedReadMemory16:
            c.BL(prelude_info.wrapped_read_memory_16);
            break;
        case LinkTarget::WrappedReadMemory32:
            c.BL(prelude_info.wrapped_read_memory_32);
            break;
        case LinkTarget::WrappedReadMemory64:
            c.BL(prelude_info.wrapped_read_memory_64);
            break;
        case LinkTarget::WrappedReadMemory128:
            c.BL(prelude_info.wrapped_read_memory_128);
            break;
        case LinkTarget::ExclusiveReadMemory8:
            c.BL(prelude_info.exclusive_read_memory_8);
            break;
        case LinkTarget::ExclusiveReadMemory16:
            c.BL(prelude_info.exclusive_read_memory_16);
            break;
        case LinkTarget::ExclusiveReadMemory32:
            c.BL(prelude_info.exclusive_read_memory_32);
            break;
        case LinkTarget::ExclusiveReadMemory64:
            c.BL(prelude_info.exclusive_read_memory_64);
            break;
        case LinkTarget::ExclusiveReadMemory128:
            c.BL(prelude_info.exclusive_read_memory_128);
            break;
        case LinkTarget::WriteMemory8:
            c.BL(prelude_info.write_memory_8);
            break;
        case LinkTarget::WriteMemory16:
            c.BL(prelude_info.write_memory_16);
            break;
        case LinkTarget::WriteMemory32:
            c.BL(prelude_info.write_memory_32);
            break;
        case LinkTarget::WriteMemory64:
            c.BL(prelude_info.write_memory_64);
            break;
        case LinkTarget::WriteMemory128:
            c.BL(prelude_info.write_memory_128);
            break;
        case LinkTarget::WrappedWriteMemory8:
            c.BL(prelude_info.wrapped_write_memory_8);
            break;
        case LinkTarget::WrappedWriteMemory16:
            c.BL(prelude_info.wrapped_write_memory_16);
            break;
        case LinkTarget::WrappedWriteMemory32:
            c.BL(prelude_info.wrapped_write_memory_32);
            break;
        case LinkTarget::WrappedWriteMemory64:
            c.BL(prelude_info.wrapped_write_memory_64);
            break;
        case LinkTarget::WrappedWriteMemory128:
            c.BL(prelude_info.wrapped_write_memory_128);
            break;
        case LinkTarget::ExclusiveWriteMemory8:
            c.BL(prelude_info.exclusive_write_memory_8);
            break;
        case LinkTarget::ExclusiveWriteMemory16:
            c.BL(prelude_info.exclusive_write_memory_16);
            break;
        case LinkTarget::ExclusiveWriteMemory32:
            c.BL(prelude_info.exclusive_write_memory_32);
            break;
        case LinkTarget::ExclusiveWriteMemory64:
            c.BL(prelude_info.exclusive_write_memory_64);
            break;
        case LinkTarget::ExclusiveWriteMemory128:
            c.BL(prelude_info.exclusive_write_memory_128);
            break;
        case LinkTarget::InlineExclusiveReadFallback8:
            c.BL(prelude_info.inline_exclusive_read_fallback_8);
            break;
        case LinkTarget::InlineExclusiveReadFallback16:
            c.BL(prelude_info.inline_exclusive_read_fallback_16);
            break;
        case LinkTarget::InlineExclusiveReadFallback32:
            c.BL(prelude_info.inline_exclusive_read_fallback_32);
            break;
        case LinkTarget::InlineExclusiveReadFallback64:
            c.BL(prelude_info.inline_exclusive_read_fallback_64);
            break;
        case LinkTarget::InlineExclusiveWriteFallback8:
            c.BL(prelude_info.inline_exclusive_write_fallback_8);
            break;
        case LinkTarget::InlineExclusiveWriteFallback16:
            c.BL(prelude_info.inline_exclusive_write_fallback_16);
            break;
        case LinkTarget::InlineExclusiveWriteFallback32:
            c.BL(prelude_info.inline_exclusive_write_fallback_32);
            break;
        case LinkTarget::InlineExclusiveWriteFallback64:
            c.BL(prelude_info.inline_exclusive_write_fallback_64);
            break;
        case LinkTarget::CallSVC:
            c.BL(prelude_info.call_svc);
            break;
        case LinkTarget::ExceptionRaised:
            c.BL(prelude_info.exception_raised);
            break;
        case LinkTarget::InstructionSynchronizationBarrierRaised:
            c.BL(prelude_info.isb_raised);
            break;
        case LinkTarget::InstructionCacheOperationRaised:
            c.BL(prelude_info.ic_raised);
            break;
        case LinkTarget::DataCacheOperationRaised:
            c.BL(prelude_info.dc_raised);
            break;
        case LinkTarget::GetCNTPCT:
            c.BL(prelude_info.get_cntpct);
            break;
        case LinkTarget::AddTicks:
            c.BL(prelude_info.add_ticks);
            break;
        case LinkTarget::GetTicksRemaining:
            c.BL(prelude_info.get_ticks_remaining);
            break;
        default:
            ASSERT_FALSE("Invalid relocation target");
        }
    }
}

void AddressSpace::LinkTargetBlock(CodePtr entry, IR::LocationDescriptor target, std::span<const BlockRelocation> links) {
    auto& incoming = block_references[target];
    const auto base = entry - reinterpret_cast<CodePtr>(CodeBaseX());
    for (const auto& [offset, type] : links) {
        incoming.push_back({base + offset, type});
    }
    LinkBlockLinks(entry, Get(target), links);
}

void AddressSpace::LinkBlockLinks(const CodePtr entry_point, const CodePtr target_ptr, std::span<const BlockRelocation> block_relocations_list) {
    using namespace oaknut;
    using namespace oaknut::util;

    for (auto [ptr_offset, type] : block_relocations_list) {
        CodeGenerator c{CodeBaseW(), CodeBaseX()};
        c.set_xptr(reinterpret_cast<u32*>(entry_point + ptr_offset));

        switch (type) {
        case BlockRelocationType::Branch:
            if (target_ptr) {
                c.B((void*)target_ptr);
            } else {
                c.NOP();
            }
            break;
        case BlockRelocationType::MoveToScratch1:
            if (target_ptr) {
                c.ADRL(Xscratch1, (void*)target_ptr);
            } else {
                c.ADRL(Xscratch1, prelude_info.return_to_dispatcher);
            }
            break;
        case BlockRelocationType::BranchFlagsValid:
            if (target_ptr) {
                const auto offset = flags_entry_offsets.find(target_ptr);
                c.B((void*)(target_ptr + (offset == flags_entry_offsets.end() ? 0 : offset->second)));
            } else {
                c.NOP();
            }
            break;
        default:
            ASSERT_FALSE("Invalid BlockRelocationType");
        }
    }
}

void AddressSpace::RelinkForDescriptor(IR::LocationDescriptor target_descriptor, CodePtr target_ptr, CodePtr* flush_begin, CodePtr flush_end) {
    const auto references = block_references.find(target_descriptor);
    if (references == block_references.end()) {
        return;
    }
    const auto base = reinterpret_cast<CodePtr>(CodeBaseX());
    LinkBlockLinks(base, target_ptr, references->second);
    for (auto [offset, type] : references->second) {
        const size_t patch_size = type == BlockRelocationType::MoveToScratch1 ? 8 : 4;
        const CodePtr patch_ptr = base + offset;
        // Include only sites already inside [*flush_begin, flush_end] or within
        // 256 bytes immediately preceding *flush_begin in the same chunk.
        if (flush_begin) {
            const auto patch_u = reinterpret_cast<uintptr_t>(patch_ptr);
            const auto begin_u = reinterpret_cast<uintptr_t>(*flush_begin);
            const auto end_u = reinterpret_cast<uintptr_t>(flush_end);
            if (flush_end && patch_u >= begin_u && patch_u + patch_size <= end_u) {
                continue;
            }
            if (patch_u < begin_u && (begin_u - patch_u) <= 256 && SameChunk(patch_ptr, *flush_begin)) {
                *flush_begin = patch_ptr;
                continue;
            }
        }
        InvalidateCode(reinterpret_cast<u32*>(patch_ptr), patch_size);
    }
}

FakeCall AddressSpace::FastmemCallback(u64 host_pc) {
    {
        const auto host_ptr = mcl::bit_cast<CodePtr>(host_pc);

        const auto patch_entry = fastmem_patches.find(host_ptr);
        if (patch_entry == fastmem_patches.end()) {
            goto fail;
        }

        const auto fc = patch_entry->second.fc;

        if (patch_entry->second.recompile) {
            const auto marker = patch_entry->second.marker;
            fastmem_manager.MarkDoNotFastmem(marker);
            InvalidateBasicBlocks({std::get<0>(marker)});
        }

        return fc;
    }

fail:
    fmt::print("dynarmic: Segfault happened within JITted code at host_pc = {:016x}\n", host_pc);
    fmt::print("Segfault wasn't at a fastmem patch location!\n");
    ASSERT_FALSE("segfault");
}

}  // namespace Dynarmic::Backend::Arm64
