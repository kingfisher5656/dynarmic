/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/a32_address_space.h"

#include "dynarmic/backend/arm64/a32_jitstate.h"
#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/devirtualize.h"
#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/backend/arm64/host_features.h"
#include "dynarmic/backend/arm64/stack_layout.h"
#include "dynarmic/common/cast_util.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/frontend/A32/a32_location_descriptor.h"
#include "dynarmic/frontend/A32/translate/a32_translate.h"
#include "dynarmic/interface/A32/config.h"
#include "dynarmic/interface/exclusive_monitor.h"
#include "dynarmic/ir/opt/passes.h"

namespace Dynarmic::Backend::Arm64 {

template<auto mfp, typename T>
static void* EmitCallTrampoline(oaknut::CodeGenerator& code, T* this_) {
    using namespace oaknut::util;

    const auto info = Devirtualize<mfp>(this_);

    oaknut::Label l_addr, l_this;

    void* target = code.xptr<void*>();
    code.LDR(X0, l_this);
    code.LDR(Xscratch0, l_addr);
    code.BR(Xscratch0);

    code.align(8);
    code.l(l_this);
    code.dx(info.this_ptr);
    code.l(l_addr);
    code.dx(info.fn_ptr);

    return target;
}

template<auto mfp, typename T>
static void* EmitWrappedReadCallTrampoline(oaknut::CodeGenerator& code, T* this_) {
    using namespace oaknut::util;

    const auto info = Devirtualize<mfp>(this_);

    oaknut::Label l_addr, l_this;

    constexpr u64 save_regs = ABI_CALLER_SAVE & ~ToRegList(Xscratch0);

    void* target = code.xptr<void*>();
    ABI_PushRegisters(code, save_regs, 16);
    code.MRS(Xscratch1, oaknut::SystemReg::NZCV);
    code.STR(Xscratch1, SP, 0);
    code.LDR(X0, l_this);
    code.MOV(X1, Xscratch0);
    code.LDR(Xscratch0, l_addr);
    code.BLR(Xscratch0);
    code.MOV(Xscratch0, X0);
    code.LDR(Xscratch1, SP, 0);
    code.MSR(oaknut::SystemReg::NZCV, Xscratch1);
    ABI_PopRegisters(code, save_regs, 16);
    code.RET();

    code.align(8);
    code.l(l_this);
    code.dx(info.this_ptr);
    code.l(l_addr);
    code.dx(info.fn_ptr);

    return target;
}

template<auto callback, typename T>
static void* EmitExclusiveReadCallTrampoline(oaknut::CodeGenerator& code, const A32::UserConfig& conf) {
    using namespace oaknut::util;

    oaknut::Label l_addr, l_this;

    auto fn = [](const A32::UserConfig& conf, A32::VAddr vaddr) -> T {
        return conf.global_monitor->ReadAndMark<T>(conf.processor_id, vaddr, [&]() -> T {
            return (conf.callbacks->*callback)(vaddr);
        });
    };

    void* target = code.xptr<void*>();
    code.LDR(X0, l_this);
    code.LDR(Xscratch0, l_addr);
    code.BR(Xscratch0);

    code.align(8);
    code.l(l_this);
    code.dx(mcl::bit_cast<u64>(&conf));
    code.l(l_addr);
    code.dx(mcl::bit_cast<u64>(Common::FptrCast(fn)));

    return target;
}

template<auto mfp, typename T>
static void* EmitWrappedWriteCallTrampoline(oaknut::CodeGenerator& code, T* this_) {
    using namespace oaknut::util;

    const auto info = Devirtualize<mfp>(this_);

    oaknut::Label l_addr, l_this;

    constexpr u64 save_regs = ABI_CALLER_SAVE;

    void* target = code.xptr<void*>();
    ABI_PushRegisters(code, save_regs, 16);
    code.LDR(X0, l_this);
    code.MOV(X1, Xscratch0);
    code.MOV(X2, Xscratch1);
    code.MRS(Xscratch1, oaknut::SystemReg::NZCV);
    code.STR(Xscratch1, SP, 0);
    code.LDR(Xscratch0, l_addr);
    code.BLR(Xscratch0);
    code.LDR(Xscratch1, SP, 0);
    code.MSR(oaknut::SystemReg::NZCV, Xscratch1);
    ABI_PopRegisters(code, save_regs, 16);
    code.RET();

    code.align(8);
    code.l(l_this);
    code.dx(info.this_ptr);
    code.l(l_addr);
    code.dx(info.fn_ptr);

    return target;
}

template<auto callback, typename T>
static void* EmitExclusiveWriteCallTrampoline(oaknut::CodeGenerator& code, const A32::UserConfig& conf) {
    using namespace oaknut::util;

    oaknut::Label l_addr, l_this;

    auto fn = [](const A32::UserConfig& conf, A32::VAddr vaddr, T value) -> u32 {
        return conf.global_monitor->DoExclusiveOperation<T>(conf.processor_id, vaddr,
                                                            [&](T expected) -> bool {
                                                                return (conf.callbacks->*callback)(vaddr, value, expected);
                                                            })
                 ? 0
                 : 1;
    };

    void* target = code.xptr<void*>();
    code.LDR(X0, l_this);
    code.LDR(Xscratch0, l_addr);
    code.BR(Xscratch0);

    code.align(8);
    code.l(l_this);
    code.dx(mcl::bit_cast<u64>(&conf));
    code.l(l_addr);
    code.dx(mcl::bit_cast<u64>(Common::FptrCast(fn)));

    return target;
}

// Slow paths of the inline exclusive accesses (emit_arm64_memory.cpp): the same protocol,
// with the memory callbacks doing the access. Called through a wrapped trampoline that
// preserves all registers except Xscratch0 (vaddr in, result out) and the flags.
using InlineExclusiveFallbackContext = A32AddressSpace::InlineExclusiveFallbackContext;

template<typename T>
static u64 InlineExclusiveReadFallback(const InlineExclusiveFallbackContext& context, A32JitState& state, u32 vaddr) {
    // A misaligned access can span two reservation words: it reserves both.
    const auto& word = context.reservations[ExclusiveMonitor::InlineReservationIndex(vaddr)];
    const auto& last_word = context.reservations[ExclusiveMonitor::InlineReservationIndex(vaddr + sizeof(T) - 1)];
    const u64 version = word.load(std::memory_order_acquire) & ~u64(1);
    const u64 last_version = &last_word != &word ? last_word.load(std::memory_order_acquire) & ~u64(1) : 0;
    T value;
    if constexpr (sizeof(T) == 1) {
        value = context.callbacks->MemoryRead8(vaddr);
    } else if constexpr (sizeof(T) == 2) {
        value = context.callbacks->MemoryRead16(vaddr);
    } else if constexpr (sizeof(T) == 4) {
        value = context.callbacks->MemoryRead32(vaddr);
    } else {
        value = context.callbacks->MemoryRead64(vaddr);
    }
    state.exclusive_version = version;
    state.exclusive_next_version = last_version;
    state.exclusive_value = value;
    state.exclusive_address = vaddr;
    state.exclusive_state = 2;
    return value;
}

// The inline code has already checked and used up the reservation.
template<typename T>
static u64 InlineExclusiveWriteFallback(const InlineExclusiveFallbackContext& context, A32JitState& state, u32 vaddr, u64 value) {
    auto& word = context.reservations[ExclusiveMonitor::InlineReservationIndex(vaddr)];
    // A misaligned access can reach into the next word's addresses: check that word's version
    // too (recorded by InlineExclusiveReadFallback) and lock it, so an inline store-exclusive
    // there cannot land between the callback's compare and store.
    auto* const last_word = &context.reservations[ExclusiveMonitor::InlineReservationIndex(vaddr + sizeof(T) - 1)];
    const bool spans = last_word != &word;
    u64 version = word.load(std::memory_order_relaxed);
    u64 last_version = spans ? last_word->load(std::memory_order_relaxed) : 0;
    // Plain loads first: a stale reservation fails without taking the cache lines.
    if (((version | last_version) & 1) != 0 || version != state.exclusive_version || (spans && last_version != state.exclusive_next_version)) {
        return 1;
    }
    if (!word.compare_exchange_strong(version, version | 1, std::memory_order_acquire, std::memory_order_relaxed)) {
        return 1;
    }
    if (spans && !last_word->compare_exchange_strong(last_version, last_version | 1, std::memory_order_acquire, std::memory_order_relaxed)) {
        word.store(version, std::memory_order_release);
        return 1;
    }
    const T expected = static_cast<T>(state.exclusive_value);
    bool stored;
    if constexpr (sizeof(T) == 1) {
        stored = context.callbacks->MemoryWriteExclusive8(vaddr, static_cast<T>(value), expected);
    } else if constexpr (sizeof(T) == 2) {
        stored = context.callbacks->MemoryWriteExclusive16(vaddr, static_cast<T>(value), expected);
    } else if constexpr (sizeof(T) == 4) {
        stored = context.callbacks->MemoryWriteExclusive32(vaddr, static_cast<T>(value), expected);
    } else {
        stored = context.callbacks->MemoryWriteExclusive64(vaddr, static_cast<T>(value), expected);
    }
    if (spans) {
        last_word->store(stored ? last_version + 2 : last_version, std::memory_order_release);
    }
    word.store(stored ? version + 2 : version, std::memory_order_release);
    return stored ? 0 : 1;
}

// Calls fn(context, jit state, vaddr = Xscratch0, value = Xscratch1), result in Xscratch0.
template<auto fn>
static void* EmitInlineExclusiveFallbackTrampoline(oaknut::CodeGenerator& code, const InlineExclusiveFallbackContext* context) {
    using namespace oaknut::util;

    oaknut::Label l_addr, l_context;

    constexpr u64 save_regs = ABI_CALLER_SAVE & ~ToRegList(Xscratch0);

    void* target = code.xptr<void*>();
    ABI_PushRegisters(code, save_regs, 16);
    code.MOV(X2, Xscratch0);
    code.MOV(X3, Xscratch1);
    code.MRS(Xscratch1, oaknut::SystemReg::NZCV);
    code.STR(Xscratch1, SP, 0);
    code.LDR(X0, l_context);
    code.MOV(X1, Xstate);
    code.LDR(Xscratch0, l_addr);
    code.BLR(Xscratch0);
    code.MOV(Xscratch0, X0);
    code.LDR(Xscratch1, SP, 0);
    code.MSR(oaknut::SystemReg::NZCV, Xscratch1);
    ABI_PopRegisters(code, save_regs, 16);
    code.RET();

    code.align(8);
    code.l(l_context);
    code.dx(mcl::bit_cast<u64>(context));
    code.l(l_addr);
    code.dx(mcl::bit_cast<u64>(fn));

    return target;
}

A32AddressSpace::A32AddressSpace(const A32::UserConfig& conf)
        : AddressSpace(conf.code_cache_size, conf.fastmem_pointer.has_value(),
                       conf.code_slab, conf.code_slab_max_bytes)
        , conf(conf) {
    ASSERT(!(conf.write_page_table && conf.fastmem_pointer));
    AttachTranslations();
    AllocateFastDispatchTable();
    EmitPrelude();
    if (slab) {
        compact_reserve = compact_block_limit;
        ASSERT(GetRemainingSize() >= compact_reserve);
    } else if (conf.compact_code_cache && !conf.fastmem_pointer && !conf.very_verbose_debugging_output) {
        compact_reserve = A32::UserConfig::compact_reserve;
        static_assert(A32::UserConfig::compact_reserve >= compact_block_limit);
        ASSERT(GetRemainingSize() >= compact_reserve + compact_block_limit);
    }
}

IR::Block A32AddressSpace::GenerateIR(IR::LocationDescriptor descriptor) const {
    return TranslateBlock(descriptor, conf.callbacks, compact_reserve ? compact_max_instructions : 0);
}

IR::Block A32AddressSpace::TranslateBlock(IR::LocationDescriptor descriptor, A32::TranslateCallbacks* callbacks, u32 max_instructions, u32* translated_instructions) const {
    A32::TranslationOptions options{conf.arch_version, conf.define_unpredictable_behaviour, conf.hook_hint_instructions};
    // With page tables, a widened 64-bit access that crosses into the next page has to reach
    // the fallback (as LDRD/STRD already do); otherwise both words would use the first page.
    const bool page_crossing_64_detected = !conf.page_table || (conf.detect_misaligned_access_via_page_table & 64) != 0;
    options.wide_vector_memory = conf.HasOptimization(OptimizationFlag::WideVectorMemory) && page_crossing_64_detected;
    // Fused runs skip the per-access checks: only usable when misaligned accesses need the
    // callbacks just at page boundaries (which the run's range check covers).
    const bool strict_alignment_checks = !conf.only_detect_misalignment_via_page_table_on_page_boundary && (conf.detect_misaligned_access_via_page_table & (32 | 64)) != 0;
    options.memory_range_fusion = conf.HasOptimization(OptimizationFlag::MemoryRangeFusion) && conf.page_table && !conf.fastmem_pointer && !conf.check_halt_on_memory_access && !strict_alignment_checks;
    options.max_instructions = max_instructions;
    options.translated_instructions = translated_instructions;
    IR::Block ir_block = A32::Translate(A32::LocationDescriptor{descriptor}, callbacks, options);

    Optimization::PolyfillPass(ir_block, {});
    if (conf.fastmem_pointer || conf.very_verbose_debugging_output) {
        Optimization::NamingPass(ir_block);
    }
    if (conf.HasOptimization(OptimizationFlag::GetSetElimination)) {
        Optimization::A32GetSetElimination(ir_block, {.convert_nzc_to_nz = true, .forward_ext_reg_views = conf.HasOptimization(OptimizationFlag::WideVectorMemory)});
        Optimization::DeadCodeElimination(ir_block);
    }
    if (conf.HasOptimization(OptimizationFlag::ConstProp)) {
        if (!conf.skip_constant_memory_reads) {
            Optimization::A32ConstantMemoryReads(ir_block, conf.callbacks);
        }
        Optimization::ConstantPropagation(ir_block);
        Optimization::DeadCodeElimination(ir_block);
    }
    if (conf.HasOptimization(OptimizationFlag::HostFlagForwarding)) {
        Optimization::A32TerminalFlagsPass(ir_block);
    }
    Optimization::IdentityRemovalPass(ir_block);
#ifndef NDEBUG
    Optimization::VerificationPass(ir_block);
#endif

    return ir_block;
}

CodePtr A32AddressSpace::Compile(IR::LocationDescriptor descriptor) {
    const auto* observer = conf.translation_observer;
    const auto token = observer ? observer->start() : 0;
    size_t replayed = 0;
    const auto entry = CompileChecked(descriptor, replayed);
    if (token)
        observer->finish(token, conf.processor_id, replayed);
    return entry;
}

CodePtr A32AddressSpace::CompileChecked(IR::LocationDescriptor descriptor, size_t& replayed) {
    u32 translated_instructions = 0;
    if (!compact_reserve)
        return CompileBlock(descriptor, replayed, 0, translated_instructions);

    u32 max_instructions = compact_max_instructions;
    bool rolled_chunk = false;
    for (;;) {
        translated_instructions = 0;
        try {
            return CompileBlock(descriptor, replayed, max_instructions, translated_instructions);
        } catch (const oaknut::CodeGenerator::BufferFull&) {
            // An unusually dense block reached the write bound before publishing
            // any links, metadata or template. Rewind the code buffer first.
            code.set_write_end(nullptr);
            code.set_xptr(emit_start_xptr);
            ProtectCodeMemory();
            // In slab mode, if emission failed only because we were near the
            // end of the current chunk (< compact_block_limit remaining),
            // roll over to a fresh chunk once and retry with the same cap so
            // normal blocks are not artificially split.
            if (slab && !rolled_chunk && emit_write_limit < compact_block_limit && TryAllocateNewChunk()) {
                rolled_chunk = true;
                continue;
            }
            if (max_instructions <= 1) {
                throw;
            }
            const u32 attempted = translated_instructions ? std::min(max_instructions, translated_instructions) : max_instructions;
            max_instructions = std::max<u32>(1, attempted / 4);
        }
    }
}

void A32AddressSpace::ClearCache() {
    last_record_end = 0;
    block_ranges.ClearCache();
    AddressSpace::ClearCache();
}

void A32AddressSpace::InvalidateCacheRanges(const boost::icl::interval_set<u32>& ranges) {
    InvalidateBasicBlocks(block_ranges.InvalidateRanges(ranges));
}

void A32AddressSpace::EmitPrelude() {
    using namespace oaknut::util;

    UnprotectCodeMemory();

    prelude_info.read_memory_8 = EmitCallTrampoline<&A32::UserCallbacks::MemoryRead8>(code, conf.callbacks);
    prelude_info.read_memory_16 = EmitCallTrampoline<&A32::UserCallbacks::MemoryRead16>(code, conf.callbacks);
    prelude_info.read_memory_32 = EmitCallTrampoline<&A32::UserCallbacks::MemoryRead32>(code, conf.callbacks);
    prelude_info.read_memory_64 = EmitCallTrampoline<&A32::UserCallbacks::MemoryRead64>(code, conf.callbacks);
    prelude_info.wrapped_read_memory_8 = EmitWrappedReadCallTrampoline<&A32::UserCallbacks::MemoryRead8>(code, conf.callbacks);
    prelude_info.wrapped_read_memory_16 = EmitWrappedReadCallTrampoline<&A32::UserCallbacks::MemoryRead16>(code, conf.callbacks);
    prelude_info.wrapped_read_memory_32 = EmitWrappedReadCallTrampoline<&A32::UserCallbacks::MemoryRead32>(code, conf.callbacks);
    prelude_info.wrapped_read_memory_64 = EmitWrappedReadCallTrampoline<&A32::UserCallbacks::MemoryRead64>(code, conf.callbacks);
    prelude_info.exclusive_read_memory_8 = EmitExclusiveReadCallTrampoline<&A32::UserCallbacks::MemoryRead8, u8>(code, conf);
    prelude_info.exclusive_read_memory_16 = EmitExclusiveReadCallTrampoline<&A32::UserCallbacks::MemoryRead16, u16>(code, conf);
    prelude_info.exclusive_read_memory_32 = EmitExclusiveReadCallTrampoline<&A32::UserCallbacks::MemoryRead32, u32>(code, conf);
    prelude_info.exclusive_read_memory_64 = EmitExclusiveReadCallTrampoline<&A32::UserCallbacks::MemoryRead64, u64>(code, conf);
    prelude_info.write_memory_8 = EmitCallTrampoline<&A32::UserCallbacks::MemoryWrite8>(code, conf.callbacks);
    prelude_info.write_memory_16 = EmitCallTrampoline<&A32::UserCallbacks::MemoryWrite16>(code, conf.callbacks);
    prelude_info.write_memory_32 = EmitCallTrampoline<&A32::UserCallbacks::MemoryWrite32>(code, conf.callbacks);
    prelude_info.write_memory_64 = EmitCallTrampoline<&A32::UserCallbacks::MemoryWrite64>(code, conf.callbacks);
    prelude_info.wrapped_write_memory_8 = EmitWrappedWriteCallTrampoline<&A32::UserCallbacks::MemoryWrite8>(code, conf.callbacks);
    prelude_info.wrapped_write_memory_16 = EmitWrappedWriteCallTrampoline<&A32::UserCallbacks::MemoryWrite16>(code, conf.callbacks);
    prelude_info.wrapped_write_memory_32 = EmitWrappedWriteCallTrampoline<&A32::UserCallbacks::MemoryWrite32>(code, conf.callbacks);
    prelude_info.wrapped_write_memory_64 = EmitWrappedWriteCallTrampoline<&A32::UserCallbacks::MemoryWrite64>(code, conf.callbacks);
    prelude_info.exclusive_write_memory_8 = EmitExclusiveWriteCallTrampoline<&A32::UserCallbacks::MemoryWriteExclusive8, u8>(code, conf);
    prelude_info.exclusive_write_memory_16 = EmitExclusiveWriteCallTrampoline<&A32::UserCallbacks::MemoryWriteExclusive16, u16>(code, conf);
    prelude_info.exclusive_write_memory_32 = EmitExclusiveWriteCallTrampoline<&A32::UserCallbacks::MemoryWriteExclusive32, u32>(code, conf);
    prelude_info.exclusive_write_memory_64 = EmitExclusiveWriteCallTrampoline<&A32::UserCallbacks::MemoryWriteExclusive64, u64>(code, conf);
    if (InlineExclusiveMemory()) {
        inline_exclusive_context = {conf.callbacks, conf.global_monitor->InlineReservationTable()};
        prelude_info.inline_exclusive_read_fallback_8 = EmitInlineExclusiveFallbackTrampoline<&InlineExclusiveReadFallback<u8>>(code, &inline_exclusive_context);
        prelude_info.inline_exclusive_read_fallback_16 = EmitInlineExclusiveFallbackTrampoline<&InlineExclusiveReadFallback<u16>>(code, &inline_exclusive_context);
        prelude_info.inline_exclusive_read_fallback_32 = EmitInlineExclusiveFallbackTrampoline<&InlineExclusiveReadFallback<u32>>(code, &inline_exclusive_context);
        prelude_info.inline_exclusive_read_fallback_64 = EmitInlineExclusiveFallbackTrampoline<&InlineExclusiveReadFallback<u64>>(code, &inline_exclusive_context);
        prelude_info.inline_exclusive_write_fallback_8 = EmitInlineExclusiveFallbackTrampoline<&InlineExclusiveWriteFallback<u8>>(code, &inline_exclusive_context);
        prelude_info.inline_exclusive_write_fallback_16 = EmitInlineExclusiveFallbackTrampoline<&InlineExclusiveWriteFallback<u16>>(code, &inline_exclusive_context);
        prelude_info.inline_exclusive_write_fallback_32 = EmitInlineExclusiveFallbackTrampoline<&InlineExclusiveWriteFallback<u32>>(code, &inline_exclusive_context);
        prelude_info.inline_exclusive_write_fallback_64 = EmitInlineExclusiveFallbackTrampoline<&InlineExclusiveWriteFallback<u64>>(code, &inline_exclusive_context);
    }
    prelude_info.call_svc = EmitCallTrampoline<&A32::UserCallbacks::CallSVC>(code, conf.callbacks);
    prelude_info.exception_raised = EmitCallTrampoline<&A32::UserCallbacks::ExceptionRaised>(code, conf.callbacks);
    prelude_info.isb_raised = EmitCallTrampoline<&A32::UserCallbacks::InstructionSynchronizationBarrierRaised>(code, conf.callbacks);
    prelude_info.add_ticks = EmitCallTrampoline<&A32::UserCallbacks::AddTicks>(code, conf.callbacks);
    prelude_info.get_ticks_remaining = EmitCallTrampoline<&A32::UserCallbacks::GetTicksRemaining>(code, conf.callbacks);

    oaknut::Label return_from_run_code, l_return_to_dispatcher, l_inline_reservations;
    oaknut::Label l_page_table, l_fastmem;

    prelude_info.run_code = code.xptr<PreludeInfo::RunCodeFuncType>();
    {
        ABI_PushRegisters(code, ABI_CALLEE_SAVE | (1 << 30), sizeof(StackLayout));

        code.MOV(X19, X0);
        code.MOV(Xstate, X1);
        code.MOV(Xhalt, X2);
        if (conf.page_table) {
            code.LDR(Xpagetable, l_page_table);
        }
        if (conf.fastmem_pointer || conf.write_page_table) {
            code.LDR(Xfastmem, l_fastmem);
        }

        if (conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
            code.LDR(Xscratch0, l_return_to_dispatcher);
            for (size_t i = 0; i < RSBCount; i++) {
                code.STR(Xscratch0, SP, offsetof(StackLayout, rsb) + offsetof(RSBEntry, code_ptr) + i * sizeof(RSBEntry));
            }
        }

        if (InlineExclusiveMemory()) {
            code.LDR(Xscratch0, l_inline_reservations);
            code.STR(Xscratch0, SP, offsetof(StackLayout, inline_reservation_table));
        }

        if (conf.enable_cycle_counting) {
            code.BL(prelude_info.get_ticks_remaining);
            code.MOV(Xticks, X0);
            code.STR(Xticks, SP, offsetof(StackLayout, cycles_to_run));
        }

        code.LDR(Wscratch0, Xstate, offsetof(A32JitState, upper_location_descriptor));
        code.AND(Wscratch0, Wscratch0, 0xffff0000);
        code.MRS(Xscratch1, oaknut::SystemReg::FPCR);
        code.STR(Wscratch1, SP, offsetof(StackLayout, save_host_fpcr));
        {
            oaknut::Label skip_fpcr;
            code.CMP(Wscratch0, Wscratch1);
            code.B(EQ, skip_fpcr);
            code.MSR(oaknut::SystemReg::FPCR, Xscratch0);
            code.l(skip_fpcr);
        }

        code.LDAR(Wscratch0, Xhalt);
        code.CBNZ(Wscratch0, return_from_run_code);

        code.BR(X19);
    }

    prelude_info.step_code = code.xptr<PreludeInfo::RunCodeFuncType>();
    {
        ABI_PushRegisters(code, ABI_CALLEE_SAVE | (1 << 30), sizeof(StackLayout));

        code.MOV(X19, X0);
        code.MOV(Xstate, X1);
        code.MOV(Xhalt, X2);
        if (conf.page_table) {
            code.LDR(Xpagetable, l_page_table);
        }
        if (conf.fastmem_pointer || conf.write_page_table) {
            code.LDR(Xfastmem, l_fastmem);
        }

        if (conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
            code.LDR(Xscratch0, l_return_to_dispatcher);
            for (size_t i = 0; i < RSBCount; i++) {
                code.STR(Xscratch0, SP, offsetof(StackLayout, rsb) + offsetof(RSBEntry, code_ptr) + i * sizeof(RSBEntry));
            }
        }

        if (InlineExclusiveMemory()) {
            code.LDR(Xscratch0, l_inline_reservations);
            code.STR(Xscratch0, SP, offsetof(StackLayout, inline_reservation_table));
        }

        if (conf.enable_cycle_counting) {
            code.MOV(Xticks, 1);
            code.STR(Xticks, SP, offsetof(StackLayout, cycles_to_run));
        }

        code.LDR(Wscratch0, Xstate, offsetof(A32JitState, upper_location_descriptor));
        code.AND(Wscratch0, Wscratch0, 0xffff0000);
        code.MRS(Xscratch1, oaknut::SystemReg::FPCR);
        code.STR(Wscratch1, SP, offsetof(StackLayout, save_host_fpcr));
        {
            oaknut::Label skip_fpcr;
            code.CMP(Wscratch0, Wscratch1);
            code.B(EQ, skip_fpcr);
            code.MSR(oaknut::SystemReg::FPCR, Xscratch0);
            code.l(skip_fpcr);
        }

        oaknut::Label step_hr_loop;
        code.l(step_hr_loop);
        code.LDAXR(Wscratch0, Xhalt);
        code.CBNZ(Wscratch0, return_from_run_code);
        code.ORR(Wscratch0, Wscratch0, static_cast<u32>(HaltReason::Step));
        code.STLXR(Wscratch1, Wscratch0, Xhalt);
        code.CBNZ(Wscratch1, step_hr_loop);

        code.BR(X19);
    }

    prelude_info.return_to_dispatcher = code.xptr<void*>();
    {
        oaknut::Label l_this, l_addr;

        code.LDAR(Wscratch0, Xhalt);
        code.CBNZ(Wscratch0, return_from_run_code);

        if (conf.enable_cycle_counting) {
            code.CMP(Xticks, 0);
            code.B(LE, return_from_run_code);
        }

        // Fast path: direct-mapped lookup of the location descriptor
        // (regs[15] | upper_location_descriptor << 32). Guest registers are
        // all in the JIT state here, so X0-X3 are free.
        oaknut::Label l_table, l_slow;
        static_assert(offsetof(A32JitState, upper_location_descriptor) == offsetof(A32JitState, regs) + 16 * sizeof(u32));
        static_assert(sizeof(FastDispatchEntry) == 16);
        code.LDR(X0, l_table);
        code.LDUR(X1, Xstate, offsetof(A32JitState, regs) + 15 * sizeof(u32));
        code.UBFX(X2, X1, 1, fast_dispatch_table_bits);
        code.ADD(X0, X0, X2, LSL, 4);
        code.LDP(X2, X3, X0);
        code.CMP(X2, X1);
        code.B(NE, l_slow);
        code.BR(X3);

        code.l(l_slow);
        code.LDR(X0, l_this);
        code.MOV(X1, Xstate);
        code.LDR(Xscratch0, l_addr);
        code.BLR(Xscratch0);
        code.BR(X0);

        const auto fn = [](A32AddressSpace& self, A32JitState& context) -> CodePtr {
            const IR::LocationDescriptor descriptor = context.GetLocationDescriptor();
            const CodePtr entry_point = self.GetOrEmit(descriptor);
            self.fast_dispatch_table[FastDispatchIndex(descriptor.Value())] = {descriptor.Value(), entry_point};
            return entry_point;
        };

        code.align(8);
        code.l(l_this);
        code.dx(mcl::bit_cast<u64>(this));
        code.l(l_addr);
        code.dx(mcl::bit_cast<u64>(Common::FptrCast(fn)));
        code.l(l_table);
        code.dx(mcl::bit_cast<u64>(fast_dispatch_table.data()));
    }

    prelude_info.return_from_run_code = code.xptr<void*>();
    {
        code.l(return_from_run_code);

        if (conf.enable_cycle_counting) {
            code.LDR(X1, SP, offsetof(StackLayout, cycles_to_run));
            code.SUB(X1, X1, Xticks);
            code.BL(prelude_info.add_ticks);
        }

        code.LDR(Wscratch0, SP, offsetof(StackLayout, save_host_fpcr));
        code.MRS(Xscratch1, oaknut::SystemReg::FPCR);
        {
            oaknut::Label skip_fpcr;
            code.CMP(Wscratch0, Wscratch1);
            code.B(EQ, skip_fpcr);
            code.MSR(oaknut::SystemReg::FPCR, Xscratch0);
            code.l(skip_fpcr);
        }

        oaknut::Label exit_hr_loop;
        code.l(exit_hr_loop);
        code.LDAXR(W0, Xhalt);
        code.STLXR(Wscratch0, WZR, Xhalt);
        code.CBNZ(Wscratch0, exit_hr_loop);

        ABI_PopRegisters(code, ABI_CALLEE_SAVE | (1 << 30), sizeof(StackLayout));
        code.RET();
    }

    code.align(8);
    code.l(l_return_to_dispatcher);
    code.dx(mcl::bit_cast<u64>(prelude_info.return_to_dispatcher));
    code.l(l_inline_reservations);
    code.dx(mcl::bit_cast<u64>(inline_exclusive_context.reservations));
    code.l(l_page_table);
    code.dx(mcl::bit_cast<u64>(conf.page_table));
    code.l(l_fastmem);
    code.dx(conf.fastmem_pointer ? *conf.fastmem_pointer : mcl::bit_cast<u64>(conf.write_page_table));

    prelude_info.end_of_prelude = code.xptr<CodePtr>() - reinterpret_cast<CodePtr>(Chunk0Xptr());
    if (slab) {
        chunks[0].used_bytes = static_cast<size_t>(prelude_info.end_of_prelude);
    }

    InvalidateCode(Chunk0Xptr(), static_cast<size_t>(prelude_info.end_of_prelude));
    ProtectCodeMemory();
}

bool A32AddressSpace::InlineExclusiveMemory() const {
    return conf.HasOptimization(OptimizationFlag::InlineExclusiveMemory) && conf.page_table && !conf.fastmem_pointer && conf.global_monitor;
}

EmitConfig A32AddressSpace::GetEmitConfig() {
    return EmitConfig{
        .optimizations = conf.unsafe_optimizations ? conf.optimizations : conf.optimizations & all_safe_optimizations,

        .hook_isb = conf.hook_isb,

        .cntfreq_el0{},
        .ctr_el0{},
        .dczid_el0{},
        .tpidrro_el0{},
        .tpidr_el0{},

        .check_halt_on_memory_access = conf.check_halt_on_memory_access,

        .page_table_pointer = mcl::bit_cast<u64>(conf.page_table),
        .write_page_table_pointer = mcl::bit_cast<u64>(conf.write_page_table),
        .page_table_address_space_bits = 32,
        .page_table_pointer_mask_bits = conf.page_table_pointer_mask_bits,
        .silently_mirror_page_table = true,
        .absolute_offset_page_table = conf.absolute_offset_page_table,
        .detect_misaligned_access_via_page_table = conf.detect_misaligned_access_via_page_table,
        .only_detect_misalignment_via_page_table_on_page_boundary = conf.only_detect_misalignment_via_page_table_on_page_boundary,
        .zero_extend_32bit_page_table_address = true,
        .wrapped_memory_preserves_flags = true,

        .fastmem_pointer = conf.fastmem_pointer,
        .recompile_on_fastmem_failure = conf.recompile_on_fastmem_failure,
        .fastmem_address_space_bits = 32,
        .silently_mirror_fastmem = true,

        .wall_clock_cntpct = conf.wall_clock_cntpct,
        .enable_cycle_counting = conf.enable_cycle_counting,

        .always_little_endian = conf.always_little_endian,

        .descriptor_to_fpcr = [](const IR::LocationDescriptor& location) { return FP::FPCR{A32::LocationDescriptor{location}.FPSCR().Value()}; },
        .emit_cond = EmitA32Cond,
        .emit_condition_failed_terminal = EmitA32ConditionFailedTerminal,
        .emit_terminal = EmitA32Terminal,
        .emit_check_memory_abort = EmitA32CheckMemoryAbort,

        .state_nzcv_offset = offsetof(A32JitState, cpsr_nzcv),
        .state_fpsr_offset = offsetof(A32JitState, fpsr),
        .state_exclusive_state_offset = offsetof(A32JitState, exclusive_state),

        .inline_exclusive_memory = InlineExclusiveMemory(),
        .state_exclusive_address_offset = offsetof(A32JitState, exclusive_address),
        .state_exclusive_value_offset = offsetof(A32JitState, exclusive_value),
        .state_exclusive_version_offset = offsetof(A32JitState, exclusive_version),

        .host_has_lse = GetHostFeatures().lse,

        .host_flag_forwarding = conf.HasOptimization(OptimizationFlag::HostFlagForwarding),

        .coprocessors = conf.coprocessors,
        .cp15_uro_ptr = conf.cp15_uro_ptr,
        .cp15_uprw_ptr = conf.cp15_uprw_ptr,

        .very_verbose_debugging_output = conf.very_verbose_debugging_output,
    };
}

void A32AddressSpace::RegisterNewBasicBlock(IR::LocationDescriptor start, IR::LocationDescriptor end) {
    const A32::LocationDescriptor descriptor{start};
    const A32::LocationDescriptor end_location{end};
    block_ranges.AddRange(descriptor.PC(), end_location.PC() - 1, descriptor);
    if (conf.report_code_cache_usage) {
        const size_t used = TotalUsedBytes();
        if (used > reported_bytes) {
            constexpr size_t mib = 1024 * 1024;
            reported_bytes = (used + mib - 1) & ~(mib - 1);
            conf.report_code_cache_usage(conf.processor_id, used);
        }
    }
}

}  // namespace Dynarmic::Backend::Arm64
