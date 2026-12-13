/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */
#pragma once

#include <mcl/stdint.hpp>

#include "dynarmic/interface/A32/arch_version.h"

namespace Dynarmic::IR {
class Block;
}  // namespace Dynarmic::IR

namespace Dynarmic::A32 {

class LocationDescriptor;
struct TranslateCallbacks;

struct TranslationOptions {
    ArchVersion arch_version;

    /// This changes what IR we emit when we translate an unpredictable instruction.
    /// If this is false, the ExceptionRaised IR instruction is emitted.
    /// If this is true, we define some behaviour for some instructions.
    bool define_unpredictable_behaviour = false;

    /// This changes what IR we emit when we translate a hint instruction.
    /// If this is false, we treat the instruction as a NOP.
    /// If this is true, we emit an ExceptionRaised instruction.
    bool hook_hint_instructions = true;

    /// Little-endian 64-bit VFP/NEON loads and stores (VLDR/VSTR/VLDM/VSTM/VPUSH/VPOP of
    /// D registers, VLD1/VST1) use one 64-bit memory access per D register.
    bool wide_vector_memory = false;

    /// Runs of memory accesses with a known extent (LDM/STM, PUSH/POP, VLDM/VSTM,
    /// VPUSH/VPOP, VLD1/VST1) share one page-table lookup. The backend must support the
    /// A32PageRangeLookup* and A32*MemoryHosted* opcodes.
    bool memory_range_fusion = false;

    /// End the block after one instruction without changing its descriptor.
    bool single_instruction = false;

    /// Optional upper bound on guest instructions per translated block (0 = unlimited).
    u32 max_instructions = 0;

    /// Optional out-parameter receiving the exact guest instruction count translated.
    u32* translated_instructions = nullptr;
};

/**
 * This function translates instructions in memory into our intermediate representation.
 * @param descriptor The starting location of the basic block. Includes information like PC, Thumb state, &c.
 * @param tcb The callbacks we should use to read emulated memory.
 * @param options Configures how certain instructions are translated.
 * @return A translated basic block in the intermediate representation.
 */
IR::Block Translate(LocationDescriptor descriptor, TranslateCallbacks* tcb, const TranslationOptions& options);

/**
 * This function translates a single provided instruction into our intermediate representation.
 * @param block The block to append the IR for the instruction to.
 * @param descriptor The location of the instruction. Includes information like PC, Thumb state, &c.
 * @param instruction The instruction to translate.
 * @return The translated instruction translated to the intermediate representation.
 */
bool TranslateSingleInstruction(IR::Block& block, LocationDescriptor descriptor, u32 instruction);

}  // namespace Dynarmic::A32
