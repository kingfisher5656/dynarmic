/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <atomic>

#include "dynarmic/backend/arm64/address_space.h"
#include "dynarmic/backend/arm64/a32_block_ranges.h"
#include "dynarmic/interface/A32/config.h"
#include "dynarmic/interface/exclusive_monitor.h"

namespace Dynarmic::Backend::Arm64 {

struct EmittedBlockInfo;

class A32AddressSpace final : public AddressSpace {
public:
    explicit A32AddressSpace(const A32::UserConfig& conf);

    IR::Block GenerateIR(IR::LocationDescriptor) const override;

    void ClearCache() override;
    void InvalidateCacheRanges(const boost::icl::interval_set<u32>& ranges);

protected:
    friend class A32Core;

    void EmitPrelude();
    void AttachTranslations();
    bool reuse_translations = false;
    size_t last_record_end = 0;
    static constexpr u32 compact_max_instructions = 512;
    CodePtr Compile(IR::LocationDescriptor descriptor) override;
    CodePtr CompileChecked(IR::LocationDescriptor descriptor, size_t& replayed);
    CodePtr CompileBlock(IR::LocationDescriptor descriptor, size_t& replayed, u32 max_instructions, u32& translated_instructions);
    CodePtr TryReplay(IR::LocationDescriptor descriptor, bool& collect, size_t& replayed);
    IR::Block TranslateBlock(IR::LocationDescriptor descriptor, A32::TranslateCallbacks* callbacks, u32 max_instructions = 0, u32* translated_instructions = nullptr) const;
    EmitConfig GetEmitConfig() override;
    void RegisterNewBasicBlock(IR::LocationDescriptor start, IR::LocationDescriptor end) override;

    /// OptimizationFlag::InlineExclusiveMemory is on and usable with this configuration.
    bool InlineExclusiveMemory() const;

    const A32::UserConfig conf;
    A32BlockRanges block_ranges;
    size_t reported_bytes = 0;

public:
    /// What the inline exclusive access slow paths need (a32_address_space.cpp).
    struct InlineExclusiveFallbackContext {
        A32::UserCallbacks* callbacks;
        ExclusiveMonitor::InlineReservationWord* reservations;
    };

private:
    InlineExclusiveFallbackContext inline_exclusive_context{};
};

}  // namespace Dynarmic::Backend::Arm64
