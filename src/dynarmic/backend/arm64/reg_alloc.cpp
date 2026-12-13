/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/reg_alloc.h"

#include <algorithm>
#include <array>
#include <iterator>

#include <mcl/assert.hpp>
#include <mcl/bit/bit_field.hpp>
#include <mcl/bit_cast.hpp>
#include <mcl/mp/metavalue/lift_value.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/emit_context.h"
#include "dynarmic/backend/arm64/fpsr_manager.h"
#include "dynarmic/backend/arm64/verbose_debugging_output.h"
#include "dynarmic/common/always_false.h"

namespace Dynarmic::Backend::Arm64 {

using namespace oaknut::util;

constexpr size_t spill_offset = offsetof(StackLayout, spill);
constexpr size_t spill_slot_size = sizeof(decltype(StackLayout::spill)::value_type);

static bool IsValuelessType(IR::Type type) {
    switch (type) {
    case IR::Type::Table:
        return true;
    default:
        return false;
    }
}

IR::Type Argument::GetType() const {
    return value.GetType();
}

bool Argument::IsImmediate() const {
    return value.IsImmediate();
}

bool Argument::GetImmediateU1() const {
    return value.GetU1();
}

u8 Argument::GetImmediateU8() const {
    const u64 imm = value.GetImmediateAsU64();
    ASSERT(imm < 0x100);
    return u8(imm);
}

u16 Argument::GetImmediateU16() const {
    const u64 imm = value.GetImmediateAsU64();
    ASSERT(imm < 0x10000);
    return u16(imm);
}

u32 Argument::GetImmediateU32() const {
    const u64 imm = value.GetImmediateAsU64();
    ASSERT(imm < 0x100000000);
    return u32(imm);
}

u64 Argument::GetImmediateU64() const {
    return value.GetImmediateAsU64();
}

IR::Cond Argument::GetImmediateCond() const {
    ASSERT(IsImmediate() && GetType() == IR::Type::Cond);
    return value.GetCond();
}

IR::AccType Argument::GetImmediateAccType() const {
    ASSERT(IsImmediate() && GetType() == IR::Type::AccType);
    return value.GetAccType();
}

HostLoc::Kind Argument::CurrentLocationKind() const {
    return reg_alloc.ValueLocation(value.GetInst())->kind;
}

bool HostLocInfo::Contains(const IR::Inst* value) const {
    for (u8 i = 0; i < inline_count; ++i) {
        if (inline_values[i] == value) {
            return true;
        }
    }
    return !overflow_values.empty() && std::find(overflow_values.begin(), overflow_values.end(), value) != overflow_values.end();
}

void HostLocInfo::SetupScratchLocation() {
    DEBUG_ASSERT(IsCompletelyEmpty());
    realized = true;
}

void HostLocInfo::SetupLocation(const IR::Inst* value, u8 tag) {
    DEBUG_ASSERT(IsCompletelyEmpty());
    inline_count = 0;
    if (!overflow_values.empty()) {
        overflow_values.clear();
    }
    PushValue(value);
    value->SetRALoc(tag);
    realized = true;
    uses_this_inst = 0;
    accumulated_uses = 0;
    expected_uses = value->UseCount();
}

bool HostLocInfo::IsCompletelyEmpty() const {
    return inline_count == 0 && !locked && !realized && !accumulated_uses && !expected_uses && !uses_this_inst;
}

bool HostLocInfo::MaybeAllocatable() const {
    return !locked && !realized;
}

bool HostLocInfo::IsOneRemainingUse() const {
    return accumulated_uses + 1 == expected_uses && uses_this_inst == 1;
}

bool HostLocInfo::UpdateUses() {
    accumulated_uses += uses_this_inst;
    uses_this_inst = 0;

    if (accumulated_uses == expected_uses) {
        ClearValues();
        accumulated_uses = 0;
        expected_uses = 0;
        return true;
    }
    return false;
}

RegAlloc::ArgumentInfo RegAlloc::GetArgumentInfo(IR::Inst* inst) {
    ArgumentInfo ret = {Argument{*this}, Argument{*this}, Argument{*this}, Argument{*this}};
    const size_t n = inst->NumArgs();
    for (size_t i = 0; i < n; i++) {
        const IR::Value arg = inst->GetArg(i);
        ret[i].value = arg;
        if (!arg.IsImmediate() && !IsValuelessType(arg.GetType())) {
            const auto loc = ValueLocation(arg.GetInst());
            ASSERT_MSG(loc, "argument must already been defined");
            ValueInfo(*loc).uses_this_inst++;
            MarkDirty(*loc);
        }
    }
    return ret;
}

bool RegAlloc::WasValueDefined(IR::Inst* inst) const {
    return inst->IsRADefined();
}

void RegAlloc::PrepareForCall(std::optional<Argument::copyable_reference> arg0, std::optional<Argument::copyable_reference> arg1, std::optional<Argument::copyable_reference> arg2, std::optional<Argument::copyable_reference> arg3) {
    fpsr_manager.Spill();
    SpillFlags();

    // TODO: Spill into callee-save registers

    for (int i = 0; i < 32; i++) {
        if (mcl::bit::get_bit(i, static_cast<u32>(ABI_CALLER_SAVE))) {
            SpillGpr(i);
        }
    }

    for (int i = 0; i < 32; i++) {
        if (mcl::bit::get_bit(i, static_cast<u32>(ABI_CALLER_SAVE >> 32))) {
            SpillFpr(i);
        }
    }

    const std::array<std::optional<Argument::copyable_reference>, 4> args{arg0, arg1, arg2, arg3};

    // AAPCS64 Next General-purpose Register Number
    int ngrn = 0;
    // AAPCS64 Next SIMD and Floating-point Register Number
    int nsrn = 0;

    for (int i = 0; i < 4; i++) {
        if (args[i]) {
            if (args[i]->get().GetType() == IR::Type::U128) {
                ASSERT(fprs[nsrn].IsCompletelyEmpty());
                LoadCopyInto(args[i]->get().value, oaknut::QReg{nsrn});
                nsrn++;
            } else {
                ASSERT(gprs[ngrn].IsCompletelyEmpty());
                LoadCopyInto(args[i]->get().value, oaknut::XReg{ngrn});
                ngrn++;
            }
        } else {
            // Gaps are assumed to be in general-purpose registers
            // TODO: should there be a separate list passed for FPRs instead?
            ngrn++;
        }
    }
}

void RegAlloc::DefineAsExisting(IR::Inst* inst, Argument& arg) {
    inst->SetRADefined();

    AssertNotDefinedYet(inst);

    if (arg.value.IsImmediate()) {
        inst->ReplaceUsesWith(arg.value);
        return;
    }

    const auto loc = ValueLocation(arg.value.GetInst());
    ASSERT(loc);
    auto& info = ValueInfo(*loc);
    info.PushValue(inst);
    inst->SetRALoc(EncodeLoc(*loc));
    info.expected_uses += inst->UseCount();
    MarkLive(*loc);
    MarkDirty(*loc);
}

void RegAlloc::DefineAsRegister(IR::Inst* inst, oaknut::Reg reg) {
    inst->SetRADefined();

    AssertNotDefinedYet(inst);
    const HostLoc loc{reg.is_vector() ? HostLoc::Kind::Fpr : HostLoc::Kind::Gpr, reg.index()};
    auto& info = ValueInfo(loc);
    DEBUG_ASSERT(info.IsCompletelyEmpty());
    info.PushValue(inst);
    inst->SetRALoc(EncodeLoc(loc));
    info.expected_uses += inst->UseCount();
    MarkLive(loc);
    MarkDirty(loc);
}

void RegAlloc::UpdateAllUses() {
    u32 g = dirty_gprs;
    dirty_gprs = 0;
    while (g) {
        const int i = __builtin_ctz(g);
        g &= g - 1;
        if (gprs[i].UpdateUses()) {
            live_gprs &= ~(u32{1} << i);
        }
    }
    u32 f = dirty_fprs;
    dirty_fprs = 0;
    while (f) {
        const int i = __builtin_ctz(f);
        f &= f - 1;
        if (fprs[i].UpdateUses()) {
            live_fprs &= ~(u32{1} << i);
        }
    }
    if (dirty_flags) {
        dirty_flags = false;
        if (flags.UpdateUses()) {
            live_flags = false;
        }
    }
    u64 s = dirty_spills;
    dirty_spills = 0;
    while (s) {
        const int i = __builtin_ctzll(s);
        s &= s - 1;
        if (spills[i].UpdateUses()) {
            live_spills &= ~(u64{1} << i);
        }
    }
}

void RegAlloc::AssertAllUnlocked() const {
    ASSERT(total_locked == 0 && realized_gprs == 0 && realized_fprs == 0 && !realized_flags);
#ifndef NDEBUG  // full scan in debug builds
    const auto is_unlocked = [](const auto& i) { return !i.locked && !i.realized; };
    ASSERT(std::all_of(gprs.begin(), gprs.end(), is_unlocked));
    ASSERT(std::all_of(fprs.begin(), fprs.end(), is_unlocked));
    ASSERT(is_unlocked(flags));
    ASSERT(std::all_of(spills.begin(), spills.end(), is_unlocked));
#endif
}

void RegAlloc::AssertNotDefinedYet([[maybe_unused]] const IR::Inst* inst) const {
#ifndef NDEBUG  // scans every location for every value defined
    ASSERT(!ValueLocation(inst));
#endif
}

void RegAlloc::AssertNoMoreUses() const {
    ASSERT(live_gprs == 0 && live_fprs == 0 && !live_flags && live_spills == 0);
#ifndef NDEBUG
    const auto is_empty = [](const auto& i) { return i.IsCompletelyEmpty(); };
    ASSERT(std::all_of(gprs.begin(), gprs.end(), is_empty));
    ASSERT(std::all_of(fprs.begin(), fprs.end(), is_empty));
    ASSERT(is_empty(flags));
    ASSERT(std::all_of(spills.begin(), spills.end(), is_empty));
#endif
}

void RegAlloc::EmitVerboseDebuggingOutput() {
    code.MOV(X19, mcl::bit_cast<u64>(&PrintVerboseDebuggingOutputLine));  // Non-volatile register

    const auto do_location = [&](HostLocInfo& info, HostLocType type, size_t index) {
        using namespace oaknut::util;
        info.ForEachValue([&](const IR::Inst* value) {
            code.MOV(X0, SP);
            code.MOV(X1, static_cast<u64>(type));
            code.MOV(X2, index);
            code.MOV(X3, value->GetName());
            code.MOV(X4, static_cast<u64>(value->GetType()));
            code.BLR(X19);
        });
    };

    for (size_t i = 0; i < gprs.size(); i++) {
        do_location(gprs[i], HostLocType::X, i);
    }
    for (size_t i = 0; i < fprs.size(); i++) {
        do_location(fprs[i], HostLocType::Q, i);
    }
    do_location(flags, HostLocType::Nzcv, 0);
    for (size_t i = 0; i < spills.size(); i++) {
        do_location(spills[i], HostLocType::Spill, i);
    }
}

template<HostLoc::Kind kind>
int RegAlloc::GenerateImmediate(const IR::Value& value) {
    ASSERT(value.GetType() != IR::Type::U1);
    if constexpr (kind == HostLoc::Kind::Gpr) {
        const int new_location_index = AllocateRegister(gprs, gpr_order);
        SpillGpr(new_location_index);
        gprs[new_location_index].SetupScratchLocation();
        MarkRealized(HostLoc{HostLoc::Kind::Gpr, new_location_index});

        code.MOV(oaknut::XReg{new_location_index}, value.GetImmediateAsU64());

        return new_location_index;
    } else if constexpr (kind == HostLoc::Kind::Fpr) {
        const int new_location_index = AllocateRegister(fprs, fpr_order);
        SpillFpr(new_location_index);
        fprs[new_location_index].SetupScratchLocation();
        MarkRealized(HostLoc{HostLoc::Kind::Fpr, new_location_index});

        code.MOV(Xscratch0, value.GetImmediateAsU64());
        code.FMOV(oaknut::DReg{new_location_index}, Xscratch0);

        return new_location_index;
    } else if constexpr (kind == HostLoc::Kind::Flags) {
        SpillFlags();
        flags.SetupScratchLocation();
        MarkRealized(HostLoc{HostLoc::Kind::Flags, 0});

        code.MOV(Xscratch0, value.GetImmediateAsU64());
        code.MSR(oaknut::SystemReg::NZCV, Xscratch0);

        return 0;
    } else {
        static_assert(Common::always_false_v<mcl::mp::lift_value<kind>>);
    }
}

template<HostLoc::Kind required_kind>
int RegAlloc::RealizeReadImpl(const IR::Value& value) {
    if (value.IsImmediate()) {
        return GenerateImmediate<required_kind>(value);
    }

    const auto current_location = ValueLocation(value.GetInst());
    ASSERT(current_location);

    if (current_location->kind == required_kind) {
        SetRealized(*current_location);
        return current_location->index;
    }

    ASSERT(!ValueInfo(*current_location).realized);
    ASSERT(ValueInfo(*current_location).locked);

    if constexpr (required_kind == HostLoc::Kind::Gpr) {
        const int new_location_index = AllocateRegister(gprs, gpr_order);
        SpillGpr(new_location_index);

        switch (current_location->kind) {
        case HostLoc::Kind::Gpr:
            ASSERT_FALSE("Logic error");
            break;
        case HostLoc::Kind::Fpr:
            code.FMOV(oaknut::XReg{new_location_index}, oaknut::DReg{current_location->index});
            // ASSERT size fits
            break;
        case HostLoc::Kind::Spill:
            code.LDR(oaknut::XReg{new_location_index}, SP, spill_offset + current_location->index * spill_slot_size);
            break;
        case HostLoc::Kind::Flags:
            code.MRS(oaknut::XReg{new_location_index}, oaknut::SystemReg::NZCV);
            break;
        }

        MoveLocation(*current_location, HostLoc{HostLoc::Kind::Gpr, new_location_index});
        SetRealized(HostLoc{HostLoc::Kind::Gpr, new_location_index});
        return new_location_index;
    } else if constexpr (required_kind == HostLoc::Kind::Fpr) {
        const int new_location_index = AllocateRegister(fprs, fpr_order);
        SpillFpr(new_location_index);

        switch (current_location->kind) {
        case HostLoc::Kind::Gpr:
            code.FMOV(oaknut::DReg{new_location_index}, oaknut::XReg{current_location->index});
            break;
        case HostLoc::Kind::Fpr:
            ASSERT_FALSE("Logic error");
            break;
        case HostLoc::Kind::Spill:
            code.LDR(oaknut::QReg{new_location_index}, SP, spill_offset + current_location->index * spill_slot_size);
            break;
        case HostLoc::Kind::Flags:
            ASSERT_FALSE("Moving from flags into fprs is not currently supported");
            break;
        }

        MoveLocation(*current_location, HostLoc{HostLoc::Kind::Fpr, new_location_index});
        SetRealized(HostLoc{HostLoc::Kind::Fpr, new_location_index});
        return new_location_index;
    } else if constexpr (required_kind == HostLoc::Kind::Flags) {
        ASSERT_FALSE("A simple read from flags is likely a logic error.");
    } else {
        static_assert(Common::always_false_v<mcl::mp::lift_value<required_kind>>);
    }
}

template<HostLoc::Kind kind>
int RegAlloc::RealizeWriteImpl(const IR::Inst* value) {
    value->SetRADefined();

    AssertNotDefinedYet(value);

    if constexpr (kind == HostLoc::Kind::Gpr) {
        const int new_location_index = AllocateRegister(gprs, gpr_order);
        SpillGpr(new_location_index);
        const HostLoc loc{HostLoc::Kind::Gpr, new_location_index};
        gprs[new_location_index].SetupLocation(value, EncodeLoc(loc));
        MarkRealized(loc);
        MarkLive(loc);
        if (value->UseCount() == 0) {
            MarkDirty(loc);
        }
        return new_location_index;
    } else if constexpr (kind == HostLoc::Kind::Fpr) {
        const int new_location_index = AllocateRegister(fprs, fpr_order);
        SpillFpr(new_location_index);
        const HostLoc loc{HostLoc::Kind::Fpr, new_location_index};
        fprs[new_location_index].SetupLocation(value, EncodeLoc(loc));
        MarkRealized(loc);
        MarkLive(loc);
        if (value->UseCount() == 0) {
            MarkDirty(loc);
        }
        return new_location_index;
    } else if constexpr (kind == HostLoc::Kind::Flags) {
        SpillFlags();
        const HostLoc loc{HostLoc::Kind::Flags, 0};
        flags.SetupLocation(value, EncodeLoc(loc));
        MarkRealized(loc);
        MarkLive(loc);
        if (value->UseCount() == 0) {
            MarkDirty(loc);
        }
        return 0;
    } else {
        static_assert(Common::always_false_v<mcl::mp::lift_value<kind>>);
    }
}

template<HostLoc::Kind kind>
int RegAlloc::RealizeReadWriteImpl(const IR::Value& read_value, const IR::Inst* write_value) {
    write_value->SetRADefined();

    // TODO: Move elimination

    const int write_loc = RealizeWriteImpl<kind>(write_value);

    if constexpr (kind == HostLoc::Kind::Gpr) {
        LoadCopyInto(read_value, oaknut::XReg{write_loc});
        return write_loc;
    } else if constexpr (kind == HostLoc::Kind::Fpr) {
        LoadCopyInto(read_value, oaknut::QReg{write_loc});
        return write_loc;
    } else if constexpr (kind == HostLoc::Kind::Flags) {
        ASSERT_FALSE("Incorrect function for ReadWrite of flags");
    } else {
        static_assert(Common::always_false_v<mcl::mp::lift_value<kind>>);
    }
}

template int RegAlloc::RealizeReadImpl<HostLoc::Kind::Gpr>(const IR::Value& value);
template int RegAlloc::RealizeReadImpl<HostLoc::Kind::Fpr>(const IR::Value& value);
template int RegAlloc::RealizeReadImpl<HostLoc::Kind::Flags>(const IR::Value& value);
template int RegAlloc::RealizeWriteImpl<HostLoc::Kind::Gpr>(const IR::Inst* value);
template int RegAlloc::RealizeWriteImpl<HostLoc::Kind::Fpr>(const IR::Inst* value);
template int RegAlloc::RealizeWriteImpl<HostLoc::Kind::Flags>(const IR::Inst* value);
template int RegAlloc::RealizeReadWriteImpl<HostLoc::Kind::Gpr>(const IR::Value&, const IR::Inst*);
template int RegAlloc::RealizeReadWriteImpl<HostLoc::Kind::Fpr>(const IR::Value&, const IR::Inst*);
template int RegAlloc::RealizeReadWriteImpl<HostLoc::Kind::Flags>(const IR::Value&, const IR::Inst*);

int RegAlloc::AllocateRegister(const std::array<HostLocInfo, 32>& regs, std::span<const int> order) const {
    for (int i : order) {
        if (regs[i].IsCompletelyEmpty()) {
            return i;
        }
    }

    std::array<int, 32> candidates;
    size_t count = 0;
    for (int i : order) {
        if (regs[i].MaybeAllocatable()) {
            candidates[count++] = i;
        }
    }
    ASSERT(count > 0);
    return candidates[evict_cursor++ % count];
}

void RegAlloc::SpillGpr(int index) {
    DEBUG_ASSERT(!gprs[index].locked && !gprs[index].realized);
    if (gprs[index].Empty()) {
        return;
    }
    const int new_location_index = FindFreeSpill();
    code.STR(oaknut::XReg{index}, SP, spill_offset + new_location_index * spill_slot_size);
    MoveLocation(HostLoc{HostLoc::Kind::Gpr, index}, HostLoc{HostLoc::Kind::Spill, new_location_index});
}

void RegAlloc::SpillFpr(int index) {
    DEBUG_ASSERT(!fprs[index].locked && !fprs[index].realized);
    if (fprs[index].Empty()) {
        return;
    }
    const int new_location_index = FindFreeSpill();
    code.STR(oaknut::QReg{index}, SP, spill_offset + new_location_index * spill_slot_size);
    MoveLocation(HostLoc{HostLoc::Kind::Fpr, index}, HostLoc{HostLoc::Kind::Spill, new_location_index});
}

void RegAlloc::ReadWriteFlags(Argument& read, IR::Inst* write) {
    if (write) {
        write->SetRADefined();
    }

    auto current_location = ValueLocation(read.value.GetInst());
    ASSERT(current_location);

    if (current_location->kind == HostLoc::Kind::Flags) {
        if (!flags.IsOneRemainingUse()) {
            SpillFlags();
        } else if (write) {
            flags.ClearValues();
            flags.uses_this_inst = 0;
            flags.accumulated_uses = 0;
            flags.expected_uses = 0;
            live_flags = false;
            dirty_flags = false;
        }
    } else {
        if (!flags.Empty()) {
            // Spilling the flags takes a GPR. Keep the one holding the value to read from
            // being picked (and overwritten by the MRS).
            HostLocInfo& read_info = ValueInfo(read.value.GetInst());
            read_info.locked++;
            total_locked++;
            SpillFlags();
            read_info.locked--;
            total_locked--;
            current_location = ValueLocation(read.value.GetInst());
            ASSERT(current_location);
        }
        if (current_location->kind == HostLoc::Kind::Gpr) {
            code.MSR(oaknut::SystemReg::NZCV, oaknut::XReg{current_location->index});
        } else if (current_location->kind == HostLoc::Kind::Spill) {
            code.LDR(Wscratch0, SP, spill_offset + current_location->index * spill_slot_size);
            code.MSR(oaknut::SystemReg::NZCV, Xscratch0);
        } else {
            ASSERT_FALSE("Invalid current location for flags");
        }
    }

    if (write) {
        const HostLoc loc{HostLoc::Kind::Flags, 0};
        flags.SetupLocation(write, EncodeLoc(loc));
        flags.realized = false;
        MarkLive(loc);
        if (write->UseCount() == 0) {
            MarkDirty(loc);
        }
    }
}

RegAlloc::ScratchGpr::ScratchGpr(RegAlloc& reg_alloc)
        : reg_alloc{reg_alloc}, index{reg_alloc.AllocateRegister(reg_alloc.gprs, reg_alloc.gpr_order)} {
    reg_alloc.SpillGpr(index);
    reg_alloc.gprs[index].SetupScratchLocation();
    reg_alloc.MarkRealized(HostLoc{HostLoc::Kind::Gpr, index});
}

RegAlloc::ScratchGpr::~ScratchGpr() {
    reg_alloc.ClearRealized(HostLoc{HostLoc::Kind::Gpr, index});
}

void RegAlloc::SpillFlags() {
    DEBUG_ASSERT(!flags.locked && !flags.realized);
    if (flags.Empty()) {
        return;
    }
    const int new_location_index = AllocateRegister(gprs, gpr_order);
    SpillGpr(new_location_index);
    code.MRS(oaknut::XReg{new_location_index}, oaknut::SystemReg::NZCV);
    MoveLocation(HostLoc{HostLoc::Kind::Flags, 0}, HostLoc{HostLoc::Kind::Gpr, new_location_index});
}

int RegAlloc::FindFreeSpill() {
    const u64 free_mask = ~live_spills;
    ASSERT_MSG(free_mask != 0, "All spill locations are full");
    const int idx = __builtin_ctzll(free_mask);
    if (static_cast<size_t>(idx) >= spills_touched) {
        spills_touched = static_cast<size_t>(idx) + 1;
    }
    return idx;
}

void RegAlloc::LoadCopyInto(const IR::Value& value, oaknut::XReg reg) {
    if (value.IsImmediate()) {
        code.MOV(reg, value.GetImmediateAsU64());
        return;
    }

    const auto current_location = ValueLocation(value.GetInst());
    ASSERT(current_location);
    switch (current_location->kind) {
    case HostLoc::Kind::Gpr:
        code.MOV(reg, oaknut::XReg{current_location->index});
        break;
    case HostLoc::Kind::Fpr:
        code.FMOV(reg, oaknut::DReg{current_location->index});
        // ASSERT size fits
        break;
    case HostLoc::Kind::Spill:
        code.LDR(reg, SP, spill_offset + current_location->index * spill_slot_size);
        break;
    case HostLoc::Kind::Flags:
        code.MRS(reg, oaknut::SystemReg::NZCV);
        break;
    }
}

void RegAlloc::LoadCopyInto(const IR::Value& value, oaknut::QReg reg) {
    if (value.IsImmediate()) {
        code.MOV(Xscratch0, value.GetImmediateAsU64());
        code.FMOV(reg.toD(), Xscratch0);
        return;
    }

    const auto current_location = ValueLocation(value.GetInst());
    ASSERT(current_location);
    switch (current_location->kind) {
    case HostLoc::Kind::Gpr:
        code.FMOV(reg.toD(), oaknut::XReg{current_location->index});
        break;
    case HostLoc::Kind::Fpr:
        code.MOV(reg.B16(), oaknut::QReg{current_location->index}.B16());
        break;
    case HostLoc::Kind::Spill:
        // TODO: Minimize move size to max value width
        code.LDR(reg, SP, spill_offset + current_location->index * spill_slot_size);
        break;
    case HostLoc::Kind::Flags:
        ASSERT_FALSE("Moving from flags into fprs is not currently supported");
        break;
    }
}

std::optional<HostLoc> RegAlloc::ValueLocation(const IR::Inst* value) const {
    return DecodeLoc(value->GetRALoc());
}

HostLocInfo& RegAlloc::ValueInfo(HostLoc host_loc) {
    switch (host_loc.kind) {
    case HostLoc::Kind::Gpr:
        return gprs[static_cast<size_t>(host_loc.index)];
    case HostLoc::Kind::Fpr:
        return fprs[static_cast<size_t>(host_loc.index)];
    case HostLoc::Kind::Flags:
        return flags;
    case HostLoc::Kind::Spill:
        return spills[static_cast<size_t>(host_loc.index)];
    }
    ASSERT_FALSE("RegAlloc::ValueInfo: Invalid HostLoc::Kind");
}

HostLocInfo& RegAlloc::ValueInfo(const IR::Inst* value) {
    const auto loc = DecodeLoc(value->GetRALoc());
    ASSERT_MSG(loc, "RegAlloc::ValueInfo: Value not found");
    return ValueInfo(*loc);
}

}  // namespace Dynarmic::Backend::Arm64
