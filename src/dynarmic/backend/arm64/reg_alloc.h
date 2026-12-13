/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <mcl/assert.hpp>
#include <mcl/stdint.hpp>
#include <mcl/type_traits/is_instance_of_template.hpp>
#include <oaknut/oaknut.hpp>

#include "dynarmic/backend/arm64/stack_layout.h"
#include "dynarmic/ir/cond.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/value.h"

namespace Dynarmic::Backend::Arm64 {

class FpsrManager;
class RegAlloc;

struct HostLoc final {
    enum class Kind {
        Gpr,
        Fpr,
        Flags,
        Spill,
    } kind;
    int index;
};

enum RWType {
    Void,
    Read,
    Write,
    ReadWrite,
};

struct Argument final {
public:
    using copyable_reference = std::reference_wrapper<Argument>;

    IR::Type GetType() const;
    bool IsVoid() const { return GetType() == IR::Type::Void; }
    bool IsImmediate() const;

    bool GetImmediateU1() const;
    u8 GetImmediateU8() const;
    u16 GetImmediateU16() const;
    u32 GetImmediateU32() const;
    u64 GetImmediateU64() const;
    IR::Cond GetImmediateCond() const;
    IR::AccType GetImmediateAccType() const;

    // Only valid if not immediate
    HostLoc::Kind CurrentLocationKind() const;
    bool IsInGpr() const { return !IsImmediate() && CurrentLocationKind() == HostLoc::Kind::Gpr; }
    bool IsInFpr() const { return !IsImmediate() && CurrentLocationKind() == HostLoc::Kind::Fpr; }

private:
    friend class RegAlloc;
    explicit Argument(RegAlloc& reg_alloc)
            : reg_alloc{reg_alloc} {}

    bool allocated = false;
    RegAlloc& reg_alloc;
    IR::Value value;
};

struct FlagsTag final {
private:
    template<typename>
    friend struct RAReg;

    explicit FlagsTag(int) {}
    int index() const { return 0; }
};

template<typename T>
struct RAReg final {
public:
    static constexpr HostLoc::Kind kind = !std::is_same_v<FlagsTag, T>
                                            ? std::is_base_of_v<oaknut::VReg, T>
                                                ? HostLoc::Kind::Fpr
                                                : HostLoc::Kind::Gpr
                                            : HostLoc::Kind::Flags;

    operator T() const { return reg.value(); }

    operator oaknut::WRegWsp() const
    requires(std::is_same_v<T, oaknut::WReg>)
    {
        return reg.value();
    }

    operator oaknut::XRegSp() const
    requires(std::is_same_v<T, oaknut::XReg>)
    {
        return reg.value();
    }

    T operator*() const { return reg.value(); }
    const T* operator->() const { return &reg.value(); }

    ~RAReg();
    RAReg(RAReg&& other)
            : reg_alloc{other.reg_alloc}
            , rw{std::exchange(other.rw, RWType::Void)}
            , read_value{std::exchange(other.read_value, {})}
            , write_value{std::exchange(other.write_value, nullptr)}
            , reg{std::exchange(other.reg, std::nullopt)} {
    }
    RAReg& operator=(RAReg&&) = delete;

private:
    friend class RegAlloc;
    explicit RAReg(RegAlloc& reg_alloc, RWType rw, const IR::Value& read_value, const IR::Inst* write_value);

    RAReg(const RAReg&) = delete;
    RAReg& operator=(const RAReg&) = delete;

    void Realize();

    RegAlloc& reg_alloc;
    RWType rw;
    IR::Value read_value;
    const IR::Inst* write_value;
    std::optional<T> reg;
};

struct HostLocInfo final {
    static constexpr size_t kInlineValues = 4;
    std::array<const IR::Inst*, kInlineValues> inline_values{};
    u8 inline_count = 0;
    std::vector<const IR::Inst*> overflow_values;
    size_t locked = 0;
    bool realized = false;
    size_t uses_this_inst = 0;
    size_t accumulated_uses = 0;
    size_t expected_uses = 0;

    bool Empty() const { return inline_count == 0; }
    void PushValue(const IR::Inst* v) {
        if (inline_count < kInlineValues) {
            inline_values[inline_count++] = v;
        } else {
            overflow_values.push_back(v);
        }
    }
    template<typename Fn>
    void ForEachValue(Fn&& fn) const {
        for (u8 i = 0; i < inline_count; ++i) {
            fn(inline_values[i]);
        }
        for (const IR::Inst* v : overflow_values) {
            fn(v);
        }
    }
    void ClearValues() {
        ForEachValue([](const IR::Inst* v) { v->SetRALoc(IR::Inst::kInvalidRALoc); });
        inline_count = 0;
        if (!overflow_values.empty()) {
            overflow_values.clear();
        }
    }
    void AssignRALoc(u8 tag) const {
        ForEachValue([tag](const IR::Inst* v) { v->SetRALoc(tag); });
    }

    bool Contains(const IR::Inst*) const;
    void SetupScratchLocation();
    void SetupLocation(const IR::Inst*, u8 tag);
    bool IsCompletelyEmpty() const;
    bool MaybeAllocatable() const;
    bool IsOneRemainingUse() const;
    bool UpdateUses();
};

class RegAlloc final {
public:
    using ArgumentInfo = std::array<Argument, IR::max_arg_count>;

    explicit RegAlloc(oaknut::CodeGenerator& code, FpsrManager& fpsr_manager, std::span<const int> gpr_order, std::span<const int> fpr_order)
            : code{code}, fpsr_manager{fpsr_manager}, gpr_order{gpr_order}, fpr_order{fpr_order} {}

    ArgumentInfo GetArgumentInfo(IR::Inst* inst);
    bool WasValueDefined(IR::Inst* inst) const;

    auto ReadX(Argument& arg) { return RAReg<oaknut::XReg>{*this, RWType::Read, arg.value, nullptr}; }
    auto ReadW(Argument& arg) { return RAReg<oaknut::WReg>{*this, RWType::Read, arg.value, nullptr}; }

    auto ReadQ(Argument& arg) { return RAReg<oaknut::QReg>{*this, RWType::Read, arg.value, nullptr}; }
    auto ReadD(Argument& arg) { return RAReg<oaknut::DReg>{*this, RWType::Read, arg.value, nullptr}; }
    auto ReadS(Argument& arg) { return RAReg<oaknut::SReg>{*this, RWType::Read, arg.value, nullptr}; }
    auto ReadH(Argument& arg) { return RAReg<oaknut::HReg>{*this, RWType::Read, arg.value, nullptr}; }
    auto ReadB(Argument& arg) { return RAReg<oaknut::BReg>{*this, RWType::Read, arg.value, nullptr}; }

    template<size_t size>
    auto ReadReg(Argument& arg) {
        if constexpr (size == 64) {
            return ReadX(arg);
        } else if constexpr (size == 32) {
            return ReadW(arg);
        } else {
            ASSERT_FALSE("Invalid size to ReadReg {}", size);
        }
    }

    template<size_t size>
    auto ReadVec(Argument& arg) {
        if constexpr (size == 128) {
            return ReadQ(arg);
        } else if constexpr (size == 64) {
            return ReadD(arg);
        } else if constexpr (size == 32) {
            return ReadS(arg);
        } else if constexpr (size == 16) {
            return ReadH(arg);
        } else if constexpr (size == 8) {
            return ReadB(arg);
        } else {
            ASSERT_FALSE("Invalid size to ReadVec {}", size);
        }
    }

    auto WriteX(IR::Inst* inst) { return RAReg<oaknut::XReg>{*this, RWType::Write, {}, inst}; }
    auto WriteW(IR::Inst* inst) { return RAReg<oaknut::WReg>{*this, RWType::Write, {}, inst}; }

    auto WriteQ(IR::Inst* inst) { return RAReg<oaknut::QReg>{*this, RWType::Write, {}, inst}; }
    auto WriteD(IR::Inst* inst) { return RAReg<oaknut::DReg>{*this, RWType::Write, {}, inst}; }
    auto WriteS(IR::Inst* inst) { return RAReg<oaknut::SReg>{*this, RWType::Write, {}, inst}; }
    auto WriteH(IR::Inst* inst) { return RAReg<oaknut::HReg>{*this, RWType::Write, {}, inst}; }
    auto WriteB(IR::Inst* inst) { return RAReg<oaknut::BReg>{*this, RWType::Write, {}, inst}; }

    auto WriteFlags(IR::Inst* inst) { return RAReg<FlagsTag>{*this, RWType::Write, {}, inst}; }

    template<size_t size>
    auto WriteReg(IR::Inst* inst) {
        if constexpr (size == 64) {
            return WriteX(inst);
        } else if constexpr (size == 32) {
            return WriteW(inst);
        } else {
            ASSERT_FALSE("Invalid size to WriteReg {}", size);
        }
    }

    template<size_t size>
    auto WriteVec(IR::Inst* inst) {
        if constexpr (size == 128) {
            return WriteQ(inst);
        } else if constexpr (size == 64) {
            return WriteD(inst);
        } else if constexpr (size == 32) {
            return WriteS(inst);
        } else if constexpr (size == 16) {
            return WriteH(inst);
        } else if constexpr (size == 8) {
            return WriteB(inst);
        } else {
            ASSERT_FALSE("Invalid size to WriteVec {}", size);
        }
    }

    auto ReadWriteX(Argument& arg, const IR::Inst* inst) { return RAReg<oaknut::XReg>{*this, RWType::ReadWrite, arg.value, inst}; }
    auto ReadWriteW(Argument& arg, const IR::Inst* inst) { return RAReg<oaknut::WReg>{*this, RWType::ReadWrite, arg.value, inst}; }

    auto ReadWriteQ(Argument& arg, const IR::Inst* inst) { return RAReg<oaknut::QReg>{*this, RWType::ReadWrite, arg.value, inst}; }
    auto ReadWriteD(Argument& arg, const IR::Inst* inst) { return RAReg<oaknut::DReg>{*this, RWType::ReadWrite, arg.value, inst}; }
    auto ReadWriteS(Argument& arg, const IR::Inst* inst) { return RAReg<oaknut::SReg>{*this, RWType::ReadWrite, arg.value, inst}; }
    auto ReadWriteH(Argument& arg, const IR::Inst* inst) { return RAReg<oaknut::HReg>{*this, RWType::ReadWrite, arg.value, inst}; }
    auto ReadWriteB(Argument& arg, const IR::Inst* inst) { return RAReg<oaknut::BReg>{*this, RWType::ReadWrite, arg.value, inst}; }

    template<size_t size>
    auto ReadWriteReg(Argument& arg, const IR::Inst* inst) {
        if constexpr (size == 64) {
            return ReadWriteX(arg, inst);
        } else if constexpr (size == 32) {
            return ReadWriteW(arg, inst);
        } else {
            ASSERT_FALSE("Invalid size to ReadWriteReg {}", size);
        }
    }

    template<size_t size>
    auto ReadWriteVec(Argument& arg, const IR::Inst* inst) {
        if constexpr (size == 128) {
            return ReadWriteQ(arg, inst);
        } else if constexpr (size == 64) {
            return ReadWriteD(arg, inst);
        } else if constexpr (size == 32) {
            return ReadWriteS(arg, inst);
        } else if constexpr (size == 16) {
            return ReadWriteH(arg, inst);
        } else if constexpr (size == 8) {
            return ReadWriteB(arg, inst);
        } else {
            ASSERT_FALSE("Invalid size to ReadWriteVec {}", size);
        }
    }

    void PrepareForCall(std::optional<Argument::copyable_reference> arg0 = {}, std::optional<Argument::copyable_reference> arg1 = {}, std::optional<Argument::copyable_reference> arg2 = {}, std::optional<Argument::copyable_reference> arg3 = {});

    void DefineAsExisting(IR::Inst* inst, Argument& arg);
    void DefineAsRegister(IR::Inst* inst, oaknut::Reg reg);

    void ReadWriteFlags(Argument& read, IR::Inst* write);
    void SpillFlags();
    void SpillAll();

    /// A general-purpose register the instruction being emitted may use as a temporary.
    /// Take it after realizing the instruction's operands; it is released when the
    /// ScratchGpr goes away (before the instruction's emitter returns).
    class ScratchGpr final {
    public:
        explicit ScratchGpr(RegAlloc& reg_alloc);
        ~ScratchGpr();
        ScratchGpr(const ScratchGpr&) = delete;
        ScratchGpr& operator=(const ScratchGpr&) = delete;

        oaknut::XReg X() const { return oaknut::XReg{index}; }
        oaknut::WReg W() const { return oaknut::WReg{index}; }

    private:
        RegAlloc& reg_alloc;
        int index;
    };

    template<typename... Ts>
    static void Realize(Ts&... rs) {
        static_assert((mcl::is_instance_of_template<RAReg, Ts>() && ...));
        (rs.Realize(), ...);
    }

    void UpdateAllUses();
    void AssertAllUnlocked() const;
    void AssertNoMoreUses() const;

    void EmitVerboseDebuggingOutput();

private:
    friend struct Argument;
    template<typename>
    friend struct RAReg;

    template<HostLoc::Kind kind>
    int GenerateImmediate(const IR::Value& value);
    template<HostLoc::Kind kind>
    int RealizeReadImpl(const IR::Value& value);
    template<HostLoc::Kind kind>
    int RealizeWriteImpl(const IR::Inst* value);
    template<HostLoc::Kind kind>
    int RealizeReadWriteImpl(const IR::Value& read_value, const IR::Inst* write_value);

    int AllocateRegister(const std::array<HostLocInfo, 32>& regs, std::span<const int> order) const;
    void SpillGpr(int index);
    void SpillFpr(int index);
    void AssertNotDefinedYet(const IR::Inst* inst) const;
    int FindFreeSpill();

    void LoadCopyInto(const IR::Value& value, oaknut::XReg reg);
    void LoadCopyInto(const IR::Value& value, oaknut::QReg reg);

    static u8 EncodeLoc(HostLoc loc) {
        switch (loc.kind) {
        case HostLoc::Kind::Gpr:
            return static_cast<u8>(loc.index);
        case HostLoc::Kind::Fpr:
            return static_cast<u8>(32 + loc.index);
        case HostLoc::Kind::Flags:
            return 64;
        case HostLoc::Kind::Spill:
            return static_cast<u8>(65 + loc.index);
        }
        return IR::Inst::kInvalidRALoc;
    }

    static std::optional<HostLoc> DecodeLoc(u8 tag) {
        if (tag == IR::Inst::kInvalidRALoc) {
            return std::nullopt;
        }
        if (tag < 32) {
            return HostLoc{HostLoc::Kind::Gpr, tag};
        }
        if (tag < 64) {
            return HostLoc{HostLoc::Kind::Fpr, tag - 32};
        }
        if (tag == 64) {
            return HostLoc{HostLoc::Kind::Flags, 0};
        }
        return HostLoc{HostLoc::Kind::Spill, tag - 65};
    }

    void MarkLive(HostLoc loc) {
        switch (loc.kind) {
        case HostLoc::Kind::Gpr:
            live_gprs |= (u32{1} << loc.index);
            break;
        case HostLoc::Kind::Fpr:
            live_fprs |= (u32{1} << loc.index);
            break;
        case HostLoc::Kind::Flags:
            live_flags = true;
            break;
        case HostLoc::Kind::Spill:
            live_spills |= (u64{1} << loc.index);
            break;
        }
    }

    void ClearLive(HostLoc loc) {
        switch (loc.kind) {
        case HostLoc::Kind::Gpr:
            live_gprs &= ~(u32{1} << loc.index);
            break;
        case HostLoc::Kind::Fpr:
            live_fprs &= ~(u32{1} << loc.index);
            break;
        case HostLoc::Kind::Flags:
            live_flags = false;
            break;
        case HostLoc::Kind::Spill:
            live_spills &= ~(u64{1} << loc.index);
            break;
        }
    }

    void MarkDirty(HostLoc loc) {
        switch (loc.kind) {
        case HostLoc::Kind::Gpr:
            dirty_gprs |= (u32{1} << loc.index);
            break;
        case HostLoc::Kind::Fpr:
            dirty_fprs |= (u32{1} << loc.index);
            break;
        case HostLoc::Kind::Flags:
            dirty_flags = true;
            break;
        case HostLoc::Kind::Spill:
            dirty_spills |= (u64{1} << loc.index);
            break;
        }
    }

    void ClearDirty(HostLoc loc) {
        switch (loc.kind) {
        case HostLoc::Kind::Gpr:
            dirty_gprs &= ~(u32{1} << loc.index);
            break;
        case HostLoc::Kind::Fpr:
            dirty_fprs &= ~(u32{1} << loc.index);
            break;
        case HostLoc::Kind::Flags:
            dirty_flags = false;
            break;
        case HostLoc::Kind::Spill:
            dirty_spills &= ~(u64{1} << loc.index);
            break;
        }
    }

    void MoveLocation(HostLoc from, HostLoc to) {
        HostLocInfo& src = ValueInfo(from);
        HostLocInfo& dst = ValueInfo(to);
        dst = std::exchange(src, {});
        dst.AssignRALoc(EncodeLoc(to));
        ClearLive(from);
        MarkLive(to);
        ClearDirty(from);
        if (dst.uses_this_inst || dst.accumulated_uses == dst.expected_uses) {
            MarkDirty(to);
        }
    }

    void MarkRealized(HostLoc loc) {
        switch (loc.kind) {
        case HostLoc::Kind::Gpr:
            realized_gprs |= (u32{1} << loc.index);
            break;
        case HostLoc::Kind::Fpr:
            realized_fprs |= (u32{1} << loc.index);
            break;
        case HostLoc::Kind::Flags:
            realized_flags = true;
            break;
        case HostLoc::Kind::Spill:
            ASSERT_FALSE("Spill locations cannot be realized");
        }
    }

    void SetRealized(HostLoc loc) {
        ValueInfo(loc).realized = true;
        MarkRealized(loc);
    }

    void ClearRealized(HostLoc loc) {
        ValueInfo(loc).realized = false;
        switch (loc.kind) {
        case HostLoc::Kind::Gpr:
            realized_gprs &= ~(u32{1} << loc.index);
            break;
        case HostLoc::Kind::Fpr:
            realized_fprs &= ~(u32{1} << loc.index);
            break;
        case HostLoc::Kind::Flags:
            realized_flags = false;
            break;
        case HostLoc::Kind::Spill:
            break;
        }
    }

    void LockLocation(const IR::Inst* inst) {
        ValueInfo(inst).locked++;
        total_locked++;
    }

    void UnlockLocation(const IR::Inst* inst) {
        ValueInfo(inst).locked--;
        total_locked--;
    }

    std::optional<HostLoc> ValueLocation(const IR::Inst* value) const;
    HostLocInfo& ValueInfo(HostLoc host_loc);
    HostLocInfo& ValueInfo(const IR::Inst* value);

    oaknut::CodeGenerator& code;
    FpsrManager& fpsr_manager;
    std::span<const int> gpr_order;
    std::span<const int> fpr_order;

    std::array<HostLocInfo, 32> gprs;
    std::array<HostLocInfo, 32> fprs;
    HostLocInfo flags;
    std::array<HostLocInfo, SpillCount> spills;
    size_t spills_touched = 0;

    u32 live_gprs = 0;
    u32 live_fprs = 0;
    u64 live_spills = 0;
    bool live_flags = false;

    u32 dirty_gprs = 0;
    u32 dirty_fprs = 0;
    u64 dirty_spills = 0;
    bool dirty_flags = false;

    u32 realized_gprs = 0;
    u32 realized_fprs = 0;
    bool realized_flags = false;
    size_t total_locked = 0;

    mutable u32 evict_cursor = 0;
};

template<typename T>
RAReg<T>::RAReg(RegAlloc& reg_alloc, RWType rw, const IR::Value& read_value, const IR::Inst* write_value)
        : reg_alloc{reg_alloc}, rw{rw}, read_value{read_value}, write_value{write_value} {
    if (rw != RWType::Write && !read_value.IsImmediate()) {
        reg_alloc.LockLocation(read_value.GetInst());
    }
}

template<typename T>
RAReg<T>::~RAReg() {
    if (rw != RWType::Write && !read_value.IsImmediate()) {
        reg_alloc.UnlockLocation(read_value.GetInst());
    }
    if (reg) {
        reg_alloc.ClearRealized(HostLoc{kind, reg->index()});
    }
}

template<typename T>
void RAReg<T>::Realize() {
    switch (rw) {
    case RWType::Read:
        reg = T{reg_alloc.RealizeReadImpl<kind>(read_value)};
        break;
    case RWType::Write:
        reg = T{reg_alloc.RealizeWriteImpl<kind>(write_value)};
        break;
    case RWType::ReadWrite:
        reg = T{reg_alloc.RealizeReadWriteImpl<kind>(read_value, write_value)};
        break;
    default:
        ASSERT_FALSE("Invalid RWType");
    }
}

}  // namespace Dynarmic::Backend::Arm64
