/* This file is part of the dynarmic project.
 * Copyright (c) 2021 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <memory>
#include <cstdio>
#include <atomic>
#include <chrono>
#include <mutex>
#include <new>

#include <boost/icl/interval_set.hpp>
#include <mcl/assert.hpp>
#include <mcl/scope_exit.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/backend/arm64/a32_address_space.h"
#include "dynarmic/backend/arm64/a32_core.h"
#include "dynarmic/backend/arm64/a32_jitstate.h"
#include "dynarmic/common/atomic.h"
#include "dynarmic/interface/A32/a32.h"

namespace Dynarmic::A32 {

using namespace Backend::Arm64;

struct Jit::Impl final {
    Impl(Jit* jit_interface, A32::UserConfig conf)
            : jit_interface(jit_interface)
            , conf(conf)
            , current_address_space(std::make_unique<A32AddressSpace>(conf))
            , core(conf) {
        current_state.cp15_uro_ptr = conf.cp15_uro_ptr;
        current_state.cp15_uprw_ptr = conf.cp15_uprw_ptr;
        current_address_space->SetHaltReason(&halt_reason);
    }

    HaltReason Run() {
        ASSERT(!jit_interface->is_executing);
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&halt_reason)));

        jit_interface->is_executing = true;
        SCOPE_EXIT {
            jit_interface->is_executing = false;
        };

        HaltReason hr = core.Run(*current_address_space, current_state, &halt_reason);

        PerformRequestedCacheInvalidation(hr);

        return hr;
    }

    HaltReason Step() {
        ASSERT(!jit_interface->is_executing);
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&halt_reason)));

        jit_interface->is_executing = true;
        SCOPE_EXIT {
            jit_interface->is_executing = false;
        };

        HaltReason hr = core.Step(*current_address_space, current_state, &halt_reason);

        PerformRequestedCacheInvalidation(hr);

        return hr;
    }

    void ClearCache() {
        std::unique_lock lock{invalidation_mutex};
        invalidate_entire_cache = true;
        HaltExecution(HaltReason::CacheInvalidation);
    }

    void ClearCacheNow() {
        ASSERT(!jit_interface->is_executing);
        std::unique_lock lock{invalidation_mutex};
        current_address_space->ClearCache();
        invalidate_entire_cache = false;
        invalid_cache_ranges.clear();
        ClearHalt(HaltReason::CacheInvalidation);
    }

    void InvalidateCacheRange(std::uint32_t start_address, std::size_t length) {
        std::unique_lock lock{invalidation_mutex};
        invalid_cache_ranges.add(boost::icl::discrete_interval<u32>::closed(start_address, static_cast<u32>(start_address + length - 1)));
        HaltExecution(HaltReason::CacheInvalidation);
    }

    void Reset() {
        current_state = {};
        current_state.cp15_uro_ptr = conf.cp15_uro_ptr;
        current_state.cp15_uprw_ptr = conf.cp15_uprw_ptr;
    }

    void HaltExecution(HaltReason hr) {
        Atomic::Or(&halt_reason, static_cast<u32>(hr));
        Atomic::Barrier();
    }

    void ClearHalt(HaltReason hr) {
        Atomic::And(&halt_reason, ~static_cast<u32>(hr));
        Atomic::Barrier();
    }

    std::array<std::uint32_t, 16>& Regs() {
        return current_state.regs;
    }

    const std::array<std::uint32_t, 16>& Regs() const {
        return current_state.regs;
    }

    std::array<std::uint32_t, 64>& ExtRegs() {
        return current_state.ext_regs;
    }

    const std::array<std::uint32_t, 64>& ExtRegs() const {
        return current_state.ext_regs;
    }

    std::uint32_t Cpsr() const {
        return current_state.Cpsr();
    }

    void SetCpsr(std::uint32_t value) {
        current_state.SetCpsr(value);
    }

    std::uint32_t Fpscr() const {
        return current_state.Fpscr();
    }

    void SetFpscr(std::uint32_t value) {
        current_state.SetFpscr(value);
    }

    void ClearExclusiveState() {
        current_state.exclusive_state = false;
    }

    void DumpDisassembly() const {
        ASSERT_FALSE("Unimplemented");
    }

private:
    /// A larger, empty address space, or nullptr if the cache cannot grow (now).
    std::unique_ptr<A32AddressSpace> BuildGrownAddressSpace() {
        const size_t new_size = conf.code_cache_max_size;
        if (new_size <= conf.code_cache_size || !conf.prepare_code_cache_growth || !conf.prepare_code_cache_growth(new_size)) {
            return nullptr;
        }
        A32::UserConfig new_conf = conf;
        new_conf.code_cache_size = new_size;
        new_conf.compact_code_cache = false;  // full-size spare
        try {
            auto result = std::make_unique<A32AddressSpace>(new_conf);
            result->SetHaltReason(&halt_reason);
            return result;
        } catch (const std::bad_alloc&) {
            return nullptr;
        }
    }

    void PerformRequestedCacheInvalidation(HaltReason hr) {
        if (current_address_space->ClearCacheRequested()) {
            // Outside the lock: preparing executable memory can take a while. Invalidations
            // requested meanwhile are covered, as the new cache is empty.
            std::unique_ptr<A32AddressSpace> grown = BuildGrownAddressSpace();

            std::unique_lock lock{invalidation_mutex};
            if (grown) {
                std::fprintf(stderr, "dynarmic: code cache grown from %g to %zu MiB\n", double(conf.code_cache_size) / (1 << 20), conf.code_cache_max_size >> 20);
                current_address_space = std::move(grown);
                conf.code_cache_size = conf.code_cache_max_size;
                conf.compact_code_cache = false;
                invalidate_entire_cache = false;
                invalid_cache_ranges.clear();
                ClearHalt(HaltReason::CacheInvalidation);
                return;
            }
            static std::atomic<unsigned> full_clears{0};
            const unsigned n = ++full_clears;
            if (n <= 64 || (n & (n - 1)) == 0) {
                static const auto start = std::chrono::steady_clock::now();
                const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                if (conf.code_slab) {
                    const auto s = conf.code_slab->GetStats();
                    const auto cause = current_address_space->LastClearCause();
                    const char* cause_name = cause == AddressSpace::ClearCause::SlabPerJitCap ? "per-jit-cap"
                        : cause == AddressSpace::ClearCause::SlabExhausted                    ? "slab-exhausted"
                                                                                              : "full";
                    std::fprintf(stderr,
                                 "dynarmic: slab code cache id=%zu cleared between runs (%s, #%u, %.1f s; "
                                 "jit=%.1f/%.1f MiB in %zu/%zu chunks; slab free=%zu/%zu peak=%zu)\n",
                                 conf.processor_id, cause_name, n, t,
                                 double(current_address_space->TotalUsedBytes()) / (1 << 20),
                                 double(current_address_space->TotalCapacityBytes()) / (1 << 20),
                                 current_address_space->OwnedChunkCount(),
                                 current_address_space->MaxChunkCount(),
                                 s.free_chunks, s.total_chunks, s.peak_used_chunks);
                } else {
                    std::fprintf(stderr, "dynarmic: code cache (%g MiB) nearly full, cleared between runs (#%u, %.1f s after the first)\n",
                                 double(conf.code_cache_size) / (1 << 20), n, t);
                }
            }
            current_address_space->ClearCache();
            invalidate_entire_cache = false;
            invalid_cache_ranges.clear();
            ClearHalt(HaltReason::CacheInvalidation);
            return;
        }
        if (Has(hr, HaltReason::CacheInvalidation)) {
            std::unique_lock lock{invalidation_mutex};

            ClearHalt(HaltReason::CacheInvalidation);

            if (invalidate_entire_cache) {
                current_address_space->ClearCache();

                invalidate_entire_cache = false;
                invalid_cache_ranges.clear();
                return;
            }

            if (!invalid_cache_ranges.empty()) {
                current_address_space->InvalidateCacheRanges(invalid_cache_ranges);

                invalid_cache_ranges.clear();
                return;
            }
        }
    }

    Jit* jit_interface;
    A32::UserConfig conf;
    A32JitState current_state{};
    std::unique_ptr<A32AddressSpace> current_address_space;
    A32Core core;

    volatile u32 halt_reason = 0;

    std::mutex invalidation_mutex;
    boost::icl::interval_set<u32> invalid_cache_ranges;
    bool invalidate_entire_cache = false;
};

Jit::Jit(UserConfig conf)
        : impl(std::make_unique<Impl>(this, conf)) {}

Jit::~Jit() = default;

HaltReason Jit::Run() {
    return impl->Run();
}

HaltReason Jit::Step() {
    return impl->Step();
}

void Jit::ClearCache() {
    impl->ClearCache();
}

void Jit::ClearCacheNow() {
    impl->ClearCacheNow();
}

void Jit::InvalidateCacheRange(std::uint32_t start_address, std::size_t length) {
    impl->InvalidateCacheRange(start_address, length);
}

void Jit::Reset() {
    impl->Reset();
}

void Jit::HaltExecution(HaltReason hr) {
    impl->HaltExecution(hr);
}

void Jit::ClearHalt(HaltReason hr) {
    impl->ClearHalt(hr);
}

std::array<std::uint32_t, 16>& Jit::Regs() {
    return impl->Regs();
}

const std::array<std::uint32_t, 16>& Jit::Regs() const {
    return impl->Regs();
}

std::array<std::uint32_t, 64>& Jit::ExtRegs() {
    return impl->ExtRegs();
}

const std::array<std::uint32_t, 64>& Jit::ExtRegs() const {
    return impl->ExtRegs();
}

std::uint32_t Jit::Cpsr() const {
    return impl->Cpsr();
}

void Jit::SetCpsr(std::uint32_t value) {
    impl->SetCpsr(value);
}

std::uint32_t Jit::Fpscr() const {
    return impl->Fpscr();
}

void Jit::SetFpscr(std::uint32_t value) {
    impl->SetFpscr(value);
}

void Jit::ClearExclusiveState() {
    impl->ClearExclusiveState();
}

void Jit::DumpDisassembly() const {
    impl->DumpDisassembly();
}

}  // namespace Dynarmic::A32
