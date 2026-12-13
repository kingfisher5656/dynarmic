// SPDX-License-Identifier: 0BSD
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace Dynarmic::Backend::Arm64 {
class A32AddressSpace;
}

namespace Dynarmic::A32 {
struct UserConfig;

/// Optional, bounded bank of unlinked AArch64 templates. One guest process,
/// one set of compilation options. No executable memory is shared.
class TranslationCache final {
public:
    explicit TranslationCache(const UserConfig& config, size_t capacity_bytes);
    ~TranslationCache();

    struct Snapshot {
        const std::byte* data;  // Immutable until this cache is destroyed.
        size_t bytes;
        size_t blocks;
        size_t disk_hits;
        size_t shared_hits;    // Other processors, this session.
        size_t local_hits;     // Clears/growth on the same processor.
        size_t rejected;       // Source words changed or no longer executable.
        size_t batches;        // Installations of two or more blocks.
        size_t ahead;          // Extra linked blocks installed by those batches.
    };

    Snapshot Inspect() const;

    /// Restore once into an unused bank. JIT construction can overlap this
    /// call because attachment reads only immutable code generation options.
    /// Join the loader before first execution, Inspect or any other bank use.
    /// The reader MUST authenticate the exact
    /// bytes and verify the backend build identity before returning true.
    /// A snapshot contains native code. Never accept untrusted input.
    using TrustedReader = bool (*)(void* context, std::byte* destination, size_t bytes);
    bool Restore(size_t bytes, TrustedReader read, void* context);

private:
    friend class Backend::Arm64::A32AddressSpace;
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}  // namespace Dynarmic::A32
