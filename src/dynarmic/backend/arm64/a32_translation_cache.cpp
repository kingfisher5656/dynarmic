// SPDX-License-Identifier: 0BSD
#include "dynarmic/interface/A32/translation_cache.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <mutex>
#include <new>
#include <utility>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif

#include "dynarmic/backend/arm64/a32_address_space.h"
#include "dynarmic/backend/arm64/host_features.h"
#include "dynarmic/frontend/A32/a32_location_descriptor.h"

namespace Dynarmic {
namespace {
using namespace Backend::Arm64;

// The host additionally authenticates the exact build UUID. Options which
// affect code generation must match even within one process. Page tables,
// monitor, dispatcher and callbacks themselves live in the private prelude.
using Options = std::array<u32, 18>;

Options CodeOptions(const A32::UserConfig& c) {
    return {3, static_cast<u32>(c.arch_version), static_cast<u32>(c.optimizations),
            c.unsafe_optimizations, c.page_table != nullptr, c.write_page_table != nullptr,
            c.absolute_offset_page_table, static_cast<u32>(c.page_table_pointer_mask_bits),
            c.detect_misaligned_access_via_page_table, c.only_detect_misalignment_via_page_table_on_page_boundary,
            c.global_monitor != nullptr, c.hook_isb, c.hook_hint_instructions, c.define_unpredictable_behaviour,
            c.wall_clock_cntpct, c.check_halt_on_memory_access, c.enable_cycle_counting,
            u32(c.always_little_endian) | (u32(GetHostFeatures().lse) << 1) |
            (u32(c.cp15_uro_ptr != nullptr) << 2) | (u32(c.cp15_uprw_ptr != nullptr) << 3)};
}

// Fast 64-bit avalanche hash for fetched guest instruction words. Snapshots
// are independently HMAC-SHA256 authenticated by the launcher's Keychain key;
// this hash detects guest memory changes/overlays without storing raw words.
inline u64 MixWord(u64 h, u64 v) {
    h ^= v + 0x9e3779b97f4a7c15ULL;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

inline u64 HashGuestWords(u32 base, const u32* words, size_t count) {
    u64 h = MixWord(static_cast<u64>(base) | (static_cast<u64>(count) << 32), 0x517cc1b727220a95ULL);
    size_t i = 0;
    for (; i + 1 < count; i += 2) {
        const u64 pair = static_cast<u64>(words[i]) | (static_cast<u64>(words[i + 1]) << 32);
        h = MixWord(h, pair);
    }
    if (i < count) {
        h = MixWord(h, words[i]);
    }
    return h;
}

// Record the actual fetch stream, including decoder lookahead, permission
// checks and instruction substitutions. Re-reading after emission could
// associate a stale translation with a new guest mapping.
struct Fetches final : A32::TranslateCallbacks {
    explicit Fetches(A32::UserCallbacks& source, u32 pc)
            : source(source), base(pc & ~3u) {}

    std::optional<u32> MemoryReadCode(u32 address) override {
        const auto word = source.MemoryReadCode(address);
        if (valid) {
            const size_t index = (address - base) / 4;
            if (!word || (address & 3) || address < base || index >= words.size() || index > count ||
                (index < count && words[index] != *word)) {
                valid = false;
            } else if (index == count) {
                words[count++] = *word;
            }
        }
        return word;
    }

    bool PreCodeReadHook(bool thumb, u32 pc, A32::IREmitter& ir) override {
        return source.PreCodeReadHook(thumb, pc, ir);
    }
    void PreCodeTranslationHook(bool thumb, u32 pc, A32::IREmitter& ir) override {
        source.PreCodeTranslationHook(thumb, pc, ir);
    }
    u64 GetTicksForCode(bool thumb, u32 pc, u32 instruction) override {
        return source.GetTicksForCode(thumb, pc, instruction);
    }

    A32::UserCallbacks& source;
    const u32 base;
    bool valid = true;
    size_t count = 0;
    static constexpr size_t limit = 256;
    std::array<u32, limit> words;
};

// All wire fields are fixed width and have no padding. Record layout:
// header (includes 64-bit guest code hash), prelude fixups, block fixups, unlinked instructions.
struct Header {
    u64 location;
    u64 end;
    u64 code_hash;
    u32 size;
    u16 flags;
    u16 follows;  // The preceding record was this JIT's previous compilation.
    u16 words;
    u16 calls;
    u16 links;
    u16 processor;

    size_t Metadata() const { return sizeof(Header) + 4u * calls + 12u * links; }
    size_t Bytes() const { return Metadata() + size; }
};
static_assert(sizeof(Header) == 40);

template<class T>
T Read(const std::byte*& src) {
    T value;
    std::memcpy(&value, src, sizeof(T));
    src += sizeof(T);
    return value;
}

template<class T>
void Write(std::byte*& dst, T value) {
    std::memcpy(dst, &value, sizeof(T));
    dst += sizeof(T);
}

// The index only contains records written by Store or checked by Restore.
// Keep views into the immutable prefix, never pointers into the mutable index.
struct Record {
    Header h;
    const std::byte* payload;
    CodePtr entry;

    void Load(const std::byte* p) {
        h = Read<Header>(p);
        payload = p;
    }

    const std::byte* Calls() const { return payload; }
    const std::byte* Links() const { return Calls() + 4u * h.calls; }
    const std::byte* Code() const { return Links() + 12u * h.links; }
    const std::byte* Next() const { return Code() + h.size; }

    bool BranchesTo(u64 location) const {
        auto* p = Links();
        for (size_t i = 0; i < h.links; ++i) {
            Read<u16>(p);
            const auto kind = static_cast<BlockRelocationType>(Read<u16>(p));
            if (Read<u64>(p) == location && kind != BlockRelocationType::MoveToScratch1)
                return true;
        }
        return false;
    }

    // Only the demanded block may fall back to scalar instruction fetches.
    // Read-ahead requires explicit permission from the host for every word.
    enum class Match { Miss, Scalar, Batch };
    Match Check(A32::UserCallbacks& source, bool demand) const {
        const auto base = static_cast<u32>(h.location) & ~3u;
        const size_t bytes = 4u * h.words;
        if ((base & 4095u) + bytes <= 4096 &&
            !A32::LocationDescriptor{IR::LocationDescriptor{h.location}}.SingleStepping()) {
            std::array<u32, Fetches::limit> current;
            if (source.MemoryReadCodeForReplay(base, current.data(), h.words))
                return HashGuestWords(base, current.data(), h.words) == h.code_hash ? Match::Batch : Match::Miss;
        }
        if (!demand)
            return Match::Miss;
        std::array<u32, Fetches::limit> current;
        for (u32 i = 0; i < h.words; ++i) {
            const auto word = source.MemoryReadCode(base + i * 4);
            if (!word)
                return Match::Miss;
            current[i] = *word;
        }
        return HashGuestWords(base, current.data(), h.words) == h.code_hash ? Match::Scalar : Match::Miss;
    }
};

bool ValidRecord(const Header& h, const std::byte* p, size_t available) {
    const auto pc = static_cast<u32>(h.location);
    const auto end = static_cast<u32>(h.end);
    if (h.follows > 1 || !h.words || h.words > Fetches::limit || !h.size || h.size > UINT16_MAX ||
        (h.size & 3) || (h.flags & 3) || h.flags >= h.size ||
        end <= pc || end - (pc & ~3u) > 4u * h.words || h.Bytes() > available)
        return false;
    const auto* instructions = p + 4u * h.calls + 12u * h.links;
    for (size_t i = 0; i < h.calls + size_t(h.links); ++i) {
        const auto offset = Read<u16>(p);
        const auto kind = Read<u16>(p);
        if ((offset & 3) || offset >= h.size)
            return false;
        const auto* site = instructions + offset;
        if (i < h.calls) {
            if (kind > static_cast<u16>(LinkTarget::GetTicksRemaining))
                return false;
        } else {
            Read<u64>(p);
            if (kind > static_cast<u16>(BlockRelocationType::BranchFlagsValid))
                return false;
            if (kind == static_cast<u16>(BlockRelocationType::MoveToScratch1) &&
                (offset + 8u > h.size || Read<u32>(site) != 0xd4200000))
                return false;
        }
        if (Read<u32>(site) != 0xd503201f)  // NOP relocation placeholder
            return false;
    }
    return true;
}
}  // namespace

namespace A32 {

struct TranslationCache::Impl {
    explicit Impl(const UserConfig& config, size_t bytes)
            : options(CodeOptions(config)), capacity(std::clamp<size_t>(bytes, sizeof(Options), 128u << 20)) {
#if !defined(_WIN32)
        if (capacity >= (1u << 20)) {
            void* mapped = mmap(nullptr, capacity, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
            if (mapped == MAP_FAILED)
                throw std::bad_alloc{};
            storage = static_cast<std::byte*>(mapped);
            storage_mmap = true;
        } else
#endif
        {
            storage = new std::byte[capacity];
        }
        std::memcpy(storage, options.data(), sizeof(options));
    }

    ~Impl() {
#if !defined(_WIN32)
        if (storage_mmap) {
            munmap(storage, capacity);
            return;
        }
#endif
        delete[] storage;
    }

    // The arena never moves. Readers hold the lock only while finding a
    // record. No fetch, JIT operation, signing or file IO holds this lock.
    const Options options;
    const size_t capacity;
    std::byte* storage = nullptr;
    bool storage_mmap = false;
    std::mutex mutex;
    size_t used = sizeof(Options);
    size_t restored = 0;
    static constexpr size_t max_blocks = 524288;
    tsl::robin_map<u64, u32> index;
    std::atomic<size_t> disk{0}, shared{0}, local{0}, rejected{0};
    std::atomic<size_t> batches{0}, ahead{0};

    // Capture the end of the published prefix under the lock. Never read
    // a record another processor is still appending, or cross from restored
    // records into this session's unrelated compilation order.
    const std::byte* Find(u64 location, Record& first, bool& collect, bool& from_disk) {
        std::lock_guard lock{mutex};
        const auto it = index.find(location);
        if (it == index.end()) {
            collect = index.size() < max_blocks && capacity - used >= 64;
            return nullptr;
        }
        from_disk = it->second < restored;
        first.Load(storage + it->second);
        return storage + (from_disk ? restored : used);
    }

    size_t Store(size_t last_end, const Fetches& fetched, u64 location, u64 end, size_t id, const EmittedBlockInfo& info, const std::byte* bytes) {
        if (!info.relocatable || !fetched.valid || !fetched.count || !info.fastmem_patch_info.empty() ||
            info.size > UINT16_MAX || static_cast<size_t>(info.flags_entry_offset) >= info.size ||
            info.relocations.size() > UINT16_MAX || id > UINT16_MAX ||
            static_cast<u32>(end) <= static_cast<u32>(location))
            return 0;
        const size_t links = info.block_relocations.size();
        if (links > UINT16_MAX)
            return 0;
        const u64 hash = HashGuestWords(fetched.base, fetched.words.data(), fetched.count);
        Header h{location, end, hash, static_cast<u32>(info.size), static_cast<u16>(info.flags_entry_offset), 0,
                 static_cast<u16>(fetched.count), static_cast<u16>(info.relocations.size()),
                 static_cast<u16>(links), static_cast<u16>(id)};

        std::lock_guard lock{mutex};
        if (index.size() >= max_blocks || h.Bytes() > capacity - used || !index.emplace(location, static_cast<u32>(used)).second)
            return 0;
        auto* p = storage + used;
        // Skip read-ahead across an uncacheable block, a hit, a clear or
        // records interleaved from other JITs, even on the same processor.
        h.follows = last_end == used;
        Write(p, h);
        for (const auto& [offset, target] : info.relocations) {
            Write(p, static_cast<u16>(offset));
            Write(p, static_cast<u16>(target));
        }
        for (const auto& [target, link] : info.block_relocations) {
            Write(p, static_cast<u16>(link.code_offset));
            Write(p, static_cast<u16>(link.type));
            Write(p, target.Value());
        }
        std::memcpy(p, bytes, h.size);
        used += h.Bytes();
        return used;
    }
};

TranslationCache::TranslationCache(const UserConfig& config, size_t capacity_bytes)
        : impl(std::make_unique<Impl>(config, capacity_bytes)) {}

TranslationCache::~TranslationCache() = default;

TranslationCache::Snapshot TranslationCache::Inspect() const {
    std::lock_guard lock{impl->mutex};
    return {impl->storage, impl->used, impl->index.size(), impl->disk.load(),
            impl->shared.load(), impl->local.load(), impl->rejected.load(),
            impl->batches.load(), impl->ahead.load()};
}

bool TranslationCache::Restore(size_t bytes, TrustedReader read, void* context) {
    if (!read || bytes <= sizeof(Options) || bytes > impl->capacity || !impl->index.empty())
        return false;

    auto* const data = impl->storage;
    if (!read(context, data, bytes) || std::memcmp(data, impl->options.data(), sizeof(Options)) != 0) {
        std::memcpy(data, impl->options.data(), sizeof(Options));
        return false;
    }

    decltype(impl->index) index;
    index.reserve(std::min<size_t>(Impl::max_blocks, bytes / 180 + 64));
    for (size_t offset = sizeof(Options); offset < bytes;) {
        if (bytes - offset < sizeof(Header) || index.size() == Impl::max_blocks)
            return false;
        const auto* p = data + offset;
        const auto h = Read<Header>(p);
        if (!ValidRecord(h, p, bytes - offset) || !index.emplace(h.location, static_cast<u32>(offset)).second)
            return false;
        offset += h.Bytes();
    }
    impl->index.swap(index);
    impl->used = impl->restored = bytes;
    return true;
}
}  // namespace A32

namespace Backend::Arm64 {

void A32AddressSpace::AttachTranslations() {
    // A startup loader can still be building the index. Only immutable
    // options are available here. Execution waits for the host's join.
    reuse_translations = conf.translation_cache && !conf.fastmem_pointer &&
                         !conf.very_verbose_debugging_output && conf.translation_cache->impl->options == CodeOptions(conf);
}

CodePtr A32AddressSpace::TryReplay(IR::LocationDescriptor descriptor, bool& collect, size_t& replayed) {
    auto& cache = *conf.translation_cache->impl;
    bool from_disk = false;
    std::array<Record, 64> records;
    auto& first = records.front();
    const auto* limit = cache.Find(descriptor.Value(), first, collect, from_disk);
    if (!limit)
        return nullptr;
    const auto match = first.Check(*conf.callbacks, true);
    if (match == Record::Match::Miss) {
        cache.rejected.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }

    // Follow observed direct edges across validated RX pages. Avoid speculative
    // installs near the chunk/growth reserve.
    size_t count = 1;
    size_t bytes = first.h.size;
    constexpr size_t max_batch_bytes = 32 * 1024;
    if (slab && first.h.size > GetRemainingSize()) {
        if (!TryAllocateNewChunk()) {
            collect = false;
            return nullptr;
        }
    }
    size_t batch_byte_limit = max_batch_bytes;
    bool allow_ahead = false;
    if (match == Record::Match::Batch) {
        if (slab) {
            const size_t rem = GetRemainingSize();
            if (rem >= slab_chunk_rollover_reserve + first.h.size) {
                allow_ahead = true;
                batch_byte_limit = std::min(max_batch_bytes, rem - slab_chunk_rollover_reserve);
            }
        } else {
            allow_ahead = GetRemainingSize() >=
                std::max(compact_reserve ? compact_reserve : (size_t{2} << 20), code_cache_size / 4) + max_batch_bytes;
        }
    }
    while (allow_ahead && count < records.size() && bytes < batch_byte_limit) {
        const auto& previous = records[count - 1];
        if (!previous.h.links || previous.Next() >= limit)
            break;
        auto& next = records[count];
        next.Load(previous.Next());
        if (!next.h.follows || next.h.processor != first.h.processor || bytes + next.h.size > batch_byte_limit ||
            !previous.BranchesTo(next.h.location) || Get(IR::LocationDescriptor{next.h.location}) ||
            next.Check(*conf.callbacks, false) != Record::Match::Batch)
            break;
        bytes += next.h.size;
        ++count;
    }

    // No guest execution or external fetch callbacks between opening the
    // write window and flushing. Register every destination before fixing
    // up outgoing links. Only sites in earlier batches need relinking.
    static_assert(UINT16_MAX < compact_block_limit);
    BeginEmit();
    code.set_write_end(nullptr);
    ASSERT(bytes <= GetRemainingSize());
    auto flush_begin = code.xptr<CodePtr>();
    const auto batch_end = flush_begin + bytes;
    const std::span<Record> batch{records.data(), count};
    for (auto& record : batch) {
        const IR::LocationDescriptor start{record.h.location};
        record.entry = code.xptr<CodePtr>();
        std::memcpy(code.wptr<CodePtr>(), record.Code(), record.h.size);
        code.set_offset(code.offset() + static_cast<std::ptrdiff_t>(record.h.size));
        RegisterEntry(start, record.entry, record.h.flags);
        RelinkForDescriptor(start, record.entry, &flush_begin, batch_end);
    }

    // Consume packed fixups directly. No temporary target maps or
    // relocation vectors are needed for replay.
    for (const auto& record : batch) {
        auto* p = record.Calls();
        for (size_t i = 0; i < record.h.calls; ++i) {
            const auto site = Read<u16>(p);
            const Relocation call{site, static_cast<LinkTarget>(Read<u16>(p))};
            LinkPrelude(record.entry, {&call, 1});
        }
        for (size_t i = 0; i < record.h.links; ++i) {
            const auto site = Read<u16>(p);
            const BlockRelocation link{site, static_cast<BlockRelocationType>(Read<u16>(p))};
            const IR::LocationDescriptor target{Read<u64>(p)};
            LinkTargetBlock(record.entry, target, {&link, 1});
        }
    }
    InvalidateCode(reinterpret_cast<u32*>(flush_begin), static_cast<size_t>(code.xptr<CodePtr>() - flush_begin));
    ProtectCodeMemory();
    for (const auto& record : batch) {
        RegisterNewBasicBlock(IR::LocationDescriptor{record.h.location}, IR::LocationDescriptor{record.h.end});
    }
    RequestClearIfNearlyFull();
    auto& hits = from_disk ? cache.disk : (first.h.processor == conf.processor_id ? cache.local : cache.shared);
    hits.fetch_add(count, std::memory_order_relaxed);
    if (count > 1) {
        cache.batches.fetch_add(1, std::memory_order_relaxed);
        cache.ahead.fetch_add(count - 1, std::memory_order_relaxed);
    }
    replayed = count;
    return first.entry;
}

CodePtr A32AddressSpace::CompileBlock(IR::LocationDescriptor descriptor, size_t& replayed, u32 max_instructions, u32& translated_instructions) {
    if (!reuse_translations) {
        auto block = TranslateBlock(descriptor, conf.callbacks, max_instructions, &translated_instructions);
        return Emit(std::move(block)).entry_point;
    }

    const auto previous_end = std::exchange(last_record_end, 0);
    bool collect = false;
    if (auto entry = TryReplay(descriptor, collect, replayed))
        return entry;
    if (!collect) {
        auto block = TranslateBlock(descriptor, conf.callbacks, max_instructions, &translated_instructions);
        return Emit(std::move(block)).entry_point;
    }

    Fetches fetched{*conf.callbacks, A32::LocationDescriptor{descriptor}.PC()};
    auto block = TranslateBlock(descriptor, &fetched, max_instructions, &translated_instructions);
    const auto end = block.EndLocation();
    BeginEmit();
    const auto* unlinked = code.wptr<CodePtr>();
    auto info = EmitArm64(code, std::move(block), GetEmitConfig(), fastmem_manager);
    auto& cache = *conf.translation_cache->impl;
    last_record_end = cache.Store(previous_end, fetched, descriptor.Value(), end.Value(), conf.processor_id, info, unlinked);
    Publish(descriptor, end, info);
    return info.entry_point;
}
}  // namespace Backend::Arm64
}  // namespace Dynarmic
