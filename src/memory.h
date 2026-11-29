/**
 * @file memory.h
 * @brief Owns cache-line-aligned numerical storage and optional Linux page hints.
 *
 * Standard vector semantics are retained through an optional shared allocator. Large
 * allocations may receive a best-effort Transparent Huge Page hint; ordinary
 * storage remains valid if the platform declines it. Successful advice is not
 * evidence that the kernel has allocated huge pages.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <new>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace mf::memory {

// Allocate numerical storage with 64-byte alignment, checking byte-count overflow
void* allocate(std::size_t count, std::size_t element_size);
void  release(void* pointer) noexcept;

// Advise only complete pages strictly inside the supplied allocation
bool advise_huge_pages(void* pointer, std::size_t bytes) noexcept;

// Process-wide resident anonymous huge pages in KiB; -1 means unavailable
std::int64_t anonymous_huge_pages_kib();

// Dedicated numerical regions. Large allocations are aligned to 2 MiB,
// medium allocations are subdivided into aligned size-class slabs.
// The arena owns its mappings; freeing a block never allocates metadata.
enum class PagePolicy { Automatic, Huge, Small };

struct ArenaStats {
    std::size_t allocations=0, reuse_hits=0, reused_bytes=0;
    std::size_t mapped_bytes=0, peak_mapped_bytes=0, live_bytes=0;
    std::size_t page_hints_accepted=0;
};

class Arena {
public:
    static constexpr std::size_t page_bytes=2*1024*1024;
    static constexpr std::size_t threshold=64*1024;
    explicit Arena(PagePolicy policy=PagePolicy::Automatic);
    ~Arena();
    Arena(const Arena&)=delete;
    Arena& operator=(const Arena&)=delete;
    void* allocate(std::size_t bytes);
    void release(void* ptr,std::size_t bytes) noexcept;
    void trim();
    ArenaStats stats() const;
    PagePolicy policy() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/**
 * @brief Standard allocator with optional shared numerical arena for cache-line-aligned numerical vectors.
 *
 * All allocations use 64-byte alignment. Equal allocators own the same
 * arena (or both use the system allocator). This keeps vector move/swap ownership inexpensive for
 * frontal contributions. SIMD kernels must still respect row offsets: an
 * aligned base does not align every row in triangular packed storage.
 * Page-size policy is applied separately, without changing deallocation rules.
 *
 * @tparam T Numerical element type with alignment at most one cache line.
 */
template<class T>
struct AlignedAllocator {
    using value_type      = T;
    using is_always_equal = std::false_type;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;
    using propagate_on_container_copy_assignment = std::true_type;
    std::shared_ptr<Arena> arena;

    static_assert(alignof(T) <= 64);

    AlignedAllocator() noexcept = default;
    explicit AlignedAllocator(std::shared_ptr<Arena> resource) noexcept : arena(std::move(resource)) {}
    template<class U> AlignedAllocator(const AlignedAllocator<U>& other) noexcept : arena(other.arena) {}

    T* allocate(std::size_t count) {
        if (count > static_cast<std::size_t>(-1)/sizeof(T)) { throw std::bad_array_new_length(); }
        return static_cast<T*>(arena ? arena->allocate(count*sizeof(T)) : memory::allocate(count,sizeof(T)));
    }
    void deallocate(T* pointer, std::size_t count) noexcept {
        if (arena) { arena->release(pointer,count*sizeof(T)); }
        else { memory::release(pointer); }
    }

    template<class U> bool operator==(const AlignedAllocator<U>& other) const noexcept { return arena==other.arena; }
    template<class U> bool operator!=(const AlignedAllocator<U>& other) const noexcept { return !(*this==other); }
};

using Values  = std::vector<double, AlignedAllocator<double>>;
using Indices = std::vector<int, AlignedAllocator<int>>;

/**
 * @brief Aligned storage for trivial scalars whose owner initializes every entry.
 *
 * Default construction starts the scalar lifetime without writing its value.
 * Explicit value construction and copying retain standard vector behavior.
 * This lets factor columns receive their first writes in the worker that owns
 * them, instead of serially touching the entire factor before task execution.
 * Every resized entry must be written before it is read; ordinary frontal
 * buffers continue using AlignedAllocator and normal value initialization.
 */
template<class T>
struct UninitializedAllocator : AlignedAllocator<T> {
    static_assert(std::is_trivial_v<T>);

    UninitializedAllocator() noexcept = default;
    explicit UninitializedAllocator(std::shared_ptr<Arena> resource) noexcept : AlignedAllocator<T>(std::move(resource)) {}
    template<class U> UninitializedAllocator(const UninitializedAllocator<U>& other) noexcept : AlignedAllocator<T>(other) {}

    // Preserve explicit values while avoiding implicit scalar zero initialization
    template<class U, class... Args>
    void construct(U* pointer, Args&&... args) {
        if constexpr (sizeof...(Args) == 0) {
            ::new (static_cast<void*>(pointer)) U;
        } else {
            ::new (static_cast<void*>(pointer)) U(std::forward<Args>(args)...);
        }
    }

    template<class U> bool operator==(const UninitializedAllocator<U>& other) const noexcept { return this->arena==other.arena; }
    template<class U> bool operator!=(const UninitializedAllocator<U>& other) const noexcept { return !(*this==other); }
};

using UninitializedValues  = std::vector<double, UninitializedAllocator<double>>;
using UninitializedIndices = std::vector<int, UninitializedAllocator<int>>;

} // namespace mf::memory
