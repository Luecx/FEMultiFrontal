/**
 * @file memory.cpp
 * @brief Implements aligned allocations and observable best-effort page advice.
 *
 * Numerical buffers use normal free-compatible POSIX allocations, not a
 * reserved hugetlb pool. Linux MADV_HUGEPAGE is optional and limited to complete
 * owned pages. A process-level smaps summary distinguishes accepted hints from
 * actual resident anonymous huge pages without claiming per-buffer attribution.
 */
#include "memory.h"

#include <cstdlib>
#include <fstream>
#include <limits>
#include <new>
#include <string>
#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <exception>

#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace mf::memory {

/**
 * Allocate count numerical entries on a 64-byte boundary.
 *
 * Reject byte-count overflow before multiplication. Zero storage has no owned
 * address; allocation failure follows the standard allocator bad_alloc contract.
 */
void* allocate(std::size_t count, std::size_t element_size) {
    // Validate the multiplication before asking the allocator for storage
    if (element_size == 0 || count > std::numeric_limits<std::size_t>::max() / element_size) {
        throw std::bad_array_new_length();
    }
    if (count == 0) { return nullptr; }

    // Keep normal free-compatible ownership while aligning the numerical base
    void* pointer = nullptr;
    if (posix_memalign(&pointer, 64, count * element_size) != 0) { throw std::bad_alloc(); }
    return pointer;
}

void release(void* pointer) noexcept {
    std::free(pointer);
}

/**
 * Request Transparent Huge Pages for complete pages inside a large allocation.
 *
 * The first and last partial pages are excluded to avoid advising allocator
 * metadata or neighboring objects. A successful return reports accepted advice,
 * not actual huge-page residency. Unsupported platforms retain normal storage.
 */
bool advise_huge_pages(void* pointer, std::size_t bytes) noexcept {
#ifdef __linux__
    // Ignore small buffers and obtain the actual base page size
    if (!pointer || bytes < 2 * 1024 * 1024) { return false; }
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) { return false; }

    // Round inward so every advised byte belongs to this numerical allocation
    const auto page  = static_cast<std::uintptr_t>(page_size);
    const auto begin = reinterpret_cast<std::uintptr_t>(pointer);
    const auto first = (begin + page - 1) / page * page;
    const auto last  = (begin + bytes) / page * page;
    if (last <= first || last - first < 2 * 1024 * 1024) { return false; }
    return madvise(reinterpret_cast<void*>(first), last - first, MADV_HUGEPAGE) == 0;
#else
    (void)pointer;
    (void)bytes;
    return false;
#endif
}

/**
 * Inspect process-wide resident anonymous huge pages when Linux exposes smaps.
 *
 * The count includes all mappings in this process and cannot be attributed to
 * a particular factor or thread. Missing information is reported as unavailable.
 */
std::int64_t anonymous_huge_pages_kib() {
    // Inspect only this process, without requiring system configuration changes
    std::ifstream input("/proc/self/smaps_rollup");
    std::string key;
    std::string rest;
    while (input >> key) {
        if (key == "AnonHugePages:") {
            std::int64_t value = 0;
            if (input >> value) { return value; }
            return -1;
        }
        std::getline(input, rest);
    }
    return -1;
}

namespace {
constexpr std::size_t cache_limit=128*1024*1024;
constexpr std::size_t huge_size=Arena::page_bytes;

void* map_region(std::size_t bytes) {
#ifdef __linux__
    if (bytes>std::numeric_limits<std::size_t>::max()-huge_size) { throw std::bad_array_new_length(); }
    const std::size_t total=bytes+huge_size;
    void* raw=mmap(nullptr,total,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if (raw==MAP_FAILED) { throw std::bad_alloc(); }
    const auto address=reinterpret_cast<std::uintptr_t>(raw);
    const auto aligned=(address+huge_size-1)&~(static_cast<std::uintptr_t>(huge_size)-1);
    const std::size_t prefix=aligned-address;
    const std::size_t suffix=total-prefix-bytes;
    if (prefix) { munmap(raw,prefix); }
    if (suffix) { munmap(reinterpret_cast<void*>(aligned+bytes),suffix); }
    return reinterpret_cast<void*>(aligned);
#else
    void* raw=nullptr;
    if (posix_memalign(&raw,huge_size,bytes)!=0) { throw std::bad_alloc(); }
    return raw;
#endif
}
void unmap_region(void* ptr,std::size_t bytes) noexcept {
#ifdef __linux__
    munmap(ptr,bytes);
#else
    (void)bytes;
    std::free(ptr);
#endif
}
std::size_t size_class(std::size_t bytes) {
    if (bytes<=huge_size/2) {
        std::size_t size=Arena::threshold;
        while (size<bytes) { size*=2; }
        return size;
    }
    if (bytes>std::numeric_limits<std::size_t>::max()-(huge_size-1)) { throw std::bad_array_new_length(); }
    return (bytes+huge_size-1)/huge_size*huge_size;
}
}

struct Arena::Impl {
    struct Region {
        std::size_t bytes=0, slot=0, next=0, live=0;
        void* free_head=nullptr;
    };
    explicit Impl(PagePolicy p): policy(p) {}
    const PagePolicy policy;
    mutable std::mutex mutex;
    std::map<std::uintptr_t,Region> regions;
    ArenaStats stats;
    std::size_t free_region_bytes=0;
    void erase(std::map<std::uintptr_t,Region>::iterator it) noexcept {
        unmap_region(reinterpret_cast<void*>(it->first),it->second.bytes);
        stats.mapped_bytes-=it->second.bytes;
        regions.erase(it);
    }
    void trim(std::size_t retain) noexcept {
        for (auto it=regions.begin();it!=regions.end() && free_region_bytes>retain;) {
            if (it->second.live) { ++it; continue; }
            free_region_bytes-=it->second.bytes;
            auto current=it++;
            erase(current);
        }
    }
};

Arena::Arena(PagePolicy policy):impl_(std::make_unique<Impl>(policy)) {}
Arena::~Arena() {
    for (const auto& entry:impl_->regions) {
        unmap_region(reinterpret_cast<void*>(entry.first),entry.second.bytes);
    }
}
PagePolicy Arena::policy() const noexcept { return impl_->policy; }

void* Arena::allocate(std::size_t bytes) {
    if (bytes<threshold) { return memory::allocate(bytes,1); }
    const auto slot=size_class(bytes);
    const auto region_bytes=std::max(slot,page_bytes);
    auto& a=*impl_;
    std::lock_guard<std::mutex> lock(a.mutex);
    auto found=a.regions.end();
    // Exact slab classes; dedicated extents may reuse up to twice their size.
    for (auto it=a.regions.begin();it!=a.regions.end();++it) {
        auto& r=it->second;
        if (slot<page_bytes) {
            if (r.slot==slot && (r.free_head || r.next<r.bytes)) { found=it; break; }
        } else if (r.slot==r.bytes && r.live==0 && r.bytes>=slot && r.bytes/2<=slot &&
                   (found==a.regions.end() || r.bytes<found->second.bytes)) {
            found=it;
        }
    }
    if (found==a.regions.end()) {
        void* ptr=map_region(region_bytes);
        try {
            found=a.regions.emplace(reinterpret_cast<std::uintptr_t>(ptr),
                                    Impl::Region{region_bytes,slot,0,0,nullptr}).first;
        } catch (...) {
            unmap_region(ptr,region_bytes);
            throw;
        }
        a.free_region_bytes+=region_bytes;
        a.stats.mapped_bytes+=region_bytes;
        a.stats.peak_mapped_bytes=std::max(a.stats.peak_mapped_bytes,a.stats.mapped_bytes);
#ifdef __linux__
        if (a.policy!=PagePolicy::Automatic) {
            const int advice=a.policy==PagePolicy::Huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE;
            if (madvise(ptr,region_bytes,advice)==0) { ++a.stats.page_hints_accepted; }
        }
#endif
    }
    auto& r=found->second;
    void* ptr;
    bool reused=false;
    if (r.free_head) {
        ptr=r.free_head;
        std::memcpy(&r.free_head,ptr,sizeof(void*));
        reused=true;
    } else {
        ptr=reinterpret_cast<void*>(found->first+r.next);
        r.next+=r.slot;
    }
    if (!r.live) { a.free_region_bytes-=r.bytes; }
    ++r.live;
    ++a.stats.allocations;
    a.stats.live_bytes+=bytes;
    if (reused) { ++a.stats.reuse_hits; a.stats.reused_bytes+=bytes; }
    return ptr;
}

void Arena::release(void* ptr,std::size_t bytes) noexcept {
    if (!ptr) { return; }
    if (bytes<threshold) { memory::release(ptr); return; }
    auto& a=*impl_;
    std::lock_guard<std::mutex> lock(a.mutex);
    const auto address=reinterpret_cast<std::uintptr_t>(ptr);
    auto it=a.regions.upper_bound(address);
    if (it==a.regions.begin()) { std::terminate(); }
    --it;
    auto& r=it->second;
    if (address-it->first>=r.bytes || (address-it->first)%r.slot!=0 || !r.live) { std::terminate(); }
    std::memcpy(ptr,&r.free_head,sizeof(void*));
    r.free_head=ptr;
    --r.live;
    a.stats.live_bytes-=bytes;
    // Keep a bounded cache of entirely free regions; no per-free scan
    // while other slots in this slab are still live.
    if (!r.live) {
        a.free_region_bytes+=r.bytes;
        if (a.free_region_bytes>cache_limit) { a.trim(cache_limit); }
    }
}

void Arena::trim() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->trim(0);
}
ArenaStats Arena::stats() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->stats;
}

} // namespace mf::memory
