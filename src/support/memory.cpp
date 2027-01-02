/**
 * @file memory.cpp
 * @brief Implements aligned allocations.
 *
 * Numerical buffers use free-compatible POSIX allocations, or the aligned
 * allocations of the C runtime on Windows.
 */
#include "femf/detail/memory.h"

#include <cstdlib>
#include <limits>
#include <new>

#ifdef _WIN32
#include <malloc.h>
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

#ifdef _WIN32
    void* pointer = _aligned_malloc(count * element_size, 64);
    if (!pointer) { throw std::bad_alloc(); }
#else
    // Keep normal free-compatible ownership while aligning the numerical base
    void* pointer = nullptr;
    if (posix_memalign(&pointer, 64, count * element_size) != 0) { throw std::bad_alloc(); }
#endif
    return pointer;
}

void release(void* pointer) noexcept {
#ifdef _WIN32
    _aligned_free(pointer);
#else
    std::free(pointer);
#endif
}

} // namespace mf::memory
