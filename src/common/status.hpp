// SPDX-License-Identifier: LGPL-3.0-or-later
// The library's single status type (contract 02). Core entries return no status;
// only large-size queries, prepare steps that ask the OS for resources, and jobs do.
#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace sbn4 {

enum class code : uint8_t {
    ok = 0,
    unsupported,   // beyond a mathematical limit, or a required instruction set is missing
    insufficient,  // the caller's limits are too small, or the OS refused an explicit request
    io,            // out-of-core read or write failed
    integrity,     // a verification failed
    cancelled,     // a job was cancelled
};

// What the status is about. Numbers are stable: bh and tests record them.
enum class subject : uint16_t {
    none = 0,
    cpu_feature = 1,     // value: the missing feature bit (cpu.hpp)
    memory_bytes = 2,    // needed / limit in bytes
    locked_bytes = 3,    // mlock refused; needed = bytes requested
    hugetlb_bytes = 4,   // MAP_HUGETLB refused; needed = bytes requested
    address_space = 5,   // virtual reservation refused; needed = bytes requested
    size_limit = 6,      // value: limit id of the entry's declared mathematical limits
    threads = 7,         // a team: value = the rank whose thread could not start, or the width asked for
    domain = 8,          // the argument outside the function's domain (log x <= 0, log1p x <= -1)
};

struct status {
    code c = code::ok;
    subject about = subject::none;
    uint32_t value = 0;   // a feature bit or a limit id, depending on `about`
    uint64_t needed = 0;
    uint64_t limit = 0;

    constexpr bool ok() const noexcept { return c == code::ok; }
};

constexpr status ok_status() noexcept { return {}; }
// (contract 01 "结构布局": one status type everywhere, contract 02; 24 B, returned in memory; one padding byte at 1)
static_assert(sizeof(status) == 24 && offsetof(status, about) == 2 && offsetof(status, value) == 4 &&
              offsetof(status, needed) == 8 && offsetof(status, limit) == 16 && std::is_trivially_copyable_v<status>);

}  // namespace sbn4
