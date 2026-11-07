// SPDX-License-Identifier: LGPL-3.0-or-later
// The query counters of the test build and the query timing of the measurement build (common/query_count.hpp); empty
// in release builds.
#include "common/query_count.hpp"

#if SBN4_CHECKED || SBN4_QUERY_TIMING
#include <atomic>
#include <time.h>

namespace sbn4::detail {
namespace {
std::atomic<uint64_t> counts[unsigned(query_kind::count)];
// the keys seen since query_mark (open addressing; a lock: team ranks may query at once)
constexpr unsigned seen_bits = 16;
uint64_t seen[1u << seen_bits];
uint64_t repeats[unsigned(query_kind::count)];
std::atomic_flag seen_lock = ATOMIC_FLAG_INIT;
std::atomic<unsigned> nesting{0}, record_depth{0};
std::atomic<bool> recording{false};   // from query_mark on (other gates record nothing)
unsigned seen_count = 0;              // (recording stops at three quarters full: a probe never loops)
#if SBN4_QUERY_TIMING
uint64_t times[unsigned(query_kind::count)];   // (the measurement build: one thread)
unsigned depth = 0;
uint64_t now_ns() noexcept {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return uint64_t(t.tv_sec) * 1000000000u + uint64_t(t.tv_nsec);
}
#endif
void lock() noexcept {
    while (seen_lock.test_and_set(std::memory_order_acquire)) {
    }
}
void unlock() noexcept { seen_lock.clear(std::memory_order_release); }
}  // namespace

void count_query(query_kind k, uint64_t key) noexcept {
    counts[unsigned(k)].fetch_add(1, std::memory_order_relaxed);
    if (!key || !recording.load(std::memory_order_relaxed) ||
        nesting.load(std::memory_order_relaxed) != record_depth.load(std::memory_order_relaxed))
        return;
    const uint64_t x = (key ^ (uint64_t(k) << 56)) | 1;
    lock();
    for (uint64_t i = (x * 0x9e3779b97f4a7c15ull) >> (64 - seen_bits); seen_count < 3u << (seen_bits - 2);
         i = (i + 1) & ((1u << seen_bits) - 1)) {
        if (seen[i] == x) {
            ++repeats[unsigned(k)];
            break;
        }
        if (!seen[i]) {
            seen[i] = x;
            ++seen_count;
            break;
        }
    }
    unlock();
}
void query_counts(uint64_t *out) noexcept {
    for (unsigned i = 0; i < unsigned(query_kind::count); ++i) out[i] = counts[i].load(std::memory_order_relaxed);
}
query_depth::query_depth() noexcept { nesting.fetch_add(1, std::memory_order_relaxed); }
query_depth::~query_depth() { nesting.fetch_sub(1, std::memory_order_relaxed); }
void query_mark(unsigned depth) noexcept {
    record_depth.store(depth, std::memory_order_relaxed);
    lock();
    for (auto &w : seen) w = 0;
    for (auto &r : repeats) r = 0;
    seen_count = 0;
    unlock();
    recording.store(true, std::memory_order_relaxed);
}
void query_repeats(uint64_t *out) noexcept {
    lock();
    for (unsigned i = 0; i < unsigned(query_kind::count); ++i) out[i] = repeats[i];
    unlock();
}
#if SBN4_QUERY_TIMING
query_scope::query_scope(query_kind kind) noexcept : k(kind), t0(0), outer(depth++ == 0) {
    count_query(kind);
    if (outer) t0 = now_ns();
}
query_scope::~query_scope() {
    --depth;
    if (outer) times[unsigned(k)] += now_ns() - t0;
}
void query_times(uint64_t *ns) noexcept {
    for (unsigned i = 0; i < unsigned(query_kind::count); ++i) ns[i] = times[i];
}
void query_reset() noexcept {
    for (unsigned i = 0; i < unsigned(query_kind::count); ++i) times[i] = 0, counts[i].store(0, std::memory_order_relaxed);
}
#endif
}  // namespace sbn4::detail
#endif
