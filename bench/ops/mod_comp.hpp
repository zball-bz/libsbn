#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later
// Competitor wrappers (GMP 6.3.0 & FLINT 3.7.0-dev) for bench/ops/mod.cpp, compiled in their own translation unit
// with their own include roots (config/bench.json). All mpz_t / fmpz_t objects are pre-imported during initialize() so
// zero conversion occurs inside timed calls.
#include <cstddef>
#include <cstdint>

namespace perf {

struct GmpModSlot {
    void *opaque = nullptr;
    explicit GmpModSlot(size_t batch_count = 0);
    ~GmpModSlot();
    GmpModSlot(const GmpModSlot &) = delete;
    GmpModSlot &operator=(const GmpModSlot &) = delete;
    GmpModSlot(GmpModSlot &&o) noexcept : opaque(o.opaque) { o.opaque = nullptr; }
    GmpModSlot &operator=(GmpModSlot &&) = delete;
};

struct FlintModSlot {
    void *opaque = nullptr;
    FlintModSlot();
    ~FlintModSlot();
    FlintModSlot(const FlintModSlot &) = delete;
    FlintModSlot &operator=(const FlintModSlot &) = delete;
    FlintModSlot(FlintModSlot &&o) noexcept : opaque(o.opaque) { o.opaque = nullptr; }
    FlintModSlot &operator=(FlintModSlot &&) = delete;
};

// Preload inputs outside timing.
void gmp_slot_set(GmpModSlot &s, const uint64_t *a, size_t na, const uint64_t *e, size_t ne, const uint64_t *m,
                  size_t nm);
void gmp_slot_set_batch(GmpModSlot &s, const uint64_t *in, size_t count, size_t stride, const uint64_t *m, size_t nm);
void flint_slot_set(FlintModSlot &s, const uint64_t *a, size_t na, const uint64_t *e, size_t ne, const uint64_t *m,
                    size_t nm);

// Poison / export outside timing for uniform mathematical verification.
void gmp_slot_poison(GmpModSlot &s);
void flint_slot_poison(FlintModSlot &s);

void gmp_slot_get_r(const GmpModSlot &s, uint64_t *out, size_t cap, size_t &out_n);
void gmp_slot_get_batch_r(const GmpModSlot &s, size_t idx, uint64_t *out, size_t cap, size_t &out_n);
void flint_slot_get_r(const FlintModSlot &s, uint64_t *out, size_t cap, size_t &out_n);

bool gmp_slot_ok(const GmpModSlot &s);
int gmp_slot_status_int(const GmpModSlot &s);
bool flint_slot_ok(const FlintModSlot &s);
int flint_slot_status_int(const FlintModSlot &s);

// Timed single-call kernels (no allocation in harness-free GMP/FLINT native calls beyond their own internals).
void gmp_run_powmod(GmpModSlot &s);
void gmp_run_invmod(GmpModSlot &s);
void gmp_run_batch_inv(GmpModSlot &s);
void gmp_run_is_prime(GmpModSlot &s);
void gmp_run_is_perfect_power(GmpModSlot &s);

void flint_run_powmod(FlintModSlot &s);
void flint_run_invmod(FlintModSlot &s);
void flint_run_is_prime(FlintModSlot &s);
void flint_run_is_perfect_power(FlintModSlot &s);
void flint_run_sqrtmod(FlintModSlot &s);

const char *gmp_version_string();
const char *flint_version_string();

}  // namespace perf
