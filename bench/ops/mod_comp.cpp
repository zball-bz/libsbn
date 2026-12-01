// SPDX-License-Identifier: LGPL-3.0-or-later
// GMP 6.3.0 and FLINT 3.7.0-dev modular arithmetic and number-theory wrappers for bench/ops/mod.cpp.
#include "mod_comp.hpp"
#include <cstring>
#include <gmp.h>
#include <flint/flint.h>
#include <flint/fmpz.h>
#include <memory>

namespace perf {

namespace {

struct MpzBox {
    mpz_t z;
    MpzBox() { mpz_init(z); }
    ~MpzBox() { mpz_clear(z); }
    MpzBox(const MpzBox &) = delete;
    MpzBox &operator=(const MpzBox &) = delete;
};

struct GmpData {
    mpz_t a, e, m, r;
    size_t batch_n = 0;
    std::unique_ptr<MpzBox[]> bin;
    std::unique_ptr<MpzBox[]> bout;
    int status_int = 0;
    bool ok_flag = false;

    explicit GmpData(size_t batch_count) : batch_n(batch_count) {
        mpz_init(a), mpz_init(e), mpz_init(m), mpz_init(r);
        if (batch_count) {
            bin = std::make_unique<MpzBox[]>(batch_count);
            bout = std::make_unique<MpzBox[]>(batch_count);
        }
    }
    ~GmpData() { mpz_clear(a), mpz_clear(e), mpz_clear(m), mpz_clear(r); }
};

struct FlintData {
    fmpz_t a, e, m, r, root;
    int status_int = 0;
    bool ok_flag = false;

    FlintData() { fmpz_init(a), fmpz_init(e), fmpz_init(m), fmpz_init(r), fmpz_init(root); }
    ~FlintData() { fmpz_clear(a), fmpz_clear(e), fmpz_clear(m), fmpz_clear(r), fmpz_clear(root); }
};

void import_u64(mpz_t dst, const uint64_t *w, size_t n) {
    while (n && w[n - 1] == 0) --n;
    if (!n) {
        mpz_set_ui(dst, 0);
        return;
    }
    mpz_import(dst, n, -1, sizeof(uint64_t), -1, 0, w);
}

void export_u64(const mpz_t src, uint64_t *out, size_t cap, size_t &out_n) {
    std::memset(out, 0, cap * sizeof(uint64_t));
    if (mpz_sgn(src) == 0) {
        out_n = 0;
        return;
    }
    size_t count = 0;
    mpz_export(out, &count, -1, sizeof(uint64_t), -1, 0, src);
    while (count && out[count - 1] == 0) --count;
    out_n = count;
}

GmpData *gd(GmpModSlot &s) { return static_cast<GmpData *>(s.opaque); }
const GmpData *gd(const GmpModSlot &s) { return static_cast<const GmpData *>(s.opaque); }
FlintData *fd(FlintModSlot &s) { return static_cast<FlintData *>(s.opaque); }
const FlintData *fd(const FlintModSlot &s) { return static_cast<const FlintData *>(s.opaque); }

}  // namespace

GmpModSlot::GmpModSlot(size_t batch_count) : opaque(new GmpData(batch_count)) {}
GmpModSlot::~GmpModSlot() { delete static_cast<GmpData *>(opaque); }

FlintModSlot::FlintModSlot() : opaque(new FlintData()) {}
FlintModSlot::~FlintModSlot() { delete static_cast<FlintData *>(opaque); }

void gmp_slot_set(GmpModSlot &s, const uint64_t *a, size_t na, const uint64_t *e, size_t ne, const uint64_t *m,
                  size_t nm) {
    auto *d = gd(s);
    if (a) import_u64(d->a, a, na);
    if (e) import_u64(d->e, e, ne);
    if (m) import_u64(d->m, m, nm);
}

void gmp_slot_set_batch(GmpModSlot &s, const uint64_t *in, size_t count, size_t stride, const uint64_t *m, size_t nm) {
    auto *d = gd(s);
    import_u64(d->m, m, nm);
    for (size_t i = 0; i < count && i < d->batch_n; ++i) import_u64(d->bin[i].z, in + i * stride, stride);
}

void flint_slot_set(FlintModSlot &s, const uint64_t *a, size_t na, const uint64_t *e, size_t ne, const uint64_t *m,
                    size_t nm) {
    auto *d = fd(s);
    mpz_t tmp;
    mpz_init(tmp);
    if (a) {
        import_u64(tmp, a, na);
        fmpz_set_mpz(d->a, tmp);
    }
    if (e) {
        import_u64(tmp, e, ne);
        fmpz_set_mpz(d->e, tmp);
    }
    if (m) {
        import_u64(tmp, m, nm);
        fmpz_set_mpz(d->m, tmp);
    }
    mpz_clear(tmp);
}

void gmp_slot_poison(GmpModSlot &s) {
    auto *d = gd(s);
    mpz_set_ui(d->r, 0);
    for (size_t i = 0; i < d->batch_n; ++i) mpz_set_ui(d->bout[i].z, 0);
    d->status_int = -9;
    d->ok_flag = false;
}

void flint_slot_poison(FlintModSlot &s) {
    auto *d = fd(s);
    fmpz_zero(d->r);
    fmpz_zero(d->root);
    d->status_int = -9;
    d->ok_flag = false;
}

void gmp_slot_get_r(const GmpModSlot &s, uint64_t *out, size_t cap, size_t &out_n) {
    export_u64(gd(s)->r, out, cap, out_n);
}

void gmp_slot_get_batch_r(const GmpModSlot &s, size_t idx, uint64_t *out, size_t cap, size_t &out_n) {
    export_u64(gd(s)->bout[idx].z, out, cap, out_n);
}

void flint_slot_get_r(const FlintModSlot &s, uint64_t *out, size_t cap, size_t &out_n) {
    mpz_t tmp;
    mpz_init(tmp);
    fmpz_get_mpz(tmp, fd(s)->r);
    export_u64(tmp, out, cap, out_n);
    mpz_clear(tmp);
}

bool gmp_slot_ok(const GmpModSlot &s) { return gd(s)->ok_flag; }
int gmp_slot_status_int(const GmpModSlot &s) { return gd(s)->status_int; }
bool flint_slot_ok(const FlintModSlot &s) { return fd(s)->ok_flag; }
int flint_slot_status_int(const FlintModSlot &s) { return fd(s)->status_int; }

void gmp_run_powmod(GmpModSlot &s) {
    auto *d = gd(s);
    mpz_powm(d->r, d->a, d->e, d->m);
}

void gmp_run_invmod(GmpModSlot &s) {
    auto *d = gd(s);
    d->ok_flag = mpz_invert(d->r, d->a, d->m) != 0;
}

void gmp_run_batch_inv(GmpModSlot &s) {
    auto *d = gd(s);
    bool all_ok = true;
    for (size_t i = 0; i < d->batch_n; ++i) all_ok &= (mpz_invert(d->bout[i].z, d->bin[i].z, d->m) != 0);
    d->ok_flag = all_ok;
}

void gmp_run_is_prime(GmpModSlot &s) {
    auto *d = gd(s);
    d->status_int = mpz_probab_prime_p(d->m, 25);
}

void gmp_run_is_perfect_power(GmpModSlot &s) {
    auto *d = gd(s);
    d->status_int = mpz_perfect_power_p(d->m);
}

void flint_run_powmod(FlintModSlot &s) {
    auto *d = fd(s);
    fmpz_powm(d->r, d->a, d->e, d->m);
}

void flint_run_invmod(FlintModSlot &s) {
    auto *d = fd(s);
    d->ok_flag = fmpz_invmod(d->r, d->a, d->m) != 0;
}

void flint_run_is_prime(FlintModSlot &s) {
    auto *d = fd(s);
    d->status_int = fmpz_is_probabprime(d->m);
}

void flint_run_is_perfect_power(FlintModSlot &s) {
    auto *d = fd(s);
    d->status_int = fmpz_is_perfect_power(d->root, d->m);
}

void flint_run_sqrtmod(FlintModSlot &s) {
    auto *d = fd(s);
    d->ok_flag = fmpz_sqrtmod(d->r, d->a, d->m) != 0;
}

const char *gmp_version_string() { return gmp_version; }
const char *flint_version_string() { return flint_version; }

}  // namespace perf
