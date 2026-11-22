// SPDX-License-Identifier: LGPL-3.0-or-later
// The trig basis (series/trig_basis.hpp; docs/proofs/fp-trig.md 17-19).
#include "gen/entries.hpp"
#include "common/query_count.hpp"
#include "series/trig_basis.hpp"
#include "series/basis_lattice.hpp"
#include "common/check.hpp"
#include "common/algo.hpp"
#include <cmath>
#include <cstring>

namespace sbn4::series {
namespace {

using fp::limb;
constexpr unsigned NMAX = plan::fp_exp_basis_primes_max;
constexpr uint64_t take_bytes(uint64_t bytes) noexcept { return bytes + 63; }

status unsupported(uint32_t id, uint64_t needed, uint64_t limit) noexcept {
    status s;
    s.c = code::unsupported, s.about = subject::size_limit, s.value = id, s.needed = needed, s.limit = limit;
    return s;
}
status insufficient(uint64_t needed, uint64_t limit) noexcept {
    status s;
    s.c = code::insufficient, s.about = subject::memory_bytes, s.needed = needed, s.limit = limit;
    return s;
}

// ---- the plan's derived quantities (the query and the build: the same) ----
struct shape {
    uint64_t N[NMAX];
    uint32_t a[NMAX], b[NMAX];
    int64_t omega[NMAX];
    int64_t L, wmax, sigma_max, wl;
    uint32_t levels;
};
// the norms 2, 5, 13, 17, ... (2, then the primes 1 mod 4) and a > b > 0 with a^2 + b^2 = N (1 + i: a = b = 1)
void shape_of(unsigned n, int64_t k, shape &S) noexcept {
    unsigned m = 0;
    S.N[m] = 2, S.a[m] = S.b[m] = 1, ++m;
    for (uint64_t c = 5; m < n; c += 4) {
        bool prime = true;
        for (uint64_t d = 3; d * d <= c; d += 2)
            if (c % d == 0) prime = false;
        if (!prime) continue;
        for (uint32_t b = 1; 2ull * b * b < c; ++b) {
            const uint64_t a2 = c - uint64_t(b) * b;
            uint64_t s = uint64_t(std::sqrt(double(a2)));
            while (s * s > a2) --s;
            while ((s + 1) * (s + 1) <= a2) ++s;
            if (s * s == a2) {
                S.N[m] = c, S.a[m] = uint32_t(s), S.b[m] = b;
                break;
            }
        }
        ++m;
    }
    for (unsigned j = 0; j < n; ++j) S.omega[j] = j == 0 ? 8 : std::lround(16 * std::log2(double(S.N[j])));
    S.L = k + 8;
    S.wmax = sbn4::algo::min<int64_t>(64 * plan::fp_trig_basis_wfac * (k + 2), plan::fp_exp_basis_wcap);
    // the levels: exp's (series/exp_basis.cpp shape_of; docs/proofs/fp-exp.md 22), within the residuals' limbs
    double lo = 0;
    for (unsigned j = 0; j < n; ++j) lo += std::log2(double(S.omega[j]));
    double sm = double(n) * std::log2(16.0 * double(S.wmax) / std::sqrt(double(n))) - lo + 32;
    sm = sbn4::algo::min(sm, 64.0 * 22 - 128);
    const int64_t st = plan::fp_exp_basis_step;
    S.levels = uint32_t(sbn4::algo::max<int64_t>(1, (int64_t(std::ceil(sm)) + st - 1) / st));
    S.sigma_max = int64_t(S.levels) * st;
    S.wl = sbn4::algo::min<int64_t>(S.L, (S.sigma_max + 127) / 64 + 2);
}
// the build's own buffers (bytes): U, E, the vectors and their Gram-Schmidt, mu, Bn
uint64_t own_bytes(unsigned n, int64_t wl) noexcept {
    return take_bytes(uint64_t(n) * n * 8) + take_bytes(uint64_t(n) * uint64_t(wl + 2) * 8) +
           take_bytes(uint64_t(n) * (n + 1) * 8 * 2) + take_bytes(uint64_t(n) * n * 8) + take_bytes(uint64_t(n) * 8);
}

}  // namespace

status trig_basis_query(unsigned n, int64_t k, const series_limits &lim, trig_basis_plan &p) noexcept {
    SBN4_COUNT_QUERY(trig_basis);
    p = trig_basis_plan{};
    if (n < 1 || n > NMAX) return unsupported(spec::limit_trig_basis_primes.id, n, NMAX);
    if (k < 1 || k > plan::fp_trig_kmax()) return unsupported(spec::limit_trig_basis_limbs.id, uint64_t(k), uint64_t(plan::fp_trig_kmax()));
    shape S;
    shape_of(n, k, S);
    p.n = n, p.k = k, p.L = S.L, p.wmax = S.wmax, p.levels = S.levels;
    p.threads = sbn4::algo::max(lim.threads, 1u);
    p.bytes = plan::fp_exp_basis_bytes(n, S.L, S.levels);
    const uint64_t ab = plan::fp_trig_angle_bytes(S.L, p.threads);
    if (ab == ~uint64_t(0)) return unsupported(spec::limit_trig_basis_limbs.id, uint64_t(k), uint64_t(plan::fp_trig_kmax()));
    p.frame_bytes = own_bytes(n, S.wl) + ab;
    if (lim.memory_bytes && lim.memory_bytes < p.frame_bytes) return insufficient(p.frame_bytes, lim.memory_bytes);
    return ok_status();
}

void trig_basis_build(const trig_basis_plan &p, const exec &e, void *out) noexcept {
    SBN4_REQUIRE(out && !(reinterpret_cast<uintptr_t>(out) & 63), "trig basis: a 64-byte aligned block");
    const unsigned n = p.n;
    shape S;
    shape_of(n, p.k, S);
    SBN4_INVARIANT(S.L == p.L && S.levels == p.levels, "trig basis: the plan's shape");
    frame_scope scope(e.stack);
    int64_t *U = e.stack.take<int64_t>(size_t(n) * n);
    limb *E = e.stack.take<limb>(size_t(n) * size_t(S.wl + 2));
    double *v = e.stack.take<double>(size_t(n) * (n + 1) * 2);
    double *mu = e.stack.take<double>(size_t(n) * n);
    double *Bn = e.stack.take<double>(size_t(n));

    // the block: head, norms, omega, rows, levels
    std::memset(out, 0, sizeof(plan::fp_exp_basis_head));
    uint64_t *w = static_cast<uint64_t *>(out) + sizeof(plan::fp_exp_basis_head) / 8;
    for (unsigned j = 0; j < n; ++j) w[j] = S.N[j], w[n + j] = uint64_t(S.omega[j]);
    limb *rows = w + 2 * uint64_t(n);
    const int64_t L = S.L, rl = L + 1;
    for (unsigned j = 0; j < n; ++j) plan::fp_trig_angle(e, rows + uint64_t(j) * uint64_t(rl), S.a[j], S.b[j], L);

    // the levels
    uint64_t *lv = rows + uint64_t(n) * uint64_t(rl);
    const uint64_t lw = plan::fp_exp_basis_level_words(n);
    std::memset(lv, 0, size_t(S.levels) * lw * 8);
    lattice T{n, S.wl, L, rows, S.omega, U, E, v, v + uint64_t(n) * (n + 1), mu, Bn, 0};
    for (unsigned k = 0; k < n; ++k) {
        for (unsigned j = 0; j < n; ++j) T.u(k)[j] = k == j;
        std::memcpy(T.e(k), rows + uint64_t(k) * uint64_t(rl) + (L - S.wl), size_t(S.wl + 1) * 8);
        T.e(k)[S.wl + 1] = 0;
    }
    for (uint32_t i = 0; i < S.levels; ++i) {
        T.sigma = plan::fp_exp_basis_step * int64_t(i + 1);
        for (unsigned k = 0; k < n; ++k) T.refresh(k);
        if (!T.reduce() || !T.store(lv + uint64_t(i) * lw)) {
            lv[uint64_t(i) * lw] = 0;   // (sigma 0: the levels end here)
            break;
        }
    }

    plan::fp_exp_basis_head h{};
    h.magic = plan::fp_trig_basis_magic;
    h.version = plan::fp_trig_basis_version;
    h.n = n;
    h.k = p.k;
    h.L = L;
    h.levels = S.levels;
    h.wmax = S.wmax;
    h.bytes = p.bytes;
    std::memcpy(out, &h, sizeof h);
    h.check = plan::fp_exp_basis_hash(out, p.bytes);
    std::memcpy(out, &h, sizeof h);
}

}  // namespace sbn4::series
