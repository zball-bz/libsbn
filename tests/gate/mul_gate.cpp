// SPDX-License-Identifier: LGPL-3.0-or-later
// The multiplication route and the product API (contracts 02, 03, 05; api/mul.hpp): every shape near every
// tier threshold, balanced and unbalanced, squares (sbn4::mul with b == a and sbn4::sqr, the same bytes), up to 300k
// limbs, against the oracle; the
// value stack frame is fully rewound after each call; nothing allocates; a frame too small for
// the L tier gives insufficient with the needed bytes and leaves r untouched; the route covers
// every size with no gap (contract 03 coverage) and is O(1) pure. The query (contract 02): on every tier, a frame of
// exactly the quoted bytes ending at a PROT_NONE page holds the execution; the same query twice gives the same bytes;
// one byte below the quote either picks a smaller plan within it or is insufficient with a need above it that then
// succeeds; the fresh call (sbn4::mul, sbn4::sqr) runs in that same exact frame; mul_describe names the plan's tier.
#include "core/u52/u52.hpp"
#include "core/pq16/pq16.hpp"
#include "gen/znver5/ntt48_rule.hpp"
#include "gen/znver5/route_mul.hpp"
#include "api/mul.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/oracle.hpp"
#include <algorithm>
#include <cstring>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::core::limb;
gate::rng R(0x5eed0006);
uint64_t prime_state = 6;
sbn4::region reg;

void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) p[i] = pattern % 3 == 0 ? R() : pattern % 3 == 1 ? ~limb(0) : (R() >> R.below(64));
    if (n) p[n - 1] |= limb(1) << 63;
}

void product(size_t an, size_t bn, bool square, unsigned pattern) {
    if (square) bn = an;
    std::vector<limb> a(an), b(square ? 0 : bn), r(an + bn + 1);
    fill(a.data(), an, pattern);
    if (!square) fill(b.data(), bn, pattern + 1);
    const limb *bp = square ? a.data() : b.data();
    r[an + bn] = 0x1234;   // the word after the output stays untouched
    sbn4::frame &f = reg.stack();
    const size_t used = f.used();
    allocation_watch_start();
    const sbn4::status s = sbn4::mul(reg.exec(), r.data(), a.data(), an, bp, bn);
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(s.ok(), "%zu x %zu", an, bn);
    CHECK(f.used() == used);
    if (square) {   // the square entry: the same bytes, the word after it untouched
        std::vector<limb> q(2 * an + 1);
        q[2 * an] = 0x1234;
        allocation_watch_start();
        const sbn4::status t = sbn4::sqr(reg.exec(), q.data(), a.data(), an);
        CHECK(allocation_watch_stop() == 0);
        CHECK_MSG(t.ok() && f.used() == used && q[2 * an] == 0x1234 && !std::memcmp(q.data(), r.data(), 2 * an * 8),
                  "sqr %zu", an);
    }
    bool ok;
    if (an * bn <= 400 * 400) {
        std::vector<limb> ref(an + bn);
        oracle::mul(ref.data(), a.data(), an, bp, bn);
        ok = !std::memcmp(ref.data(), r.data(), (an + bn) * 8);
    } else ok = oracle::product_matches(a.data(), an, bp, bn, r.data(), an + bn, 2, prime_state);
    CHECK_MSG(ok && r[an + bn] == 0x1234, "%s %zu x %zu (tier %u)", square ? "sqr" : "mul", an, bn,
              unsigned(sbn4::plan::route_mul(an, bn, square)));
}

// Fold-back on the L tier (mul_ntt48_fold): the NTT48 ring just below the total plus the low part, against the
// oracle; the frame rewinds, nothing allocates, the word after r stays. Returns whether a ring fitted.
bool folded(size_t an, size_t bn, bool square, unsigned np, unsigned pattern) {
    if (square) bn = an;
    std::vector<limb> a(an), b(square ? 0 : bn), r(an + bn + 1);
    fill(a.data(), an, pattern);
    if (!square) fill(b.data(), bn, pattern + 1);
    const limb *bp = square ? a.data() : b.data();
    r[an + bn] = 0x1234;
    sbn4::frame &f = reg.stack();
    const size_t used = f.used();
    allocation_watch_start();
    const sbn4::status s = sbn4::plan::mul_ntt48_fold(reg.exec(), r.data(), a.data(), an, bp, bn, square, np);
    CHECK(allocation_watch_stop() == 0);
    CHECK(f.used() == used);
    if (!s.ok()) return false;
    const bool ok = oracle::product_matches(a.data(), an, bp, bn, r.data(), an + bn, 2, prime_state);
    CHECK_MSG(ok && r[an + bn] == 0x1234, "fold np %u %s %zu x %zu", np, square ? "sqr" : "mul", an, bn);
    return true;
}

// A frame of exactly the quote, its end on a PROT_NONE page (guard below).
uint8_t *guard = nullptr;
constexpr size_t guard_room = size_t(1) << 29;
double tightest = 1, loosest = 0;
unsigned quotes = 0;

void quoted(size_t an, size_t bn, bool square, unsigned pattern) {
    using namespace sbn4::plan;
    if (square) bn = an;
    mul_plan p, q;
    CHECK(mul_query(an, bn, square, {}, p).ok());
    CHECK(mul_query(an, bn, square, {}, q).ok() && !std::memcmp(&p, &q, sizeof p));
    CHECK_MSG(p.width == 1 && p.worker_stack_bytes == 0 && p.frame_bytes <= guard_room, "%zu x %zu", an, bn);
    std::vector<limb> a(an), b(square ? 0 : bn), r(an + bn), want(an + bn);
    fill(a.data(), an, pattern);
    if (!square) fill(b.data(), bn, pattern + 1);
    const limb *bp = square ? a.data() : b.data();
    CHECK(sbn4::mul(reg.exec(), want.data(), a.data(), an, bp, bn).ok());
    sbn4::frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    allocation_watch_start();
    mul_execute(p, sbn4::exec{f}, r.data(), a.data(), bp);
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(r == want && f.used() == 0, "quoted %s %zu x %zu (tier %u)", square ? "sqr" : "mul", an, bn, unsigned(p.tier));
    // The fresh call in the same exact frame (its first-step path takes what the quote holds).
    std::fill(r.begin(), r.end(), 0);
    allocation_watch_start();
    const sbn4::status fs = square ? sbn4::sqr(sbn4::exec{f}, r.data(), a.data(), an)
                                   : sbn4::mul(sbn4::exec{f}, r.data(), a.data(), an, bp, bn);
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(fs.ok() && r == want && f.used() == 0, "fresh in the quote %s %zu x %zu", square ? "sqr" : "mul", an, bn);
    // The description names the tier.
    const sbn4::mul_info d = sbn4::mul_describe(p);
    const mul_tier t = mul_tier(p.tier);
    const bool named = t == mul_tier::basecase ? d.algorithm == mul_algorithm::basecase
                       : t == mul_tier::u52    ? d.algorithm == mul_algorithm::u52
                       : t == mul_tier::pq16   ? d.algorithm == mul_algorithm::pq16 && d.transform == p.nfull
                       : t == mul_tier::pq16_fold ? d.algorithm == mul_algorithm::pq16_fold && d.transform == p.nfull
                       : t == mul_tier::blocked   ? (d.algorithm == mul_algorithm::blocked_u52 ||
                                                     d.algorithm == mul_algorithm::blocked_pq16 ||
                                                     d.algorithm == mul_algorithm::blocked_ntt48) && d.chunk == p.chunk
                       : (d.algorithm == mul_algorithm::ntt48_flat || d.algorithm == mul_algorithm::ntt48_bailey ||
                          d.algorithm == mul_algorithm::ntt48_fold) && d.np == p.ntt.np;
    CHECK_MSG(named && d.width == 1 && sbn4::mul_algorithm_name(d.algorithm)[0] != '?', "describe %zu x %zu", an, bn);
    if (p.frame_bytes) {
        const double ratio = double(f.peak()) / double(p.frame_bytes);
        tightest = ratio < tightest ? ratio : tightest;
        loosest = ratio > loosest ? ratio : loosest;
        mul_plan s;
        // A limit of exactly the quote gets the same plan (every tier, the L tier at its work alignment).
        CHECK_MSG(mul_query(an, bn, square, {p.frame_bytes, 1}, s).ok() && !std::memcmp(&s, &p, sizeof p),
                  "at the quote %zu x %zu", an, bn);
        const sbn4::status st = mul_query(an, bn, square, {p.frame_bytes - 1, 1}, s);
        if (st.ok()) CHECK(s.frame_bytes < p.frame_bytes);
        else {
            CHECK_MSG(st.c == sbn4::code::insufficient && st.about == sbn4::subject::memory_bytes &&
                          st.needed >= p.frame_bytes && st.limit == p.frame_bytes - 1, "ladder %zu x %zu", an, bn);
            CHECK(mul_query(an, bn, square, {st.needed, 1}, s).ok() && s.frame_bytes <= st.needed);
        }
    }
    ++quotes;
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 30;   // address space only; pages commit on demand
    CHECK(reg.create(o).ok());
    // Every tier threshold, both sides.
    const size_t edges[] = {1, 2, 3, sbn4::gen::route_mul_basecase_max, sbn4::gen::route_mul_basecase_max + 1,
                            sbn4::gen::route_sqr_basecase_max, sbn4::gen::route_sqr_basecase_max + 1,
                            sbn4::gen::route_mul_u52_max, sbn4::gen::route_mul_u52_max + 1,
                            sbn4::gen::route_sqr_u52_max, sbn4::gen::route_sqr_u52_max + 1, 2048, 2049};
    for (size_t n : edges) {
        product(n, n, false, unsigned(n));
        product(n, n, true, unsigned(n) + 1);
        if (n > 4) product(n, n / 3 + 1, false, unsigned(n) + 2);
    }
    for (size_t n = 1; n <= 64; ++n) {
        product(n, n, false, unsigned(n));
        product(n, n, true, unsigned(n));
    }
    // The short sides the inline path takes on the default tables and the first past them; the basecase bounds per bn.
    for (size_t an : {size_t(sbn4::gen::route_mul_u52_max) + 1, size_t(1000), size_t(2048), size_t(2049)})
        for (size_t bn : {size_t(sbn4::gen::route_mul_u52_short_bn), size_t(sbn4::gen::route_mul_u52_short_bn) + 1}) {
            product(an, bn, false, unsigned(an + bn));
            product(bn, an, false, unsigned(an + bn + 1));
        }
    for (size_t bn = 1; bn <= sbn4::gen::route_mul_scalar_bn_max; ++bn)
        for (size_t an : {sbn4::gen::route_mul_scalar_an[bn], sbn4::gen::route_mul_scalar_an[bn] + 1})
            if (an >= bn && an <= 4096) product(an, bn, false, unsigned(an * 7 + bn));
    // Every small shape, both operand orders (the inline path and the basecase kernels).
    for (size_t an = 1; an <= 24; ++an)
        for (size_t bn = 1; bn <= 24; ++bn) product(an, bn, false, unsigned(an * 31 + bn));
    // Unbalanced: long times short across the short-side rules.
    for (size_t bn : {1, 2, 3, 31, 32, 33, 200, 3000})
        for (size_t an : {2049, 5000, 30000, 120000}) product(an, bn, false, unsigned(an + bn));
    // Both sides of every tier change of the default tables' mul and sqr intervals (balanced).
    for (const auto *r : {&sbn4::plan::default_tuning().mul, &sbn4::plan::default_tuning().sqr})
        for (uint32_t i = 0; i + 1 < r->total.count; ++i)
            if (r->total.data[i].tier != r->total.data[i + 1].tier)
                for (uint64_t total : {r->total.key[i], r->total.key[i] + 1}) {
                    product(total / 2, total - total / 2, false, unsigned(total));
                    product(total / 2, total / 2, true, unsigned(total) + 1);
                }
    for (unsigned i = 0; i < 40; ++i) {
        const size_t an = 1 + R.below(300000), bn = 1 + R.below(an);
        product(an, bn, false, i);
    }
    // A frame too small for the L tier: insufficient, needed reported, r untouched.
    {
        const size_t n = 100000;
        std::vector<limb> a(n, 3), r(2 * n, 7);
        alignas(64) static uint8_t tiny[1 << 20];
        sbn4::frame small(tiny, sizeof tiny);
        const sbn4::status s = sbn4::mul(sbn4::exec{small}, r.data(), a.data(), n, a.data(), n);
        CHECK(s.c == sbn4::code::insufficient && s.about == sbn4::subject::memory_bytes && s.needed > sizeof tiny);
        CHECK(r[0] == 7 && r[2 * n - 1] == 7 && small.used() == 0);
        const sbn4::status q = sbn4::sqr(sbn4::exec{small}, r.data(), a.data(), n);
        CHECK(q.c == s.c && q.needed == s.needed && r[0] == 7 && r[2 * n - 1] == 7 && small.used() == 0);
    }
    // The quote on every tier: S, u52, PQ16 linear and folded (totals of the default table's fold intervals), NTT48;
    // balanced, unbalanced, squares.
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    unsigned folds = 0;
    for (const size_t n : {5ul, 20ul, size_t(sbn4::gen::route_mul_u52_max), 1100ul, 2049ul, 5000ul, 9329ul, 17109ul,
                           27554ul, 37316ul, 52773ul, 71468ul, 100000ul}) {
        quoted(n, n, false, unsigned(n));
        quoted(n, n, true, unsigned(n) + 1);
        quoted(n + n / 5, n - n / 5, false, unsigned(n) + 2);
    }
    for (const auto *r : {&sbn4::plan::default_tuning().mul, &sbn4::plan::default_tuning().sqr})
        for (uint32_t i = 0; i < r->total.count && folds < 12; ++i)
            if (sbn4::plan::tune_tier(r->total.data[i].tier) == sbn4::plan::tune_tier::pq16_fold) {
                const uint64_t total = r->total.key[i];
                quoted(total / 2, total - total / 2, false, unsigned(total));
                quoted(total / 2, total / 2, true, unsigned(total) + 1);
                ++folds;
            }
    for (const size_t bn : {3ul, 200ul, 3000ul}) quoted(120000, bn, false, unsigned(bn));
    CHECK(folds >= 4);
    // NTT48 fold-back in the route (the measured fold table): products, squares and the exact quote at its first
    // totals on the L tier.
    unsigned routed = 0;
    for (unsigned i = 0; i < sbn4::gen::ntt48_fold_runs && routed < 3; ++i) {
        const auto &f = sbn4::gen::ntt48_fold_rule[i];
        const size_t n = f.first_total / 2;
        if (!f.np || n > 4000000 || sbn4::plan::route_mul(n, n, false) != sbn4::plan::mul_tier::ntt48) continue;
        product(n, n, false, unsigned(n));
        product(n, n, true, unsigned(n + 1));
        quoted(n, n, false, unsigned(n + 2));
        quoted(n, n, true, unsigned(n + 3));
        ++routed;
    }
    if (sbn4::gen::ntt48_fold_runs > 1) CHECK(routed >= 2);
    munmap(guard, guard_room + 4096);
    // Coverage: every shape routes to a tier whose entry accepts it (contract 03).
    for (size_t an = 1; an <= 70000; an += 1 + an / 64)
        for (size_t bn = 1; bn <= an; bn += 1 + bn / 8) {
            sbn4::core::pq16_shape s{};
            const auto t = sbn4::plan::route_mul(an, bn, false, sbn4::plan::default_tuning(), &s);
            if (t == sbn4::plan::mul_tier::u52) CHECK(an <= sbn4::core::u52_max_limbs && bn <= sbn4::core::u52_max_limbs);
            if (t == sbn4::plan::mul_tier::pq16) CHECK_MSG(sbn4::core::pq16_supported(s, an, bn), "%zu x %zu", an, bn);
            if (t == sbn4::plan::mul_tier::pq16_fold) {
                uint64_t lo = 0, hi = 0;
                CHECK_MSG(sbn4::core::pq16_fold_range(s, lo, hi) && an + bn >= lo && an + bn <= hi, "fold %zu x %zu", an, bn);
            }
        }
    // Fold-back: every prime count, balanced (ring below 2n), 3:2 and squares.
    unsigned rings = 0, tried = 0;
    for (unsigned np = 4; np <= 10; ++np)
        for (size_t n : {size_t(20011), size_t(150001)}) {
            tried += 3;
            rings += folded(n, n, false, np, unsigned(n + np));
            rings += folded(n, n * 2 / 3, false, np, unsigned(n + np + 1));
            rings += folded(n, n, true, np, unsigned(n + np + 2));
        }
    CHECK_MSG(rings * 2 >= tried, "fold rings %u of %u", rings, tried);
    std::printf("mul_gate: fold-back %u of %u products had a ring\n", rings, tried);
    std::printf("mul_gate: %u quotes (peak / quote %.3f .. %.3f), %.2f s\n", quotes, tightest, loosest,
                gate::seconds() - t0);
    return gate::finish("mul_gate");
}
