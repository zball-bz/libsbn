// SPDX-License-Identifier: LGPL-3.0-or-later
// The middle product's S-tier kernels (docs/design/mulmid.md): core::mulmid_basecase and core::mulmid_u52 against the
// window of the independent reference product, within each entry's declared window error (spec/entries.json:
// c_min .. c_max), over every shape to 48 limbs, the u52 domain's boundaries (the guards, the row stream, the
// Karatsuba threshold and cap, the thin strips, the long side's end) and random shapes; guarded outputs, unchanged
// inputs, no allocation, and the u52 stack peak within mulmid_u52_scratch_bytes + the declared constant.
//
// The plan layer and the API (api/mulmid.hpp; contracts 02, 05): every method forced on shapes it runs (the S tier, PQ16
// minus rings of admitted shapes, NTT48 Flat rings of 4 .. 10 primes, the full product), each executed in a frame of
// exactly its quote ending at a PROT_NONE page, against the exact window within the plan's [c_min, c_max]; a limit of
// exactly the quote gives the same plan; sbn4::mulmid within the routed plan's error; a frame too small gives
// insufficient with r untouched; mulmid_describe names the tier.
#include "api/mul.hpp"
#include "api/mulmid.hpp"
#include "core/pq16/pq16.hpp"
#include "core/u52/u52.hpp"
#include "core/word.hpp"
#include "gen/entries.hpp"
#include "gen/znver5/pq16_envelope.hpp"
#include "gen/znver5/pq16_rest.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/oracle.hpp"
#include <algorithm>
#include <cstring>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::core::limb;
using vec = std::vector<limb>;
gate::rng R(0x5eedd1d);
unsigned seen[2][3];   // per kernel: c = -1, 0, 1

void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) {
        switch (pattern % 6) {
        case 0: p[i] = R(); break;
        case 1: p[i] = ~limb(0); break;
        case 2: p[i] = (i % 7 == 0) ? R() : 0; break;
        case 3: p[i] = R() >> R.below(64); break;
        case 4: p[i] = ~limb(0) - (R() & 0xff); break;
        default: p[i] = i < n / 2 ? ~limb(0) : R(); break;   // a full low half: the most carry from below
        }
    }
}

// c with r = T + c mod B^len (T the window of the exact product), or 2 when r is further off.
int window_error(const limb *r, const limb *t, size_t len) {
    vec d(len);
    oracle::sub_n(d.data(), r, t, len, 0);
    bool zero = true, ones = true;
    for (size_t i = 1; i < len; ++i) zero &= d[i] == 0, ones &= d[i] == ~limb(0);
    if (zero && d[0] == 0) return 0;
    if (zero && d[0] == 1) return 1;
    if (ones && d[0] == ~limb(0)) return -1;
    return 2;
}

enum kernel { basecase = 0, u52 = 1 };

void middle(kernel k, size_t an, size_t bn, unsigned pattern) {
    vec a(an), b(bn), p(an + bn);
    fill(a.data(), an, pattern);
    fill(b.data(), bn, pattern / 6 + 1);
    const vec keep_a = a, keep_b = b;
    const size_t len = an - bn + 1;
    gate::guarded<limb> r(len);
    if (k == basecase) sbn4::core::mulmid_basecase(r.data(), a.data(), an, b.data(), bn);
    else sbn4::core::mulmid_u52(r.data(), a.data(), an, b.data(), bn);
    oracle::mul(p.data(), a.data(), an, b.data(), bn);
    const sbn4::spec::entry &e = k == basecase ? sbn4::spec::mulmid_basecase : sbn4::spec::mulmid_u52;
    const int c = window_error(r.data(), p.data() + (bn - 1), len);
    const bool exact = k == basecase && bn <= 3;   // no pairs below the guards
    CHECK_MSG(c >= e.c_min && c <= e.c_max && (!exact || c == 0), "%s %zu x %zu pattern %u: c %d outside [%d, %d]",
              e.name, an, bn, pattern, c, exact ? 0 : e.c_min, exact ? 0 : e.c_max);
    CHECK_MSG(a == keep_a && b == keep_b && r.intact(), "%s %zu x %zu: inputs or guards changed", e.name, an, bn);
    if (c >= -1 && c <= 1) ++seen[k][c + 1];
}

size_t stack_bound(size_t an, size_t bn) {
    return sbn4::spec::mulmid_u52.stack_const + sbn4::core::mulmid_u52_scratch_bytes(an, bn);
}

void stack_and_allocation() {
    // The longest shapes of each u52 path: Karatsuba at its 1024-digit cap with the long side at its end, a thin
    // strip, the Newton shape, the row stream over a long band.
    const size_t shapes[][2] = {{8192, 832}, {8192, 8180}, {1663, 832}, {8192, 16}, {300, 150}, {8192, 4}};
    vec a(8192), b(8192), r(8192);
    fill(a.data(), 8192, 0);
    fill(b.data(), 8192, 0);
    for (const auto &s : shapes) {
        allocation_watch_start();
        sbn4::core::mulmid_u52(r.data(), a.data(), s[0], b.data(), s[1]);
        sbn4::core::mulmid_basecase(r.data(), a.data(), s[0], b.data(), s[1] < 64 ? s[1] : 64);
        CHECK(allocation_watch_stop() == 0);
        if (gate::asan) continue;
        const size_t base = gate::on_guarded_stack(1 << 20, [] {});
        const size_t peak = gate::on_guarded_stack(
            stack_bound(s[0], s[1]), [&] { sbn4::core::mulmid_u52(r.data(), a.data(), s[0], b.data(), s[1]); });
        CHECK_MSG(peak - base <= stack_bound(s[0], s[1]), "mulmid_u52 %zu x %zu stack %zu > %zu", s[0], s[1],
                  peak - base, stack_bound(s[0], s[1]));
        if (s[0] == 8192 && s[1] == 832)
            std::printf("mulmid_gate: u52 stack 8192x832 measured %zu B, bound %zu B\n", peak - base,
                        stack_bound(s[0], s[1]));
    }
    // The largest u52 middle product fits the 512 KiB call-chain budget (contract 01).
    CHECK(stack_bound(8192, 832) <= 384 * 1024 && stack_bound(8192, 8180) <= 384 * 1024);
}

// ---- The plan layer ----

sbn4::region reg;
uint8_t *guard = nullptr;   // a frame of exactly the quote ends at guard + guard_room, a PROT_NONE page
constexpr size_t guard_room = size_t(1) << 29;
unsigned planned[8];   // per tier

// The exact window of a*b (an >= bn): the oracle's product to 2000 x 2000 limbs, sbn4::mul's above (mul_gate).
void truth(limb *t, const limb *a, size_t an, const limb *b, size_t bn) {
    vec p(an + bn);
    if (an * bn <= 4000000) oracle::mul(p.data(), a, an, b, bn);
    else CHECK(sbn4::mul(reg.exec(), p.data(), a, an, b, bn).ok());
    std::memcpy(t, p.data() + (bn - 1), (an - bn + 1) * 8);
}

// One plan of a forced method (or the route's, forced = false) for an x bn: executed in its exact quote, within its
// error; the same plan at a limit of the quote. Returns false when the method does not run the shape.
bool planned_run(size_t an, size_t bn, const sbn4::plan::mulmid_method *m, unsigned pattern) {
    using namespace sbn4::plan;
    mulmid_plan p, q;
    const sbn4::status s = m ? mulmid_query_method(an, bn, *m, {}, p) : mulmid_query(an, bn, {}, p);
    if (!s.ok()) {
        CHECK_MSG(m && s.c == sbn4::code::unsupported, "query %zu x %zu: code %d", an, bn, int(s.c));
        return false;
    }
    CHECK(p.frame_bytes <= guard_room && p.product.width <= 1);
    vec a(an), b(bn), t(an - bn + 1);
    fill(a.data(), an, pattern);
    fill(b.data(), bn, pattern / 6 + 1);
    truth(t.data(), a.data(), an, b.data(), bn);
    gate::guarded<limb> r(an - bn + 1);
    sbn4::frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    allocation_watch_start();
    mulmid_execute(p, sbn4::exec{f}, r.data(), a.data(), b.data());
    CHECK(allocation_watch_stop() == 0);
    const int c = window_error(r.data(), t.data(), an - bn + 1);
    const mulmid_info d = mulmid_describe(p);
    CHECK_MSG(c >= p.c_min && c <= p.c_max && p.c_min >= -1 && p.c_max <= 1 && r.intact() && f.used() == 0,
              "%s %zu x %zu: c %d outside [%d, %d]", mulmid_algorithm_name(d.algorithm), an, bn, c, p.c_min, p.c_max);
    CHECK_MSG(uint8_t(d.algorithm) == p.tier && d.c_min == p.c_min && d.c_max == p.c_max &&
                  mulmid_algorithm_name(d.algorithm)[0] != '?',
              "describe %zu x %zu", an, bn);
    if (mulmid_tier(p.tier) == mulmid_tier::pq16_ring) CHECK(d.product.ring >= an + 1);
    if (mulmid_tier(p.tier) == mulmid_tier::ntt48_ring) CHECK(d.product.ring >= an + 1 && d.product.np == p.product.ntt.np);
    if (p.frame_bytes) {   // a limit of exactly the quote: the same plan
        const sbn4::status s2 = m ? mulmid_query_method(an, bn, *m, {p.frame_bytes, 1}, q) : mulmid_query(an, bn, {p.frame_bytes, 1}, q);
        CHECK_MSG(s2.ok() && !std::memcmp(&p, &q, sizeof p), "at the quote %zu x %zu", an, bn);
    }
    ++planned[p.tier];
    return true;
}

// The one-call API: within the routed plan's error, the frame rewound, nothing allocated.
void fresh(size_t an, size_t bn, unsigned pattern) {
    using namespace sbn4::plan;
    mulmid_plan p;
    CHECK(mulmid_query(an, bn, {}, p).ok());
    vec a(an), b(bn), t(an - bn + 1);
    fill(a.data(), an, pattern);
    fill(b.data(), bn, pattern / 6 + 2);
    truth(t.data(), a.data(), an, b.data(), bn);
    gate::guarded<limb> r(an - bn + 1);
    const size_t used = reg.stack().used();
    allocation_watch_start();
    const sbn4::status s = sbn4::mulmid(reg.exec(), r.data(), a.data(), an, b.data(), bn);
    CHECK(allocation_watch_stop() == 0);
    const int c = window_error(r.data(), t.data(), an - bn + 1);
    CHECK_MSG(s.ok() && c >= p.c_min && c <= p.c_max && r.intact() && reg.stack().used() == used,
              "sbn4::mulmid %zu x %zu: c %d outside [%d, %d]", an, bn, c, p.c_min, p.c_max);
}

void plan_layer() {
    using namespace sbn4::plan;
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 31;   // address space only; pages commit on demand
    CHECK(reg.create(o).ok());
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    // The S tier and the full product on every kind of shape.
    const size_t shapes[][2] = {{1, 1}, {9, 3}, {9, 4}, {40, 20}, {300, 150}, {1663, 832}, {5000, 2500}, {20000, 3},
                                {20000, 19990}, {30001, 15001}};
    for (const auto &s : shapes)
        for (mulmid_tier t : {mulmid_tier::basecase, mulmid_tier::u52, mulmid_tier::full}) {
            const mulmid_method m{t, {}, 0};
            if (t == mulmid_tier::basecase && s[1] > 200) continue;
            planned_run(s[0], s[1], &m, unsigned(s[0] + s[1]));
        }
    // PQ16 minus rings: every eighth admitted shape with a fold range, at its largest Newton shape (an = ring - 1,
    // bn the most within the range), a quarter below, and unbalanced.
    unsigned rings = 0;
    for (unsigned i = 0; i < sbn4::gen::pq16_envelope_count; i += 8) {
        const auto &w = sbn4::gen::pq16_envelope_worst[i];
        const sbn4::core::pq16_shape sh{w.nfull, w.branch, w.radix, false, sbn4::core::pq16::Recipe(w.recipe), w.bits,
                                        w.balanced};
        uint64_t hi = 0;
        if (!tune_mulmid_ring(sh, hi)) continue;
        const size_t c = sbn4::core::pq16_ring_limbs(sh);
        if (c > 40000) continue;
        const mulmid_method m{mulmid_tier::pq16_ring, sh, 0};
        const size_t an = c - 1, bn = std::min<size_t>(an, hi - an);
        rings += planned_run(an, bn, &m, i);
        rings += planned_run(an - an / 4, (an - an / 4) / 2, &m, i + 1);
        rings += planned_run(an, 5, &m, i + 2);
        CHECK(!planned_run(c, 2, &m, i + 3));   // a ring of an limbs is not enough
    }
    CHECK(rings >= 10);
    // NTT48 Flat rings, every prime count, Newton shapes and unbalanced.
    unsigned nrings = 0;
    for (unsigned np = 4; np <= 10; ++np)
        for (const size_t n : {9000ul, 70001ul}) {
            const mulmid_method m{mulmid_tier::ntt48_ring, {}, np};
            nrings += planned_run(2 * n - 1, n, &m, np);
            nrings += planned_run(2 * n - 1, n / 7 + 1, &m, np + 1);
        }
    CHECK(nrings >= 14);
    // The NTT48 middle recipe (transposed truncated transforms), every prime count: Newton shapes (around the M2
    // doublings too), unbalanced, a thin window over long operands, a short side near its 9-trunk floor.
    unsigned middles = 0;
    for (unsigned np = 4; np <= 10; ++np) {
        const mulmid_method m{mulmid_tier::ntt48_middle, {}, np};
        for (const size_t n : {700ul, 4097ul, 9000ul, 16384ul, 16385ul, 70001ul}) middles += planned_run(2 * n - 1, n, &m, np + unsigned(n));
        middles += planned_run(2 * 9000 - 1, 9000 / 7 + 1, &m, np + 1);
        middles += planned_run(30000 + 40, 30000, &m, np + 2);
        middles += planned_run(5000, 40, &m, np + 3);
    }
    CHECK(middles >= 40);
    // The same on Bailey's layout (rows reversed with their lead limbs, the tile's transposed columns, the transposed
    // forward rows), every prime count: Newton shapes on both sides of the wide decode's 2048-row bound and of a column
    // doubling, unbalanced, a thin window.
    unsigned baileys = 0;
    for (unsigned np = 4; np <= 10; ++np) {
        const mulmid_method m{mulmid_tier::ntt48_middle_bailey, {}, np};
        for (const size_t n : {4097ul, 30000ul, 70001ul}) baileys += planned_run(2 * n - 1, n, &m, np + unsigned(n) + 7);
        baileys += planned_run(2 * 30000 - 1, 30000 / 7 + 1, &m, np + 5);
        baileys += planned_run(30000 + 40, 30000, &m, np + 6);
    }
    CHECK(baileys >= 30);
    // PQ16 rings folded (rings of c <= an limbs): every 5th shape with a (ring, rest) bound up to 24576-limb rings and
    // the 16-bit unsigned PFA M1 ring of 32768, the Newton shapes at the first, middle and last keys the fold runs, the
    // shortest short side (bn = d + 2) and the longest the bound allows; patterns with the most carries.
    unsigned folds = 0;
    for (unsigned i = 0; i < sbn4::gen::pq16_rest_count; ++i) {
        const auto &w = sbn4::gen::pq16_rest_worst[i];
        const sbn4::core::pq16_shape s{w.nfull, w.branch, w.radix, false, sbn4::core::pq16::Recipe(w.recipe), w.bits, w.balanced};
        const bool big = w.ring == 32768 && w.bits == 16 && !w.balanced && w.radix == 1 && w.recipe == 0;
        if (!(big || (i % 5 == 0 && w.ring <= 24576))) continue;
        const mulmid_method m{mulmid_tier::pq16_fold, s, 0};
        const size_t c = w.ring;
        size_t kmax = 0;
        for (size_t k = 2 * c; k > c + 1 && !kmax; --k)
            if (mulmid_pq16_fold_runs(s, k - 1, k / 2)) kmax = k;
        if (!kmax) continue;
        for (const size_t k : {c + 1, (c + 1 + kmax) / 2, kmax}) folds += planned_run(k - 1, k / 2, &m, unsigned(k) + i);
        const size_t an = (c + 1 + kmax) / 2 - 1, d = an + 1 - c;
        folds += planned_run(an, d + 2, &m, 1);                                   // all ones
        folds += planned_run(an, std::min<size_t>(w.rest_hi, c - d - 1), &m, 4);  // near all ones, the longest bn
    }
    CHECK(folds >= 20);
    // The route and the API.
    for (const auto &s : shapes) {
        planned_run(s[0], s[1], nullptr, unsigned(s[0]));
        fresh(s[0], s[1], unsigned(s[1]));
    }
    for (unsigned i = 0; i < 60; ++i) {
        const size_t bn = 1 + R.below(i % 2 ? 3000 : 40000), an = bn + R.below(i % 3 ? bn : 4 * bn);
        fresh(an, bn, i);
    }
    // Both sides of every interval of the default serial route, the Newton shape and a short side, and the short-side
    // bounds: the routed plan within its error in its exact quote.
    const mulmid_route &mr = default_tuning().mulmid;
    CHECK(mr.key.count > 0);
    for (uint32_t i = 0; i + 1 < mr.key.count; ++i)
        for (uint64_t k : {uint64_t(mr.key.key[i]), uint64_t(mr.key.key[i]) + 1}) {
            if (k > 300000) continue;
            planned_run(k - 1, k / 2, nullptr, unsigned(k));
            planned_run(k - 1, k / 5 + 1, nullptr, unsigned(k) + 1);
        }
    // Shapes with a longer short side than the Newton shapes' (fp rsqrt's residual, (n + k + 4) x (k + 3), n = k/2 + 2),
    // where the key's PQ16 entry does not run the shape and the route takes a larger ring (route_rule's larger()).
    for (uint64_t k : {499u, 2543u, 5087u, 10173u, 40000u}) {
        const size_t an = size_t((k + 4) / 2 + k + 4), bn = size_t(k + 3);
        planned_run(an, bn, nullptr, unsigned(k));
        mulmid_plan p;
        CHECK(mulmid_query(an, bn, {}, p).ok());
        CHECK_MSG(mulmid_tier(p.tier) != mulmid_tier::full, "a larger ring for %zu x %zu", an, bn);
    }
    for (uint32_t i = 0; i < mr.short_side.count; ++i) {     // the short side as bn, at its bound
        const uint64_t L = std::min<uint64_t>(mr.short_side.key[i], 40000), sb = mr.short_side.data[i];
        if (sb) planned_run(L + sb - 1, sb, nullptr, unsigned(L));
    }
    for (uint32_t i = 0; i < mr.short_window.count; ++i) {   // as the window
        const uint64_t L = std::min<uint64_t>(mr.short_window.key[i], 40000), sb = mr.short_window.data[i];
        if (sb) planned_run(L + sb - 1, L, nullptr, unsigned(L) + 1);
    }
    // Coverage (contract 03): every shape gets a plan its tier runs.
    for (size_t an = 1; an <= 400000; an += 1 + an / 32)
        for (size_t bn = 1; bn <= an; bn += 1 + bn / 4) {
            mulmid_plan p;
            CHECK_MSG(mulmid_query(an, bn, {}, p).ok(), "coverage %zu x %zu", an, bn);
            switch (mulmid_tier(p.tier)) {
            case mulmid_tier::u52: CHECK(sbn4::core::mulmid_u52_supported(an, bn)); break;
            case mulmid_tier::pq16_ring:
                CHECK_MSG(mulmid_pq16_runs(plan_shape(p.product), an, bn), "coverage ring %zu x %zu", an, bn);
                break;
            case mulmid_tier::ntt48_ring: CHECK(ntt48_ring_limbs(p.product.ntt) >= an + 1); break;
            case mulmid_tier::ntt48_middle:
            case mulmid_tier::ntt48_middle_bailey: CHECK(p.product.ntt.middle && p.product.ntt.an == an && p.product.ntt.bn == bn); break;
            case mulmid_tier::pq16_fold: CHECK_MSG(mulmid_pq16_fold_runs(plan_shape(p.product), an, bn), "coverage fold %zu x %zu", an, bn); break;
            default: break;
            }
        }
    // A frame too small: insufficient, the need reported, r untouched.
    {
        const size_t n = 100000;
        vec a(2 * n, 3), r(n + 1, 7);
        alignas(64) static uint8_t tiny[1 << 16];
        sbn4::frame small(tiny, sizeof tiny);
        const sbn4::status s = sbn4::mulmid(sbn4::exec{small}, r.data(), a.data(), 2 * n - 1, a.data(), n);
        CHECK(s.c == sbn4::code::insufficient && s.about == sbn4::subject::memory_bytes && s.needed > sizeof tiny);
        CHECK(r[0] == 7 && r[n - 1] == 7 && small.used() == 0);
    }
    munmap(guard, guard_room + 4096);
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    for (size_t an = 1; an <= 48; ++an)
        for (size_t bn = 1; bn <= an; ++bn)
            for (unsigned p = 0; p < 6; ++p) {
                middle(basecase, an, bn, unsigned(an * 37 + bn * 6) + p);
                if (sbn4::core::mulmid_u52_supported(an, bn)) middle(u52, an, bn, unsigned(an * 37 + bn * 6) + p);
            }
    const double t1 = gate::seconds();
    // u52 boundaries (short side in digits = ceil(64 bn / 52)): the guards (bn = 4), the row stream (9 .. 20 digits:
    // bn 8 .. 16) over bands from 16 digits, the Karatsuba threshold (128 digits: bn 104), the mod-8 strip from
    // 512 digits, the 1024-digit cap (bn 832), thin strips above it, the long side's end (8192).
    const size_t shapes[][2] = {{4, 4},       {40, 4},      {200, 7},     {200, 8},     {200, 16},    {200, 17},
                                {207, 104},   {209, 105},   {300, 103},   {300, 104},   {1000, 104},  {829, 415},
                                {1023, 512},  {1663, 832},  {1661, 831},  {2000, 832},  {8192, 832},  {900, 833},
                                {1000, 990},  {8192, 8150}, {8192, 2000}, {8192, 8},    {5000, 2501}, {4096, 600}};
    for (const auto &s : shapes)
        for (unsigned p = 0; p < 6; ++p) {
            if (sbn4::core::mulmid_u52_supported(s[0], s[1])) middle(u52, s[0], s[1], p);
            if (s[1] <= 104) middle(basecase, s[0], s[1], p);
        }
    for (unsigned i = 0; i < 300; ++i) {
        const size_t bn = 4 + R.below(i % 3 ? 300 : 832), an = bn + R.below(i % 2 ? 600 : 2 * bn);
        middle(u52, an, bn, i);
        if (i % 3 == 0 && bn <= 120) middle(basecase, an, bn, i);
    }
    const double t2 = gate::seconds();
    stack_and_allocation();
    std::printf("mulmid_gate: exhaustive %.2f s, boundaries and random %.2f s, stack %.2f s\n", t1 - t0, t2 - t1,
                gate::seconds() - t2);
    std::printf("mulmid_gate: c = -1 / 0 / +1 seen: basecase %u / %u / %u, u52 %u / %u / %u\n", seen[0][0], seen[0][1],
                seen[0][2], seen[1][0], seen[1][1], seen[1][2]);
    const double t3 = gate::seconds();
    plan_layer();
    // Past the tables' last key (2^23, the tuner's range): the route's Bailey middle (2026-11-03; the open end was the
    // full product), one rank, against the exact window within the plan's error
    if (!gate::asan && !gate::tsan) {
        using namespace sbn4::plan;
        const size_t an = (size_t(1) << 23) + 1001, bn = an / 2;
        mulmid_plan p{};
        CHECK(mulmid_query(an, bn, {}, p).ok() && p.tier == uint8_t(mulmid_tier::ntt48_middle_bailey));
        std::vector<uint8_t> room(p.frame_bytes + 64);
        vec a(an), b(bn), t(an - bn + 1), r(an - bn + 1);
        fill(a.data(), an, 3);
        fill(b.data(), bn, 4);
        truth(t.data(), a.data(), an, b.data(), bn);
        sbn4::frame f(room.data(), room.size());
        mulmid_execute(p, sbn4::exec{f}, r.data(), a.data(), b.data());
        const int c = window_error(r.data(), t.data(), an - bn + 1);
        CHECK_MSG(c >= p.c_min && c <= p.c_max, "Bailey middle past the tables %zu x %zu: c %d outside [%d, %d]", an, bn,
                  c, p.c_min, p.c_max);
    }
    std::printf("mulmid_gate: plans basecase %u, u52 %u, PQ16 ring %u, NTT48 ring %u, full %u, NTT48 middle %u, Bailey %u, "
                "PQ16 fold %u; %.2f s\n", planned[0], planned[1], planned[2], planned[3], planned[4], planned[5], planned[6],
                planned[7], gate::seconds() - t3);
    return gate::finish("mulmid_gate");
}
