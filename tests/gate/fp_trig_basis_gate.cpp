// SPDX-License-Identifier: LGPL-3.0-or-later
// fp sin, cos, tan, atan with a trig basis (series/trig_basis.hpp, plan/ftrig.hpp; docs/proofs/fp-trig.md 17-19):
//   - the build: bases of 1 (theta_0 alone), 7, 13 and 64 Gaussian primes, the query pure (nothing allocated), the
//     build in a frame of exactly its quote ending at a PROT_NONE page (one byte below: insufficient), the same bytes
//     twice (n 13);
//   - the rows: theta_0 against the pi table (every limb), theta_j / 2 against atan(b_j / a_j) (tests/support/
//     trig_checks.hpp's inverse check) for the first, second and last j (n 13 and 64);
//   - the functions with a basis against tests/support/trig_ref.hpp (trig_checks.hpp value_ok), planned at the exact
//     quote of a plan with the basis (one byte below insufficient, no write past z), k 505 and 777 (n 7: 1100, past the
//     pi table): x = q pi / 2 + t for q 0 .. 3 (tan: 0, 1) and t below and above pi / 4 (every quadrant, the fold both
//     ways), [1, 1000), to B^3 (pi / 2 from the basis's row), x.e 400 .. 512 (the reduction's pi / 2 past the row), x
//     below B^-1 and tan near a pole (no basis taken), atan's [1/2, 1), x >= 1, +-1, huge and small x; k past the
//     basis's (no basis taken); the fresh API (half the quote: insufficient, z untouched);
//   - at 2100 and 4096 limbs the identities sin^2 + cos^2 = 1 and tan(atan x) = x with bases of those k;
//   - the block kept: a copy is the same basis (the same bits); a changed limb, size, magic or norm is integrity; exp's
//     open refuses a trig block and the trig open an exp-tagged one.
#include "api/fp.hpp"
#include "region/region.hpp"
#include "series/trig_basis.hpp"
#include "core/fp/gen/trig_tables.hpp"
#include "support/gate.hpp"
#include "support/trig_checks.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
using namespace trigref;
using trigchk::fn;
using trigchk::at_bits;
using trigchk::below_pow2;
namespace pl = sbn4::plan;
namespace se = sbn4::series;
gate::rng R(0x7b1a5e5);
sbn4::region reg;
uint8_t *guard = nullptr;
constexpr size_t guard_room = size_t(1) << 30;
const char *names[] = {"sin", "cos", "tan", "atan"};
uint64_t cases[4];

struct block {
    se::trig_basis_plan p{};
    limb *d = nullptr;
    pl::fp_trig_basis v{};
    ~block() { std::free(d); }
};
// the build at its exact quote (a frame ending at the guard page), one byte below insufficient
void build(block &b, unsigned n, int64_t k) {
    allocation_watch_start();
    const sbn4::status s = se::trig_basis_query(n, k, {0, 1}, b.p);
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(s.ok(), "basis n %u k %lld: query code %d", n, (long long)k, int(s.c));
    if (!s.ok()) return;
    CHECK(b.p.frame_bytes <= guard_room && b.p.bytes % 8 == 0 && b.p.L == k + 8);
    se::trig_basis_plan q;
    const sbn4::status s2 = se::trig_basis_query(n, k, {b.p.frame_bytes - 1, 1}, q);
    CHECK(s2.c == sbn4::code::insufficient && s2.needed == b.p.frame_bytes);
    CHECK(se::trig_basis_query(n, k, {b.p.frame_bytes, 1}, q).ok());
    b.d = static_cast<limb *>(std::aligned_alloc(64, (b.p.bytes + 63) & ~uint64_t(63)));
    sbn4::frame f(guard + guard_room - b.p.frame_bytes, b.p.frame_bytes);
    se::trig_basis_build(b.p, sbn4::exec{f}, b.d);
    CHECK(f.used() == 0);
    CHECK_MSG(pl::fp_trig_basis_open(b.d, b.p.bytes, b.v).ok(), "basis n %u: open", n);
    CHECK(b.v.v.head && b.v.v.head->n == n && b.v.v.head->k == k && b.v.v.head->levels == b.p.levels);
}
// theta_0 = pi / 2 against the table's 2 floor(pi / 4 B^m) (m = min(L, pi_limbs)): within 2 units of B^-m
void row0_vs_table(const block &b) {
    namespace tb = sbn4::core::fp::gen;
    const int64_t L = b.v.v.head->L, m = std::min<int64_t>(L, tb::pi_limbs);
    std::vector<limb> P(size_t(m) + 1), d(size_t(m) + 1);
    limb hb = 0;
    for (int64_t i = 0; i < m; ++i) {
        const limb w = tb::pi4[tb::pi_limbs - m + i];
        P[size_t(i)] = (w << 1) | hb;
        hb = w >> 63;
    }
    P[size_t(m)] = hb;
    unsigned long long br = 0;
    for (int64_t i = 0; i <= m; ++i) d[size_t(i)] = __builtin_subcll(b.v.v.logs[L - m + i], P[size_t(i)], br, &br);
    const bool zero_hi = std::all_of(d.begin() + 1, d.end(), [](limb w) { return w == 0; });
    const bool ones_hi = std::all_of(d.begin() + 1, d.end(), [](limb w) { return w == ~limb(0); });
    CHECK_MSG((zero_hi && d[0] <= 2) || (ones_hi && limb(-d[0]) <= 2), "basis theta_0 against the pi table (L %lld)", (long long)L);
}
// theta_j / 2 = atan(b_j / a_j) within 2^(-64 L + 2) (the row within 2 units of B^-L, halved)
void row_vs_atan(const block &b, unsigned j) {
    const int64_t L = b.v.v.head->L;
    const limb *row = b.v.v.logs + uint64_t(j) * uint64_t(L + 1);
    big h(row, row + L + 1);
    h = shr(h, 1);
    while (!h.empty() && !h.back()) h.pop_back();
    const fx z{h.data(), int64_t(h.size()) - L, uint64_t(h.size())};
    const int64_t G = 64 * L + 16;   // (the point exact at G bits: its unit far below 2^leps r)
    const trigref::sv Y{shl(big{limb(b.v.gb[j])}, G), false}, X{shl(big{limb(b.v.ga[j])}, G), false};
    CHECK_MSG(trigchk::inverse_ok(Y, X, 0, z, -64 * L + 2), "basis theta_%u = 2 atan(%u / %u)", j, b.v.gb[j], b.v.ga[j]);
}

int64_t top_of(fn f, const fx &x) {
    switch (f) {
    case trigchk::SIN: return sbn4::fp::sin_top(x);
    case trigchk::COS: return 0;
    case trigchk::TAN: return sbn4_fp_tan_top(&x, nullptr);
    default: return sbn4::fp::atan_top(x);
    }
}
pl::fp_trig_fn fn_of(fn f) {
    return f == trigchk::SIN ? pl::fp_trig_fn::sin : f == trigchk::COS ? pl::fp_trig_fn::cos
                             : f == trigchk::TAN ? pl::fp_trig_fn::tan : pl::fp_trig_fn::atan;
}
// the plan with the basis at need k: its exact quote, executed there (no write past z); one byte below insufficient
void planned(fn f, const fx &x, int64_t leps, const block &b, const char *what) {
    const int64_t L2 = (leps - 2) >> 6, k = top_of(f, x) - L2;
    if (k <= sbn4::core::fp::trig_max_limbs) return;
    const auto &tu = pl::default_tuning();
    pl::fp_trig_plan p;
    allocation_watch_start();
    const sbn4::status s = pl::fp_trig_query(k, fn_of(f), {0, 1}, p, tu, &b.v);
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(s.ok() && p.nb == b.p.n && p.frame_bytes <= guard_room, "%s %s: query code %d", names[f], what, int(s.c));
    if (!s.ok()) return;
    std::vector<limb> z(size_t(k) + 8, 0xa5a5a5a5a5a5a5a5ull);
    const big keep(x.d, x.d + sbn4::fp::len(x.ns));
    sbn4::frame fr(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const fxr r = pl::fp_trig_execute(p, sbn4::exec{fr}, z.data(), x, tu, &b.v);
    CHECK(fr.used() == 0);
    for (size_t i = size_t(k); i < z.size(); ++i) CHECK(z[i] == 0xa5a5a5a5a5a5a5a5ull);
    CHECK(std::equal(keep.begin(), keep.end(), x.d));
    const int64_t nz = sbn4::fp::len(r.ns);
    CHECK_MSG(nz <= k && (nz == 0 ? r.e == 0 && r.ns == 0 : z[size_t(nz - 1)] != 0 && r.e - nz == L2),
              "%s %s: not normalized on grid L2", names[f], what);
    ++cases[f];
    CHECK_MSG(trigchk::value_ok(f, x, x, fx{z.data(), r.e, r.ns}, leps), "%s %s: |error| >= 2^%lld (k %lld, x.e %lld, n %u)",
              names[f], what, (long long)leps, (long long)k, (long long)x.e, b.p.n);
    pl::fp_trig_plan q;
    const sbn4::status s3 = pl::fp_trig_query(k, fn_of(f), {p.frame_bytes - 1, 1}, q, tu, &b.v);
    CHECK_MSG(s3.c == sbn4::code::insufficient && s3.needed == p.frame_bytes,
              "%s %s: one byte below the quote %llu: code %d needed %llu (k %lld; ok: quote %llu)", names[f], what,
              (unsigned long long)p.frame_bytes, int(s3.c), (unsigned long long)s3.needed, (long long)k,
              (unsigned long long)(s3.ok() ? q.frame_bytes : 0));
}
// the one-call API with the basis: nothing allocated; half the quote: insufficient, z untouched
void fresh(fn f, const fx &x, int64_t leps, const block &b, const char *what) {
    const int64_t L2 = (leps - 2) >> 6, k = top_of(f, x) - L2;
    std::vector<limb> z(size_t(std::max<int64_t>(k, 1)) + 4);
    fxr r{};
    allocation_watch_start();
    sbn4::status s;
    switch (f) {
    case trigchk::SIN: s = sbn4::fp::sin(reg.exec(), r, z.data(), x, leps, b.v); break;
    case trigchk::COS: s = sbn4::fp::cos(reg.exec(), r, z.data(), x, leps, b.v); break;
    case trigchk::TAN: s = sbn4::fp::tan(reg.exec(), r, z.data(), x, leps, b.v); break;
    default: s = sbn4::fp::atan(reg.exec(), r, z.data(), x, leps, b.v); break;
    }
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(s.ok(), "%s %s: fresh status %d", names[f], what, int(s.c));
    if (!s.ok()) return;
    ++cases[f];
    CHECK_MSG(trigchk::value_ok(f, x, x, fx{z.data(), r.e, r.ns}, leps), "%s %s (fresh): |error| >= 2^%lld", names[f], what,
              (long long)leps);
    pl::fp_trig_plan p;
    if (!pl::fp_trig_query(k, fn_of(f), {0, 1}, p, pl::default_tuning(), &b.v).ok() || !p.frame_bytes) return;
    const uint64_t room = p.frame_bytes / 2;
    std::vector<limb> z2(z.size(), 0x77);
    fxr r2{1234, 5678};
    sbn4::frame fr(guard + guard_room - room, room);
    const sbn4::status s2 = pl::fp_trig_fresh(sbn4::exec{fr}, r2, z2.data(), x, leps, fn_of(f), pl::default_tuning(), &b.v);
    CHECK_MSG(s2.c == sbn4::code::insufficient && s2.needed > room && s2.needed <= p.frame_bytes && fr.used() == 0,
              "%s %s at half the quote: code %d", names[f], what, int(s2.c));
    CHECK(r2.e == 1234 && r2.ns == 5678 && std::all_of(z2.begin(), z2.end(), [](limb v) { return v == 0x77; }));
}

struct operand {
    big d;
    fx v;
};
operand make(size_t n, int64_t e, limb top, bool neg) {
    operand o;
    o.d.resize(n);
    for (auto &w : o.d) w = R();
    o.d.back() = top ? top : 1;
    o.v = {o.d.data(), e, uint64_t(n) | (neg ? sbn4::fp::sign_bit : 0)};
    return o;
}
operand of_big(big d, int64_t frac, bool neg) {   // d B^-frac
    while (!d.empty() && !d.back()) d.pop_back();
    operand o;
    o.d = std::move(d);
    o.v = {o.d.data(), int64_t(o.d.size()) - frac, uint64_t(o.d.size()) | (neg ? sbn4::fp::sign_bit : 0)};
    return o;
}
int64_t leps_for(fn f, const fx &x, int64_t k) { return 64 * (top_of(f, x) - k) + 2 + int64_t(R.below(64)); }

// x = q pi / 2 + t (q 0 .. 3), t = 0.3.. or 1.2.. (below and above pi / 4) on n = k + 2 fraction limbs: every quadrant,
// the fold both ways, for sin, cos, tan (the sign alternating)
void quadrants(int64_t k, const block &b) {
    const int64_t n = k + 2;
    int64_t pe;
    const big P = pi_ref(64 * n + 64, pe);
    for (int q = 0; q < 4; ++q)
        for (int hi = 0; hi < 2; ++hi) {
            big t(size_t(n) + 1);
            for (int64_t i = 0; i < n - 1; ++i) t[size_t(i)] = R();
            t[size_t(n - 1)] = hi ? 0x3333333333333333ull : 0x4ccccccccccccccdull;
            t[size_t(n)] = hi;
            const big x = addb(shr(mulb(P, big{limb(q)}), 65), t);
            const bool ng = (q + hi) & 1;
            for (fn f : {trigchk::SIN, trigchk::COS, trigchk::TAN}) {
                if (f == trigchk::TAN && q >= 2) continue;   // (tan: q's parity and the fold, four)
                operand o = of_big(x, n, ng);
                planned(f, o.v, leps_for(f, o.v, k), b, "q pi / 2 + t");
            }
        }
}
void cases_k(int64_t k, const block &b, bool wide) {
    const size_t uk = size_t(k);
    static const limb one_l = 1;
    const bool ng = R.below(2);
    for (fn f : {trigchk::SIN, trigchk::COS, trigchk::TAN}) {
        operand a = make(uk + 1, 0, R() | limb(1) << 63, ng);
        planned(f, a.v, leps_for(f, a.v, k), b, "[1/2, 1)");
        operand c = make(uk + 2, 1, 1 + R.below(1000), !ng);
        planned(f, c.v, leps_for(f, c.v, k), b, "[1, 1000)");
        if (!wide) continue;
        operand d = make(uk / 2 + 1, 2 + int64_t(R.below(2)), R(), ng);
        planned(f, d.v, leps_for(f, d.v, k), b, "to B^3");
        operand s = make(uk + 1, 0, R() >> (33 + R.below(30)), !ng);
        planned(f, s.v, leps_for(f, s.v, k), b, "below 2^-32");
        operand m = make(uk + 1, -1 - int64_t(R.below(2)), R(), ng);
        planned(f, m.v, leps_for(f, m.v, k), b, "below B^-1 (no basis)");
    }
    if (wide) {
        operand h = make(4, 400 + int64_t(R.below(113)), R(), ng);
        planned(trigchk::SIN, h.v, leps_for(trigchk::SIN, h.v, k), b, "x.e to 512");
        const int64_t n = k + 3, q = 1 + int64_t(R.below(7));   // tan near q pi / 2: the working limbs past the basis's
        int64_t pe;
        big P = shr(mulb(pi_ref(64 * n + 64, pe), big{limb(q)}), 65);
        P = addb(P, big{limb(1 + R.below(3))});
        operand x = of_big(P, n, ng);
        int64_t lz = 0;
        const int64_t lt = leps_for(trigchk::TAN, x.v, k);
        if (sbn4::core::fp::tan_need(x.v, lt, &lz) >= lz) planned(trigchk::TAN, x.v, lt, b, "near q pi / 2 (no basis)");
    }
    {
        operand a = make(uk + 1, 0, R() | limb(1) << 63, ng);
        planned(trigchk::ATAN, a.v, leps_for(trigchk::ATAN, a.v, k), b, "[1/2, 1)");
        operand c = make(uk + 2, 1 + int64_t(R.below(3)), R(), !ng);
        planned(trigchk::ATAN, c.v, leps_for(trigchk::ATAN, c.v, k), b, "large");
        if (wide) {
            const fx o{&one_l, 1, 1 | (ng ? sbn4::fp::sign_bit : 0)};
            planned(trigchk::ATAN, o, leps_for(trigchk::ATAN, o, k), b, "+-1");
            operand h = make(3, 300 + int64_t(R.below(200)), R(), ng);
            planned(trigchk::ATAN, h.v, leps_for(trigchk::ATAN, h.v, k), b, "huge");
            operand s = make(uk + 1, 0, R() >> (33 + R.below(30)), !ng);
            planned(trigchk::ATAN, s.v, leps_for(trigchk::ATAN, s.v, k), b, "below 2^-32");
            operand m = make(uk + 1, -1 - int64_t(R.below(2)), R(), ng);
            planned(trigchk::ATAN, m.v, leps_for(trigchk::ATAN, m.v, k), b, "below B^-1 (no basis)");
        }
    }
}

// sin^2 + cos^2 - 1 within 2^(leps + 2) and tan(atan x) - x within 2^(leps + 3) (fp_trig_large_gate.cpp's), every call
// with the basis
void identities(int64_t k, const block &b) {
    operand a = make(size_t(k) + 1, 0, R() | limb(1) << 63, false);
    const int64_t leps = -64 * k + 2;
    std::vector<limb> s(size_t(k) + 8), c(size_t(k) + 8), at(size_t(k) + 8), tz(size_t(k) + 8);
    fxr rs{}, rc{}, ra{}, rt{};
    CHECK(sbn4::fp::sin(reg.exec(), rs, s.data(), a.v, leps, b.v).ok() &&
          sbn4::fp::cos(reg.exec(), rc, c.data(), a.v, leps, b.v).ok());
    const int64_t F = 64 * k;
    const sv S = at_bits(fx{s.data(), rs.e, rs.ns}, F), C = at_bits(fx{c.data(), rc.e, rc.ns}, F);
    const sv d = ssub(sadd(smul(S, S), smul(C, C)), sv{pow2(2 * F), false});
    CHECK_MSG(below_pow2(d.m, 2 * F + leps + 2), "sin^2 + cos^2 at k %lld (basis n %u): off by 2^%lld", (long long)k, b.p.n,
              (long long)(bitlen(d.m) - 2 * F));
    ++cases[0], ++cases[1];
    CHECK(sbn4::fp::atan(reg.exec(), ra, at.data(), a.v, leps, b.v).ok());
    const fx zf{at.data(), ra.e, ra.ns};
    const int64_t lt = 64 * (sbn4_fp_tan_top(&zf, nullptr) - k) + 2;
    CHECK(sbn4::fp::tan(reg.exec(), rt, tz.data(), zf, lt, b.v).ok());
    const sv d2 = ssub(at_bits(fx{tz.data(), rt.e, rt.ns}, F), at_bits(a.v, F));
    CHECK_MSG(below_pow2(d2.m, F + leps + 3) || below_pow2(d2.m, F + lt + 3), "tan(atan x) - x at k %lld (basis n %u): 2^%lld",
              (long long)k, b.p.n, (long long)(bitlen(d2.m) - F));
    ++cases[2], ++cases[3];
}

// the block kept: a copy gives the same bits; damage is integrity; exp's open and the trig open keep their own
void kept(const block &b) {
    std::vector<limb> copy(b.p.bytes / 8);
    std::memcpy(copy.data(), b.d, b.p.bytes);
    pl::fp_trig_basis c;
    CHECK(pl::fp_trig_basis_open(copy.data(), b.p.bytes, c).ok());
    const int64_t k = 777;
    operand a = make(size_t(k) + 2, 1, 1 + R.below(1000), true);
    const int64_t leps = leps_for(trigchk::SIN, a.v, k);
    std::vector<limb> z1(size_t(k) + 4), z2(size_t(k) + 4);
    fxr r1{}, r2{};
    CHECK(sbn4::fp::sin(reg.exec(), r1, z1.data(), a.v, leps, b.v).ok() &&
          sbn4::fp::sin(reg.exec(), r2, z2.data(), a.v, leps, c).ok());
    CHECK(r1.e == r2.e && r1.ns == r2.ns && std::memcmp(z1.data(), z2.data(), size_t(sbn4::fp::len(r1.ns)) * 8) == 0);
    const uint64_t hw = sizeof(pl::fp_exp_basis_head) / 8, n = b.p.n;
    auto refused = [&](const char *what) {
        pl::fp_trig_basis v;
        CHECK_MSG(pl::fp_trig_basis_open(copy.data(), b.p.bytes, v).c == sbn4::code::integrity, "trig open: %s", what);
    };
    auto rehash = [&] {
        auto *h = reinterpret_cast<pl::fp_exp_basis_head *>(copy.data());
        h->check = pl::fp_exp_basis_hash(copy.data(), b.p.bytes);
    };
    copy[hw + 2 * n + 7] ^= 1;   // a row's limb
    refused("a changed limb");
    copy[hw + 2 * n + 7] ^= 1;
    pl::fp_trig_basis v;
    CHECK(pl::fp_trig_basis_open(copy.data(), b.p.bytes - 8, v).c == sbn4::code::integrity);
    pl::fp_exp_basis ev;   // exp's open refuses the trig block (its magic)
    CHECK(pl::fp_exp_basis_open(copy.data(), b.p.bytes, ev).c == sbn4::code::integrity);
    reinterpret_cast<pl::fp_exp_basis_head *>(copy.data())->magic = pl::fp_exp_basis_magic;
    rehash();
    refused("exp's magic");
    CHECK(pl::fp_exp_basis_open(copy.data(), b.p.bytes, ev).ok());   // (the layout is exp's)
    reinterpret_cast<pl::fp_exp_basis_head *>(copy.data())->magic = pl::fp_trig_basis_magic;
    copy[hw + 1] = 10;   // an even norm (a sum of two squares: only the residue check refuses it)
    rehash();
    refused("an even norm");
    copy[hw + 1] = 5;
    copy[hw] = 3;   // the first norm not 2
    rehash();
    refused("the first norm");
    copy[hw] = 2;
    rehash();
    CHECK(pl::fp_trig_basis_open(copy.data(), b.p.bytes, v).ok());
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 32;
    CHECK(reg.create(o).ok());
    exp_ref_region = &reg;
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    const bool slow = gate::asan || gate::tsan || SBN4_CHECKED;
    const bool progress = std::getenv("TRIG_PROGRESS");
    const int64_t KB = 1100;
    std::vector<std::unique_ptr<block>> bases;
    for (unsigned n : {1u, 7u, 13u, unsigned(pl::fp_exp_basis_primes_max)}) {
        if (slow && n != 13) continue;
        bases.emplace_back(new block);
        build(*bases.back(), n, n == pl::fp_exp_basis_primes_max ? 600 : KB);
        if (!bases.back()->v.v.head) return gate::finish("fp_trig_basis_gate");
        row0_vs_table(*bases.back());
        if (n == 13 || n == pl::fp_exp_basis_primes_max)   // (the reference's cost: two bases)
            for (unsigned j : {1u, 2u, n - 1})
                if (j > 0 && j < n) row_vs_atan(*bases.back(), j);
    }
    {   // the same bytes twice
        block b2;
        build(b2, 13, KB);
        const block &b1 = **std::find_if(bases.begin(), bases.end(), [](auto &b) { return b->p.n == 13; });
        CHECK(b2.p.bytes == b1.p.bytes && std::memcmp(b2.d, b1.d, b1.p.bytes) == 0);
    }
    if (progress) std::printf("  bases at %.2f s\n", gate::seconds() - t0);
    for (auto &bp : bases) {
        const block &b = *bp;
        const unsigned n = b.p.n;
        if (n == 13) {
            quadrants(505, b);
            if (progress) std::printf("  quadrants at %.2f s\n", gate::seconds() - t0);
            for (int64_t k : {505, 777}) cases_k(k, b, k == 777);
            operand a1 = make(1601, 0, R() | limb(1) << 63, false);   // (k past the basis: no basis taken)
            planned(trigchk::SIN, a1.v, leps_for(trigchk::SIN, a1.v, 1600), b, "k past the basis");
            operand a = make(778, 0, R() | limb(1) << 63, true);
            fresh(trigchk::COS, a.v, leps_for(trigchk::COS, a.v, 777), b, "fresh");
            operand c = make(800, 1, 3, false);
            fresh(trigchk::ATAN, c.v, leps_for(trigchk::ATAN, c.v, 777), b, "fresh");
            kept(b);
        } else {
            const int64_t k = n == pl::fp_exp_basis_primes_max ? 600 : n == 7 ? KB : 777;
            cases_k(k, b, false);
        }
        if (progress) std::printf("  n %u at %.2f s\n", n, gate::seconds() - t0);
    }
    if (!slow) {
        for (auto [n, k] : {std::pair<unsigned, int64_t>{13, 2100}, {7, 4096}}) {
            block b;
            build(b, n, k);
            if (b.v.v.head) identities(k, b);
        }
        if (progress) std::printf("  identities at %.2f s\n", gate::seconds() - t0);
    }
    // the query: unsupported outside n and k; the plan's nb
    se::trig_basis_plan p;
    CHECK(se::trig_basis_query(0, 1000, {0, 1}, p).about == sbn4::subject::size_limit);
    CHECK(se::trig_basis_query(pl::fp_exp_basis_primes_max + 1, 1000, {0, 1}, p).about == sbn4::subject::size_limit);
    CHECK(se::trig_basis_query(13, pl::fp_trig_kmax() + 1, {0, 1}, p).about == sbn4::subject::size_limit);
    {
        pl::fp_trig_plan q0, q1;
        const block &b = *bases.back();
        CHECK(pl::fp_trig_query(4096, pl::fp_trig_fn::sin, {0, 1}, q0).ok() && q0.nb == 0);
        CHECK(pl::fp_trig_query(4096, pl::fp_trig_fn::sin, {0, 1}, q1, pl::default_tuning(), &b.v).ok() && q1.nb == b.p.n &&
              q1.frame_bytes > q0.frame_bytes);
    }
    std::printf("fp_trig_basis_gate: sin %llu, cos %llu, tan %llu, atan %llu cases, %zu bases, %.2f s\n",
                (unsigned long long)cases[0], (unsigned long long)cases[1], (unsigned long long)cases[2],
                (unsigned long long)cases[3], bases.size(), gate::seconds() - t0);
    return gate::finish("fp_trig_basis_gate");
}
