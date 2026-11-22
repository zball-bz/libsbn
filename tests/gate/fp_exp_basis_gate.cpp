// SPDX-License-Identifier: LGPL-3.0-or-later
// exp's basis (series/exp_basis.hpp, plan/fexp.hpp; docs/proofs/fp-exp.md 21-24):
//   - the build: bases of 1, 2, 7, 13, 26 and 64 primes (26: the substitution past 97; 64: the most, P's and Q's
//     odd-subset products past a word) at k 4500, 13 also at 4096 (every limb of the logs against the table); the query pure (nothing
//     allocated), the build in a frame of exactly its quote ending at a PROT_NONE page (one byte below: insufficient),
//     the same bytes twice (n 13);
//   - the logs: 2 .. 41 against the table (plog's top limbs within the block's promise, 2^-10 B^-(k + 4)), 43 .. 311
//     against log(p) by its own formula (series/logn.hpp, the constant layer) at 300 limbs;
//   - exp with each basis against tests/support/exp_ref.hpp's reference (exp_checks.hpp: exact quotes, PROT_NONE
//     frames): k 4102 and 4500, x in [1/2, 1) of both signs, integer parts 3 and 40, f below B^-2, long x; expm1 at
//     4102 ([1/2, 1): the basis) and 3500 (small x: the basis; x >= 1: dioph);
//   - the methods: dioph to 4101, the basis within its k, burst above; the one-call API with a basis;
//   - the block kept: a copy opened is the same basis (the same results, bit for bit); a changed limb, size or head is
//     integrity.
#include "series/exp_basis.hpp"
#include "series/logn.hpp"
#include "core/fp/gen/elem_tables.hpp"
#include "support/exp_checks.hpp"
#include <algorithm>
#include <cstdlib>
#include <memory>

using namespace expchk;
using sbn4::core::limb;
namespace pl = sbn4::plan;
namespace se = sbn4::series;

namespace {
struct block {
    se::exp_basis_plan p{};
    limb *d = nullptr;
    pl::fp_exp_basis v{};
    ~block() { std::free(d); }
};
// the build at its exact quote (a frame ending at the guard page), one byte below insufficient
void build(block &b, unsigned n, int64_t k) {
    allocation_watch_start();
    const sbn4::status s = se::exp_basis_query(n, k, {0, 1}, b.p);
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(s.ok(), "basis n %u k %lld: query code %d", n, (long long)k, int(s.c));
    if (!s.ok()) return;
    CHECK(b.p.frame_bytes <= guard_room && b.p.bytes % 8 == 0);
    se::exp_basis_plan q;
    const sbn4::status s2 = se::exp_basis_query(n, k, {b.p.frame_bytes - 1, 1}, q);
    CHECK(s2.c == sbn4::code::insufficient && s2.needed == b.p.frame_bytes);
    CHECK(se::exp_basis_query(n, k, {b.p.frame_bytes, 1}, q).ok());
    b.d = static_cast<limb *>(std::aligned_alloc(64, (b.p.bytes + 63) & ~uint64_t(63)));
    sbn4::frame f(guard + guard_room - b.p.frame_bytes, b.p.frame_bytes);
    se::exp_basis_build(b.p, sbn4::exec{f}, b.d);
    CHECK(f.used() == 0);
    CHECK_MSG(pl::fp_exp_basis_open(b.d, b.p.bytes, b.v).ok(), "basis n %u: open", n);
    CHECK(b.v.head && b.v.head->n == n && b.v.head->k == k && b.v.head->levels == b.p.levels);
}
// the logs of 2 .. 41 against plog's top m = min(L, 4104) limbs: the row (truncated to m limbs) within 1 + 2^-10
// B^(m - k - 4) units of B^-m of floor(log p B^m) (the block's promise: within 2^-10 B^-(k + 4) of log p)
void logs_vs_table(const block &b) {
    namespace tb = sbn4::core::fp::gen;
    const int64_t L = b.v.head->L, m = std::min<int64_t>(L, tb::plog_limbs), k = b.v.head->k;
    CHECK(m - k - 4 <= 1);
    const limb bound = m - k - 4 == 1 ? (limb(1) << 54) + 1 : 1;
    for (unsigned j = 0; j < b.v.head->n && j < unsigned(tb::plog_count); ++j) {
        CHECK(b.v.primes[j] == tb::plog_primes[j]);
        const limb *row = b.v.logs + uint64_t(j) * uint64_t(L + 1);
        // d = row's top m + 1 limbs - plog's (two's complement over m + 1 limbs)
        unsigned long long br = 0;
        std::vector<limb> d(size_t(m) + 1);
        for (int64_t i = 0; i <= m; ++i)
            d[size_t(i)] = __builtin_subcll(row[L - m + i], tb::plog[j][tb::plog_limbs - m + i], br, &br);
        const bool zero_hi = std::all_of(d.begin() + 1, d.end(), [](limb w) { return w == 0; });
        const bool ones_hi = std::all_of(d.begin() + 1, d.end(), [](limb w) { return w == ~limb(0); });
        CHECK_MSG((zero_hi && d[0] <= bound) || (ones_hi && d[0] != 0 && limb(-d[0]) <= bound),
                  "basis log %llu against the table (k %lld)", (unsigned long long)b.v.primes[j], (long long)k);
    }
}
// the logs of 43 .. 101 against log(p) by its formula at 300 limbs: the rows' top 290 limbs equal, but for the lowest
// within one
void logs_vs_formula(const block &b) {
    const int64_t L = b.v.head->L;
    std::unique_ptr<se::constant_plan> cp(new se::constant_plan);
    for (unsigned j = 13; j < b.v.head->n; ++j) {
        const uint64_t p = b.v.primes[j];
        se::log_formula f, g;
        CHECK(se::log_formula_query(p, f, g).ok());
        CHECK(se::constant_query(se::log_constant(f), -64 * 300, {0, 1}, {}, *cp).ok());
        std::vector<limb> z(size_t(cp->limbs) + 4);
        const fxr r = se::constant_execute(*cp, reg.exec(), z.data());
        // the value on the grid B^-299 (the integer limb on top: r.e = 1)
        CHECK(r.e == 1);
        const int64_t nz = sbn4::fp::len(r.ns);
        const limb *row = b.v.logs + uint64_t(j) * uint64_t(L + 1);
        bool ok = true;
        for (int64_t i = 1; i <= 290 && ok; ++i) {   // limb B^(1 - i) from the top
            const limb a = row[L + 1 - i], c = nz - i >= 0 ? z[size_t(nz - i)] : 0;
            if (a != c) ok = i == 290 && (a - c == 1 || c - a == 1);
        }
        CHECK_MSG(ok, "basis log %llu against its formula", (unsigned long long)p);
    }
}
uint8_t method_of(bool m1, int64_t k, const pl::fp_exp_basis *b) {
    pl::fp_exp_plan p;
    CHECK(pl::fp_exp_query(k, m1, {0, 1}, p, pl::default_tuning(), b).ok());
    return p.method;
}
}  // namespace

int main() {
    const double t0 = gate::seconds();
    setup();
    const bool slow = gate::asan || gate::tsan;
    const int64_t KB = 4500;
    const uint8_t mb = uint8_t(pl::fp_exp_method::basis), mburst = uint8_t(pl::fp_exp_method::burst),
                  mdioph = uint8_t(pl::fp_exp_method::dioph);
    std::vector<std::unique_ptr<block>> bases;
    for (unsigned n : {1u, 2u, 7u, 13u, 26u, unsigned(pl::fp_exp_basis_primes_max)}) {
        if (slow && n != 13) continue;
        bases.emplace_back(new block);
        build(*bases.back(), n, KB);
        logs_vs_table(*bases.back());
        logs_vs_formula(*bases.back());
    }
    if (getenv("EXP_PROGRESS")) std::printf("  bases at %.2f s\n", gate::seconds() - t0);
    // the same bytes twice (n 13); a basis within the table's limbs: every limb of its logs against the table
    {
        block b2;
        build(b2, 13, KB);
        const block &b1 = **std::find_if(bases.begin(), bases.end(), [](auto &b) { return b->p.n == 13; });
        CHECK(b2.p.bytes == b1.p.bytes && std::memcmp(b2.d, b1.d, b1.p.bytes) == 0);
        block b3;
        build(b3, 13, 4096);
        CHECK(b3.v.head && b3.v.head->L <= sbn4::core::fp::gen::plog_limbs);
        if (b3.v.head) logs_vs_table(b3);
    }
    for (auto &bp : bases) {
        const block &b = *bp;
        const pl::fp_exp_basis *v = &b.v;
        CHECK(method_of(false, 4101, v) == mdioph && method_of(false, 4102, v) == mb && method_of(false, KB, v) == mb &&
              method_of(false, KB + 1, v) == mburst);
        if (getenv("EXP_PROGRESS")) std::printf("  n %u at %.2f s\n", b.p.n, gate::seconds() - t0);
        for (int64_t k : {int64_t(4102), KB}) {
            const size_t uk = size_t(k);
            const bool sg = (b.p.n + size_t(k)) & 1;
            operand a = make(uk, 0, R() | limb(1) << 63, sg);   // [1/2, 1)
            planned(false, a.v, leps_of(false, a.v, k), "basis [1/2, 1)", v);
            if (b.p.n == pl::fp_exp_basis_primes_max) {   // (P and Q's odd-subset products past a word)
                operand c = make(uk + 1, 1, 7, !sg);
                planned(false, c.v, leps_of(false, c.v, k), "basis 64 primes", v);
                continue;
            }
            if (b.p.n != 13 && k != KB) continue;
            operand c = make(uk + 1, 1, 3, !sg);
            planned(false, c.v, leps_of(false, c.v, k), "basis n 3", v);
            operand d = make(uk + 1, 1, 40, sg);
            planned(false, d.v, leps_of(false, d.v, k), "basis n 40", v);
            operand f = make(uk, -2, R(), !sg);   // f < B^-2
            planned(false, f.v, leps_of(false, f.v, k), "basis f < B^-2", v);
            if (b.p.n != 13) continue;
            operand h = make(3 * uk, 0, R() >> R.below(64), sg);   // long x
            planned(false, h.v, leps_of(false, h.v, k), "basis long", v);
            operand g = make(uk / 2 + 1, 1, 1 + R.below(uint64_t(1) << 10), !sg);   // to 2^10
            planned(false, g.v, leps_of(false, g.v, k), "basis range", v);
        }
        if (b.p.n == 7 || b.p.n == 13) {
            for (int i = 0; i < 2; ++i) {
                operand a = make(4102, 0, R() | limb(1) << 63, i);   // expm1 at 4102: exp's limbs 4102 (the basis)
                planned(true, a.v, leps_of(true, a.v, 4102), "basis expm1 [1/2, 1)", v);
                // expm1 at 3500: small x whose exp limbs are above 4101 (the basis), x >= 1 (dioph)
                const int64_t k = 3500, jlo = 4101 - k + 1, jhi = k / 3 - 2;
                operand c = make(size_t(k) / 2, -(jlo + int64_t(R.below(uint64_t(jhi - jlo)))), R() >> 1 | 1, i);
                const int64_t lc = leps_of(true, c.v, k);
                CHECK(!sbn4::fp::expm1_tiny(c.v, lc) && sbn4::fp::exp_top(c.v) - (sbn4::fp::expm1_top(c.v) - k) > 4101);
                planned(true, c.v, lc, "basis expm1 small", v);
                operand e = make(2, 1, 1 + R.below(30), i);
                planned(true, e.v, leps_of(true, e.v, k), "basis expm1 x >= 1", v);
                // exp's limbs on the grid at the basis's k (the basis) and one above (burst)
                unsigned hit = 0;
                for (int64_t j = KB - k - 4; j <= KB - k + 4; ++j) {
                    operand t = make(size_t(k) / 2, -j, R() >> 1 | 1, !i);
                    const int64_t lt = 64 * (sbn4::fp::expm1_top(t.v) - k) + 2;
                    const int64_t ke = sbn4::fp::exp_top(t.v) - (sbn4::fp::expm1_top(t.v) - k);
                    if (sbn4::fp::expm1_tiny(t.v, lt) || (ke != KB && ke != KB + 1)) continue;
                    ++hit;
                    planned(true, t.v, lt, ke > KB ? "basis expm1 ke past the basis" : "basis expm1 ke at the basis", v);
                }
                CHECK(hit == 2);
            }
            for (int m1 = 0; m1 < 2; ++m1) {
                operand a = make(4102, 0, R() | limb(1) << 63, false);
                fresh(m1, a.v, leps_of(m1, a.v, 4102), "basis fresh", v);
            }
        }
    }
    // the quote of a short room plans within it with a basis (expm1: the basis' and the prime logs' geometries beside
    // its own, every k from 3000 to past the basis' end)
    {
        const block &b = **std::find_if(bases.begin(), bases.end(), [](auto &bp) { return bp->p.n == 13; });
        for (int m1 = 0; m1 < 2; ++m1)
            short_quotes(m1 ? "expm1, the basis" : "exp, the basis", 3000, 5200, 5200,
                         [&](int64_t k, uint64_t room, uint64_t &fb) {
                             pl::fp_exp_plan p;
                             const sbn4::status st = pl::fp_exp_query(k, m1, {room, 1}, p, pl::default_tuning(), &b.v);
                             fb = p.frame_bytes;
                             return st;
                         });
    }
    if (getenv("EXP_PROGRESS")) std::printf("  exp at %.2f s\n", gate::seconds() - t0);
    // the block kept: a copy is the same basis; damage is integrity
    {
        const block &b = *bases.back();
        std::vector<limb> copy(b.p.bytes / 8);
        std::memcpy(copy.data(), b.d, b.p.bytes);
        pl::fp_exp_basis c;
        CHECK(pl::fp_exp_basis_open(copy.data(), b.p.bytes, c).ok());
        operand a = make(4300, 0, R() | limb(1) << 63, true);
        const int64_t leps = leps_of(false, a.v, 4300);
        std::vector<limb> z1(4310), z2(4310);
        fxr r1, r2;
        CHECK(sbn4::fp::exp(reg.exec(), r1, z1.data(), a.v, leps, b.v).ok());
        CHECK(sbn4::fp::exp(reg.exec(), r2, z2.data(), a.v, leps, c).ok());
        CHECK(r1.e == r2.e && r1.ns == r2.ns && z1 == z2);
        pl::fp_exp_basis d;
        const uint64_t at = (sizeof(pl::fp_exp_basis_head) + b.p.bytes) / 16;   // a word in the logs
        copy[at] ^= 1;
        CHECK(pl::fp_exp_basis_open(copy.data(), b.p.bytes, d).c == sbn4::code::integrity && !d.head);
        copy[at] ^= 1;
        CHECK(pl::fp_exp_basis_open(copy.data(), b.p.bytes - 8, d).c == sbn4::code::integrity);
        copy[1] ^= limb(1) << 40;   // the head's n
        CHECK(pl::fp_exp_basis_open(copy.data(), b.p.bytes, d).c == sbn4::code::integrity);
    }
    // the query's limits
    {
        se::exp_basis_plan p;
        CHECK(se::exp_basis_query(0, 4500, {0, 1}, p).c == sbn4::code::unsupported);
        CHECK(se::exp_basis_query(pl::fp_exp_basis_primes_max + 1, 4500, {0, 1}, p).c == sbn4::code::unsupported);
        CHECK(se::exp_basis_query(13, pl::fp_exp_basis_kmax() + 1, {0, 1}, p).c == sbn4::code::unsupported);
        allocation_watch_start();
        CHECK(se::exp_basis_query(pl::fp_exp_basis_primes_max, pl::fp_exp_basis_kmax(), {0, 1}, p).ok());
        CHECK(allocation_watch_stop() == 0);
    }
    std::printf("fp_exp_basis_gate: %zu bases, exp %llu cases (worst |error| / 2^leps %.3f), expm1 %llu (worst %.3f), "
                "%.2f s\n",
                bases.size(), (unsigned long long)cases[0], worst[0], (unsigned long long)cases[1], worst[1],
                gate::seconds() - t0);
    return gate::finish("fp_exp_basis_gate");
}
