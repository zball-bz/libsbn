// SPDX-License-Identifier: LGPL-3.0-or-later
// The dot of two products on stored spectra (plan/spectrum.hpp spectrum_dot, core::pq16_dot; 2026-10-31): every PQ16
// shape the dot admits, at the longest balanced operands it admits for the sum (all-ones operands: every coefficient at
// its largest; and random), and 2:1 operands on every other shape: r = a0 b0 + a1 b1 limb by limb against two library
// products and an addition; the scratch in a frame of exactly spectrum_dot_bytes ending at a PROT_NONE page; the
// stored spectra unchanged; again consuming a0's and a1's storages (b0's, b1's unchanged); spectrum_query_dot over a
// size sweep returns admitted shapes whose ring holds the sum. The minus ring (2026-10-31): every shape whose fold
// sweep admits it, a full-ring a by b of half the ring (or the range's end) and a third, against the products folded
// mod B^c - 1, both modes; spectrum_query_dot_ring over a sweep. NTT48's two-term dot (ntt48_mac): each prime count's
// plan over the GCD's top shapes, the b's with a zero top limb (the sum below B^(an + bn)), all ones and random,
// against two products and an addition; the stored spectra unchanged; both sides stored at once (ntt48_forward_n;
// on the team also three) bit-identical to one forward each, and with the dot at once (ntt48_forward_mac) the same
// dot; on its rings (ntt48_query_mac_ring: the GCD's
// application, a folded pair by matrix entries) against the sum folded mod B^c - 1. A matrix product's rows
// (spectrum_dot_rows_pointwise by shares of the frequencies, then each entry's spectrum_dot_tail) on the 2:1 shapes.
#include "api/mul.hpp"
#include "core/pq16/pq16.hpp"
#include "gen/znver5/pq16_envelope.hpp"
#include "plan/spectrum.hpp"
#include "support/gate.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <sched.h>
#include <cstring>
#include <sys/mman.h>
#include <utility>
#include <vector>

using namespace sbn4;
using namespace sbn4::plan;
using limb = uint64_t;
using vec = std::vector<limb>;

static gate::rng R(0xd07d07ull);
static uint8_t *guard = nullptr;
static constexpr size_t guard_room = size_t(1) << 28;
static std::vector<uint8_t> scratch(size_t(1) << 30);

static vec product(const vec &a, const vec &b) {
    vec r(a.size() + b.size());
    frame f(scratch.data(), scratch.size());
    CHECK(sbn4::mul(exec{f}, r.data(), a.data(), a.size(), b.data(), b.size()).ok());
    return r;
}

static unsigned shapes = 0, sums = 0;

// The dot on the plan p (its shape) of operands an, bn: all ones or random.
static void run(const spectrum_plan &p, size_t an, size_t bn, bool ones) {
    vec a0(an), a1(an), b0(bn), b1(bn);
    for (vec *v : {&a0, &a1, &b0, &b1})
        for (auto &x : *v) x = ones ? ~limb(0) : R();
    frame f(scratch.data(), scratch.size());
    const void *tables = spectrum_tables(p, f);
    std::vector<uint8_t> st(4 * (p.spectrum_bytes + 64));
    void *s[4];
    for (unsigned k = 0; k < 4; ++k) s[k] = st.data() + k * (p.spectrum_bytes + 64);
    const vec *ops[4] = {&a0, &b0, &a1, &b1};
    for (unsigned k = 0; k < 4; ++k) spectrum_forward(p, tables, exec{f}, s[k], ops[k]->data(), ops[k]->size());
    const std::vector<uint8_t> before = st;
    const size_t rn = an + bn + 1;
    vec r(rn + 2, 0x5a5a5a5a5a5a5a5aull);
    const uint64_t bytes = spectrum_dot_bytes(p);
    CHECK(bytes <= guard_room);
    frame g(guard + guard_room - bytes, bytes);
    spectrum_dot(p, tables, exec{g}, r.data(), rn, s[0], s[1], s[2], s[3], std::min(an, bn));
    CHECK(g.used() == 0 && g.peak() <= bytes && st == before);
    // Consuming a0's and a1's storages: the same sum in a frame of exactly spectrum_dot_bytes(p, true), b0's and b1's
    // storages unchanged.
    const uint64_t cbytes = spectrum_dot_bytes(p, true);
    frame g2(guard + guard_room - cbytes, cbytes);
    vec r2(rn + 2, 0x5a5a5a5a5a5a5a5aull);
    spectrum_dot(p, tables, exec{g2}, r2.data(), rn, s[0], s[1], s[2], s[3], std::min(an, bn), true);
    const size_t sb = p.spectrum_bytes + 64;
    CHECK_MSG(g2.used() == 0 && g2.peak() <= cbytes && r2 == r &&
                  std::equal(st.begin() + sb, st.begin() + 2 * sb, before.begin() + sb) &&
                  std::equal(st.begin() + 3 * sb, st.end(), before.begin() + 3 * sb),
              "consuming dot on N %u radix %u recipe %u bits %u%s: %zu x %zu", p.nfull, p.radix, p.recipe, p.bits,
              p.balanced ? " balanced" : "", an, bn);
    vec ref = product(a0, b0), t = product(a1, b1);
    ref.push_back(0);
    t.push_back(0);
    limb c = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const limb x = ref[i] + c;
        c = x < c;
        ref[i] = x + t[i];
        c += ref[i] < x;
    }
    CHECK_MSG(std::equal(ref.begin(), ref.end(), r.begin()) && r[rn] == 0x5a5a5a5a5a5a5a5aull,
              "dot on N %u radix %u recipe %u bits %u%s: %zu x %zu %s", p.nfull, p.radix, p.recipe, p.bits,
              p.balanced ? " balanced" : "", an, bn, ones ? "ones" : "random");
    ++sums;
}

// x0 y0 + x1 y1 (an + bn + 1 limbs) by two library products and an addition.
static vec dot_of(const vec &x0, const vec &y0, const vec &x1, const vec &y1) {
    vec ref = product(x0, y0), t = product(x1, y1);
    ref.push_back(0);
    t.push_back(0);
    limb c = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const limb x = ref[i] + c;
        c = x < c;
        ref[i] = x + t[i];
        c += ref[i] < x;
    }
    return ref;
}

// A matrix product's rows by their two team parts (spectrum_dot_rows_pointwise, spectrum_dot_tail; the GCD's dot tasks,
// 2026-11-01): A (2 x 2, an limbs) times B (2 x cols, bn limbs), the pointwise as parts shares of the frequencies one
// after another (every part's units once), each result's tail in a frame of exactly spectrum_dot_tail_bytes, against
// two products and an addition per entry.
static unsigned row_runs = 0;
static void run_rows(const spectrum_plan &p, size_t an, size_t bn, unsigned cols, unsigned parts) {
    vec A[2][2], B[2][2];
    for (unsigned i = 0; i < 2; ++i)
        for (unsigned j = 0; j < 2; ++j) {
            A[i][j].resize(an), B[i][j].resize(bn);
            for (auto &x : A[i][j]) x = R();
            for (auto &x : B[i][j]) x = R();
        }
    frame f(scratch.data(), scratch.size());
    const void *tables = spectrum_tables(p, f);
    void *a[2][2]{};
    const void *b[2][2]{};
    for (unsigned i = 0; i < 2; ++i)
        for (unsigned j = 0; j < 2; ++j) {
            a[i][j] = f.take(p.spectrum_bytes, 64);
            spectrum_forward(p, tables, exec{f}, a[i][j], A[i][j].data(), an);
            if (j < cols) {
                void *x = f.take(p.spectrum_bytes, 64);
                spectrum_forward(p, tables, exec{f}, x, B[i][j].data(), bn);
                b[i][j] = x;
            }
        }
    for (unsigned k = 0; k < parts; ++k) spectrum_dot_rows_pointwise(p, tables, a, b, 2, cols, k, parts);
    const size_t rn = an + bn + 1;
    const uint64_t bytes = spectrum_dot_tail_bytes(p);
    CHECK(bytes <= guard_room);
    vec r[2][2];
    for (unsigned i = 0; i < 2; ++i)
        for (unsigned c = 0; c < cols; ++c) {
            r[i][c].assign(rn + 1, 0x5a5a5a5a5a5a5a5aull);
            frame g(guard + guard_room - bytes, bytes);
            spectrum_dot_tail(p, tables, exec{g}, r[i][c].data(), rn, a[i][c], std::min(an, bn));
            CHECK(g.used() == 0);
        }
    for (unsigned i = 0; i < 2; ++i)   // the products after the tails (they take the scratch the spectra are in)
        for (unsigned c = 0; c < cols; ++c) {
            const vec ref = dot_of(A[i][0], B[0][c], A[i][1], B[1][c]);
            CHECK_MSG(std::equal(ref.begin(), ref.end(), r[i][c].begin()) && r[i][c][rn] == 0x5a5a5a5a5a5a5a5aull,
                      "rows on N %u radix %u recipe %u bits %u%s: %zu x %zu, %u columns, %u parts: entry %u %u", p.nfull,
                      p.radix, p.recipe, p.bits, p.balanced ? " balanced" : "", an, bn, cols, parts, i, c);
        }
    ++row_runs;
}

// The same on the minus ring: a's of an limbs, b's of bn (r = the sum mod B^c - 1, c the ring's limbs, canonical),
// copying and consuming.
static unsigned rings = 0;
static void run_ring(const spectrum_plan &p, size_t an, size_t bn, bool ones) {
    const size_t c = p.ring;
    vec a0(an), a1(an), b0(bn), b1(bn);
    for (vec *v : {&a0, &a1, &b0, &b1})
        for (auto &x : *v) x = ones ? ~limb(0) : R();
    frame f(scratch.data(), scratch.size());
    const void *tables = spectrum_tables(p, f);
    const size_t sb = p.spectrum_bytes + 64;
    std::vector<uint8_t> st(4 * sb);
    void *sp[4];
    for (unsigned k = 0; k < 4; ++k) sp[k] = st.data() + k * sb;
    const vec *ops[4] = {&a0, &b0, &a1, &b1};
    for (unsigned k = 0; k < 4; ++k) spectrum_forward(p, tables, exec{f}, sp[k], ops[k]->data(), ops[k]->size());
    vec r(c + 1, 0x5a5a5a5a5a5a5a5aull), r2(c + 1, 0x5a5a5a5a5a5a5a5aull);
    for (bool consume : {false, true}) {
        const uint64_t bytes = spectrum_dot_bytes(p, consume);
        frame g(guard + guard_room - bytes, bytes);
        spectrum_dot(p, tables, exec{g}, (consume ? r2 : r).data(), c, sp[0], sp[1], sp[2], sp[3], std::min(an, bn),
                     consume, true);
        CHECK(g.used() == 0 && g.peak() <= bytes);
    }
    // The reference: the two products summed, folded mod B^c - 1, canonical.
    frame h(scratch.data(), scratch.size());
    vec x = product(a0, b0), y = product(a1, b1), z(c + 1, 0);
    x.resize(an + bn + 1, 0), y.resize(an + bn + 1, 0);
    limb carry = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const limb t = x[i] + carry;
        carry = t < carry;
        x[i] = t + y[i];
        carry += x[i] < t;
    }
    for (size_t i = 0; i < x.size(); ++i) {   // fold: z += x[i] B^(i mod c), end-around
        size_t j = i % c;
        limb v = x[i];
        while (v) {
            const limb t = z[j] + v;
            v = t < v;
            z[j] = t;
            if (++j == c) j = 0;
        }
    }
    bool ones_all = true;
    for (size_t i = 0; i < c; ++i) ones_all &= z[i] == ~limb(0);
    if (ones_all) std::fill(z.begin(), z.begin() + long(c), 0);
    CHECK_MSG(std::equal(z.begin(), z.begin() + long(c), r.begin()) && r[c] == 0x5a5a5a5a5a5a5a5aull &&
                  std::equal(r.begin(), r.end(), r2.begin()),
              "ring dot on N %u radix %u recipe %u bits %u%s: %zu x %zu %s", p.nfull, p.radix, p.recipe, p.bits,
              p.balanced ? " balanced" : "", an, bn, ones ? "ones" : "random");
    ++rings;
}

// NTT48's two-term dot on the plan p: a's of p.an limbs, b's of p.bn with a zero top limb, all ones or random.
static unsigned macs = 0;
static void run_mac(const ntt48_plan &p, bool ones, team_view tv = {}) {
    const size_t an = p.an, bn = p.bn;
    vec a0(an), a1(an), b0(bn), b1(bn);
    for (vec *v : {&a0, &a1, &b0, &b1})
        for (auto &x : *v) x = ones ? ~limb(0) : R();
    b0[bn - 1] = b1[bn - 1] = 0;
    frame f(scratch.data(), scratch.size());
    frame tf(f.take(p.table_bytes), p.table_bytes);
    const void *tables = ntt48_prepare(p, tf, tv);
    void *work = f.take(p.work_bytes, std::max<uint64_t>(p.work_alignment, 64));
    const size_t sb = ntt48_spectrum_bytes(p);
    CHECK(sb > 0);
    std::vector<uint8_t> st(2 * sb), one(2 * sb);
    // a Flat spectrum: its planes from the storage's first 64-byte boundary, sb - 64 bytes
    auto same = [&](const uint8_t *x, const uint8_t *y) {
        return std::memcmp(x + (-uintptr_t(x) & 63), y + (-uintptr_t(y) & 63), sb - 64) == 0;
    };
    {   // both sides at once (ntt48_forward_n; on a team its ranks claim both sides' primes), each side's spectrum
        // bit-identical to its own forward on the caller; on a team also three sides (b1, b0, b1) at once
        void *const s2[2] = {st.data(), st.data() + sb};
        const limb *const in2[2] = {b0.data(), b1.data()};
        ntt48_forward_n(p, tables, s2, in2, 2, work, tv);
        ntt48_forward(p, tables, one.data(), b0.data(), work);
        ntt48_forward(p, tables, one.data() + sb, b1.data(), work);
        CHECK_MSG(same(st.data(), one.data()) && same(st.data() + sb, one.data() + sb),
                  "ntt48 forward_n np %u: %zu x %zu, two sides", p.np, an, bn);
        if (tv.t) {
            std::vector<uint8_t> s3v(3 * sb);
            void *const s3[3] = {s3v.data(), s3v.data() + sb, s3v.data() + 2 * sb};
            const limb *const in3[3] = {b1.data(), b0.data(), b1.data()};
            ntt48_forward_n(p, tables, s3, in3, 3, work, tv);
            CHECK_MSG(same(s3v.data(), one.data() + sb) && same(s3v.data() + sb, one.data()) &&
                          same(s3v.data() + 2 * sb, one.data() + sb),
                      "ntt48 forward_n np %u: %zu x %zu, three sides on a team", p.np, an, bn);
        }
    }
    const std::vector<uint8_t> before = st;
    limb *out = f.take<limb>(an + bn + 1);
    out[an + bn] = 0x5a5a5a5a5a5a5a5aull;
    ntt48_mac(p, tables, out, a0.data(), st.data(), a1.data(), st.data() + sb, work, tv);
    const vec r(out, out + an + bn + 1);   // out on the scratch the products below take
    {   // the forwards and the dot at once (ntt48_forward_mac; on a team one region): the dot's and the spectra the
        // same; on a team also three sides (b1, b0, b1), the dot on the second and the third
        std::vector<uint8_t> fm(3 * sb);
        void *const s3[3] = {fm.data(), fm.data() + sb, fm.data() + 2 * sb};
        const limb *const in2[2] = {b0.data(), b1.data()}, *const in3[3] = {b1.data(), b0.data(), b1.data()};
        std::memset(out, 0, (an + bn) * sizeof(limb));
        ntt48_forward_mac(p, tables, s3, in2, 2, out, a0.data(), 0, a1.data(), 1, work, tv);
        CHECK_MSG(std::equal(r.begin(), r.end(), out) && same(fm.data(), one.data()) &&
                      same(fm.data() + sb, one.data() + sb),
                  "ntt48 forward_mac np %u: %zu x %zu, two sides", p.np, an, bn);
        if (tv.t) {
            std::memset(out, 0, (an + bn) * sizeof(limb));
            ntt48_forward_mac(p, tables, s3, in3, 3, out, a0.data(), 1, a1.data(), 2, work, tv);
            CHECK_MSG(std::equal(r.begin(), r.end(), out) && same(fm.data(), one.data() + sb) &&
                          same(fm.data() + sb, one.data()) && same(fm.data() + 2 * sb, one.data() + sb),
                      "ntt48 forward_mac np %u: %zu x %zu, three sides on a team", p.np, an, bn);
        }
    }
    // Batched two-dot forward_mac2 and 2x2 mac_mat (run before product() overwrites tables on scratch).
    vec r0_got, r1_got;
    {
        frame_scope bscope(f);
        const uint64_t pw = ntt48_mac_pair_work_bytes(p);
        CHECK(pw >= p.work_bytes);
        void *pwork = f.take(pw, std::max<uint64_t>(p.work_alignment, 64));
        limb *r0 = f.take<limb>(an + bn + 1), *r1 = f.take<limb>(an + bn + 1);
        r0[an + bn] = r1[an + bn] = 0x5a5a5a5a5a5a5a5aull;
        std::vector<uint8_t> sp2(2 * sb);
        void *const s2p[2] = {sp2.data(), sp2.data() + sb};
        const limb *const in2[2] = {b0.data(), b1.data()};
        ntt48_forward_mac2(p, tables, s2p, in2, r0, a0.data(), 0, a1.data(), 1, r1, a1.data(), 0, a0.data(), 1, pwork, tv);
        CHECK(r0[an + bn] == 0x5a5a5a5a5a5a5a5aull && r1[an + bn] == 0x5a5a5a5a5a5a5a5aull);
        r0_got.assign(r0, r0 + an + bn);
        r1_got.assign(r1, r1 + an + bn);
    }
    vec a2, a3, b2, b3, mat_got[4];
    const bool do_mat = an <= 50000;
    if (do_mat) {
        frame_scope mscope(f);
        const uint64_t mw = ntt48_mac_mat_work_bytes(p);
        CHECK(mw >= p.work_bytes);
        void *mwork = f.take(mw, std::max<uint64_t>(p.work_alignment, 64));
        a2.resize(an), a3.resize(an), b2.resize(bn), b3.resize(bn);
        for (vec *v : {&a2, &a3, &b2, &b3})
            for (auto &x : *v) x = ones ? ~limb(0) : R();
        b2[bn - 1] = b3[bn - 1] = 0;
        std::vector<uint8_t> sp4(4 * sb);
        void *const s4[4] = {sp4.data(), sp4.data() + sb, sp4.data() + 2 * sb, sp4.data() + 3 * sb};
        const limb *const in_b[4] = {b0.data(), b1.data(), b2.data(), b3.data()};
        const limb *const in_a[4] = {a0.data(), a1.data(), a2.data(), a3.data()};
        limb *mr[4];
        for (unsigned d = 0; d < 4; ++d) {
            mr[d] = f.take<limb>(an + bn + 1);
            mr[d][an + bn] = 0x5a5a5a5a5a5a5a5aull;
        }
        ntt48_mac_mat(p, tables, s4, in_b, in_a, mr, mwork, tv);
        for (unsigned d = 0; d < 4; ++d) {
            CHECK(mr[d][an + bn] == 0x5a5a5a5a5a5a5a5aull);
            mat_got[d].assign(mr[d], mr[d] + an + bn);
        }
    }
    vec ref = product(a0, b0), t = product(a1, b1);
    limb c = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const limb x = ref[i] + c;
        c = x < c;
        ref[i] = x + t[i];
        c += ref[i] < x;
    }
    CHECK_MSG(!c && std::equal(ref.begin(), ref.end(), r.begin()) && r[an + bn] == 0x5a5a5a5a5a5a5a5aull && st == before,
              "ntt48 mac np %u T %u: %zu x %zu %s", p.np, p.trunk_bits, an, bn, ones ? "ones" : "random");
    {
        const vec ref_swap = dot_of(a1, b0, a0, b1);
        CHECK_MSG(r0_got == ref && std::equal(ref_swap.begin(), ref_swap.begin() + long(an + bn), r1_got.begin()),
                  "ntt48 forward_mac2 np %u: %zu x %zu", p.np, an, bn);
    }
    if (do_mat) {
        const vec *av[4] = {&a0, &a1, &a2, &a3}, *bv[4] = {&b0, &b1, &b2, &b3};
        for (unsigned row = 0; row < 2; ++row)
            for (unsigned col = 0; col < 2; ++col) {
                const vec mref = dot_of(*av[2 * row], *bv[col], *av[2 * row + 1], *bv[2 + col]);
                CHECK_MSG(std::equal(mref.begin(), mref.begin() + long(an + bn), mat_got[2 * row + col].begin()),
                          "ntt48 mac_mat np %u row %u col %u: %zu x %zu", p.np, row, col, an, bn);
            }
    }
    ++macs;
}

// The same on a ring plan: a's of p.an limbs, b's of p.bn (the stored side), (a0 b0 + a1 b1) mod B^c - 1.
static unsigned mac_rings = 0;
static void run_mac_ring(const ntt48_plan &p, bool ones) {
    const size_t an = p.an, bn = p.bn, c = ntt48_ring_limbs(p);
    vec a0(an), a1(an), b0(bn), b1(bn);
    for (vec *v : {&a0, &a1, &b0, &b1})
        for (auto &x : *v) x = ones ? ~limb(0) : R();
    frame f(scratch.data(), scratch.size());
    frame tf(f.take(p.table_bytes), p.table_bytes);
    const void *tables = ntt48_prepare(p, tf);
    void *work = f.take(p.work_bytes, std::max<uint64_t>(p.work_alignment, 64));
    const size_t sb = ntt48_spectrum_bytes(p);
    std::vector<uint8_t> st(2 * sb);
    ntt48_forward(p, tables, st.data(), b0.data(), work);
    ntt48_forward(p, tables, st.data() + sb, b1.data(), work);
    limb *out = f.take<limb>(c + 1);
    out[c] = 0x5a5a5a5a5a5a5a5aull;
    ntt48_mac(p, tables, out, a0.data(), st.data(), a1.data(), st.data() + sb, work);
    vec r(out, out + c + 1);
    vec x = product(a0, b0), y = product(a1, b1), z(c, 0);
    x.push_back(0), y.push_back(0);
    limb carry = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const limb t = x[i] + carry;
        carry = t < carry;
        x[i] = t + y[i];
        carry += x[i] < t;
    }
    for (size_t i = 0; i < x.size(); ++i) {   // fold: z += x[i] B^(i mod c), end-around
        size_t j = i % c;
        limb v = x[i];
        while (v) {
            const limb t = z[j] + v;
            v = t < v;
            z[j] = t;
            if (++j == c) j = 0;
        }
    }
    auto canonical = [&](limb *w) {
        if (std::all_of(w, w + c, [](limb q) { return q == ~limb(0); })) std::fill(w, w + c, 0);
    };
    canonical(z.data());
    canonical(r.data());
    CHECK_MSG(std::equal(z.begin(), z.end(), r.begin()) && r[c] == 0x5a5a5a5a5a5a5a5aull,
              "ntt48 ring mac np %u T %u c %zu: %zu x %zu %s", p.np, p.trunk_bits, c, an, bn, ones ? "ones" : "random");
    ++mac_rings;
}

// Bailey MAC2 (ARM_LIN & ARM_CYC) test: forward, forward_n, mac, forward_mac, forward_mac2, mac_mat, and ring fold.
static void run_bailey_mac(const ntt48_plan &p, bool ones, team_view tv = {}) {
    const size_t an = p.an, bn = p.bn, c = p.ring ? ntt48_ring_limbs(p) : an + bn;
    vec a0(an), a1(an), b0(bn), b1(bn);
    for (vec *v : {&a0, &a1, &b0, &b1})
        for (auto &x : *v) x = ones ? ~limb(0) : R();
    if (!p.ring) b0[bn - 1] = b1[bn - 1] = 0;
    frame f(scratch.data(), scratch.size());
    frame tf(f.take(p.table_bytes), p.table_bytes);
    const void *tables = ntt48_prepare(p, tf, tv);
    const uint64_t align = std::max<uint64_t>(p.work_alignment, 64);
    const uint64_t sb = ntt48_spectrum_bytes(p);
    CHECK(sb > align);
    void *work = f.take(std::max<uint64_t>(p.work_bytes, ntt48_mac_mat_work_bytes(p)), align);
    auto alloc_sp = [&](unsigned count) {
        std::vector<uint8_t *> ptrs(count);
        for (unsigned k = 0; k < count; ++k) {
            ptrs[k] = static_cast<uint8_t *>(f.take(sb, align));
            std::memset(ptrs[k], 0, sb);
        }
        return ptrs;
    };
    const size_t cmp_bytes = sb - align;
    auto st = alloc_sp(2), one = alloc_sp(2);
    const limb *const fwd_in[2] = {b0.data(), b1.data()};
    ntt48_forward_n(p, tables, reinterpret_cast<void *const *>(st.data()), fwd_in, 2, work, tv);
    ntt48_forward(p, tables, one[0], b0.data(), work, tv);
    ntt48_forward(p, tables, one[1], b1.data(), work, tv);
    CHECK_MSG(std::memcmp(st[0], one[0], cmp_bytes) == 0 && std::memcmp(st[1], one[1], cmp_bytes) == 0,
              "bailey forward_n np %u: %zu x %zu", p.np, an, bn);
    limb *out = static_cast<limb *>(f.take((c + 1) * sizeof(limb), 64));
    out[c] = 0x5a5a5a5a5a5a5a5aull;
    ntt48_mac(p, tables, out, a0.data(), st[0], a1.data(), st[1], work, tv);
    CHECK(std::memcmp(st[0], one[0], cmp_bytes) == 0 && std::memcmp(st[1], one[1], cmp_bytes) == 0);
    const vec r_raw(out, out + c + 1);
    limb *r0 = static_cast<limb *>(f.take((c + 1) * sizeof(limb), 64));
    limb *r1 = static_cast<limb *>(f.take((c + 1) * sizeof(limb), 64));
    r0[c] = r1[c] = 0x5a5a5a5a5a5a5a5aull;
    const limb *const in2[2] = {b0.data(), b1.data()};
    ntt48_forward_mac2(p, tables, reinterpret_cast<void *const *>(st.data()), in2, r0, a0.data(), 0, a1.data(), 1, r1,
                       a1.data(), 0, a0.data(), 1, work, tv);
    CHECK_MSG(r0[c] == 0x5a5a5a5a5a5a5a5aull && r1[c] == 0x5a5a5a5a5a5a5a5aull &&
                  std::equal(r0, r0 + c, r_raw.begin()),
              "bailey forward_mac2 np %u: %zu x %zu", p.np, an, bn);
    const vec r0_got(r0, r0 + c), r1_got(r1, r1 + c);
    vec a2, a3, b2, b3, mat_got[4];
    const bool do_mat = !p.ring && an <= 50000;
    if (do_mat) {
        a2.resize(an), a3.resize(an), b2.resize(bn), b3.resize(bn);
        for (vec *v : {&a2, &a3, &b2, &b3})
            for (auto &x : *v) x = ones ? ~limb(0) : R();
        b2[bn - 1] = b3[bn - 1] = 0;
        auto s4 = alloc_sp(4);
        const limb *const in_b[4] = {b0.data(), b1.data(), b2.data(), b3.data()};
        const limb *const in_a[4] = {a0.data(), a1.data(), a2.data(), a3.data()};
        limb *mr[4];
        for (unsigned d = 0; d < 4; ++d) {
            mr[d] = static_cast<limb *>(f.take((c + 1) * sizeof(limb), 64));
            mr[d][c] = 0x5a5a5a5a5a5a5a5aull;
        }
        ntt48_mac_mat(p, tables, reinterpret_cast<void *const *>(s4.data()), in_b, in_a, mr, work, tv);
        for (unsigned d = 0; d < 4; ++d) {
            CHECK(mr[d][c] == 0x5a5a5a5a5a5a5a5aull);
            mat_got[d].assign(mr[d], mr[d] + c);
        }
    }
    vec r = r_raw;
    auto canonical = [&](vec &w) {
        if (p.ring && std::all_of(w.begin(), w.begin() + long(c), [](limb q) { return q == ~limb(0); }))
            std::fill(w.begin(), w.begin() + long(c), 0);
    };
    canonical(r);
    auto fold_dot = [&](const vec &x0, const vec &y0, const vec &x1, const vec &y1) {
        vec x = product(x0, y0), y = product(x1, y1), z(c, 0);
        x.push_back(0), y.push_back(0);
        limb carry = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            const limb t = x[i] + carry;
            carry = t < carry;
            x[i] = t + y[i];
            carry += x[i] < t;
        }
        for (size_t i = 0; i < x.size(); ++i) {
            size_t j = i % c;
            limb v = x[i];
            while (v) {
                const limb t = z[j] + v;
                v = t < v;
                z[j] = t;
                if (++j == c) j = 0;
            }
        }
        canonical(z);
        return z;
    };
    if (p.ring) {
        const vec z = fold_dot(a0, b0, a1, b1), z_swap = fold_dot(a1, b0, a0, b1);
        vec r1_canon = r1_got;
        canonical(r1_canon);
        CHECK_MSG(std::equal(z.begin(), z.end(), r.begin()) && r[c] == 0x5a5a5a5a5a5a5a5aull && z_swap == r1_canon,
                  "bailey ring mac np %u c %zu: %zu x %zu %s", p.np, c, an, bn, ones ? "ones" : "random");
    } else {
        vec ref = product(a0, b0), t = product(a1, b1);
        limb cy = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const limb x = ref[i] + cy;
            cy = x < cy;
            ref[i] = x + t[i];
            cy += ref[i] < x;
        }
        const vec ref_swap = dot_of(a1, b0, a0, b1);
        CHECK_MSG(!cy && std::equal(ref.begin(), ref.end(), r.begin()) && r[c] == 0x5a5a5a5a5a5a5a5aull &&
                      std::equal(ref_swap.begin(), ref_swap.begin() + long(c), r1_got.begin()),
                  "bailey mac np %u: %zu x %zu %s", p.np, an, bn, ones ? "ones" : "random");
    }
    if (do_mat) {
        const vec *av[4] = {&a0, &a1, &a2, &a3}, *bv[4] = {&b0, &b1, &b2, &b3};
        for (unsigned row = 0; row < 2; ++row)
            for (unsigned col = 0; col < 2; ++col) {
                const vec mref = dot_of(*av[2 * row], *bv[col], *av[2 * row + 1], *bv[2 + col]);
                CHECK_MSG(std::equal(mref.begin(), mref.begin() + long(c), mat_got[2 * row + col].begin()),
                          "bailey mac_mat np %u: %zu x %zu", p.np, an, bn);
            }
    }
    ++(p.ring ? mac_rings : macs);
}

// The longest n <= cap the shape runs as a dot of n x m (m = n or n / 2).
static size_t longest(core::pq16_shape s, size_t ring, bool half) {
    size_t n = half ? (2 * (ring - 1)) / 3 : (ring - 1) / 2;
    for (; n > 8; n -= std::max<size_t>(1, n / 128)) {
        const size_t m = half ? n / 2 : n;
        if (n + m + 1 <= ring && core::pq16_code_supported(s, n, m) && core::pq16_dot_admits(s, m)) return n;
    }
    return 0;
}

int main() {
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    const double t0 = gate::seconds();
    const bool slow = gate::asan || gate::tsan;
    for (unsigned i = 0; i < gen::pq16_envelope_count; ++i) {
        const auto &w = gen::pq16_envelope_worst[i];
        const core::pq16_shape s{w.nfull, w.branch, w.radix, false, core::pq16::Recipe(w.recipe), w.bits, w.balanced};
        if (w.max_error > 0.125) continue;
        if (slow && w.nfull > 8192) continue;
        const size_t ring = core::pq16_ring_limbs(s);
        for (bool half : {false, true}) {
            if (half && (i & 1)) continue;
            const size_t n = longest(s, ring, half);
            if (!n) continue;
            const size_t m = half ? n / 2 : n;
            const spectrum_use use{n, m, spectrum_mode::linear};
            spectrum_plan p{};
            if (!spectrum_query_on(s, &use, 1, p).ok()) continue;
            run(p, n, m, !half);
            if (!half && w.nfull <= 16384) run(p, n, m, false);
            // The rows by parts: two columns or one, one part, three (uneven shares) or eight (the GCD's ranks).
            if (half && w.nfull <= (slow ? 2048u : 16384u))
                for (unsigned parts : {1u, 3u, 8u}) run_rows(p, n, m, 1 + ((i / 2 + parts) & 1), parts);
            ++shapes;
        }
    }
    CHECK(shapes >= 120 && row_runs >= (slow ? 30u : 90u));
    // The minus ring: every shape the ring dot admits with a full-ring a and b of half the ring (or the fold range's
    // end), and a third.
    unsigned ring_shapes = 0;
    for (unsigned i = 0; i < gen::pq16_envelope_count; ++i) {
        const auto &w = gen::pq16_envelope_worst[i];
        const core::pq16_shape s{w.nfull, w.branch, w.radix, false, core::pq16::Recipe(w.recipe), w.bits, w.balanced};
        if (slow && w.nfull > 8192) continue;
        uint64_t lo = 0, hi = 0;
        if (!core::pq16_fold_range(s, lo, hi)) continue;
        const size_t c = core::pq16_ring_limbs(s);
        for (size_t bn : {std::min<size_t>(c / 2, size_t(hi) - c), c / 3}) {
            if (!bn || !core::pq16_dot_ring_admits(s, c, bn)) continue;
            const spectrum_use use{c, bn, spectrum_mode::ring};
            spectrum_plan p{};
            if (!spectrum_query_on(s, &use, 1, p).ok()) continue;
            run_ring(p, c, bn, (i & 1) != 0);
            if (w.nfull <= 4096) run_ring(p, c, bn, (i & 1) == 0);
            ++ring_shapes;
        }
    }
    CHECK(ring_shapes >= 100);
    // spectrum_query_dot_ring: a ring of at least the asked limbs whose shape admits the full ring by bn.
    unsigned ring_found = 0;
    for (size_t m = 40; m <= 120000; m += m / 3 + 1)
        for (size_t bn : {m / 3 + 1, m / 2}) {
            spectrum_plan p{};
            if (!spectrum_query_dot_ring(m, m + 5, bn, p).ok()) continue;
            ++ring_found;
            const core::pq16_shape s = spectrum_shape(p);
            CHECK(p.ring >= m && core::pq16_dot_ring_admits(s, std::min<size_t>(m + 5, p.ring), bn));
            if (m <= 3000 && (ring_found & 3) == 0) run_ring(p, std::min<size_t>(m + 5, p.ring), bn, false);
        }
    CHECK(ring_found >= 20);
    // spectrum_query_dot: an admitted shape whose ring holds the sum, across sizes.
    unsigned found = 0;
    for (size_t an = 16; an <= 120000; an += an / 3 + 1)
        for (size_t bn : {an, an / 2 + 1}) {
            spectrum_plan p{};
            if (!spectrum_query_dot(an, bn, p).ok()) continue;
            ++found;
            const core::pq16_shape s = spectrum_shape(p);
            CHECK(p.ring >= an + bn + 1 && core::pq16_dot_admits(s, std::min(an, bn)) && core::pq16_code_supported(s, an, bn));
            if (an <= 3000 && (found & 3) == 0) run(p, an, bn, false);
        }
    CHECK(found >= 20);
    // NTT48's two-term dot: the GCD's compositions (m x m + 1) and adjustments (m + 1 x 2 m) at its top levels.
    unsigned mac_plans = 0;
    for (size_t m : {24577, 49153, 98305}) {
        if (slow && m > 24577) break;
        for (const auto [an, bn] : {std::pair<size_t, size_t>{m, m + 1}, {m / 2 + 1, m}})
            for (unsigned np = 4; np <= 10; ++np) {
                ntt48_plan p{};
                if (!ntt48_query_mac(an, bn, np, p).ok()) continue;
                CHECK(p.mac && p.flat && p.np == np && p.an == an && p.bn == bn);
                ++mac_plans;
                run_mac(p, (np & 1) != 0);
                if (!slow && np <= 6) run_mac(p, (np & 1) == 0);
            }
    }
    CHECK(mac_plans >= 12);
    // The two-term dot on a team of up to four ranks (the process's CPUs, the caller on the first): the GCD's top levels.
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int c = 0; c < CPU_SETSIZE && cpus.size() < 4; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        if (cpus.size() >= 2) {
            cpu_set_t self;
            CPU_ZERO(&self);
            CPU_SET(cpus[0], &self);
            CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
            team_options to;
            to.cpus = cpus.data();
            to.width = unsigned(cpus.size());
            std::vector<uint8_t> store(team_storage_bytes(to));
            team *t = nullptr;
            CHECK(team_prepare(&t, to, store.data(), store.size()).ok());
            unsigned team_macs = 0;
            for (size_t m : {24577, 49153}) {
                if (slow && m > 24577) break;
                for (unsigned np : {5u, 8u}) {
                    ntt48_plan p{};
                    if (!ntt48_query_mac(m, m + 1, np, p, to.width).ok()) continue;
                    CHECK(p.mac && p.width == to.width);
                    run_mac(p, false, team_all(t));
                    ++team_macs;
                }
            }
            CHECK(team_macs >= 2);
            team_destroy(t);
            CHECK(sched_setaffinity(0, sizeof set, &set) == 0);
        }
    }
    // Its rings: the GCD's application, the folded pair (the stored side, up to the ring) by the matrix entries.
    unsigned mac_ring_plans = 0;
    for (size_t n : {40000, 98305, 200000}) {
        if (slow && n > 40000) break;
        for (unsigned np = 5; np <= 9; np += 2) {
            ntt48_plan p{};
            if (!ntt48_query_mac_ring(n / 4 + 3, n, n + 1, np, p).ok()) continue;
            CHECK(p.mac && p.ring && ntt48_ring_limbs(p) >= n + 1);
            ++mac_ring_plans;
            run_mac_ring(p, (np & 2) != 0);
            if (!slow && n <= 98305) run_mac_ring(p, (np & 2) == 0);
        }
    }
    CHECK(mac_ring_plans >= (slow ? 2u : 4u));   // slow: n = 40000 alone (three prime counts)
    // Bailey MAC2 (linear and ring, single thread and team across np = 4..10).
    unsigned bailey_lin = 0, bailey_ring = 0;
    for (unsigned np = 4; np <= 10; ++np) {
        if (slow && np != 4 && np != 5 && np != 8) continue;
        ntt48_plan p{};
        const size_t m = 49153;
        if (ntt48_query_mac(m, m + 1, np, p, 1, true).ok()) {
            CHECK(p.mac && !p.flat && p.streamed && p.fused);
            run_bailey_mac(p, (np & 1) != 0);
            ++bailey_lin;
        }
        ntt48_plan pr{};
        const size_t rn = 98305;
        if (ntt48_query_mac_ring(rn / 4 + 3, rn, rn + 1, np, pr, 1, true).ok()) {
            CHECK(pr.mac && pr.ring && !pr.flat && ntt48_ring_limbs(pr) >= rn + 1);
            run_bailey_mac(pr, (np & 1) == 0);
            ++bailey_ring;
        }
    }
    CHECK(bailey_lin >= 3 && bailey_ring >= 3);
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int c = 0; c < CPU_SETSIZE && (!slow || cpus.size() < 4); ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        if (cpus.size() >= 2) {
            cpu_set_t self;
            CPU_ZERO(&self);
            CPU_SET(cpus[0], &self);
            CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
            team_options to;
            to.cpus = cpus.data();
            to.width = unsigned(cpus.size());
            std::vector<uint8_t> store(team_storage_bytes(to));
            team *t = nullptr;
            CHECK(team_prepare(&t, to, store.data(), store.size()).ok());
            for (unsigned np : {5u, 8u}) {
                ntt48_plan p{}, pr{};
                if (ntt48_query_mac(49153, 49154, np, p, to.width, true).ok()) run_bailey_mac(p, false, team_all(t));
                if (!slow && ntt48_query_mac_ring(40000, 98305, 98306, np, pr, to.width, true).ok())
                    run_bailey_mac(pr, false, team_all(t));
            }
            team_destroy(t);
            CHECK(sched_setaffinity(0, sizeof set, &set) == 0);
        }
    }
    std::printf("dot_gate: %u shapes, %u dots, %u rows, %u queried sizes; ring %u shapes, %u dots, %u queried; ntt48 %u "
                "plans, %u dots, rings %u plans, %u dots; %.2f s\n", shapes, sums, row_runs, found, ring_shapes, rings,
                ring_found, mac_plans, macs, mac_ring_plans, mac_rings, gate::seconds() - t0);
    return gate::finish("dot_gate");
}
