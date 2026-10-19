// SPDX-License-Identifier: LGPL-3.0-or-later
// S-tier word kernels against the independent reference (contracts 01, 03):
// exact results with carry patterns, carry in and out, permitted in-place aliases,
// chunked calls equal whole calls, outputs stay inside guarded buffers, inputs stay
// unchanged, no allocation, and the stack peak stays within the declared bound.
#include "core/word.hpp"
#include "gen/entries.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/oracle.hpp"
#include <cstring>
#include <vector>

namespace {

using sbn4::core::limb;
using vec = std::vector<limb>;

gate::rng R(0x5eed0004);

// Operand patterns that stress carry and borrow chains.
void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) {
        switch (pattern % 6) {
        case 0: p[i] = R(); break;
        case 1: p[i] = ~limb(0); break;
        case 2: p[i] = 0; break;
        case 3: p[i] = (i & 1) ? ~limb(0) : 0; break;
        case 4: p[i] = R() >> R.below(64); break;
        default: p[i] = ~limb(0) - (R() & 1); break;
        }
    }
}

limb some_limb(unsigned pattern) {
    switch (pattern % 4) {
    case 0: return R();
    case 1: return ~limb(0);
    case 2: return 0;
    default: return 1;
    }
}

void linear(size_t n, unsigned pattern) {
    vec a(n), b(n), keep_a, keep_b;
    fill(a.data(), n, pattern);
    fill(b.data(), n, pattern / 6 + 1);
    keep_a = a;
    keep_b = b;
    gate::guarded<limb> r(n);
    vec ref(n), init(n);
    for (limb c = 0; c <= 1; ++c) {
        CHECK(sbn4::core::add_n(r.data(), a.data(), b.data(), n, c) == oracle::add_n(ref.data(), a.data(), b.data(), n, c));
        CHECK(!n || std::memcmp(r.data(), ref.data(), n * 8) == 0);
        CHECK(sbn4::core::sub_n(r.data(), a.data(), b.data(), n, c) == oracle::sub_n(ref.data(), a.data(), b.data(), n, c));
        CHECK(!n || std::memcmp(r.data(), ref.data(), n * 8) == 0);
    }
    const limb m = some_limb(pattern), cin = some_limb(pattern + 1);
    CHECK(sbn4::core::mul_1(r.data(), a.data(), n, m, cin) == oracle::mul_1(ref.data(), a.data(), n, m, cin, false));
    CHECK(!n || std::memcmp(r.data(), ref.data(), n * 8) == 0);
    fill(init.data(), n, pattern + 2);
    if (n) std::memcpy(r.data(), init.data(), n * 8);
    ref = init;
    CHECK(sbn4::core::addmul_1(r.data(), a.data(), n, m, cin) == oracle::mul_1(ref.data(), a.data(), n, m, cin, true));
    CHECK(!n || std::memcmp(r.data(), ref.data(), n * 8) == 0);
    if (n) std::memcpy(r.data(), init.data(), n * 8);
    ref = init;
    CHECK(sbn4::core::submul_1(r.data(), a.data(), n, m, cin) == oracle::submul_1(ref.data(), a.data(), n, m, cin));
    CHECK(!n || std::memcmp(r.data(), ref.data(), n * 8) == 0);
    CHECK(a == keep_a && b == keep_b && r.intact());

    // In place (spec: add_n/sub_n r==a and r==b, mul_1 r==a).
    vec x = a, y = b;
    oracle::add_n(ref.data(), a.data(), b.data(), n, 1);
    sbn4::core::add_n(x.data(), x.data(), b.data(), n, 1);
    sbn4::core::add_n(y.data(), a.data(), y.data(), n, 1);
    CHECK(x == ref && y == ref);
    x = a;
    oracle::mul_1(ref.data(), a.data(), n, m, cin, false);
    sbn4::core::mul_1(x.data(), x.data(), n, m, cin);
    CHECK(x == ref);

    // Chunked equals whole (contract 03).
    if (n >= 2) {
        const size_t k = 1 + R.below(n - 1);
        vec whole(n), parts(n);
        const limb cw = sbn4::core::add_n(whole.data(), a.data(), b.data(), n, 0);
        limb cp = sbn4::core::add_n(parts.data(), a.data(), b.data(), k, 0);
        cp = sbn4::core::add_n(parts.data() + k, a.data() + k, b.data() + k, n - k, cp);
        CHECK(cw == cp && whole == parts);
        const limb sw = sbn4::core::sub_n(whole.data(), a.data(), b.data(), n, 1);
        limb sp = sbn4::core::sub_n(parts.data(), a.data(), b.data(), k, 1);
        sp = sbn4::core::sub_n(parts.data() + k, a.data() + k, b.data() + k, n - k, sp);
        CHECK(sw == sp && whole == parts);
        const limb mw = sbn4::core::mul_1(whole.data(), a.data(), n, m, cin);
        limb mp = sbn4::core::mul_1(parts.data(), a.data(), k, m, cin);
        mp = sbn4::core::mul_1(parts.data() + k, a.data() + k, n - k, m, mp);
        CHECK(mw == mp && whole == parts);
        whole = init;
        parts = init;
        const limb aw = sbn4::core::addmul_1(whole.data(), a.data(), n, m, cin);
        limb ap = sbn4::core::addmul_1(parts.data(), a.data(), k, m, cin);
        ap = sbn4::core::addmul_1(parts.data() + k, a.data() + k, n - k, m, ap);
        CHECK(aw == ap && whole == parts);
        whole = init;
        parts = init;
        const limb bw = sbn4::core::submul_1(whole.data(), a.data(), n, m, cin);
        limb bp = sbn4::core::submul_1(parts.data(), a.data(), k, m, cin);
        bp = sbn4::core::submul_1(parts.data() + k, a.data() + k, n - k, m, bp);
        CHECK(bw == bp && whole == parts);
    }

    // addmul_2: r[0 .. n+2) = r[0 .. n) + a*(b0 + b1 B); r[n] is written, not read.
    if (n >= 2) {
        vec r2(n + 1), acc(n + 2, 0);
        fill(r2.data(), n + 1, pattern + 3);
        std::memcpy(acc.data(), r2.data(), n * 8);
        const limb top = sbn4::core::addmul_2(r2.data(), a.data(), n, b.data());
        limb c = oracle::mul_1(acc.data(), a.data(), n, b[0], 0, true);   // carry into acc[n]
        const limb t = acc[n] + c;
        acc[n + 1] += t < c;
        acc[n] = t;
        c = oracle::mul_1(acc.data() + 1, a.data(), n, b[1], 0, true);   // carry into acc[n+1]
        acc[n + 1] += c;
        CHECK(std::memcmp(r2.data(), acc.data(), (n + 1) * 8) == 0 && top == acc[n + 1]);
    }
}

void products(size_t an, size_t bn, unsigned pattern) {
    vec a(an), b(bn), ref(an + bn);
    fill(a.data(), an, pattern);
    fill(b.data(), bn, pattern + 1);
    const vec keep_a = a, keep_b = b;
    gate::guarded<limb> r(an + bn);
    sbn4::core::mul_basecase(r.data(), a.data(), an, b.data(), bn);
    oracle::mul(ref.data(), a.data(), an, b.data(), bn);
    CHECK_MSG(std::memcmp(r.data(), ref.data(), (an + bn) * 8) == 0, "mul %zu x %zu pattern %u", an, bn, pattern);
    CHECK(a == keep_a && b == keep_b && r.intact());
    if (an == bn) {
        gate::guarded<limb> s(2 * an);
        sbn4::core::sqr_basecase(s.data(), a.data(), an);
        oracle::mul(ref.data(), a.data(), an, a.data(), an);
        CHECK_MSG(std::memcmp(s.data(), ref.data(), 2 * an * 8) == 0, "sqr %zu pattern %u", an, pattern);
        CHECK(a == keep_a && s.intact());
    }
}

// Contract 01: the kernels never allocate or map memory.
void no_allocation() {
    const size_t n = 300;
    vec a(n), b(n), r(2 * n + 2);
    fill(a.data(), n, 0);
    fill(b.data(), n, 0);
    allocation_watch_start();
    sbn4::core::add_n(r.data(), a.data(), b.data(), n, 1);
    sbn4::core::sub_n(r.data(), a.data(), b.data(), n, 1);
    sbn4::core::mul_1(r.data(), a.data(), n, 3, 1);
    sbn4::core::addmul_1(r.data(), a.data(), n, 3, 1);
    sbn4::core::submul_1(r.data(), a.data(), n, 3, 1);
    sbn4::core::addmul_2(r.data(), a.data(), n, b.data());
    sbn4::core::mul_basecase(r.data(), a.data(), n, b.data(), n);
    sbn4::core::sqr_basecase(r.data(), a.data(), n);
    CHECK(allocation_watch_stop() == 0);
}

// The stack peak of fn minus that of an empty call through the same harness.
template <class F> size_t stack_of(size_t bound, F &&fn) {
    const size_t base = gate::on_guarded_stack(bound, [] {});
    const size_t peak = gate::on_guarded_stack(bound, fn);
    return peak > base ? peak - base : 0;
}

void stack_bounds() {
    if (gate::asan) return;
    namespace spec = sbn4::spec;
    const size_t n = 5000;
    vec a(n), b(n), r(2 * n + 2);
    fill(a.data(), n, 0);
    fill(b.data(), n, 0);
    size_t peak = stack_of(spec::add_n.stack_const, [&] { sbn4::core::add_n(r.data(), a.data(), b.data(), n, 1); });
    CHECK_MSG(peak <= spec::add_n.stack_const, "add_n stack %zu", peak);
    peak = stack_of(spec::sub_n.stack_const, [&] { sbn4::core::sub_n(r.data(), a.data(), b.data(), n, 1); });
    CHECK_MSG(peak <= spec::sub_n.stack_const, "sub_n stack %zu", peak);
    peak = stack_of(spec::mul_1.stack_const, [&] { sbn4::core::mul_1(r.data(), a.data(), n, 7, 1); });
    CHECK_MSG(peak <= spec::mul_1.stack_const, "mul_1 stack %zu", peak);
    peak = stack_of(spec::addmul_1.stack_const, [&] { sbn4::core::addmul_1(r.data(), a.data(), n, 7, 1); });
    CHECK_MSG(peak <= spec::addmul_1.stack_const, "addmul_1 stack %zu", peak);
    peak = stack_of(spec::submul_1.stack_const, [&] { sbn4::core::submul_1(r.data(), a.data(), n, 7, 1); });
    CHECK_MSG(peak <= spec::submul_1.stack_const, "submul_1 stack %zu", peak);
    peak = stack_of(spec::addmul_2.stack_const, [&] { sbn4::core::addmul_2(r.data(), a.data(), n, b.data()); });
    CHECK_MSG(peak <= spec::addmul_2.stack_const, "addmul_2 stack %zu", peak);
    for (size_t m : {size_t(1), size_t(5), size_t(16), size_t(17), size_t(2000)}) {
        peak = stack_of(spec::mul_basecase.stack_const, [&] { sbn4::core::mul_basecase(r.data(), a.data(), m, b.data(), m); });
        CHECK_MSG(peak <= spec::mul_basecase.stack_const, "mul_basecase %zu stack %zu", m, peak);
        peak = stack_of(spec::sqr_basecase.stack_const, [&] { sbn4::core::sqr_basecase(r.data(), a.data(), m); });
        CHECK_MSG(peak <= spec::sqr_basecase.stack_const, "sqr_basecase %zu stack %zu", m, peak);
    }
    peak = stack_of(spec::mul_basecase.stack_const, [&] { sbn4::core::mul_basecase(r.data(), a.data(), 8192, b.data(), 2); });
    CHECK_MSG(peak <= spec::mul_basecase.stack_const, "mul_basecase stream stack %zu", peak);
    const size_t big = stack_of(spec::mul_basecase.stack_const, [&] { sbn4::core::mul_basecase(r.data(), a.data(), 2000, b.data(), 2000); });
    std::printf("word_gate: measured stack of mul_basecase 2000x2000: %zu B (declared %llu; harness %zu B, total %zu B)\n", big,
                (unsigned long long)spec::mul_basecase.stack_const, gate::on_guarded_stack(4096, [] {}),
                gate::on_guarded_stack(4096, [&] { sbn4::core::mul_basecase(r.data(), a.data(), 2000, b.data(), 2000); }));
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    for (size_t n = 0; n <= 80; ++n)
        for (unsigned p = 0; p < 12; ++p) linear(n, p);
    for (unsigned i = 0; i < 300; ++i) linear(1 + R.below(4000), i);
    const double t1 = gate::seconds();
    for (size_t an = 1; an <= 40; ++an)
        for (size_t bn = 1; bn <= 40; ++bn)
            for (unsigned p = 0; p < 3; ++p) products(an, bn, p + 3 * (an + bn));
    for (size_t n = 1; n <= 16; ++n)                // the squares under every fill pattern
        for (unsigned p = 0; p < 24; ++p) products(n, n, p);
    for (unsigned i = 0; i < 200; ++i) {
        const size_t an = 1 + R.below(600), bn = 1 + R.below(600);
        products(an, bn, i);
        products(an, an, i + 1);
    }
    for (size_t an = 8190; an <= 8200; ++an) products(an, 2, unsigned(an));   // the 2-limb stream
    const double t2 = gate::seconds();
    no_allocation();
    stack_bounds();
    std::printf("word_gate: linear %.2f s, products %.2f s, stack %.2f s\n", t1 - t0, t2 - t1, gate::seconds() - t2);
    return gate::finish("word_gate");
}
