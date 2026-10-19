// SPDX-License-Identifier: LGPL-3.0-or-later
// Self-test of the gate tools: if these do not catch what they claim to catch, every
// other gate's evidence is void.
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/oracle.hpp"
#include <alloca.h>
#include <cstdlib>
#include <vector>

namespace {

[[gnu::noinline]] void use_stack(size_t bytes) {
    auto *p = static_cast<volatile uint8_t *>(alloca(bytes));
    for (size_t i = 0; i < bytes; i += 512) p[i] = 1;
    p[0] = 2;
    p[bytes - 1] = 2;
}

void allocation_watch() {
    allocation_watch_start();
    void *volatile p = std::malloc(64);  // volatile: clang may elide an unused malloc/free pair
    std::free(p);
    CHECK(allocation_watch_stop() == 2);
    allocation_watch_start();
    CHECK(allocation_watch_stop() == 0);
}

void guards() {
    gate::guarded<uint64_t> g(37);
    for (size_t i = 0; i < g.size(); ++i) g[i] = i;
    CHECK(g.intact());
    if (!gate::asan) CHECK(gate::dies([&] { static_cast<volatile uint64_t *>(g.data())[g.size()] = 1; }));  // overrun hits the guard
    gate::guarded<uint64_t> h(5);
    h.data()[-1] = 7;                                         // underrun breaks the canary
    CHECK(!h.intact());
    gate::guarded<uint64_t> empty(0);
    CHECK(empty.intact());
}

void stacks() {
    if (gate::asan) return;
    const size_t want = 100 * 1024;
    const size_t peak = gate::on_guarded_stack(128 * 1024, [&] { use_stack(want); });
    CHECK_MSG(peak >= want && peak < want + 4096, "peak %zu for %zu", peak, want);
    CHECK(gate::dies([] { gate::on_guarded_stack(16 * 1024, [] { use_stack(512 * 1024); }); }));
}

void oracle_self() {
    gate::rng r(1);
    uint64_t state = 42;
    for (size_t an = 1; an <= 40; ++an)
        for (size_t bn = 1; bn <= an; bn += 3) {
            std::vector<uint64_t> a(an), b(bn), p(an + bn), q(an + bn);
            for (auto &x : a) x = r();
            for (auto &x : b) x = r();
            if (an == 7) a.assign(an, ~uint64_t(0)), b.assign(bn, ~uint64_t(0));
            oracle::mul(p.data(), a.data(), an, b.data(), bn);
            // Independent check by the modular route, then a single-bit error must be caught.
            CHECK(oracle::product_matches(a.data(), an, b.data(), bn, p.data(), an + bn, 2, state));
            q = p;
            q[r.below(an + bn)] ^= uint64_t(1) << r.below(64);
            CHECK(!oracle::product_matches(a.data(), an, b.data(), bn, q.data(), an + bn, 2, state));
        }
    // (2^64-1)^2 = 2^128 - 2^65 + 1.
    const uint64_t m = ~uint64_t(0);
    uint64_t sq[2];
    oracle::mul(sq, &m, 1, &m, 1);
    CHECK(sq[0] == 1 && sq[1] == ~uint64_t(1));
    const uint64_t p = oracle::random_prime61(state);
    CHECK(p >> 60 == 1);
    // The exact convolution against a direct sum, with signs and near-bound magnitudes.
    for (size_t na : {1, 2, 7, 64, 300})
        for (size_t nb : {1, 5, 64, 129}) {
            std::vector<int64_t> x(na), y(nb), z(na + nb - 1), w(na + nb - 1, 0);
            for (auto &v : x) v = int64_t(r() % (1u << 21)) - (1 << 20);
            for (auto &v : y) v = int64_t(r() % (1u << 21)) - (1 << 20);
            if (na == 300) for (auto &v : x) v = (1 << 20);
            oracle::convolve(x.data(), na, y.data(), nb, z.data());
            for (size_t i = 0; i < na; ++i)
                for (size_t j = 0; j < nb; ++j) w[i + j] += x[i] * y[j];
            CHECK(z == w);
        }
}

}  // namespace

int main() {
    allocation_watch();
    guards();
    stacks();
    oracle_self();
    return gate::finish("support_gate");
}
