// SPDX-License-Identifier: LGPL-3.0-or-later
// Division by a one- or two-limb divisor (core/div_short.hpp): for every divisor pattern (1, 2, 3, B - 1, 2^63 and its
// neighbours, random; two limbs with the top limb 1, 2^63, B - 1 and the low limb 0, B - 1, random), remainder in
// (0, D - 1, random), dividend lengths 0 .. 40 and zero tails across the chains' threshold and remainders of the
// chains' split: q D + r_out = r_in B^(nn + s) + N B^s exactly with r_out < D; two chunks (the dividend's limbs, then
// the tail) equal one call; outputs stay inside guarded buffers.
#include "core/div_short.hpp"
#include "core/word.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include <cstring>
#include <vector>

namespace {

using sbn4::core::limb;
using vec = std::vector<limb>;

gate::rng R(0xd1f5407);
unsigned cases = 0, chained = 0;

bool below(const limb *r, const limb *d, size_t dn) {
    return dn == 1 ? r[0] < d[0] : r[1] < d[1] || (r[1] == d[1] && r[0] < d[0]);
}

void one(const limb *d, size_t dn, const limb *rin, const vec &n, size_t s) {
    const size_t nn = n.size(), nq = nn + s;
    gate::guarded<limb> q(nq ? nq : 1);
    limb r[2] = {rin[0], dn == 2 ? rin[1] : 0};
    gate::watched([&] { sbn4::core::div_short(q.data(), r, n.data(), nn, s, d, dn); }, "core::div_short");
    CHECK_MSG(q.intact() && below(r, d, dn), "dn %zu nn %zu s %zu: the remainder or the guard", dn, nn, s);
    // q D + r_out against r_in B^nq + N B^s
    vec y(nq + dn + 1, 0), x(nq + dn + 1, 0);
    if (nq) {
        y[nq] = sbn4::core::mul_1(y.data(), q.data(), nq, d[0]);
        if (dn == 2) y[nq + 1] = sbn4_addmul_1(y.data() + 1, q.data(), long(nq), d[1]);
    }
    limb c = 0;
    for (size_t i = 0; i < dn; ++i) {
        const limb t = y[i] + r[i] + c;
        c = (t < y[i]) || (c && t == y[i]);
        y[i] = t;
    }
    sbn4::core::add_1(y.data() + dn, y.size() - dn, c);
    for (size_t i = 0; i < nn; ++i) x[s + i] = n[i];
    for (size_t i = 0; i < dn; ++i) x[nq + i] = rin[i];
    CHECK_MSG(x == y, "dn %zu (d %016llx %016llx) nn %zu s %zu: q D + r", dn, (unsigned long long)d[dn - 1],
              (unsigned long long)d[0], nn, s);
    // two chunks through the remainder: the dividend's limbs, then the tail
    if (nn && s) {
        vec q2(nq);
        limb r2[2] = {rin[0], dn == 2 ? rin[1] : 0};
        sbn4::core::div_short(q2.data() + s, r2, n.data(), nn, 0, d, dn);
        sbn4::core::div_short(q2.data(), r2, nullptr, 0, s, d, dn);
        CHECK_MSG(!std::memcmp(q2.data(), q.data(), nq * sizeof(limb)) && r2[0] == r[0] && r2[1] == r[1],
                  "dn %zu nn %zu s %zu: two chunks", dn, nn, s);
    }
    ++cases;
    if (s >= (dn == 1 ? sbn4::core::div_short_chains_min1 : sbn4::core::div_short_chains_min2)) ++chained;
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    const limb top = limb(1) << 63, ones = ~limb(0);
    std::vector<vec> ds = {{1}, {2}, {3}, {ones}, {top}, {top - 1}, {top + 1}, {0x9e3779b97f4a7c15ull}, {R() | 1},
                           {R() >> 40}, {0, 1}, {ones, 1}, {0, top}, {ones, top}, {0, ones}, {ones, ones}, {R(), 1},
                           {R(), R() | top}, {R(), R() >> 33}, {R(), 3}};
    const size_t nns[] = {0, 1, 2, 3, 7, 40};
    const size_t ss[] = {0, 1, 2, 31, 32, 33, 55, 56, 57, 63, 64, 65, 67, 100, 257, 1000, 4099};
    unsigned pattern = 0;
    for (const vec &d : ds) {
        const size_t dn = d.size();
        for (size_t nn : nns)
            for (size_t s : ss) {
                limb rin[2] = {0, 0};
                switch (pattern++ % 3) {
                case 0: break;
                case 1:   // D - 1
                    rin[0] = d[0] - 1;
                    if (dn == 2) rin[1] = d[1] - (d[0] == 0);
                    break;
                default:
                    if (dn == 1) rin[0] = R() % d[0];
                    else rin[1] = R() % d[1], rin[0] = R();
                }
                vec n(nn);
                for (auto &v : n) v = pattern % 5 == 4 ? ones : R();
                one(d.data(), dn, rin, n, s);
            }
    }
    CHECK(cases > 1000 && chained > 500);
    std::printf("div_short_gate: %u divisions (%u with the chained tail), %.2f s\n", cases, chained, gate::seconds() - t0);
    return gate::finish("div_short_gate");
}
