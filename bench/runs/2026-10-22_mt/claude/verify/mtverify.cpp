// SPDX-License-Identifier: LGPL-3.0-or-later
// Team products at the full width of a CPU list (the gate's teams stop at the gate's 4 CPUs): every ct-16b shape the
// team splits (radix 1 N 4096-131072, radix 3/5/7 classic), linear products (mul, sqr, an unequal pair) and the minus
// ring, at widths 2, 4, 8, repeated, each compared byte for byte with the serial mul_pq16 / mul_pq16_cyclic.
// Link with build/native/libsbn4.a.     mtverify CPUS [repeats]
#include "core/pq16.hpp"
#include "team/team.hpp"
#include <cstdio>
#include <cstdlib>
#include <sched.h>
#include <string>
#include <vector>

using sbn4::core::limb;
using sbn4::core::pq16_shape;

static std::vector<int> cpulist(const char *s) {
    std::vector<int> out;
    std::string str(s);
    size_t i = 0;
    while (i < str.size()) {
        size_t j = str.find(',', i);
        std::string part = str.substr(i, j == std::string::npos ? std::string::npos : j - i);
        size_t d = part.find('-');
        int lo = atoi(part.c_str()), hi = d == std::string::npos ? lo : atoi(part.c_str() + d + 1);
        for (int c = lo; c <= hi; ++c) out.push_back(c);
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return out;
}

static uint64_t state = 0x7e5711;
static limb rnd() {
    state ^= state << 13, state ^= state >> 7, state ^= state << 17;
    return state;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const std::vector<int> cpus = cpulist(argv[1]);
    const int repeats = argc > 2 ? atoi(argv[2]) : 3;
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    sched_setaffinity(0, sizeof self, &self);
    sbn4::team_options o;
    o.cpus = cpus.data();
    o.width = unsigned(cpus.size());
    std::vector<uint8_t> store(sbn4::team_storage_bytes(o));
    sbn4::team *tm = nullptr;
    if (!sbn4::team_prepare(&tm, o, store.data(), store.size()).ok()) return 2;
    unsigned products = 0, rings = 0, bad = 0;
    const unsigned shapes[][2] = {{1, 4096},  {1, 8192},  {1, 16384}, {1, 32768},  {1, 65536},  {1, 131072},
                                  {3, 49152}, {3, 98304}, {3, 196608}, {5, 81920}, {5, 163840}, {7, 114688},
                                  {7, 229376}};
    for (auto &e : shapes) {
        const pq16_shape s{e[1], e[1] / e[0], e[0], false, sbn4::core::pq16::Recipe::CooleyTukeyPQ, 16, true};
        size_t m = 0;
        for (size_t lo = 0, hi = s.nfull; lo < hi || (m = lo, false);) {
            const size_t mid = (lo + hi + 1) / 2;
            if (sbn4::core::pq16_supported(s, mid, mid)) lo = mid;
            else hi = mid - 1;
        }
        if (!m) continue;
        const size_t tb = sbn4::core::pq16_table_bytes(s) + (1 << 16);
        void *tbase = std::aligned_alloc(4096, (tb + 4095) / 4096 * 4096);
        sbn4::frame tf(tbase, tb);
        const auto *t = sbn4::core::pq16_prepare(tf, s);
        const size_t ring = sbn4::core::pq16_ring_limbs(s);
        const struct {
            size_t an, bn;
            bool square, cyclic;
        } cases[] = {{m, m, false, false}, {m, m, true, false}, {m, m / 3 + 1, false, false},
                     {ring, ring, false, true}, {ring / 2 + 3, ring - 5, false, true}};
        for (auto c : cases) {
            if (c.cyclic && !sbn4::core::pq16_cyclic_code_supported(s, c.an, c.bn)) continue;
            std::vector<limb> a(c.an), b(c.bn);
            for (int rep = 0; rep < repeats; ++rep) {
                for (auto &x : a) x = rep % 2 ? ~limb(0) : rnd();
                for (auto &x : b) x = rep % 2 ? ~limb(0) : rnd();
                const limb *bp = c.square ? a.data() : b.data();
                const size_t bn = c.square ? c.an : c.bn, out = c.cyclic ? ring : c.an + bn;
                std::vector<limb> ref(out), got(out);
                std::vector<uint8_t> scratch(c.cyclic ? sbn4::core::pq16_cyclic_team_scratch_bytes(s, 8)
                                                      : sbn4::core::pq16_team_scratch_bytes(s, c.an, bn, 8));
                if (c.cyclic) sbn4::core::mul_pq16_cyclic(ref.data(), a.data(), c.an, bp, bn, *t, scratch.data(), scratch.size());
                else sbn4::core::mul_pq16(ref.data(), a.data(), c.an, bp, bn, *t, scratch.data(), scratch.size());
                for (unsigned w = 2; w <= o.width; w *= 2) {
                    got.assign(out, 0x5a5a5a5a5a5a5a5aull);
                    const bool ran = c.cyclic ? sbn4::core::mul_pq16_cyclic_team(got.data(), a.data(), c.an, bp, bn, *t,
                                                                                 scratch.data(), scratch.size(), tm, w)
                                              : sbn4::core::mul_pq16_team(got.data(), a.data(), c.an, bp, bn, *t,
                                                                          scratch.data(), scratch.size(), tm, w);
                    if (!ran) continue;
                    (c.cyclic ? rings : products)++;
                    if (got != ref) {
                        ++bad;
                        std::printf("MISMATCH M%u N%u w%u %zu x %zu%s%s rep %d\n", e[0], e[1], w, c.an, bn,
                                    c.square ? " sqr" : "", c.cyclic ? " ring" : "", rep);
                    }
                }
            }
        }
        std::free(tbase);
    }
    sbn4::team_destroy(tm);
    std::printf("mtverify: %u team products, %u team rings at widths 2..%u, %u mismatches\n", products, rings, o.width,
                bad);
    return bad ? 1 : 0;
}
