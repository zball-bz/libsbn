// R1b quote probe (README.md here): every fp plan family's query at k 1 .. 1200 (every k), then k += k / 64 to 20000,
// team widths 1, 2, 4, 8, 16: one line per query, "family fn k w : code frame_bytes plan-hash | code needed" (the second
// pair: the same query at a limit of one byte, insufficient with needed = the quote's floor). Linked against the old and
// the new archive; cmp.py lists the queries whose line differs and hashes each family.
#include "plan/fexp.hpp"
#include "plan/fhyp.hpp"
#include "plan/flog.hpp"
#include "plan/fp.hpp"
#include "plan/fpow.hpp"
#include "plan/ftrig.hpp"
#include <cstdio>

namespace pl = sbn4::plan;
using sbn4::fp::fx;
using sbn4::fp::limb;

namespace {
// the plan's bytes (contract 05: no padding, every field initialized): FNV-1a
template <class P> uint64_t bytes_hash(const P &p) {
    const unsigned char *b = reinterpret_cast<const unsigned char *>(&p);
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < sizeof p; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}
template <class P, class Q> void line(const char *fam, int fn, int64_t k, unsigned w, Q &&q) {
    P p{}, p1{};
    const sbn4::status s = q(pl::mul_limits{0, w}, p), s1 = q(pl::mul_limits{1, w}, p1);
    std::printf("%s %d k %lld w %u : %d %llu %016llx | %d %llu\n", fam, fn, (long long)k, w, int(s.c),
                (unsigned long long)(s.ok() ? p.frame_bytes : 0), (unsigned long long)(s.ok() ? bytes_hash(p) : 0), int(s1.c),
                (unsigned long long)s1.needed);
}
}  // namespace

int main() {
    static const limb y25[2] = {limb(1) << 63, 2};
    const fx y{y25, 1, 2};
    for (int64_t k = 1; k <= 20000; k += k < 1200 ? 1 : k / 64)
        for (unsigned w : {1u, 2u, 4u, 8u, 16u}) {
            for (int m1 = 0; m1 < 2; ++m1) {
                line<pl::fp_exp_plan>("exp", m1, k, w, [&](pl::mul_limits l, pl::fp_exp_plan &p) { return pl::fp_exp_query(k, m1, l, p); });
                line<pl::fp_log_plan>("log", m1, k, w, [&](pl::mul_limits l, pl::fp_log_plan &p) { return pl::fp_log_query(k, m1, l, p); });
            }
            for (int f = 0; f < 7; ++f)
                line<pl::fp_trig_plan>("trig", f, k, w, [&](pl::mul_limits l, pl::fp_trig_plan &p) {
                    return pl::fp_trig_query(k, pl::fp_trig_fn(f), l, p);
                });
            for (int f = 0; f < 6; ++f)
                line<pl::fp_hyp_plan>("hyp", f, k, w, [&](pl::mul_limits l, pl::fp_hyp_plan &p) {
                    return pl::fp_hyp_query(k, pl::fp_hyp_fn(f), l, p);
                });
            line<pl::fp_plan>("inv", 0, k, w, [&](pl::mul_limits l, pl::fp_plan &p) { return pl::fp_inv_query(k, k, l, p); });
            line<pl::fp_plan>("div", 0, k, w, [&](pl::mul_limits l, pl::fp_plan &p) { return pl::fp_div_query(k, k, l, p); });
            line<pl::fp_plan>("sqrt", 0, k, w, [&](pl::mul_limits l, pl::fp_plan &p) { return pl::fp_sqrt_query(k, k, l, p); });
            line<pl::fp_plan>("rsqrt", 0, k, w, [&](pl::mul_limits l, pl::fp_plan &p) { return pl::fp_rsqrt_query(k, k, l, p); });
            line<pl::fp_plan>("cbrt", 0, k, w, [&](pl::mul_limits l, pl::fp_plan &p) { return pl::fp_cbrt_query(k, k, l, p); });
            line<pl::fp_plan>("mul", 0, k, w, [&](pl::mul_limits l, pl::fp_plan &p) {
                return pl::fp_mul_query(sbn4::fp::mulshape{k, k, k, false}, false, l, p);
            });
            line<pl::fp_root_plan>("root", 5, k, w, [&](pl::mul_limits l, pl::fp_root_plan &p) { return pl::fp_root_query(k, 5, l, p); });
            line<pl::fp_pow_plan>("pow", 0, k, w, [&](pl::mul_limits l, pl::fp_pow_plan &p) { return pl::fp_pow_query(k, y, l, p); });
        }
}
