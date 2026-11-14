// R3 survey (README.md here; plans.txt its output, the old library): what each Integer operation's query gives with no memory limit against the smallest quote (memory 1 byte:
// insufficient, needed = the smallest step; then the query at exactly that).
#include "api/div.hpp"
#include "api/gcd.hpp"
#include "api/mul.hpp"
#include "api/radix.hpp"
#include "api/sqrt.hpp"
#include <cstdio>

using namespace sbn4;
namespace pl = sbn4::plan;

int main() {
    const size_t sizes[] = {16, 64, 256, 1024, 4096, 16384, 65536, 100000, 140000, 200000, 262144, 400000, 1000000};
    for (size_t n : sizes) {
        for (int sq = 0; sq < 2; ++sq) {
            pl::mul_plan a{}, b{};
            const status s0 = pl::mul_query(n, n, sq, {0, 1}, a);
            const status s1 = pl::mul_query(n, n, sq, {1, 1}, b);
            pl::mul_plan c{};
            const status s2 = pl::mul_query(n, n, sq, {s1.needed, 1}, c);
            const auto da = pl::mul_describe(a), dc = pl::mul_describe(c);
            std::printf("%s n %zu: free %s np %u bits %u frame %llu | least(%llu) %s np %u bits %u frame %llu  %s\n",
                        sq ? "sqr" : "mul", n, pl::mul_algorithm_name(da.algorithm), da.np, da.bits,
                        (unsigned long long)a.frame_bytes, (unsigned long long)s1.needed, pl::mul_algorithm_name(dc.algorithm),
                        dc.np, dc.bits, (unsigned long long)c.frame_bytes,
                        s0.ok() && s2.ok() && a.frame_bytes == c.frame_bytes && da.algorithm == dc.algorithm ? "same" : "DIFF");
        }
        for (int w = 0; w < 3; ++w) {
            const pl::residue_want want = w == 0 ? pl::residue_want::remainder : w == 1 ? pl::residue_want::quotient : pl::residue_want::remainder;
            const size_t na = w == 2 ? n + 4 : 2 * n - 1;   // (w 2: a short quotient)
            pl::div_plan a{}, c{};
            const status s0 = pl::div_query(na, n, want, {0, 1}, a);
            pl::div_plan b{};
            const status s1 = pl::div_query(na, n, want, {1, 1}, b);
            const status s2 = pl::div_query(na, n, want, {s1.needed ? s1.needed : 1, 1}, c);
            const auto da = pl::div_describe(a), dc = pl::div_describe(c);
            std::printf("div%d %zu/%zu: free %s s %llu t %llu res %u frame %llu | least %s s %llu t %llu res %u frame %llu  %s\n", w,
                        na, n, pl::div_method_name(da.method), (unsigned long long)da.s, (unsigned long long)da.t,
                        unsigned(da.residue), (unsigned long long)a.frame_bytes, pl::div_method_name(dc.method),
                        (unsigned long long)dc.s, (unsigned long long)dc.t, unsigned(dc.residue),
                        (unsigned long long)c.frame_bytes,
                        s0.ok() && s2.ok() && a.frame_bytes == c.frame_bytes && da.method == dc.method && da.s == dc.s ? "same" : "DIFF");
        }
        {
            pl::sqrt_plan a{}, b{}, c{};
            const size_t na = 2 * n;
            const status s0 = pl::sqrt_query(na, pl::root_want::root, {0, 1}, a);
            const status s1 = pl::sqrt_query(na, pl::root_want::root, {1, 1}, b);
            const status s2 = pl::sqrt_query(na, pl::root_want::root, {s1.needed ? s1.needed : 1, 1}, c);
            std::printf("sqrt %zu: free frame %llu | least frame %llu  %s\n", na, (unsigned long long)a.frame_bytes,
                        (unsigned long long)c.frame_bytes, s0.ok() && s2.ok() && a.frame_bytes == c.frame_bytes ? "same" : "DIFF");
        }
        {
            pl::gcd_plan a{}, b{}, c{};
            const status s0 = pl::gcd_query(n, n, {0, 1}, a);
            const status s1 = pl::gcd_query(n, n, {1, 1}, b);
            const status s2 = pl::gcd_query(n, n, {s1.needed ? s1.needed : 1, 1}, c);
            std::printf("gcd %zu: free frame %llu | least frame %llu  %s\n", n, (unsigned long long)a.frame_bytes,
                        (unsigned long long)c.frame_bytes, s0.ok() && s2.ok() && a.frame_bytes == c.frame_bytes ? "same" : "DIFF");
        }
        {
            uint8_t alpha[64];
            radix_alphabet(10, alpha);
            format_shape sh;
            sh.base = 10, sh.limbs = n;
            pl::format_plan a{}, b{}, c{};
            const status s0 = pl::format_query(sh, alpha, {0, 1}, a);
            const status s1 = pl::format_query(sh, alpha, {1, 1}, b);
            const status s2 = pl::format_query(sh, alpha, {s1.needed ? s1.needed : 1, 1}, c);
            std::printf("format %zu: free frame %llu | least frame %llu  %s\n", n, (unsigned long long)a.frame_bytes,
                        (unsigned long long)c.frame_bytes, s0.ok() && s2.ok() && a.frame_bytes == c.frame_bytes ? "same" : "DIFF");
            parse_shape ps;
            ps.base = 10, ps.integer_digits = 19 * n;
            pl::parse_plan pa{}, pb{}, pc{};
            const status t0 = pl::parse_query(ps, nullptr, {0, 1}, pa);
            const status t1 = pl::parse_query(ps, nullptr, {1, 1}, pb);
            const status t2 = pl::parse_query(ps, nullptr, {t1.needed ? t1.needed : 1, 1}, pc);
            std::printf("parse %zu digits: free frame %llu | least frame %llu  %s\n", 19 * n, (unsigned long long)pa.frame_bytes,
                        (unsigned long long)pc.frame_bytes, t0.ok() && t2.ok() && pa.frame_bytes == pc.frame_bytes ? "same" : "DIFF");
        }
    }
}
