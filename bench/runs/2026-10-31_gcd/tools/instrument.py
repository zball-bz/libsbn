# Build/use: see README batch 7. # instrument.py SRC OUT: phase timers in a copy of src/plan/gcd.cpp (scratch)
import sys
src = open(sys.argv[1]).read()
def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, (old[:70], n)
    src = src.replace(old, new)
rep('#include <cstring>\n',
'''#include <cstring>
#include <cstdio>
#include <x86intrin.h>
namespace sbn4::plan {
struct gprof_t { uint64_t t[16][48]; uint64_t c[16][48]; };
gprof_t gprof{};
uint64_t g_steps[48];
enum { PH_LEAF_E, PH_LEAF_A, PH_STEP_E, PH_STEP_A, PH_ADJ1, PH_ADJ2, PH_APPLY, PH_COMP_E, PH_COMP_A, PH_COPY, PH_OUTER, PH_FIRST, PH_TRAIL_E, PH_N };
struct gtm { unsigned ph, bin; uint64_t t0; bool on;
  gtm(unsigned p, size_t n, bool on_ = true) : ph(p), bin(63 - unsigned(__builtin_clzll(n | 1))), t0(__rdtsc()), on(on_) {}
  ~gtm() { if (on) gprof.t[ph][bin] += __rdtsc() - t0, gprof.c[ph][bin]++; } };
}
''')
rep('''        bool success = false;
        size_t nn;
        if (n > leaf && k + 1 < depths) {
            const size_t n2 = (3 * n) / 4 + 1, p = n / 2;''',
'''        bool success = false;
        size_t nn;
        const size_t n_node = n;
        const bool leafy = !(n > leaf && k + 1 < depths);
        if (n > leaf && k + 1 < depths) {
            const size_t n2 = (3 * n) / 4 + 1, p = n / 2;''')
rep('''            while (n > n2 && 2 * n - 2 * s - 1 > lv[k + 1].n) {
                nn = step(n, a, b, s, M, k, obs);
                if (!nn) return success ? n : 0;
                n = nn;
                success = true;
            }''',
'''            {gtm T_(PH_STEP_E, n_node);
            while (n > n2 && 2 * n - 2 * s - 1 > lv[k + 1].n) {
                nn = step(n, a, b, s, M, k, obs);
                if (!nn) return success ? n : 0;
                n = nn;
                success = true;
            }}''')
rep('''                if (nn) {
                    n = adjust(M1, p2 + nn, a, b, p2, lv[k].adj2);
                    if (!mul_dot(M, M1, lv[k].mul.dot) && !mul_mac(M, M1, lv[k].mul.dot)) mul(M, M1, lv[k].mul);
                    success = true;
                }''',
'''                if (nn) {
                    {gtm T_(PH_ADJ2, n_node);
                    n = adjust(M1, p2 + nn, a, b, p2, lv[k].adj2);}
                    {gtm T_(PH_COMP_E, n_node);
                    if (!mul_dot(M, M1, lv[k].mul.dot) && !mul_mac(M, M1, lv[k].mul.dot)) mul(M, M1, lv[k].mul);}
                    success = true;
                }''')
rep('''        for (;;) {
            nn = step(n, a, b, s, M, k, obs);
            if (!nn) return success ? n : 0;
            n = nn;
            success = true;
        }
    }''',
'''        gtm T_(leafy ? PH_LEAF_E : PH_TRAIL_E, n_node);
        for (;;) {
            if (!leafy) ++g_steps[63 - __builtin_clzll(n_node)];
            nn = step(n, a, b, s, M, k, obs);
            if (!nn) return success ? n : 0;
            n = nn;
            success = true;
        }
    }''')
rep('''        if (n <= leaf) {   // a leaf (its matrix on the team's second rank where there is one)
            with_leaf_rank(M, [&] {''',
'''        if (n <= leaf) {   // a leaf (its matrix on the team's second rank where there is one)
            gtm T_(PH_LEAF_E, n_node);
            with_leaf_rank(M, [&] {''')
rep('''            const size_t nn = hgcd(a + p, b + p, n - p, M, k + 1, obs);
            return nn ? adjust(M, p + nn, a, b, p, L.adj1) : 0;''',
'''            const size_t nn = hgcd(a + p, b + p, n - p, M, k + 1, obs);
            gtm T_(PH_ADJ1, n);
            return nn ? adjust(M, p + nn, a, b, p, L.adj1) : 0;''')
rep('''            A[c] = B[c] = 0;
            if (!appr(A, B, c, M, k + 1, obs)) return 0;
        }
        return apply(M, a, b, n, k);''',
'''            A[c] = B[c] = 0;
            if (!appr(A, B, c, M, k + 1, obs)) return 0;
        }
        gtm T_(PH_APPLY, n);
        return apply(M, a, b, n, k);''')
rep('''        size_t s = n / 2 + 1;
        bool success = false;
        if (n <= leaf || k + 1 >= depths) {''',
'''        size_t s = n / 2 + 1;
        bool success = false;
        const size_t n_node = n;
        if (n <= leaf || k + 1 >= depths) {
            gtm T_(PH_LEAF_A, n_node, !ring);''')
rep('''        while (n > n2 && 2 * n - 2 * s - 1 > lv[k + 1].n) {   // as hgcd's: the second half absorbs the rest
            nn = step(n, a, b, s, M, k, obs);
            if (!nn) return success;
            n = nn;
            success = true;
        }''',
'''        {gtm T_(PH_STEP_A, n_node);
        while (n > n2 && 2 * n - 2 * s - 1 > lv[k + 1].n) {   // as hgcd's: the second half absorbs the rest
            nn = step(n, a, b, s, M, k, obs);
            if (!nn) return success;
            n = nn;
            success = true;
        }}''')
rep('''            if (appr(a + p, b + p, n - p, M1, k + 1, obs)) {
                if (!mul_dot(M, M1, lv[k].mul.dot) && !mul_mac(M, M1, lv[k].mul.dot)) mul(M, M1, lv[k].mul);
                return true;
            }
        }
        for (;;) {''',
'''            if (appr(a + p, b + p, n - p, M1, k + 1, obs)) {
                gtm T_(PH_COMP_A, n_node);
                if (!mul_dot(M, M1, lv[k].mul.dot) && !mul_mac(M, M1, lv[k].mul.dot)) mul(M, M1, lv[k].mul);
                return true;
            }
        }
        gtm T_(PH_STEP_A, n_node);
        for (;;) {''')
rep('''        if (!nn) {
            gcd_found f;
            const size_t m = eng.subdiv(A, B, n, 0, f);''',
'''        if (!nn) {
            gtm T_(PH_OUTER, n);
            gcd_found f;
            const size_t m = eng.subdiv(A, B, n, 0, f);''')
rep('static status quote_gcd(', '''void gprof_levels(size_t N, const tuning &tu) {
    gcd_plan p{};
    (void)gcd_query(N, N, mul_limits{0, 1}, p, tu);
    frame none;
    const exec ex{none};
    const engine g(ex, rule_of(p, tu), p.leaf, N, true, p.dot_min, p.reduce_min);
    for (unsigned k = 0; k < g.depths; ++k)
        std::printf("lv %2u n=%8zu apply=%10llu mul.dot=%10llu adj1.dot=%10llu adj2.dot=%10llu node=%llu\\n", k, g.lv[k].n,
                    (unsigned long long)g.lv[k].apply, (unsigned long long)g.lv[k].mul.dot,
                    (unsigned long long)g.lv[k].adj1.dot, (unsigned long long)g.lv[k].adj2.dot,
                    (unsigned long long)g.lv[k].node);
    std::printf("frame %llu\\n", (unsigned long long)p.frame_bytes);
}
static status quote_gcd(''')
open(sys.argv[2], 'w').write(src)
print('instrumented')
