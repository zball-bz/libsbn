# stage costs (README.md 2): TSC accumulators in log_general, printed at exit (one variant)
T0 = ('// ---- fixed point: two\'s complement, n limbs ----', '''struct stg { double c[8] = {}; uint64_t calls = 0; ~stg() {
    if (!calls) return;
    const char *nm[8] = {"setup+estimate", "reduction", "top chunks", "readings", "chunks", "final division", "atanh", "rest"};
    double s = 0; for (double v : c) s += v;
    std::fprintf(stderr, "stages over %llu calls:", (unsigned long long)calls);
    for (int i = 0; i < 8; ++i) std::fprintf(stderr, " %s %.1f%%", nm[i], 100 * c[i] / s);
    std::fprintf(stderr, "\\n"); } } STG;
inline uint64_t tsc() { return __builtin_ia32_rdtsc(); }
// ---- fixed point: two's complement, n limbs ----''')
A = ('''    const int method = c.g.method;
    const int64_t Wd = 1 - L2, D0 = top < 0 ? -top : 0;''', '''    const int method = c.g.method;
    const int64_t Wd = 1 - L2, D0 = top < 0 ? -top : 0;
    uint64_t tq = tsc(), tn;
    auto lap = [&](int i) { tn = tsc(); STG.c[i] += double(tn - tq); tq = tn; };
    ++STG.calls;''')
B = ('''    const bool reduce = method != M_BURST && D0 == 0;
    if (reduce) {''', '''    const bool reduce = method != M_BURST && D0 == 0;
    lap(0);
    if (reduce) {''')
C = ('''    // ---- the chunks (sections 11, 12) ----''', '''    lap(1);
    // ---- the chunks (sections 11, 12) ----''')
D = ('''    if (D == 0) D = 1;   // (no chunk at all: t below directly)''', '''    lap(2);
    if (D == 0) D = 1;   // (no chunk at all: t below directly)''')
E = ('''        const status st = read_chunk(c, U, V, D, L, kq_plan, ub, un, lneg);
        if (!st.ok()) return st;''', '''        const status st = read_chunk(c, U, V, D, L, kq_plan, ub, un, lneg);
        if (!st.ok()) return st;
        lap(3);''')
F = ('''            fix_add(A, na, Wd - D - L, ub, un, lneg);
        }
        D += L;''', '''            fix_add(A, na, Wd - D - L, ub, un, lneg);
        }
        lap(4);
        D += L;''')
G = ('''            const int64_t nt = fp::len(rt.ns);
            if (nt) {''', '''            const int64_t nt = fp::len(rt.ns);
            lap(5);
            if (nt) {''')
H = ('''                fix_add(acc, na, at, a2, n2, dneg);
            }''', '''                fix_add(acc, na, at, a2, n2, dneg);
                lap(6);
            }''')
I = ('''    out = cut_result(z, acc, na, L2, k);
    return ok_status();
}''', '''    out = cut_result(z, acc, na, L2, k);
    lap(7);
    return ok_status();
}''')
VARIANTS = [[T0, A, B, C, D, E, F, G, H, I, ('#include "plan/fexp_parts.hpp"', '#include "plan/fexp_parts.hpp"\n#include <cstdio>')]]
