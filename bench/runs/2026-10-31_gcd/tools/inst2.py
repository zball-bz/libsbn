# inst2.py FILE: on instrument.py's output, the dot tasks' tails phase and the NTT48 dots' time (scratch)
import sys
f = sys.argv[1]
src = open(f).read()
def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, (old[:70], n)
    src = src.replace(old, new)
rep('uint64_t g_steps[48];\n', '''uint64_t g_steps[48];
uint64_t gx[4][48], gxc[48], gmac[16], gmacc[16];
volatile uint64_t g_t2;
struct xtm { unsigned np; uint64_t t0; xtm(unsigned n) : np(n), t0(__rdtsc()) {}
  ~xtm() { gmac[np] += __rdtsc() - t0, gmacc[np]++; } };
''')
rep('''    spectrum_dot_rows_pointwise(*j.p, j.tables, j.a, j.b, j.nr, j.cols, rank, width);   // every rank its frequencies
    team_barrier(j.v, rank);
''', '''    spectrum_dot_rows_pointwise(*j.p, j.tables, j.a, j.b, j.nr, j.cols, rank, width);   // every rank its frequencies
    team_barrier(j.v, rank);
    if (rank == 0) g_t2 = __rdtsc();
''')
rep('''        team_run(j.v, dot_tasks_run, &j);
    }''', '''        const uint64_t t0 = __rdtsc();
        team_run(j.v, dot_tasks_run, &j);
        const uint64_t t1 = __rdtsc(), tl = t1 - g_t2;
        const unsigned w = j.v.t ? j.v.width : 1u, b = 63 - unsigned(__builtin_clzll(j.rn | 1));
        gx[0][b] += t1 - t0, gx[1][b] += tl, gx[2][b] += tl * (w - std::min(j.nt, w)) / w, gx[3][b] += j.nt, gxc[b]++;
    }''')
rep('''        if (!room || !mac_plan(M.n, M1.n + 1, p) || compose_mac_bytes(p) > room) return false;
''', '''        if (!room || !mac_plan(M.n, M1.n + 1, p) || compose_mac_bytes(p) > room) return false;
        xtm X_(p.np);
''')
rep('''        if (!room || !mac_plan(m + 1, p, q) || adjust_mac_bytes(q) > room) return false;
''', '''        if (!room || !mac_plan(m + 1, p, q) || adjust_mac_bytes(q) > room) return false;
        xtm X_(q.np);
''')
rep('''        if (!apply_mac_plan(nn + 1, n, m, q) || apply_mac_bytes(q) > lv[k].apply) return apply_mac_pieces(M, a, b, n, k, nn);
''', '''        if (!apply_mac_plan(nn + 1, n, m, q) || apply_mac_bytes(q) > lv[k].apply) return apply_mac_pieces(M, a, b, n, k, nn);
        xtm X_(q.np);
''')
open(f, 'w').write(src)
print('inst2 ok')
