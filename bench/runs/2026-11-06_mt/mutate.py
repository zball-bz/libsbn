#!/usr/bin/env python3
# (README.md 4) mutations of the transcendental functions' team paths (src/plan/fexp_parts.hpp, fexp.cpp, flog.cpp,
# ftrig.cpp, 2026-11-06): each (file, old, new) patched in (the original kept as <file>.mutate_orig, restored at the next
# start if a run is killed), the library and fp_team_gate built (VARIANT: native, or checked for the bounds the checked
# build verifies), the gate run under 120 s / 24 GB, the file restored. Run under both benchmark locks (taskset -c 2-5);
# never edit the sources while it runs.
import os, subprocess, sys
root = '/home/dev/bigint/libsbn_v4'
P = 'src/plan/fexp_parts.hpp'
L = 'src/plan/flog.cpp'
T = 'src/plan/ftrig.cpp'
E = 'src/plan/fexp.cpp'
M = [
    ("bs_team: the left's shift one term short", P, "    shift_up(TL, B.sb * int64_t(b - m));", "    shift_up(TL, B.sb * int64_t(b - m - 1));"),
    ("bs_team: the power one level low", P, "    if (!B.unit) vmul(c, TR, B.pw[i], TR);", "    if (!B.unit) vmul(c, TR, B.pw[i ? i - 1 : 0], TR);"),
    ("bs_team: Q = Q_L", P, "    vmul(c, Q, QL, QR);\n    SBN4_CHECKED_INVARIANT(Q.n <= qroom, \"fp exp: Q within its room\");\n}\n// one chunk",
     "    vmul(c, Q, QL, QL);\n    SBN4_CHECKED_INVARIANT(Q.n <= qroom, \"fp exp: Q within its room\");\n}\n// one chunk"),
    ("bs_team: the split one term past 2^i", P, "    const uint64_t m = a + (uint64_t(1) << i), nl = m - a;\n    const int64_t q = qb(nl, B.N), tl = std::min(c.g.cap + 2, q + limbs_of_bits(B.sb * int64_t(nl)) + 3 + B.tx);\n    const int64_t ql = std::min(c.g.cap + 2, q + 1);\n    frame_scope",
     "    const uint64_t m = a + (uint64_t(1) << i) + 1, nl = m - a;\n    const int64_t q = qb(nl, B.N), tl = std::min(c.g.cap + 2, q + limbs_of_bits(B.sb * int64_t(nl)) + 3 + B.tx);\n    const int64_t ql = std::min(c.g.cap + 2, q + 1);\n    frame_scope"),
    ("chunk_team: Q not shifted", P, "    shift_up(Q, s.sb * int64_t(s.N));\n    cut_to(Q, c.cut);\n    vadd(c, up, Q, T);", "    cut_to(Q, c.cut);\n    vadd(c, up, Q, T);"),
    ("chunk_team: the sides not swapped", P, "return chunk_team(c, cs[0], cs[0].swap ? D : U, cs[0].swap ? U : D);", "return chunk_team(c, cs[0], U, D);"),
    ("quote: a bs node's outputs 3", P, "        bnodeb[w] = std::max(slot_at(w), 4 * chunk_out(g) + std::max(pr, slot_at(w))) + 1;", "        bnodeb[w] = std::max(slot_at(w), 3 * chunk_out(g) + std::max(pr, slot_at(w))) + 1;"),
    ("quote: a bs child without its arena", P, "        if (!bchildb[w]) bchildb[w] = prod() + lxlt() + arena() + bnode(w) + 1;", "        if (!bchildb[w]) bchildb[w] = prod() + lxlt() + bnode(w) + 1;"),
    ("quote: parts split in halves only", P, "        for (unsigned a = 1; a < w; ++a) pr = std::max(pr, part(a) + part(w - a));\n        partb[w]",
     "        for (unsigned a = w / 2; a <= w / 2; ++a) pr = std::max(pr, part(a) + part(w - a));\n        partb[w]"),
    ("bs_team: a child's arena shared with the parent's", P, "    B.c = &c, B.top = ar, B.end = ar + pc.g.arena;", "    B.c = &c, B.end = ar + pc.g.arena;"),
    ("cbs_team: Ti = T_Li + T_Ri's real part", T, "    sadd(c, Ti, TLi, TRi);", "    sadd(c, Ti, TLi, TRr);"),
    ("cbs_team: the power one level low", T, "    for (sval *x : {&TRr, &TRi}) vmul(c, x->v, B.pw[i], x->v);", "    for (sval *x : {&TRr, &TRi}) vmul(c, x->v, B.pw[i ? i - 1 : 0], x->v);"),
    ("cchunk_team: S's sign without back", T, "o.Ui.neg = S.v.n && (S.neg != s.back);", "o.Ui.neg = S.v.n && S.neg;"),
    ("quote: a complex node's outputs 5", T, "        nodeb[w] = std::max(slot_at(w), 6 * out() + std::max(pr, slot_at(w))) + 1;", "        nodeb[w] = std::max(slot_at(w), 5 * out() + std::max(pr, slot_at(w))) + 1;"),
    ("quote: a complex child without its arena", T, "        if (!childb[w]) childb[w] = prod() + 4 * lw() + arena() + node(w) + 1;", "        if (!childb[w]) childb[w] = prod() + 4 * lw() + node(w) + 1;"),
    ("atan_team: the copies uncapped", T, "P = std::min<int64_t>(Wd, 2 * std::max(Dend, D0) + 8)", "P = std::min<int64_t>(4 * Wd, 2 * std::max(Dend, D0) + 8)"),
    ("log team: a factor on the wrong side", L, "cs[n] = cspec{u.n == 1 ? u.p[0] : 0, u.n == 1 ? val{} : u, sb, N, tx, chunk_cost(N, sb, c.g.cap), neg};",
     "cs[n] = cspec{u.n == 1 ? u.p[0] : 0, u.n == 1 ? val{} : u, sb, N, tx, chunk_cost(N, sb, c.g.cap), !neg};"),
    ("log team: the copies rotated the wrong way", L, "chunk(c, u, sb, Nl, neg ? UL : VL, neg ? VL : UL, tx);", "chunk(c, u, sb, Nl, neg ? VL : UL, neg ? UL : VL, tx);"),
    ("log team: the copies uncapped", L, "const int64_t P = std::min<int64_t>(Wd, 2 * std::min(Dmax, Dend) + 8), saved = c.cut;", "const int64_t P = std::min<int64_t>(4 * Wd, 2 * std::min(Dmax, Dend) + 8), saved = c.cut;"),
    ("log team: a reading's angle not added", L, "                fix_add(A, na, Wd - D - L, us + uo, un, lneg);\n                uo += un;", "                uo += un;"),
    ("log team: U and V exchanged in the run", L, "        run_chunks(c, cs, n, V, U);", "        run_chunks(c, cs, n, U, V);"),
    ("exp team: the top pieces' terms one bit shallow", E, "cs[n] = cspec{ui, {}, d + w, terms_bits(d, Wd), 0, chunk_cost(terms_bits(d, Wd), d + w, c.g.cap), false}, ++n;",
     "cs[n] = cspec{ui, {}, d + w, terms_bits(d + 8, Wd), 0, chunk_cost(terms_bits(d, Wd), d + w, c.g.cap), false}, ++n;"),
]
files = {f for _, f, _, _ in M}
for f in files:
    bk = f'{root}/{f}.mutate_orig'
    if os.path.exists(bk):
        os.replace(bk, f'{root}/{f}'); print('restored', f, 'from a killed run', flush=True)
variant = os.environ.get('VARIANT', 'native')
sel = sys.argv[1:]
res = []
for i, (name, f, old, new) in enumerate(M):
    if sel and str(i) not in sel: continue
    p = f'{root}/{f}'
    src = open(p).read()
    if src.count(old) != 1:
        res.append((name, 'pattern not found')); print(res[-1], flush=True); continue
    open(p + '.mutate_orig', 'w').write(src)
    open(p, 'w').write(src.replace(old, new))
    try:
        b = subprocess.run(['python3', '-B', 'tools/build.py', 'check', '--only', 'fp_team_gate', '--variant', variant, '--locks-held',
                            '--build-only'], cwd=root, capture_output=True, text=True)
        if b.returncode:
            res.append((name, 'COMPILE ERROR')); print(res[-1], flush=True); continue
        r = subprocess.run(['sh', '-c', f'ulimit -v 25165824; exec timeout -s KILL 120 build/{variant}/gates/fp_team_gate'],
                           cwd=root, capture_output=True, text=True)
        fails = [l for l in r.stdout.split('\n') if l.startswith('FAIL')]
        tail = (fails[0][:170] if fails else (r.stdout + r.stderr)[-170:].replace('\n', ' | '))
        res.append((name, ('caught' if r.returncode else 'SURVIVED') + f' (exit {r.returncode}): ' + tail))
    finally:
        open(p, 'w').write(src)
        os.remove(p + '.mutate_orig')
    print(f'{i}', res[-1], flush=True)
print('\n'.join(f'{a}: {b}' for a, b in res))
