# w1stamps.py SRC OUT: a copy of plan/ntt48/instance.hpp with stamps around the one-rank two-term dot's products and
# emit (rank 62 of sbn4_ntt48_trace; with -DSBN4_NTT48_TEAM_TRACE; scratch include directory ahead of src)
import sys
s = open(sys.argv[1]).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)
rep('''    run(0, PN, 1, false, fn, &c, worker);
    EmitCtx e{};''', '''    NTT48_STAMP(62, 0);
    run(0, PN, 1, false, fn, &c, worker);
    NTT48_STAMP(62, 1);
    EmitCtx e{};''')
rep('''    run(0, uint64_t(tasks), 1, false, emit, &e, worker);
    emit_join(e);
    if (g.ring_rn) fold_cyc(r, g.ring_rn, tail, g.nl - g.outcap);
}
''', '''    run(0, uint64_t(tasks), 1, false, emit, &e, worker);
    NTT48_STAMP(62, 2);
    emit_join(e);
    if (g.ring_rn) fold_cyc(r, g.ring_rn, tail, g.nl - g.outcap);
}
''')
open(sys.argv[2], 'w').write(s)
