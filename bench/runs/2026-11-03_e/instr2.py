# counts merge_shared's outcomes in engine_probe.cpp: by reason and log2 of T_L + D_R
import sys
f = sys.argv[1]
s = open(f).read()
s = s.replace('namespace sbn4::series {\nstd::atomic<uint64_t> probe_merge_ns', 'namespace sbn4::series {\nstd::atomic<uint64_t> probe_sh[6][40], probe_shw[17][3], probe_dir[17][2], probe_room[17][2];\nstd::atomic<uint64_t> probe_merge_ns', 1)
def rep(old, new):
    global s
    assert old in s, old
    s = s.replace(old, new, 1)
rep('    shared_plan bound{};\n    if (!shared_of(c, s0.an, s1.an, s0.bn, wide, bound)) return false;\n',
    '    shared_plan bound{};\n    const unsigned pb = 63 - __builtin_clzll(s0.an + s0.bn);\n    if (!shared_of(c, s0.an, s1.an, s0.bn, wide, bound)) { if (c.e) { probe_sh[0][pb]++; probe_shw[c.width][0]++; } return false; }\n')
rep('    if (!shared_of(c, TL.n, DL.n, DR.n, wide, s) || s.bytes > bound.bytes) return false;\n',
    '    if (!shared_of(c, TL.n, DL.n, DR.n, wide, s)) { probe_sh[1][pb]++; return false; }\n    if (s.bytes > bound.bytes) { probe_sh[2][pb]++; return false; }\n    probe_sh[s.tier == plan::mul_tier::pq16 ? 3 : 4][pb]++; probe_shw[c.width][s.q.flat ? 1 : 2]++;\n')
rep('        const bool direct = orooms[1] >= rn && (!s.q.flat || !(uintptr_t(out.d.p) & 63));   // Flat: 64-byte aligned\n',
    '        const bool direct = orooms[1] >= rn && (!s.q.flat || !(uintptr_t(out.d.p) & 63));   // Flat: 64-byte aligned\n        probe_dir[c.width][direct]++; if (!direct) { probe_room[c.width][0] += orooms[1]; probe_room[c.width][1] += rn; }\n')
open(f, 'w').write(s)
