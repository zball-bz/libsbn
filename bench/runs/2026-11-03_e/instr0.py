# the serial subtrees' timing in top() (the old probe diff's third hunk, by text)
import sys
f = sys.argv[1]
s = open(f).read()
old = "    if (!N.fork) return serial_root(c, N.a, N.b, N.need, out, own);\n"
new = """    if (!N.fork) {
        const uint64_t t0 = probe_now();
        serial_root(c, N.a, N.b, N.need, out, own);
        if (c.e) { const uint64_t d = probe_now() - t0; probe_serial_ns[c.width] += d; uint64_t m = probe_serial_max[c.width]; while (d > m && !probe_serial_max[c.width].compare_exchange_weak(m, d)) {} }
        return;
    }
"""
assert old in s
s = s.replace(old, new, 1)
old = """        exec_fork(*c.e, w0, N.bytes[0], N.bytes[1], fork_part, &j);
    }
    merge(c, L, R, a, m, b, need, out, orr, slots_of(c, lr, rr), true, own);
"""
new = """        const uint64_t tf0 = probe_now();
        exec_fork(*c.e, w0, N.bytes[0], N.bytes[1], fork_part, &j);
        probe_fork_ns[c.width] += probe_now() - tf0;
    }
    const uint64_t tm1 = probe_now();
    merge(c, L, R, a, m, b, need, out, orr, slots_of(c, lr, rr), true, own);
    if (c.e) probe_merge_ns[c.width] += probe_now() - tm1, probe_merge_cnt[c.width] += 1;
"""
assert old in s
s = s.replace(old, new, 1)
open(f, 'w').write(s)
