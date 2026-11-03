# adds per-size product accounting (time and DRAM fills into L2, by width and log2 of the total) to engine_probe.cpp
import sys
f = sys.argv[1]
s = open(f).read()
hdr = '''#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>
namespace sbn4::series {
std::atomic<uint64_t> probe_prod_ns[17][40], probe_prod_fill[17][40], probe_prod_cnt[17][40];
static int probe_fd() {
    thread_local int fd = -2;
    if (fd == -2) {
        perf_event_attr a; std::memset(&a, 0, sizeof a);
        a.size = sizeof a, a.type = PERF_TYPE_RAW, a.config = 0x100000865ull, a.exclude_hv = 1;
        fd = int(syscall(SYS_perf_event_open, &a, 0, -1, -1, 0));
    }
    return fd;
}
static uint64_t probe_fills() { uint64_t v = 0; const int fd = probe_fd(); if (fd < 0 || read(fd, &v, 8) != 8) v = 0; return v; }
}
'''
s = s.replace('namespace sbn4::series {\nstd::atomic<uint64_t> probe_merge_ns', hdr + 'namespace sbn4::series {\nstd::atomic<uint64_t> probe_merge_ns', 1)
old = '    SBN4_INVARIANT(x.n <= s.an && y.n <= s.bn && x.n + y.n <= dst_room, "series: a product within its slot and room");\n'
assert old in s
s = s.replace(old, old + '    const uint64_t pq_t0 = probe_now(), pq_f0 = x.n + y.n > 64 ? probe_fills() : 0;\n', 1)
old2 = '    dst.n = x.n + y.n, dst.e2 = x.e2 + y.e2, dst.neg = x.neg ^ y.neg;\n    trim(dst);\n}\n'
assert old2 in s
new2 = '''    {
        const unsigned bk = 63 - __builtin_clzll(x.n + y.n), wk = c.width;
        probe_prod_ns[wk][bk] += probe_now() - pq_t0, probe_prod_cnt[wk][bk] += 1;
        if (x.n + y.n > 64) probe_prod_fill[wk][bk] += probe_fills() - pq_f0;
    }
''' + old2
s = s.replace(old2, new2, 1)
open(f, 'w').write(s)
