// SPDX-License-Identifier: LGPL-3.0-or-later
// The route plan::mul_query takes per size and thread limit, with the NTT48 plan's geometry (2026-10-24 W8 band).
//   routes THREADS SQUARE N...
#include "plan/mul.hpp"
#include <cstdio>
#include <cstdlib>
int main(int argc, char **argv) {
    const unsigned threads = unsigned(atoi(argv[1]));
    const bool square = atoi(argv[2]) != 0;
    static const char *tier[] = {"basecase", "u52", "pq16", "ntt48", "pq16_fold"};
    for (int i = 3; i < argc; ++i) {
        const size_t n = strtoull(argv[i], nullptr, 10);
        sbn4::plan::mul_plan p;
        const auto s = sbn4::plan::mul_query(n, n, square, {0, threads}, p);
        std::printf("%zu %s %s w%u", n, s.ok() ? "ok" : "refused", tier[p.tier], p.width);
        const auto &t = p.ntt;
        if (p.tier == 3)
            std::printf(" np%u %s w%u trunk %u C2^%u M2^%u fused %u streamed %u codec %u crt %u ladder %u ring %u work %.1fMiB tables %.1fMiB",
                        t.np, t.flat ? "flat" : "bailey", t.width, t.trunk_bits, t.column_log, t.row_log, t.fused,
                        t.streamed, t.codec_mode, t.crt_mode, t.ladder_step, t.ring, t.work_bytes / 1048576.0,
                        t.table_bytes / 1048576.0);
        else
            std::printf(" nfull %u branch %u radix %u bits %u", p.nfull, p.branch, p.radix, p.bits);
        std::printf("\n");
    }
}
