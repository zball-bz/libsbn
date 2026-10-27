// Feasibility of a cost-composed blocked NTT48 planner (owner 2026-10-27): one chunk's cost against its length on the
// chunk's linear Flat plan (the L tier's prime count, plan/mul.cpp blocked_setup), i.e. the truncated transform's line
// within a tower and the steps between towers; and the composition F + sum A against the blocked loop (prepare, b's
// forward, q applications each added at its offset: plan/mul.cpp blocked_run's NTT48 path) on test shapes.
// usage: nttcost R scan bn [c_lo c_hi]      one chunk per c on the 1/32-octave grid (default bn .. 16 bn)
//        nttcost R test an:bn[:q] ...       the evened chunks (q default: from the chunk plan of at most 8 bn)
#include "plan/mul.hpp"
#include "plan/ntt48.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <vector>

using namespace sbn4;
using namespace sbn4::plan;
using core::limb;

static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static unsigned R = 5;

template <class F> double timed(F &&call) {
    call();
    double t0 = now();
    call();
    const size_t k = std::max<size_t>(1, size_t(1e5 / std::max(now() - t0, 1.0)));
    double v[32];
    for (unsigned r = 0; r < R; ++r) {
        call();
        t0 = now();
        for (size_t i = 0; i < k; ++i) call();
        v[r] = (now() - t0) / double(k);
    }
    std::sort(v, v + R);
    return v[R / 2];
}

static bool chunk_plan(size_t c, size_t bn, ntt48_plan &p) {
    ntt48_plan q;
    if (!ntt48_query(c, bn, false, ntt48_limits{}, q).ok()) return false;
    return ntt48_query_candidate(c, bn, false, q.np, true, p, 1).ok() && ntt48_spectrum_bytes(p);
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(3, &cs);
    sched_setaffinity(0, sizeof cs, &cs);
    R = std::min(31u, unsigned(std::atoi(argv[1])));
    region reg;
    region_options o;
    o.bytes = uint64_t(16) << 30;
    if (!reg.create(o).ok()) return 1;
    const exec e = reg.exec();
    const size_t amax = size_t(1) << 23, bmax = size_t(1) << 20;
    std::vector<limb> A(amax), B(bmax);
    limb *Rr = e.stack.take<limb>(amax + bmax + 64);   // 64-byte aligned output
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (auto &v : A) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
    for (auto &v : B) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
    auto one = [&](const ntt48_plan &p, size_t bn, double &F, double &Ap) {
        F = timed([&] {
            frame_scope scope(e.stack);
            frame tables(e.stack.take(p.table_bytes, 64), p.table_bytes);
            const void *h = ntt48_prepare(p, tables);
            void *work = e.stack.take(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment);
            void *spec = e.stack.take(size_t(ntt48_spectrum_bytes(p)), 64);
            ntt48_forward(p, h, spec, B.data(), work);
        });
        frame_scope scope(e.stack);
        frame tables(e.stack.take(p.table_bytes, 64), p.table_bytes);
        const void *h = ntt48_prepare(p, tables);
        void *work = e.stack.take(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment);
        void *spec = e.stack.take(size_t(ntt48_spectrum_bytes(p)), 64);
        ntt48_forward(p, h, spec, B.data(), work);
        auto *T = static_cast<limb *>(e.stack.take((p.an + bn) * sizeof(limb), 64));
        Ap = timed([&] {
            ntt48_apply(p, h, T, A.data(), spec, work);
            const limb cy = core::add_n(Rr, Rr, T, bn);
            std::memcpy(Rr + bn, T + bn, p.an * sizeof(limb));
            if (cy) core::add_1(Rr + bn, p.an, cy);
        });
    };
    if (!std::strcmp(argv[2], "scan")) {
        const size_t bn = std::strtoull(argv[3], nullptr, 10);
        const size_t clo = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : bn, chi = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 16 * bn;
        std::printf("c\tbn\tA\tF\tnp\tT\tflat\tcol\trow\tring\n");
        size_t prev = 0;
        for (int j = 0;; ++j) {
            const size_t c = size_t(std::llround(double(clo) * std::exp2(j / 32.0)));
            if (c > chi || c + bn > amax) break;
            if (c == prev) continue;
            prev = c;
            ntt48_plan p;
            if (!chunk_plan(c, bn, p)) continue;
            double F, Ap;
            one(p, bn, F, Ap);
            std::printf("%zu\t%zu\t%.0f\t%.0f\t%u\t%u\t%u\t%u\t%u\t%u\n", c, bn, Ap, F, unsigned(p.np), unsigned(p.trunk_bits),
                        unsigned(p.flat), unsigned(p.column_log), unsigned(p.row_log), unsigned(p.ring));
            std::fflush(stdout);
        }
        return 0;
    }
    std::printf("an\tbn\tq\tc\tT\tP\tPT\tA\tF\tnp\ttrunk\tlib\tW\n");
    const tuning &D = default_tuning();
    tuning W = D;
    W.unbal = {};
    for (auto &w : W.unbal_w) w = {};
    for (int ai = 3; ai < argc; ++ai) {
        size_t an = 0, bn = 0, q = 0;
        if (std::sscanf(argv[ai], "%zu:%zu:%zu", &an, &bn, &q) < 2 || an + bn > amax) continue;
        if (!q) q = (an + 8 * bn - 1) / (8 * bn);
        if (q < 2) q = 2;
        const size_t c = (an + q - 1) / q, d = q * c - an;
        ntt48_plan p;
        if (!chunk_plan(c, bn, p)) continue;
        const double T = timed([&] {
            frame_scope scope(e.stack);
            frame tables(e.stack.take(p.table_bytes, 64), p.table_bytes);
            const void *h = ntt48_prepare(p, tables);
            void *work = e.stack.take(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment);
            void *spec = e.stack.take(size_t(ntt48_spectrum_bytes(p)), 64);
            ntt48_forward(p, h, spec, B.data(), work);
            auto *Tt = static_cast<limb *>(e.stack.take((c + bn) * sizeof(limb), 64));
            auto *P = d ? static_cast<limb *>(e.stack.take(c * sizeof(limb), 64)) : nullptr;
            size_t at = 0;
            for (size_t i = 0; i < q; ++i) {
                const size_t len = i < q - d ? c : c - 1;
                const limb *xa = A.data() + at;
                if (len < c) {
                    std::memcpy(P, xa, len * sizeof(limb));
                    P[len] = 0;
                    xa = P;
                }
                ntt48_apply(p, h, Tt, xa, spec, work);
                if (!i) std::memcpy(Rr, Tt, (len + bn) * sizeof(limb));
                else {
                    const limb cy = core::add_n(Rr + at, Rr + at, Tt, bn);
                    std::memcpy(Rr + at + bn, Tt + bn, len * sizeof(limb));
                    if (cy) core::add_1(Rr + at + bn, len, cy);
                }
                at += len;
            }
        });
        double F, Ap;
        one(p, bn, F, Ap);
        const double lib = timed([&] { (void)mul_fresh(e, Rr, A.data(), an, B.data(), bn, false, D); });
        const double w = timed([&] { (void)mul_fresh(e, Rr, A.data(), an, B.data(), bn, false, W); });
        const double P = F + double(q) * Ap;
        std::printf("%zu\t%zu\t%zu\t%zu\t%.0f\t%.0f\t%.4f\t%.0f\t%.0f\t%u\t%u\t%.0f\t%.0f\n", an, bn, q, c, T, P, P / T, Ap, F,
                    unsigned(p.np), unsigned(p.trunk_bits), lib, w);
        std::fflush(stdout);
    }
    return 0;
}
