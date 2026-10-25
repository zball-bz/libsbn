// probe: NTT48 middle (transposed TFT) vs the Flat ring and the product, Newton shapes (2n-1) x n, W1
#include "api/mul.hpp"
#include "plan/ntt48.hpp"
#include "region/region.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

using sbn4::core::limb;
static double now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return double(t.tv_sec) * 1e9 + double(t.tv_nsec);
}
struct runner {
    sbn4::plan::ntt48_plan p;
    std::vector<uint8_t> tab, work;
    const void *h = nullptr;
    void *wk() { return reinterpret_cast<void *>((uintptr_t(work.data()) + 4095) & ~uintptr_t(4095)); }
    bool init(bool middle, size_t an, size_t bn, unsigned np, bool bailey = false) {
        const auto s = middle ? sbn4::plan::ntt48_query_middle(an, bn, np, p, 1, bailey)
                              : sbn4::plan::ntt48_query_ring(an, bn, an + 1, np, p, 1);
        if (!s.ok()) return false;
        tab.resize(p.table_bytes + 64);
        work.resize(p.work_bytes + 8192);
        sbn4::frame f(reinterpret_cast<void *>((uintptr_t(tab.data()) + 63) & ~uintptr_t(63)), p.table_bytes);
        h = sbn4::plan::ntt48_prepare(p, f, {});
        return true;
    }
    void run(limb *r, const limb *a, const limb *b) { sbn4::plan::ntt48_execute(p, h, r, a, b, wk(), {}); }
};

int main(int argc, char **argv) {
    sbn4::region reg;
    sbn4::region_options opt;
    opt.bytes = uint64_t(4) << 30;
    if (!reg.create(opt).ok()) return 2;
    const unsigned np = argc > 1 ? unsigned(std::atoi(argv[1])) : 6;
    for (int ai = 2; ai < argc; ++ai) {
        const size_t n = std::strtoull(argv[ai], nullptr, 10), an = 2 * n - 1, bn = n, len = an - bn + 1;
        std::vector<limb> a(an), b(bn), full(an + bn + 8), r1(len + 8), r2(an + 64 + 8);
        uint64_t x = 88172645463325252ull ^ n;
        for (auto &v : a) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
        for (auto &v : b) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
        if (sbn4::mul(reg.exec(), full.data(), a.data(), an, b.data(), bn).c != sbn4::code::ok) return 3;
        runner mid, ring;
        if (!mid.init(true, an, bn, np, true)) { std::printf("n %zu np %u: no Bailey middle plan\n", n, np); continue; }
        mid.run(r1.data(), a.data(), b.data());
        // r1 - window of the full product, mod B^len: expect 0 or -1
        const limb *w = full.data() + (bn - 1);
        limb borrow = 0;
        bool zero = true, minus1 = true;
        for (size_t j = 0; j < len; ++j) {
            const limb t = w[j] + borrow, c1 = t < borrow, d = r1[j] - t;
            borrow = limb(r1[j] < t) | c1;
            zero &= d == 0;
            minus1 &= d == ~limb(0);
        }
        const char *c = zero ? "0" : minus1 ? "-1" : "WRONG";
        auto t = [&](auto f) {
            double best = 1e30;
            for (int k = 0; k < 7; ++k) {
                const double t0 = now();
                f();
                best = std::min(best, now() - t0);
            }
            return best / 1e3;
        };
        const double tm = t([&] { mid.run(r1.data(), a.data(), b.data()); });
        if (std::getenv("PROD")) {   // the product's Bailey, n x n, the same primes
            sbn4::plan::ntt48_plan q;
            if (!sbn4::plan::ntt48_query_candidate(bn, bn, false, np, false, q, 1).ok()) { std::printf("no product plan\n"); continue; }
            std::vector<uint8_t> tb(q.table_bytes + 64), wb(q.work_bytes + 8192);
            sbn4::frame f(reinterpret_cast<void *>((uintptr_t(tb.data()) + 63) & ~uintptr_t(63)), q.table_bytes);
            const void *h = sbn4::plan::ntt48_prepare(q, f, {});
            void *wk = reinterpret_cast<void *>((uintptr_t(wb.data()) + 4095) & ~uintptr_t(4095));
            std::vector<limb> out(2 * bn + 64);
            limb *o = reinterpret_cast<limb *>((uintptr_t(out.data()) + 63) & ~uintptr_t(63));
            const double tq = t([&] { sbn4::plan::ntt48_execute(q, h, o, a.data(), b.data(), wk, {}); });
            for (int k = 0; k < 20; ++k) sbn4::plan::ntt48_execute(q, h, o, a.data(), b.data(), wk, {});
            std::printf("product Bailey n %zu np %u: %.1f us (M2 2^%u C 2^%u fused %u)\n", bn, np, tq, q.row_log, q.column_log, q.fused);
            continue;
        }
        if (std::getenv("ONLY")) { for (int k = 0; k < 20; ++k) mid.run(r1.data(), a.data(), b.data()); std::printf("bailey %.1f us\n", tm); continue; }
        double tr = 0;
        if (ring.init(true, an, bn, np, false)) tr = t([&] { ring.run(r2.data(), a.data(), b.data()); });   // the Flat middle
        const double tp = t([&] { (void)sbn4::mul(reg.exec(), full.data(), a.data(), bn, b.data(), bn); });
        std::printf("n %8zu np %u: c %s  T %u lead %u top %u M2 2^%u | bailey %8.1f us  flat %8.1f us  mul n x n %8.1f us | bailey/flat %.3f bailey/mul %.3f (C 2^%u)\n",
                    n, np, c, mid.p.trunk_bits, mid.p.lead, mid.p.top, mid.p.row_log, tm, tr, tp, tr ? tm / tr : 0.0, tm / tp, mid.p.column_log);
    }
}
