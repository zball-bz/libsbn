// probe: the product's truncated transforms against the middle product's transposed ones at Flat geometries (one prime)
#define CR_NP 5
#define SBN4_P48_NS p48_xf
#include "plan/ntt48/instance.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>

using namespace sbn4::ntt48::p48_xf;
namespace xf = sbn4::ntt48::xf;

static double now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return double(t.tv_sec) * 1e9 + double(t.tv_nsec);
}

int main(int argc, char **argv) {
    static uint8_t buf[size_t(64) << 20] __attribute__((aligned(64)));
    sbn4::frame storage(buf, sizeof buf);
    auto *pr = new (storage.take(sizeof(Primes), 64)) Primes{};
    pr->init(storage, 21);
    const auto &P = pr->P[0];
    const auto &pv = pr->V[0];
    {   // check: the fast transposed inverse (fused scale) against the recursive normalized one, mod p
        uint64_t x = 88172645463325252ull;
        auto rnd = [&] { x ^= x << 13, x ^= x >> 7, x ^= x << 17; return x; };
        size_t checks = 0, bad = 0;
        for (size_t n = 16; n <= 16384; n *= 2)
            for (int t = 0; t < 12; ++t) {
                const size_t l = t == 0 ? n : t == 1 ? n - 1 : t == 2 ? n / 2 + 1 : 1 + rnd() % n;
                for (unsigned q = 0; q < 2; ++q) {
                    const auto &Pq = pr->P[q]; const auto &pq = pr->V[q];
                    V *a = static_cast<V *>(aligned_alloc(64, (n + 16) * 64)), *b = static_cast<V *>(aligned_alloc(64, (n + 16) * 64));
                    auto *ua = reinterpret_cast<uint64_t *>(a), *ub = reinterpret_cast<uint64_t *>(b);
                    for (size_t i = 0; i < 8 * n; ++i) ua[i] = ub[i] = i < 8 * l ? rnd() % (2 * Pq.p) : 0;
                    xf::itft<1, 1, 1, true>(a, n, 0, l, Pq, pq);
                    xf::itft<1, 0, 1, true>(b, n, 0, l, Pq, pq);
                    for (size_t i = 0; i < 8 * l; ++i, ++checks)
                        if (ua[i] % Pq.p != ub[i] % Pq.p) { if (bad < 5) std::printf("invT n %zu l %zu q %u: slot %zu\n", n, l, q, i / 8); ++bad; break; }
                    std::free(a); std::free(b);
                }
            }
        for (size_t n = 16; n <= 32768; n *= 2)
            for (int t = 0; t < 24; ++t) {
                const size_t l = t == 0 ? n : t == 1 ? n - 1 : t == 2 ? n / 2 + 1 : 1 + rnd() % n;
                const size_t lout = t == 3 ? n : t == 4 ? l : 1 + rnd() % n;
                const auto &Pq = pr->P[t & 1]; const auto &pq = pr->V[t & 1];
                V *a = static_cast<V *>(aligned_alloc(64, (n + 16) * 64)), *b = static_cast<V *>(aligned_alloc(64, (n + 16) * 64));
                auto *ua = reinterpret_cast<uint64_t *>(a), *ub = reinterpret_cast<uint64_t *>(b);
                for (size_t i = 0; i < 8 * n; ++i) ua[i] = ub[i] = i < 8 * l ? rnd() % (2 * Pq.p) : 0;
                xf::tft<1, 1>(a, n, 0, l, Pq, pq, nullptr, lout);
                xf::tft_blkT(b, n, 0, l, lout, Pq, pq);
                for (size_t i = 0; i < 8 * lout; ++i, ++checks)
                    if (ua[i] % Pq.p != ub[i] % Pq.p) { if (bad < 5) std::printf("fwdT n %zu l %zu lout %zu: slot %zu\n", n, l, lout, i / 8); ++bad; break; }
                std::free(a); std::free(b);
            }
        std::printf("check: %zu values, %zu mismatching transforms\n", checks, bad);
        if (bad) return 1;
    }
    struct G { size_t n, l, lin; };
    std::vector<G> gs = {{16384, 8698, 4349}, {16384, 14288, 7144}, {32768, 18184, 9092}, {32768, 30771, 15386}, {65536, 37502, 18751}, {65536, 46156, 23078}};
    if (argc > 3) gs = {{size_t(atol(argv[1])), size_t(atol(argv[2])), size_t(atol(argv[3]))}};
    for (const G &g : gs) {
        const size_t n = g.n, l = g.l, lin = g.lin;
        V *a = static_cast<V *>(aligned_alloc(2 << 20, ((n + 16) * 64 + (2 << 20) - 1) & ~size_t((2 << 20) - 1)));
        auto *ua = reinterpret_cast<uint64_t *>(a);
        auto run = [&](int which) {
            double best = 1e30;
            for (int r = 0; r < 15; ++r) {
                for (size_t i = 0; i < 8 * n; ++i) ua[i] = i < 8 * l ? (i * 2654435761u) % P.p : 0;
                if (which == 0) for (size_t i = 8 * lin; i < 8 * n; ++i) ua[i] = 0;
                const double t0 = now();
                switch (which) {
                case 0: xf::tft_blk(a, n, 0, l, lin, P, pv); break;              // product: forward of b
                case 1: xf::itft<0, 1, 1, true>(a, n, 0, l, P, pv); break;        // product: inverse (vdH)
                case 2: xf::itft_blk<true>(a, n, 0, l, P, pv); break;             // product: inverse (blocked)
                case 3: xf::tft<1, 1>(a, n, 0, l, P, pv, nullptr, lin); break;    // middle: forward transposed
                case 4: xf::itft<1, 1, 1, true>(a, n, 0, l, P, pv); break;        // middle: inverse transposed
                case 5: xf::scale_vec(a, n / 2, P.invpow2[3], pv); break;        // one scale pass over half
                case 6: xf::full<false, false, 1>((uint64_t *)a, n, 0, P, pv); break;
                case 7: xf::full<false, true, 1>((uint64_t *)a, n, 0, P, pv); break;
                case 8: xf::full<true, true, 1>((uint64_t *)a, n, 0, P, pv); break;
                case 9: xf::full<true, false, 1>((uint64_t *)a, n, 0, P, pv); break;
                case 10: xf::cfinv<0, 1, 1>(a, n, 0, P, pv.p, pv.p2, pv.pn); break;
                case 11: xf::cfinv<1, 1, 1>(a, n, 0, P, pv.p, pv.p2, pv.pn); break;
                case 12: xf::tft_blkT(a, n, 0, l, lin, P, pv); break;
                }
                best = std::min(best, now() - t0);
            }
            return best / 1e3;
        };
        std::printf("M2 %6zu l %6zu (fill %.3f) lin %6zu: fwd(b) %7.1f  inv vdH %7.1f  inv blk %7.1f | fwdT %7.1f  invT %7.1f | scale half %6.1f  full %7.1f us\n",
                    n, l, double(l) / double(n), lin, run(0), run(1), run(2), run(3), run(4), run(5), run(6));
        std::printf("   full<F,F> %7.1f <F,WI> %7.1f <IS,WI> %7.1f <IS,F> %7.1f  cfinv %7.1f cfinvT %7.1f | tft_blkT %7.1f\n", run(6), run(7), run(8), run(9), run(10), run(11), run(12));
        std::free(a);
    }
}
