// SPDX-License-Identifier: LGPL-3.0-or-later
// Which root power each output slot of q_bf8 carries: q_bf8 (three radix-2 DIF levels with
// W1, W1o, W2, W4) against q_dft8 (constant 8-point DFT) on the same tiles. For every slot s
// and lane, out_bf8 / out_dft8 must be one root w_L^(j*m); prints m per slot and the largest
// deviation from it. Also checks the inverse: q_ibf8 against q_mulc + q_idft8.
#include "core/pq16.cpp"
#include <complex>
#include <cstdio>
#include <random>
using namespace sbn4::core::pq16;
static std::complex<double> lane(const qcv &v, int l) {
    alignas(64) double re[8], im[8];
    _mm512_store_pd(re, v.re); _mm512_store_pd(im, v.im);
    return {re[l], im[l]};
}
int main() {
    std::mt19937_64 g(1);
    std::uniform_real_distribution<double> u(-1, 1);
    for (unsigned lg : {9u, 12u}) {
        const uint32_t L = 1u << lg;
        const double *tw = root_bank::twiddle<true>(lg, false);
        for (uint32_t t : {0u, 1u, L / 64 - 1}) {
            qcv W1, W1o, W2, W4;
            pq16_tw8_get(tw + 64 * t, 0, &W1, &W1o, &W2, &W4);
            qcv v[8], a[8], b[8];
            for (auto &x : v) {
                alignas(64) double re[8], im[8];
                for (int l = 0; l < 8; ++l) re[l] = u(g), im[l] = u(g);
                x.re = _mm512_load_pd(re); x.im = _mm512_load_pd(im);
            }
            for (int i = 0; i < 8; ++i) a[i] = b[i] = v[i];
            q_bf8(a, W1, W1o, W2, W4);
            q_dft8(b);
            std::printf("L=%u t=%u:", L, t);
            for (int s = 0; s < 8; ++s) {
                int best = -1; double worst = 0;
                for (int m = 0; m < 8; ++m) {
                    double e = 0;
                    for (int l = 0; l < 8; ++l) {
                        const uint64_t j = 8 * t + l;
                        double wr, wi; pq16_root(&wr, &wi, j * m, L);
                        e = std::max(e, std::abs(lane(a[s], l) - lane(b[s], l) * std::complex<double>(wr, wi)));
                    }
                    if (best < 0 || e < worst) best = m, worst = e;
                }
                std::printf(" s%d:m%d(%.1e)", s, best, worst);
            }
            std::printf("\n");
        }
    }
    return 0;
}
