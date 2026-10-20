// SPDX-License-Identifier: LGPL-3.0-or-later
// Numerical identities behind the radix-4 / radix-8 rewrites (before they replace the radix-2^k forms):
//   q_bf4(v, w1, w2)            = 4-point DFT, slots 1..3 times w^2, w^1, w^3        (candidate q_bf4r)
//   q_ibf4(v, w1, w2)           = conj roots on slots 1..3, then the inverse 4-point DFT (q_ibf4r)
//   q_ibf8(v, W1, W1o, W2, W4)  = conj roots w^m(s) on slots 1..7, then q_idft8
// Prints the largest absolute difference per identity over random tiles and several stage roots.
#include "core/pq16.cpp"
#include <complex>
#include <cstdio>
#include <random>
using namespace sbn4::core::pq16;
static std::mt19937_64 g(7);
static qcv rnd() {
    std::uniform_real_distribution<double> u(-1, 1);
    alignas(64) double re[8], im[8];
    for (int l = 0; l < 8; ++l) re[l] = u(g), im[l] = u(g);
    return {_mm512_load_pd(re), _mm512_load_pd(im)};
}
static qcv root_cv(uint64_t j, uint64_t m, uint64_t L) {
    alignas(64) double re[8], im[8];
    for (int l = 0; l < 8; ++l) pq16_root(re + l, im + l, (j + l) * m, L);
    return {_mm512_load_pd(re), _mm512_load_pd(im)};
}
static double diff(const qcv *a, const qcv *b, int n) {
    double e = 0;
    for (int i = 0; i < n; ++i) {
        alignas(64) double ar[8], ai[8], br[8], bi[8];
        _mm512_store_pd(ar, a[i].re); _mm512_store_pd(ai, a[i].im); _mm512_store_pd(br, b[i].re); _mm512_store_pd(bi, b[i].im);
        for (int l = 0; l < 8; ++l) e = std::max(e, std::abs(std::complex<double>(ar[l] - br[l], ai[l] - bi[l])));
    }
    return e;
}
static void bf4r(qcv v[4], qcv w1, qcv w2, qcv w3) {
    qcv a = q_add(v[0], v[2]), b = q_sub(v[0], v[2]), c = q_add(v[1], v[3]), d = q_sub(v[1], v[3]);
    v[0] = q_add(a, c);
    v[1] = q_mul(q_sub(a, c), w2);
    v[2] = q_mul(qcv{_mm512_sub_pd(b.re, d.im), _mm512_add_pd(b.im, d.re)}, w1);
    v[3] = q_mul(qcv{_mm512_add_pd(b.re, d.im), _mm512_sub_pd(b.im, d.re)}, w3);
}
static void ibf4r(qcv v[4], qcv w1, qcv w2, qcv w3) {
    qcv y2 = q_mulc(v[1], w2), y1 = q_mulc(v[2], w1), y3 = q_mulc(v[3], w3);
    qcv a = q_add(v[0], y2), b = q_sub(v[0], y2), c = q_add(y1, y3), d = q_sub(y1, y3);
    v[0] = q_add(a, c); v[2] = q_sub(a, c);
    v[1] = qcv{_mm512_add_pd(b.re, d.im), _mm512_sub_pd(b.im, d.re)};
    v[3] = qcv{_mm512_sub_pd(b.re, d.im), _mm512_add_pd(b.im, d.re)};
}
int main() {
    static const int m8[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    double e4 = 0, ie4 = 0, ie8 = 0;
    for (uint64_t L : {32ull, 128ull, 4096ull})
        for (uint64_t j = 0; j < L / 4; j += 8) {
            qcv w1 = root_cv(j, 1, L), w2 = root_cv(j, 2, L), w3 = root_cv(j, 3, L);
            qcv v[4], a[4], b[4];
            for (auto &x : v) x = rnd();
            for (int i = 0; i < 4; ++i) a[i] = b[i] = v[i];
            q_bf4(a, w1, w2); bf4r(b, w1, w2, w3); e4 = std::max(e4, diff(a, b, 4));
            for (int i = 0; i < 4; ++i) a[i] = b[i] = v[i];
            q_ibf4(a, w1, w2); ibf4r(b, w1, w2, w3); ie4 = std::max(ie4, diff(a, b, 4));
            if (j < L / 8) {
                qcv W1 = root_cv(j, 1, L), W1o, W2 = root_cv(j, 2, L), W4 = root_cv(j, 4, L);
                alignas(64) double re[8], im[8];
                for (int l = 0; l < 8; ++l) pq16_root(re + l, im + l, (j + l) + L / 8, L);
                W1o = {_mm512_load_pd(re), _mm512_load_pd(im)};
                qcv u[8], c8[8], d8[8];
                for (auto &x : u) x = rnd();
                for (int i = 0; i < 8; ++i) c8[i] = d8[i] = u[i];
                q_ibf8(c8, W1, W1o, W2, W4);
                for (int s = 1; s < 8; ++s) d8[s] = q_mulc(d8[s], root_cv(j, m8[s], L));
                q_idft8(d8);
                ie8 = std::max(ie8, diff(c8, d8, 8));
            }
        }
    std::printf("bf4 vs radix-4: %.2e   ibf4 vs radix-4: %.2e   ibf8 vs radix-8: %.2e\n", e4, ie4, ie8);
    return 0;
}
