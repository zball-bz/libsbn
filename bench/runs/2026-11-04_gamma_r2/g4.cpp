// probe G4 (gamma.md 2.4, 13.4 item 5): per tree level of a block, log2 of M (odd primes <= P0 at their lcm exponents,
// the others as in D) and of the full lcm, against log2 of D's odd part. Sampled nodes per level (midpoint tree).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstdint>
static std::vector<uint32_t> primes;
static void sieve(uint64_t n) {
    std::vector<uint8_t> c(n + 1, 0);
    for (uint64_t i = 2; i <= n; ++i) if (!c[i]) { primes.push_back(uint32_t(i)); for (uint64_t j = i * i; j <= n; j += i) c[j] = 1; }
}
// sum_{k in [a, b)} v_p(k) and max_{k in [a, b)} v_p(k)
static void vals(uint64_t p, uint64_t a, uint64_t b, uint64_t &sum, unsigned &mx) {
    sum = 0, mx = 0; unsigned e = 0;
    for (uint64_t q = p; q <= b - 1; q *= p) {
        ++e;
        const uint64_t cnt = (b - 1) / q - (a - 1) / q;
        if (!cnt) break;
        sum += cnt, mx = e;
        if (q > (b - 1) / p) break;
    }
}
int main(int argc, char **argv) {
    const uint64_t a0 = strtoull(argv[1], 0, 10), b0 = strtoull(argv[2], 0, 10);
    const unsigned leaf = 16, samples = argc > 3 ? atoi(argv[3]) : 6;
    sieve(b0);
    const uint64_t P0s[3] = {1423, 65536, UINT64_MAX};
    std::printf("block [%llu, %llu): per level: terms, mu = log2 M / log2 D (odd parts) for P0 = 1423, 65536, all\n", (unsigned long long)a0, (unsigned long long)b0);
    for (unsigned d = 0;; ++d) {
        const uint64_t len = (b0 - a0) >> d;
        if (len < leaf) break;
        double acc[3] = {0, 0, 0}, dd = 0; unsigned n = 0;
        const uint64_t nodes = uint64_t(1) << d;
        for (unsigned s = 0; s < samples && s < nodes; ++s) {
            const uint64_t i = nodes == 1 ? 0 : (nodes - 1) * s / (samples > 1 ? samples - 1 : 1);
            // node i of level d (midpoint cuts, approximately)
            const uint64_t a = a0 + (b0 - a0) * i / nodes, b = a0 + (b0 - a0) * (i + 1) / nodes;
            double ld = 0; for (uint64_t k = a; k < b; ++k) ld += std::log2(double(k));
            uint64_t s2; unsigned m2; vals(2, a, b, s2, m2);
            const double dodd = ld - double(s2);
            double ex[3] = {0, 0, 0};
            for (uint32_t p : primes) {
                if (p == 2) continue;
                if (p > b - 1) break;
                uint64_t sum; unsigned mx; vals(p, a, b, sum, mx);
                const double e = double(sum - mx) * std::log2(double(p));
                for (unsigned t = 0; t < 3; ++t) if (p <= P0s[t]) ex[t] += e;
            }
            for (unsigned t = 0; t < 3; ++t) acc[t] += (dodd - ex[t]) / dodd;
            dd += dodd / double(b - a); ++n;
        }
        std::printf("  depth %2u terms %9llu D bits/term %5.2f  mu %.3f %.3f %.3f\n", d, (unsigned long long)len, dd / n, acc[0] / n, acc[1] / n, acc[2] / n);
    }
}
