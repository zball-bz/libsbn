// SPDX-License-Identifier: LGPL-3.0-or-later
// Every x in [2, X] with x^2 - 1 = (x - 1)(x + 1) B-smooth (docs/design/logn.md 6, A: our own search): a segmented
// logarithm sieve over m = 1 .. X + 1 (each prime power p^k <= X + 1 adds round(4 log2 p) to its multiples; m is a
// candidate when its sum reaches 4 log2 m - 17: the roundings lose at most 1/2 a factor and m has at most 33 factors,
// so no B-smooth m is missed), every candidate checked by division, then the pairs m, m + 2 both smooth. Threads take
// segments in turn; each segment overlaps the next by 2. Prints x ascending, one a line, and a summary on stderr.
//   smooth_search <B> <X> <threads>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    const unsigned B = unsigned(atoi(argv[1]));
    const uint64_t X = strtoull(argv[2], nullptr, 10);
    const unsigned T = unsigned(atoi(argv[3]));
    std::vector<uint32_t> primes;
    for (uint32_t p = 2; p <= B; ++p) {
        bool q = true;
        for (uint32_t d = 2; d * d <= p; ++d) q = q && p % d;
        if (q) primes.push_back(p);
    }
    struct power {
        uint64_t q;
        uint8_t w;
    };
    std::vector<power> powers;
    for (uint32_t p : primes) {
        const uint8_t w = uint8_t(std::lround(4 * std::log2(double(p))));
        for (uint64_t q = p; q <= X + 1; q *= p) powers.push_back({q, w});
    }
    auto smooth = [&](uint64_t m) {
        for (uint32_t p : primes)
            while (m % p == 0) m /= p;
        return m == 1;
    };
    constexpr uint64_t S = uint64_t(1) << 18;
    const uint64_t top = X + 1;   // m runs 1 .. X + 1
    const uint64_t segments = (top + S - 1) / S;
    std::atomic<uint64_t> next{0};
    std::vector<std::vector<uint64_t>> found(T);
    std::vector<uint64_t> checked(T, 0);
    auto work = [&](unsigned t) {
        std::vector<uint8_t> acc(S + 2);
        for (uint64_t s; (s = next.fetch_add(1)) < segments;) {
            const uint64_t lo = 1 + s * S, n = std::min<uint64_t>(S + 2, top + 1 - lo);   // m = lo .. lo + n - 1
            std::fill(acc.begin(), acc.begin() + long(n), 0);
            for (const power &pw : powers) {
                if (pw.q > lo + n) continue;
                for (uint64_t m = (lo + pw.q - 1) / pw.q * pw.q; m < lo + n; m += pw.q) acc[m - lo] += pw.w;
            }
            // smooth flags of this segment's m (the 2 overlap included), then the pairs whose m lies in the segment
            std::vector<uint8_t> sm(n, 0);
            for (uint64_t i = 0; i < n; ++i) {
                const uint64_t m = lo + i;
                const double need = 4 * std::log2(double(m)) - 17;
                if (double(acc[i]) >= need) ++checked[t], sm[i] = smooth(m);
            }
            for (uint64_t i = 0; i + 2 < n && i < S; ++i)
                if (sm[i] && sm[i + 2] && lo + i + 1 >= 2) found[t].push_back(lo + i + 1);
        }
    };
    std::vector<std::thread> th;
    for (unsigned t = 0; t < T; ++t) th.emplace_back(work, t);
    for (auto &x : th) x.join();
    std::vector<uint64_t> all;
    uint64_t cand = 0;
    for (unsigned t = 0; t < T; ++t) all.insert(all.end(), found[t].begin(), found[t].end()), cand += checked[t];
    std::sort(all.begin(), all.end());
    all.erase(std::unique(all.begin(), all.end()), all.end());
    for (uint64_t x : all) std::printf("%llu\n", (unsigned long long)x);
    std::fprintf(stderr, "B %u, x to %llu: %zu x, %llu candidates checked by division\n", B, (unsigned long long)X,
                 all.size(), (unsigned long long)cand);
    return 0;
}
