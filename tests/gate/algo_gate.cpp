// SPDX-License-Identifier: LGPL-3.0-or-later
// Gate for common/algo.hpp (sbn4::algo): verifies correctness, stability, edge cases,
// and strictly zero heap allocations (via allocation_watch) against std::* references.
#include "common/algo.hpp"
#include "support/gate.hpp"
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

extern "C" void allocation_watch_start();
extern "C" uint64_t allocation_watch_stop();

namespace {

namespace a = sbn4::algo;
gate::rng R(0xA160cafe);

struct item {
    int key;
    int seq;
    bool operator==(const item &o) const { return key == o.key && seq == o.seq; }
};

void basic_ops() {
    CHECK(a::min(3, 7) == 3 && a::min(7, 3) == 3 && a::min(5, 5) == 5);
    CHECK(a::max(3, 7) == 7 && a::max(7, 3) == 7 && a::max(5, 5) == 5);
    CHECK(a::min({9, 2, 5, -1, 4}) == -1);
    CHECK(a::max({9, 2, 5, -1, 4}) == 9);
    CHECK(a::clamp(-5, 0, 10) == 0 && a::clamp(5, 0, 10) == 5 && a::clamp(20, 0, 10) == 10);

    int x = 11, y = 22;
    a::swap(x, y);
    CHECK(x == 22 && y == 11);

    int src[6] = {1, 2, 3, 4, 5, 6}, dst[6] = {};
    CHECK(a::copy(src, src + 6, dst) == dst + 6);
    for (int i = 0; i < 6; ++i) CHECK(dst[i] == src[i]);

    a::fill(dst, dst + 6, 42);
    CHECK(a::all_of(dst, dst + 6, [](int v) { return v == 42; }));
    dst[3] = 7;
    CHECK(!a::all_of(dst, dst + 6, [](int v) { return v == 42; }));

    int u[8] = {1, 1, 2, 3, 3, 3, 4, 4};
    int *ue = a::unique(u, u + 8);
    CHECK(ue - u == 4 && u[0] == 1 && u[1] == 2 && u[2] == 3 && u[3] == 4);
    CHECK(a::unique(u, u) == u);

    int sorted[6] = {10, 20, 20, 20, 30, 50};
    CHECK(a::lower_bound(sorted, sorted + 6, 5) == sorted);
    CHECK(a::lower_bound(sorted, sorted + 6, 20) == sorted + 1);
    CHECK(a::upper_bound(sorted, sorted + 6, 20, [](int p, int q) { return p < q; }) == sorted + 4);
    CHECK(a::lower_bound(sorted, sorted + 6, 25) == sorted + 4);
    CHECK(a::lower_bound(sorted, sorted + 6, 99) == sorted + 6);

    CHECK(a::gcd(uint64_t(0), uint64_t(0)) == 0);
    CHECK(a::gcd(uint64_t(0), uint64_t(42)) == 42);
    CHECK(a::gcd(uint64_t(42), uint64_t(0)) == 42);
    CHECK(a::gcd(uint64_t(48), uint64_t(18)) == 6);
    CHECK(a::gcd(int64_t(-48), int64_t(18)) == 6);
    CHECK(a::gcd(int64_t(-48), int64_t(-18)) == 6);
    for (int i = 0; i < 500; ++i) {
        const uint64_t p = R() % 1000000, q = R() % 1000000;
        CHECK(a::gcd(p, q) == std::gcd(p, q));
    }
}

void sort_and_stable_sort() {
    const int sizes[] = {0, 1, 2, 3, 4, 5, 15, 16, 17, 31, 32, 33, 64, 127, 256, 513};
    std::vector<int> v1, v2;
    std::vector<item> s1, s2;
    v1.reserve(600), v2.reserve(600), s1.reserve(600), s2.reserve(600);

    for (int n : sizes) {
        for (int pattern = 0; pattern < 6; ++pattern) {
            v1.resize(size_t(n));
            s1.resize(size_t(n));
            for (int i = 0; i < n; ++i) {
                int k = 0;
                if (pattern == 0) k = int(R() % 1000) - 500;       // random wide
                else if (pattern == 1) k = int(R() % 5);           // heavy duplicates
                else if (pattern == 2) k = 7;                      // all equal
                else if (pattern == 3) k = i;                      // ascending
                else if (pattern == 4) k = n - i;                  // descending
                else k = i < n / 2 ? i : n - i;                    // organ pipe
                v1[size_t(i)] = k;
                s1[size_t(i)] = item{k, i};
            }
            v2 = v1;
            s2 = s1;

            std::sort(v2.begin(), v2.end());
            std::stable_sort(s2.begin(), s2.end(), [](const item &l, const item &r) { return l.key < r.key; });

            allocation_watch_start();
            a::sort(v1.data(), v1.data() + v1.size());
            a::stable_sort(s1.data(), s1.data() + s1.size(), [](const item &l, const item &r) { return l.key < r.key; });
            const uint64_t allocs = allocation_watch_stop();

            CHECK_MSG(allocs == 0, "algo::sort / stable_sort allocated (%llu calls) at n=%d pattern=%d",
                      (unsigned long long)allocs, n, pattern);
            CHECK(v1 == v2);
            CHECK(s1 == s2);
        }
    }

    // Randomized stress against std::sort and std::stable_sort with custom descending comparator
    for (int t = 0; t < 400; ++t) {
        const int n = int(R() % 180);
        const int mod = 1 + int(R() % 32);
        s1.resize(size_t(n));
        for (int i = 0; i < n; ++i) s1[size_t(i)] = item{int(R() % uint64_t(mod)), i};
        s2 = s1;
        auto desc = [](const item &l, const item &r) { return l.key > r.key; };
        std::stable_sort(s2.begin(), s2.end(), desc);

        allocation_watch_start();
        a::stable_sort(s1.data(), s1.data() + s1.size(), desc);
        const uint64_t allocs = allocation_watch_stop();
        CHECK(allocs == 0);
        CHECK(s1 == s2);
    }
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    basic_ops();
    sort_and_stable_sort();
    std::printf("algo_gate: %.2f s\n", gate::seconds() - t0);
    return gate::finish("algo_gate");
}
