// exp at n limbs in a loop (8 inputs in turn) for perf record (README.md 4)
#include "api/fp.hpp"
#include "region/region.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char **argv) {
    sbn4::region reg; sbn4::region_options o; o.bytes = uint64_t(1) << 34; if (!reg.create(o).ok()) return 1;
    const long n = atol(argv[1]), it = atol(argv[2]);
    uint64_t rng = 0x9e3779b97f4a7c15ull; auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    std::vector<std::vector<uint64_t>> m(8, std::vector<uint64_t>(size_t(n) + 4));
    for (auto &v : m) { for (long i = 0; i < n; ++i) v[size_t(i)] = nx(); v[size_t(n) - 1] |= uint64_t(1) << 63; }
    std::vector<uint64_t> z(size_t(n) + 16);
    sbn4::fp::fxr out;
    for (long r = 0; r < it; ++r) {
        const sbn4::fp::fx x{m[size_t(r & 7)].data(), 0, uint64_t(n)};
        if (!sbn4::fp::exp(reg.exec(), out, z.data(), x, -64 * n + 2).ok()) return 3;
    }
    std::printf("%llu\n", (unsigned long long)z[0]);
}
