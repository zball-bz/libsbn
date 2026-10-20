// SPDX-License-Identifier: LGPL-3.0-or-later
// The v4 side of README §6: repeats one user-facing product (plan::mul on a region's value stack) for a
// number of seconds so `perf record` can attribute its cycles by symbol. Same operand generator as yc_probe.cpp.
// usage: v4_probe mul|sqr N SECONDS
#include "plan/mul.hpp"
#include "region/region.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

static uint64_t now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return uint64_t(t.tv_sec) * 1000000000u + uint64_t(t.tv_nsec);
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    const bool square = !std::strcmp(argv[1], "sqr");
    const size_t n = std::strtoull(argv[2], nullptr, 10);
    const double seconds = std::atof(argv[3]);
    sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(4) << 30;
    if (!reg.create(o).ok()) return 3;
    std::vector<uint64_t> a(n), b(n), out(2 * n);
    uint64_t s = 0x9e3779b97f4a7c15u;
    for (size_t j = 0; j < n; ++j) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17; a[j] = s;
        s ^= s << 13; s ^= s >> 7; s ^= s << 17; b[j] = s;
    }
    a[n - 1] |= uint64_t(1) << 63;
    b[n - 1] |= uint64_t(1) << 63;
    uint64_t calls = 0;
    const uint64_t t0 = now(), limit = uint64_t(seconds * 1e9);
    do {
        for (int k = 0; k < 16; ++k)
            sbn4::plan::mul(reg.stack(), out.data(), a.data(), n, square ? a.data() : b.data(), n);
        calls += 16;
    } while (now() - t0 < limit);
    std::printf("{\"kind\":\"loop\",\"op\":\"%s\",\"n\":%zu,\"calls\":%lu,\"ns_per_call\":%.1f}\n", argv[1], n, calls,
                double(now() - t0) / double(calls));
    return 0;
}
