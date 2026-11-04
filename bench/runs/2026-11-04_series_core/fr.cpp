// the plans' frames and terms: constants x digits x widths (no timing)
#include "series/constant.hpp"
#include <cmath>
#include <cstdio>
using namespace sbn4::series;
int main() {
    for (unsigned id : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u})
        for (uint64_t digits : {10ull, 50ull, 100ull, 333ull, 1000ull, 3000ull, 10000ull, 50000ull, 200000ull, 1000000ull})
            for (unsigned w : {1u, 4u, 16u}) {
                series_limits lim; lim.threads = w;
                digits_plan d;
                if (!constant_digits_query(constant_id(id), digits, lim, series_switches{}, d).ok()) { std::printf("%u %llu %u refused\n", id, (unsigned long long)digits, w); continue; }
                std::printf("%u %llu %u frame %llu value %llu", id, (unsigned long long)digits, w, (unsigned long long)d.frame_bytes, (unsigned long long)d.value.frame_bytes);
                for (unsigned i = 0; i < d.value.n; ++i) std::printf(" c%u %llu/%u/%llu", i, (unsigned long long)d.value.comp[i].end, d.value.comp[i].blocks, (unsigned long long)d.value.comp[i].frame_bytes);
                std::printf("\n");
            }
}
