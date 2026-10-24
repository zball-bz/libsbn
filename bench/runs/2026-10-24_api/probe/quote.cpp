#include "api/mul.hpp"
#include <cstdio>
int main() {
    for (unsigned w : {1u, 2u, 4u, 8u, 16u})
        for (size_t n : {71468ul, 100000ul, 300000ul, 1000000ul}) {
            sbn4::mul_plan p, q;
            auto s0 = sbn4::mul_query(n, n, false, {0, w}, p);
            auto s1 = sbn4::mul_query(n, n, false, {p.frame_bytes, w}, q);
            std::printf("w%-2u n %7zu tier %u width %u frame %llu align %llu work %llu | at quote: code %u needed %llu tier %u width %u frame %llu\n",
                w, n, p.tier, p.width, (unsigned long long)p.frame_bytes, (unsigned long long)p.ntt.work_alignment,
                (unsigned long long)p.ntt.work_bytes, unsigned(s1.c), (unsigned long long)s1.needed, q.tier, q.width,
                (unsigned long long)q.frame_bytes);
            (void)s0;
        }
}
