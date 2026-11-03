// ntt48_query_middle at the fp ladders' shapes: which primes and layouts run (2n + 3) x n. args: n...
#include "plan/ntt48.hpp"
#include <cstdio>
#include <cstdlib>
using namespace sbn4; using namespace sbn4::plan;
int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        const size_t n = strtoull(argv[i], 0, 10), an = 2 * n + 3;
        printf("n %9zu:", n);
        for (unsigned np = 6; np <= 10; ++np)
            for (int bailey = 0; bailey < 2; ++bailey) {
                ntt48_plan p{};
                const status s = ntt48_query_middle(an, n, np, p, 16, bailey);
                printf(" np%u%s %s", np, bailey ? "B" : "F", s.ok() ? "ok" : (s.c == code::unsupported ? "uns" : "ins"));
                if (s.ok()) printf("(T%u w%u)", p.trunk_bits, p.width);
            }
        ntt48_plan q{};
        const status s2 = ntt48_query(n, n, false, ntt48_limits{0, 16, false}, q);
        printf(" | product np%u %s T%u\n", q.np, q.flat ? "Flat" : "Bailey", q.trunk_bits);
        (void)s2;
    }
}
