// the fp route tables' last entries (mul, sqr, inv, rsqrt, div, sqrt)
#include "plan/fp.hpp"
#include "plan/tuning.hpp"
#include <cstdio>
using namespace sbn4::plan;
int main() {
    const tuning &t = default_tuning();
    const char *op[6] = {"mul", "sqr", "inv", "rsqrt", "div", "sqrt"};
    for (unsigned o = 0; o < 6; ++o) {
        const fp_route &r = t.fp[o];
        printf("%s: %u keys from %u; last:", op[o], r.key.count, r.first_k);
        for (unsigned i = r.key.count > 6 ? r.key.count - 6 : 0; i < r.key.count; ++i) printf(" [%u: m%u]", r.key.key[i], unsigned(r.key.data[i].method));
        printf("\n");
    }
}
