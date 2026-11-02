// the route and the shared spectrum's admission at a few hyper merge shapes (an0 = T_L, an1 = D_L, bn = D_R)
#include "plan/mul.hpp"
#include "plan/ntt48.hpp"
#include "plan/spectrum.hpp"
#include <cstdio>
#include <cstdlib>
using namespace sbn4; using namespace sbn4::plan;
int main(int argc, char **argv) {
    const tuning &tu = default_tuning();
    const mul_rule rule{&tu, 1, false, false};
    for (int i = 1; i + 2 < argc; i += 3) {
        const size_t an0 = strtoull(argv[i], 0, 10), an1 = strtoull(argv[i + 1], 0, 10), bn = strtoull(argv[i + 2], 0, 10);
        const size_t an = an0 > an1 ? an0 : an1, hi = an > bn ? an : bn, lo = an > bn ? bn : an;
        core::pq16_shape shape{}; ntt48_plan q{};
        const mul_tier t = mul_rule_route(hi, lo, rule, shape, q);
        printf("%zu %zu x %zu: tier %u", an0, an1, bn, unsigned(t));
        if (t == mul_tier::pq16 || t == mul_tier::pq16_fold) {
            printf(" ring %llu", (unsigned long long)core::pq16_ring_limbs(shape));
            const spectrum_use uses[2] = {{an0, bn, spectrum_mode::linear}, {an1, bn, spectrum_mode::linear}};
            spectrum_plan sp{};
            const status st = spectrum_query_on(shape, uses, 2, sp, tu, 1);
            printf(", query_on %s", st.ok() ? "ok" : "refused");
            if (st.ok()) for (auto &u : uses) { uint64_t d = 0; const bool ad = spectrum_admits(spectrum_shape(sp), u, d); printf(", admits %d deficit %llu", ad, (unsigned long long)d); }
        }
        printf("\n");
    }
}
