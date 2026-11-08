#include "plan/slot.hpp"
#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include <cstdio>
using namespace sbn4;
static unsigned cls(unsigned w) { return w <= 1 ? 1 : w < 4 ? 2 : w < 8 ? 4 : w; }
int main() {
    int bad = 0;
    for (int ld = 0; ld < 2; ++ld)
        for (size_t n = 1; n <= (size_t(1) << 23); n = n < 64 ? n + 1 : n + n / 16) {
            for (unsigned w = 2; w <= 16; ++w) {
                const plan::mul_rule a{&plan::default_tuning(), w, false, bool(ld)}, b{&plan::default_tuning(), cls(w), false, bool(ld)};
                const uint64_t sa = plan::slot_bytes(plan::slot_of(n, n, a)), sb = plan::slot_bytes(plan::slot_of(n, n, b));
                if (sa > sb && bad++ < 30) std::printf("ld %d n %zu w %u: slot %llu > class %u's %llu\n", ld, n, w, (unsigned long long)sa, cls(w), (unsigned long long)sb);
            }
        }
    std::printf("%d violations\n", bad);
}
