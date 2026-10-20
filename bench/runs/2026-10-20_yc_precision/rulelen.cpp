// Our PQ16 rule's shape (complex length, bits, balanced, radix) for every total an+bn in the M band, balanced split.
#include "plan/pq16_rule.hpp"
#include <cstdio>
int main() {
    for (size_t t = 256; t <= 49152; ++t) {
        const size_t an = t - t / 2, bn = t / 2;
        const auto s = sbn4::plan::pq16_rule_shape(an, bn);
        std::printf("%zu %u %u %u %d\n", t, s.nfull, s.radix, s.bits, int(s.balanced));
    }
}
