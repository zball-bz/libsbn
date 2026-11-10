// R1: the S tiny paths' machine stack at large k with short operands (n = k + 1), against the declared bound (stack_const
// plus the formula at the result's need). Each call in a forked child on a guarded stack with 64 MiB of PROT_NONE below.
// Linked once against each archive (README.md section 1).
#include "core/fp/kernel.hpp"
#include "gen/entries.hpp"
#include "support/guard.hpp"
#include <cstdio>
#include <vector>

using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
namespace fp = sbn4::fp;
namespace cf = sbn4::core::fp;

int main() {
    std::vector<limb> d(1024), z(4096);
    uint64_t s = 0x2545f4914f6cdd1dull;
    for (auto &w : d) s ^= s << 13, s ^= s >> 7, s ^= s << 17, w = s | 1;
    const size_t base = gate::on_guarded_stack(1 << 20, [] {});
    for (int f = 0; f < 3; ++f)
        for (int64_t k0 : {int64_t(64), int64_t(200), int64_t(400), int64_t(511)}) {
            const int64_t k = f == 2 && k0 > cf::trig_max_limbs ? cf::trig_max_limbs : k0;   // (sin's S tier: k <= 504)
            d[size_t(k)] |= limb(1) << 63;
            const int64_t e = f == 2 ? -(k / 2) - 2 : -(k / 3) - 2;   // tiny (trig: 5 z >= ..., expm1 / log1p: 4 z >= ...)
            const fx x{d.data(), e, uint64_t(k + 1)};
            const int64_t top = f == 0 ? fp::expm1_top(x) : f == 1 ? fp::log1p_top(x) : fp::sin_top(x), l = 64 * (top - k) + 2;
            const bool tiny = f == 2 ? fp::trig_tiny(x, l) : fp::expm1_tiny(x, l);
            const sbn4::spec::entry &en = f == 0 ? sbn4::spec::fp_expm1 : f == 1 ? sbn4::spec::fp_log1p : sbn4::spec::fp_sin;
            const size_t bound = en.stack_const + (f == 0 ? cf::exp_stack_bytes(k) : f == 1 ? cf::log_stack_bytes(k) : cf::trig_stack_bytes(k));
            int fd[2];
            if (pipe(fd)) return 2;
            const pid_t pid = fork();
            if (!pid) {
                size_t p = gate::on_guarded_stack(bound + (1 << 20), [&] {
                    const fxr r = f == 0 ? cf::expm1(z.data(), x, l) : f == 1 ? cf::log1p(z.data(), x, l) : cf::sin(z.data(), x, l);
                    (void)r;
                }, size_t(64) << 20);
                (void)!write(fd[1], &p, sizeof p);
                _exit(0);
            }
            close(fd[1]);
            size_t p = 0;
            const bool got = read(fd[0], &p, sizeof p) == ssize_t(sizeof p);
            close(fd[0]);
            int st = 0;
            waitpid(pid, &st, 0);
            std::printf("%-6s k %3lld n %3lld tiny %d: peak %7zu B, bound %7zu B%s\n", en.name + 3, (long long)k, (long long)(k + 1),
                        int(tiny), got ? p - base : 0, bound, !got ? "  (died)" : p - base > bound ? "  OVER" : "");
        }
}
