// Pre-existing (e5568abc): the plan's s_kernel method for expm1 takes a non-tiny argument whose exp_need is past 512
#include "api/fp.hpp"
#include "region/region.hpp"
#include <cstdio>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
using namespace sbn4;
using fp::fx;
using fp::fxr;
using fp::limb;
int main() {
    region reg;
    region_options o;
    o.bytes = uint64_t(1) << 30;
    if (!reg.create(o).ok()) return 2;
    const exec e = reg.exec();
    std::vector<limb> z(4096), d(64, 0x9e3779b97f4a7c15ull);
    d.back() |= limb(1) << 63;
    struct c { const char *fn; int64_t ex, k; };
    for (c t : {c{"expm1", -120, 450}, c{"expm1", -100, 400}, c{"expm1", -134, 402}, c{"sinh", -134, 400}, c{"expm1", -60, 200}}) {
        const fx x{d.data(), t.ex, 64};
        const bool sh = t.fn[0] == 's';
        const int64_t top = sh ? fp::sinh_top(x) : fp::expm1_top(x), l = 64 * (top - t.k) + 2;
        const pid_t p = fork();
        if (!p) {
            fxr r{};
            const status st = sh ? fp::sinh(e, r, z.data(), x, l) : fp::expm1(e, r, z.data(), x, l);
            _exit(st.ok() ? 0 : 1);
        }
        int s = 0;
        waitpid(p, &s, 0);
        std::printf("%s x = 0.9.. B^%lld, k %lld: expm1_need %lld, exp_need %lld, tiny %d -> %s\n", t.fn, (long long)t.ex,
                    (long long)t.k, (long long)fp::expm1_need(x, l), (long long)fp::exp_need(x, l), int(fp::expm1_tiny(x, l)),
                    WIFSIGNALED(s) ? (WTERMSIG(s) == SIGSEGV ? "SIGSEGV" : "signal") : WEXITSTATUS(s) ? "status error" : "ok");
    }
}
