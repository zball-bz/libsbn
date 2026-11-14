// R1b (README.md here, D): the S kernel's expm1 called directly where exp_need is 0 (x = -64 B, x.e = 2: e^x below
// every grid) and expm1_need is large (B^k - 1 units): the old wrapper's requirement (exp_need <= 512 suffices) admits it,
// the new one (core::fp::expm1_s_tier) does not. expm1_need 300 and 2e6 (minus one's alloca of k + 2 limbs), each in a
// non-dumpable child.
#include "core/fp/kernel.hpp"
#include <cstdio>
#include <cstring>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
using namespace sbn4;
using fp::fx;
using fp::fxr;
using fp::limb;
int main() {
    static limb d[2] = {0, 64};
    const fx x{d, 2, 2 | fp::sign_bit};
    for (int64_t k : {int64_t(300), int64_t(2000000)}) {
        const int64_t l = -64 * k + 2;
        std::printf("expm1_need %lld, exp_need %lld: old requirement %d, new %d -> ", (long long)fp::expm1_need(x, l),
                    (long long)fp::exp_need(x, l), int(fp::exp_need(x, l) <= 512), int(core::fp::expm1_s_tier(x, l)));
        std::fflush(stdout);
        const pid_t p = fork();
        if (!p) {
            prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
            std::vector<limb> z(size_t(k) + 8);
            const fxr r = sbn4_fp_expm1(z.data(), &x, l);
            _exit(fp::len(r.ns) == k ? 0 : 1);
        }
        int st = 0;
        waitpid(p, &st, 0);
        std::printf("%s\n", WIFSIGNALED(st) ? sigabbrev_np(WTERMSIG(st)) : WEXITSTATUS(st) ? "wrong length" : "returned (B^k - 1 units)");
    }
}
