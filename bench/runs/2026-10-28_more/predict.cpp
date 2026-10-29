// The cost planner's predictions against the measured loop (owner 2026-10-28, folded chunks): per listed an x bn and
// per tuning blob, the planner's choice (route_mul: the envelope shape, the chunks, folded or not), its predicted cost
// (F + q A, a folded chunk base + the short product's line) and the route by the total's line; measured: the one-call
// path (mul_fresh) with that blob, the blocked loop on its choice (mul_blocked_on), the route by the total.
// usage: predict R A.bin B.bin an:bn ...
#include "core/pq16.hpp"
#include "gen/pq16_envelope.hpp"
#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <vector>

using namespace sbn4;
using namespace sbn4::plan;
using core::limb;

static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static unsigned R = 7;

template <class F> double timed(F &&call) {
    call();
    double t0 = now();
    call();
    const size_t k = std::max<size_t>(1, size_t(1e5 / std::max(now() - t0, 1.0)));
    double v[32];
    for (unsigned r = 0; r < R; ++r) {
        call();
        t0 = now();
        for (size_t i = 0; i < k; ++i) call();
        v[r] = (now() - t0) / double(k);
    }
    std::sort(v, v + R);
    return v[R / 2];
}

static core::pq16_shape shape_of(unsigned i) {
    const auto &g = gen::pq16_envelope_worst[i];
    return {g.nfull, g.branch, g.radix, false, core::pq16::Recipe(g.recipe), g.bits, g.balanced};
}

int main(int argc, char **argv) {
    if (argc < 5) return 2;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(3, &cs);
    sched_setaffinity(0, sizeof cs, &cs);
    R = std::min(31u, unsigned(std::atoi(argv[1])));
    region reg;
    region_options o;
    o.bytes = uint64_t(3) << 30;
    if (!reg.create(o).ok()) return 1;
    const exec e = reg.exec();
    std::vector<uint64_t> tbuf(1 << 17), sbuf(1 << 17);
    frame tf(tbuf.data(), tbuf.size() * 8), sf(sbuf.data(), sbuf.size() * 8);
    const tuning *T[2] = {};
    for (int k = 0; k < 2; ++k)
        if (!tuning_load(tf, sf, argv[2 + k], T[k]).ok()) return 1;
    tuning W = *T[1];
    W.unbal = {};
    for (auto &w : W.unbal_w) w = {};
    W.bcost = {};
    const size_t amax = size_t(1) << 22, bmax = size_t(1) << 21;
    std::vector<limb> A(amax), B(bmax), Rr(amax + bmax + 64);
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (auto &v : A) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
    for (auto &v : B) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
    std::printf("an\tbn\tblob\tL\tq\tc\tfold\tP\tPW\tfresh\tloop\tW\n");
    for (int ai = 4; ai < argc; ++ai) {
        size_t an = 0, bn = 0;
        if (std::sscanf(argv[ai], "%zu:%zu", &an, &bn) != 2 || an > amax || bn > bmax) continue;
        const double tw = timed([&] { (void)mul_fresh(e, Rr.data(), A.data(), an, B.data(), bn, false, W); });
        for (int k = 0; k < 2; ++k) {
            const tuning &t = *T[k];
            const blocked_costs &bc = t.bcost;
            unbal_entry u{};
            const mul_tier tier = route_mul(an, bn, false, t, nullptr, 1, &u);
            const cost_line &wl = query(bc.total, uint64_t(an) + bn);
            const double pw = double(wl.base) + double(wl.per_limb) * double(an + bn);
            const double fresh = timed([&] { (void)mul_fresh(e, Rr.data(), A.data(), an, B.data(), bn, false, t); });
            if (tier != mul_tier::blocked || u.m) {
                std::printf("%zu\t%zu\t%d\t-\t-\t-\t-\t-\t%.0f\t%.0f\t-\t%.0f\n", an, bn, k, pw, fresh, tw);
                continue;
            }
            if (unbal_kernel(u.kernel) == unbal_kernel::ntt48) {   // NTT48 chunks: the row's interpolated costs
                const size_t q = u.ratio16 >> 8, c = (an + q - 1) / q;
                const blocked_ntt_row &row = bc.ntt[query(bc.ntt_row, bn)];
                const double x = double(c) / double(bn), lx = 2 * std::log2(x);
                const unsigned j = unsigned(lx);
                const double f = lx - j, a = row.apply[j] + (j + 1 < blocked_ntt_ratios ? f * (row.apply[j + 1] - row.apply[j]) : 0),
                             g = row.forward[j] + (j + 1 < blocked_ntt_ratios ? f * (row.forward[j + 1] - row.forward[j]) : 0);
                const double P = g * double(c + bn) + double(q) * a * double(c);
                const double loop = timed([&] { (void)mul_blocked_ntt48_on(e, Rr.data(), A.data(), an, B.data(), bn, q, t); });
                std::printf("%zu\t%zu\t%d\tntt\t%zu\t%zu\t-\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\n", an, bn, k, q, c, P, pw, fresh, loop, tw);
                continue;
            }
            const unsigned i = u.ratio16 & 255;
            const size_t q = u.ratio16 >> 8, c = (an + q - 1) / q;
            const core::pq16_shape s = shape_of(i);
            const uint64_t L = core::pq16_ring_limbs(s);
            double a = bc.shape[i].apply_ns;
            uint64_t kk = 0;
            if (bc.fold && c + bn > L) {
                kk = c + bn - L;
                const cost_line &m = query(bc.mullo, kk);
                a = bc.fold[i].base_ns + std::max(0.0, double(m.base) + double(m.per_limb) * double(kk));
            }
            const double P = bc.shape[i].forward_ns + double(q) * a;
            const double loop = timed([&] { (void)mul_blocked_on(e, Rr.data(), A.data(), an, B.data(), bn, s, q, t); });
            std::printf("%zu\t%zu\t%d\t%llu\t%zu\t%zu\t%llu\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\n", an, bn, k, (unsigned long long)L,
                        q, c, (unsigned long long)kk, P, pw, fresh, loop, tw);
        }
        std::fflush(stdout);
    }
    return 0;
}
