#include "plan/fexp_parts.hpp"
#include <cstdio>
using namespace sbn4;
using namespace sbn4::plan;
using namespace sbn4::plan::fparts;
struct fr {
    static constexpr int NT = 1, NW = 2, NW_TAIL = 2, NO = 2, NBUF = 3;
    static constexpr bool LEAN_MERGE = true;
    static uint64_t merge_bytes(uint64_t, uint64_t) noexcept { return 0; }
};
int main() {
    for (int64_t k : {182000, 1830000}) {
        const int64_t Wd = k + 2, cap = Wd + 3;
        const double V = 8.0 * double(Wd);
        geo g{};
        g.k = k; g.Wd = Wd; g.cap = cap; g.WF = Wd; g.pm = 1;
        g.arena = arena_of(Wd, cap);
        g.arena_leaf = arena_of(Wd, cap, true, true);
        g.table = arena_table_of(Wd, cap);
        g.arena_fork = arena_of(Wd, cap, false, false, false); g.arena_fork_leaf = arena_of(Wd, cap, true, false, false);
        std::printf("fork %.2f fork_leaf %.2f V\n", 8.0 * g.arena_fork / V, 8.0 * g.arena_fork_leaf / V);
        std::printf("table %.2f V\n", 8.0 * g.table / V);
        for (unsigned lw : {1u, 2u, 4u, 8u}) {
            part_quote<fr> q{g, default_tuning(), lw};
            std::printf("k %lld lw %u: bufs %.1f bufs_leaf %.1f\n", (long long)k, lw, q.bufs() / V, q.bufs_leaf() / V);
            for (unsigned w = 1; w <= 16; ++w) {
                uint64_t pr = 0; unsigned am = 0;
                for (unsigned a = lw; a + lw <= w; a += lw) if (q.part(a) + q.part(w - a) > pr) pr = q.part(a) + q.part(w - a), am = a;
                std::printf("  w %2u: part %6.1f  bnode %6.1f  bchild %6.1f  slot %5.1f | onechunk %6.1f split %6.1f (worst a=%u: %6.1f)\n", w,
                            q.part(w) / V, q.bnode(w) / V, w >= 2 ? q.bchild(w) / V : 0.0, q.slot_at(w) / V,
                            q.one(w) / V, (q.prod() + 2 * fr::NO * q.out() + std::max(pr, q.slot_at(w))) / V, am, pr / V);
            }
            std::printf("  chunks_bytes(16) %.1f V\n", chunks_bytes<fr>(g, default_tuning(), 16, lw) / V);
        }
    }
}
