// the middle-product tables' last entries per width class (serial and 2, 4, 8, 16)
#include "plan/tuning.hpp"
#include <cstdio>
using namespace sbn4::plan;
int main() {
    const tuning &t = default_tuning();
    const char *tn[] = {"small", "pq16_ring", "ntt48_ring", "full", "ntt48_middle", "ntt48_middle_bailey", "pq16_fold", "?", "?"};
    for (int w : {1, 2, 4, 8, 16}) {
        const mulmid_route *r = w == 1 ? &t.mulmid : nullptr;
        if (w > 1) { const int i = mulmid_width_index(unsigned(w)); r = i >= 0 ? &t.mulmid_w[i] : nullptr; }
        if (!r || !r->key.count) { printf("w%d: no table\n", w); continue; }
        printf("w%d: %u keys, first %u; last entries:", w, r->key.count, r->first_key);
        for (unsigned i = r->key.count > 8 ? r->key.count - 8 : 0; i < r->key.count; ++i)
            printf(" [%u: %s np%u w%u]", r->key.key[i], tn[r->key.data[i].tier < 7 ? r->key.data[i].tier : 7], r->key.data[i].np, r->key.data[i].width);
        printf("\n");
    }
}
