// R2 identity probe (README.md here): every tier C entry through its one call or plan, as tests/gate/worker_stack_gate.cpp
// runs it (its runners, included below: the same operands, sizes and queries, made with the team's width), on a region's
// exec alone (w 1) and on teams of 2, 4, 8, 16 ranks (IDENT_CPUS: their CPUs in rank order; the caller pinned to the
// first). Before each run the outputs (out1, out2, text) are set to a pattern; after it one line "entry w n : hash" of all
// three. Compiled with each tree's headers, linked with its library; cmp.py compares the two outputs line by line.
#define main wsg_main
#include "../../../tests/gate/worker_stack_gate.cpp"
#undef main
#include <cstdlib>

namespace {
uint64_t fnv(const void *p, size_t n, uint64_t h) {
    const unsigned char *b = static_cast<const unsigned char *>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}
}  // namespace

int main(int argc, char **argv) {
    std::vector<unsigned> widths;
    for (int i = 1; i < argc; ++i) widths.push_back(unsigned(std::atoi(argv[i])));
    if (widths.empty()) widths = {1, 2, 4, 8, 16};
    if (const char *order = std::getenv("IDENT_CPUS")) {
        for (const char *p = order; *p;) {
            allowed.push_back(int(std::strtol(p, const_cast<char **>(&p), 10)));
            if (*p == ',') ++p;
        }
    } else {
        cpu_set_t s;
        if (sched_getaffinity(0, sizeof s, &s) == 0)
            for (int i = 0; i < CPU_SETSIZE; ++i)
                if (CPU_ISSET(i, &s)) allowed.push_back(i);
    }
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(allowed[0], &self);
    sched_setaffinity(0, sizeof self, &self);
    const std::vector<runner> rs = runners();
    size_t top = 0;
    for (const runner &r : rs) top = std::max(top, r.gate_max);
    sizes_for(std::max<size_t>(top, 1 << 17));
    sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(4) << 30;
    if (!reg.create(o).ok()) return 2;
    for (const unsigned w : widths) {
        std::vector<int> cpus = team_cpus(w);
        sbn4::team_options to;
        to.cpus = cpus.data();
        to.width = w;
        std::vector<uint8_t> store(w > 1 ? sbn4::team_storage_bytes(to) : 0);
        sbn4::team *t = nullptr;
        if (w > 1 && !sbn4::team_prepare(&t, to, store.data(), store.size()).ok()) return 3;
        const sbn4::exec e{reg.stack(), sbn4::team_all(t)};
        E = &e;
        for (const runner &r : rs)
            for (double s = 1; s <= double(r.gate_max) * 1.0001; s *= 1.41421356237) {
                const size_t n = size_t(s + 0.5);
                const made m = r.make(n, w);
                if (!m.run) continue;
                std::fill(out1.begin(), out1.end(), 0x5a5a5a5a5a5a5a5aull);
                std::fill(out2.begin(), out2.end(), 0xa5a5a5a5a5a5a5a5ull);
                std::fill(text.begin(), text.end(), uint8_t(0x3c));
                m.run();
                uint64_t h = 0xcbf29ce484222325ull;
                h = fnv(out1.data(), out1.size() * 8, h);
                h = fnv(out2.data(), out2.size() * 8, h);
                h = fnv(text.data(), text.size(), h);
                std::printf("%s w %u n %zu : %016llx\n", r.name, w, n, (unsigned long long)h);
            }
        sbn4::team_destroy(t);
    }
    return 0;
}
