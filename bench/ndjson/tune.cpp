// SPDX-License-Identifier: LGPL-3.0-or-later
// The tuner as a program (plan/tune.hpp): measures this machine and writes a tuning blob that
// tuning_load installs; prints every measured item as NDJSON for bh.
//   tune run OUT.bin [rounds=R] [sample=US] [nofold]   measure (about 2-3 s on one core), write the
//                               blob; nofold: no fold candidates (a reference table, same vocabulary)
//   tune show BLOB              the intervals and short-side bounds of a blob, as text
// The library's default tables are such a blob from the reference machine, timed under bh
// (bench/rules/tuning-<date>.bin, tools/gen_tuning_default.py).
#include "plan/tune.hpp"
#include "plan/tuning.hpp"
#include "region/region.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

const char *recipe_name(sbn4::core::pq16::Recipe r) {
    return r == sbn4::core::pq16::Recipe::PfaPQ ? "pfa" : r == sbn4::core::pq16::Recipe::CooleyTukeyPQ ? "ct" : "rac";
}

void shape_name(char *out, size_t n, sbn4::core::pq16_shape s) {
    std::snprintf(out, n, "%s-%u%c-M%u-%u", recipe_name(s.recipe), s.bits, s.balanced ? 'b' : 'u', s.radix, s.nfull);
}

void report(void *, const sbn4::plan::tune_sample &x) {
    using sbn4::plan::tune_kind;
    char ver[64];
    const char *op = x.kind == tune_kind::small ? "tune-short"
                     : x.kind == tune_kind::mullo ? (x.square ? "tune-sqrlo" : "tune-mullo")
                     : x.square ? "tune-sqr" : "tune-mul";
    if (x.kind == tune_kind::pq16 || x.kind == tune_kind::fold) {
        shape_name(ver, sizeof ver, x.shape);
        if (x.kind == tune_kind::fold) std::strncat(ver, x.role ? "-probe" : "-ring", sizeof ver - std::strlen(ver) - 1);
    } else if (x.kind == tune_kind::mullo) {
        const auto m = sbn4::plan::mullo_method(x.lo.method);
        if (m == sbn4::plan::mullo_method::mulders) std::snprintf(ver, sizeof ver, "mulders-%u", unsigned(x.lo.beta));
        else std::snprintf(ver, sizeof ver, "%s", m == sbn4::plan::mullo_method::u52 ? "u52-low" : "full");
    } else
        std::snprintf(ver, sizeof ver, "%s", x.kind == tune_kind::u52 ? "u52" : x.kind == tune_kind::ntt48 ? "ntt48" : "small");
    std::printf("{\"t\":\"m\",\"s\":\"%s.%s\",\"mode\":\"hot\",\"a\":{\"op\":\"%s\",\"lib\":\"libsbn/diag\",\"ver\":\"%s\"},"
                "\"x\":[%llu,%llu],\"ns\":%.4f,\"clk\":\"wall\",\"reps\":[",
                op, ver, op, ver, (unsigned long long)x.an, (unsigned long long)x.bn, x.ns);
    for (unsigned i = 0; i < x.nreps; ++i) std::printf("%s%.4f", i ? "," : "", x.reps[i]);
    std::printf("]}\n");
}

std::string machine() {
    FILE *f = std::fopen("/proc/cpuinfo", "r");
    char line[512];
    std::string m = "unknown";
    while (f && std::fgets(line, sizeof line, f))
        if (!std::strncmp(line, "model name", 10)) {
            const char *c = std::strchr(line, ':');
            if (c) m = c + 2;
            if (!m.empty() && m.back() == '\n') m.pop_back();
            break;
        }
    if (f) std::fclose(f);
    return m;
}

void show_route(const char *name, const sbn4::plan::tune_route &r) {
    using sbn4::plan::tune_tier;
    const auto &t = r.total;
    std::printf("%s: from total %u, %u intervals, %u index classes\n", name, r.first_total, unsigned(t.count), unsigned(t.len));
    uint64_t lo = r.first_total;
    for (uint32_t i = 0; i < t.count; ++i) {
        const auto &e = t.data[i];
        char what[64];
        if (tune_tier(e.tier) == tune_tier::pq16) shape_name(what, sizeof what, sbn4::plan::tune_shape(e));
        else if (tune_tier(e.tier) == tune_tier::pq16_fold) {
            char sh[48];
            shape_name(sh, sizeof sh, sbn4::plan::tune_shape(e));
            std::snprintf(what, sizeof what, "fold %s (ring %zu)", sh, sbn4::core::pq16_ring_limbs(sbn4::plan::tune_shape(e)));
        }
        else std::snprintf(what, sizeof what, "%s", tune_tier(e.tier) == tune_tier::u52 ? "u52" : tune_tier(e.tier) == tune_tier::ntt48 ? "ntt48" : "small");
        if (t.key[i] == UINT32_MAX) std::printf("  %8llu ..          %s\n", (unsigned long long)lo, what);
        else std::printf("  %8llu .. %8llu %s\n", (unsigned long long)lo, (unsigned long long)t.key[i], what);
        lo = t.key[i] + 1;
    }
    const auto &s = r.short_side;
    std::printf("  short side (longer side .. bound):");
    for (uint32_t i = 0; i < s.count; ++i) {
        if (s.key[i] == UINT32_MAX) std::printf(" ..: %u", s.data[i]);
        else std::printf(" ..%llu: %u", (unsigned long long)s.key[i], s.data[i]);
    }
    std::printf("\n");
}

void show_mullo(const char *name, const sbn4::plan::mullo_table &t) {
    std::printf("%s: %u intervals by k:", name, unsigned(t.count));
    uint64_t lo = 1;
    for (uint32_t i = 0; i < t.count; ++i) {
        const auto &e = t.data[i];
        const auto m = sbn4::plan::mullo_method(e.method);
        char what[32];
        if (m == sbn4::plan::mullo_method::mulders) std::snprintf(what, sizeof what, "mulders %u%%", unsigned(e.beta));
        else std::snprintf(what, sizeof what, "%s", m == sbn4::plan::mullo_method::u52 ? "u52 low" : "full");
        if (t.key[i] == UINT32_MAX) std::printf(" %llu..: %s", (unsigned long long)lo, what);
        else std::printf(" %llu..%u: %s;", (unsigned long long)lo, t.key[i], what);
        lo = uint64_t(t.key[i]) + 1;
    }
    std::printf("\n");
}

}  // namespace

int main(int argc, char **argv) {
    if (argc >= 3 && !std::strcmp(argv[1], "show")) {
        FILE *f = std::fopen(argv[2], "rb");
        if (!f) return 2;
        std::vector<uint64_t> buf(1 << 17);
        const size_t n = std::fread(buf.data(), 1, buf.size() * 8, f);
        std::fclose(f);
        std::vector<uint64_t> mem(1 << 17);
        sbn4::frame tables(mem.data(), mem.size() * 8);
        const sbn4::plan::tuning *t = nullptr;
        const sbn4::status s = sbn4::plan::tuning_install(tables, buf.data(), n, t);
        if (!s.ok()) {
            std::fprintf(stderr, "tune show: blob refused (code %u)\n", unsigned(s.c));
            return 1;
        }
        show_route("mul", t->mul);
        show_route("sqr", t->sqr);
        show_mullo("mullo", t->mullo);
        show_mullo("sqrlo", t->sqrlo);
        return 0;
    }
    if (argc < 3 || std::strcmp(argv[1], "run")) {
        std::fprintf(stderr, "usage: tune run OUT.bin [rounds=R] [sample=US] [calls=K] [nofold] [mullofull] [norac] | tune show BLOB\n");
        return 2;
    }
    sbn4::region reg;
    sbn4::region_options opt;
    opt.bytes = uint64_t(4) << 30;   // address space; pages commit on demand
    if (!reg.create(opt).ok()) return 2;
    sbn4::plan::tune_options o;
    for (int i = 3; i < argc; ++i) {   // rounds=R, sample=US, nofold
        if (!std::strncmp(argv[i], "rounds=", 7)) o.rounds = unsigned(std::strtoul(argv[i] + 7, nullptr, 10));
        else if (!std::strncmp(argv[i], "sample=", 7)) o.sample_ns = 1e3 * std::strtod(argv[i] + 7, nullptr);
        else if (!std::strncmp(argv[i], "calls=", 6)) o.min_calls = unsigned(std::strtoul(argv[i] + 6, nullptr, 10));
        else if (!std::strcmp(argv[i], "nofold")) o.fold = false;
        else if (!std::strcmp(argv[i], "mullofull")) o.mullo_kernels = false;
        else if (!std::strcmp(argv[i], "norac")) o.right_angle = false;
        else {
            std::fprintf(stderr, "tune: unknown option %s\n", argv[i]);
            return 2;
        }
    }
    std::printf("{\"t\":\"run\",\"bench\":\"tune\",\"harness\":\"v4-tune-3\",\"dims\":[\"an\",\"bn\"],\"units\":{},"
                "\"modes\":{\"hot\":\"plan::tune items in turn: PQ16 shapes at capacity (tables prepared then mul_pq16), "
                "fold shapes at their ring (mul_folded, k = 0) and the fold correction C(k) (mullo k x k plus the assembly) "
                "on the 1/16-octave grid of k, u52 and NTT48 on the 1/16-octave grid, the small dispatch for short sides; "
                "%u rounds of about %.0f us; median ns per call\"}}\n", o.rounds, o.sample_ns / 1e3);
    std::vector<uint64_t> out(1 << 16);
    size_t bytes = 0;
    const std::string m = machine();
    const sbn4::status s = sbn4::plan::tune(reg.stack(), o, m.c_str(), out.data(), out.size() * 8, bytes, report, nullptr);
    if (!s.ok()) {
        std::fprintf(stderr, "tune: failed (code %u, needed %llu)\n", unsigned(s.c), (unsigned long long)s.needed);
        return 1;
    }
    FILE *f = std::fopen(argv[2], "wb");
    if (!f || std::fwrite(out.data(), 1, bytes, f) != bytes || std::fclose(f)) return 1;
    std::printf("{\"t\":\"end\"}\n");
    std::fprintf(stderr, "tune: wrote %zu bytes to %s\n", bytes, argv[2]);
    return 0;
}
