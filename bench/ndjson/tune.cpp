// SPDX-License-Identifier: LGPL-3.0-or-later
// The tuner as a program (plan/tune.hpp): measures this machine and writes a tuning blob that
// tuning_load installs; prints every measured item as NDJSON for bh.
//   tune run OUT.bin [rounds=R] [sample=US] [nofold] [cpus=LIST]   measure (about 2-3 s on one core), write the
//                               blob; nofold: no fold candidates (a reference table, same vocabulary); cpus: a
//                               team on these CPUs in rank order (the first the caller's, which the tuner pins), and
//                               the routes of each width within it (plan/tune.hpp)
//   tune merge BASE NEW OUT [routes|lows]   OUT: BASE with the width routes and width short-product tables of NEW
//   tune merge BASE NEW OUT midw            OUT: BASE with the middle product's width classes of NEW (their short
//                                           sides BASE's serial one, as the tuner builds them)
//                               (BASE's own dropped; routes / lows: only those of NEW, the others stay BASE's);
//                               the serial routes and short products stay BASE's
//   tune show BLOB              the intervals and short-side bounds of a blob, as text
//   tune fp BASE OUT.bin [rounds=R] [sample=US] [ops=LIST]   the fp operations' routes measured alone (plan/tune.hpp
//                               tune_fp; ops: of mul, sqr, inv, rsqrt, div, sqrt, default mul,sqr), written with every other
//                               table of BASE; div and sqrt run on BASE's inv and rsqrt routes
//                               (a blob, or 'default': the library's own)
//   tune unbal BASE OUT.bin [rounds=R] [sample=US] [cpus=LIST] [width=W]   the unbalanced products' routes measured
//                               alone (plan/tune.hpp tune_unbal), serially and at each width within the team (width=W:
//                               only that width's, 1 the serial one; rows_to=B: only the rows up to bn B, BASE's
//                               above; rows_from=B: only the rows reaching bn B, BASE's below; coarse: PQ16 rows of one
//                               band from the coarse ratio grid, no ratio bands), written with BASE's other tables
//   tune short BASE OUT.bin [rounds=R] [sample=US]   the mul route's short-side bounds measured alone (plan/tune.hpp
//                               tune_short: the small dispatch against the route by the total on each shape), written
//                               with BASE's other tables
//   tune mulmid BASE OUT.bin [rounds=R] [sample=US] [cpus=LIST] [middle_lo=K] [short]   the middle product's routes
//                               measured alone (middle_lo: the NTT48 middle recipe only from key K, a reference table;
//                               short: only the S tier's short-side and narrow-window bounds, against BASE's routes)
//                               (plan/tune.hpp tune_mulmid), written with every other table of BASE (a blob, or
//                               'default': the library's own)
// The library's default tables are such a blob from the reference machine, timed under bh
// (bench/rules/tuning-<date>.bin, tools/gen_tuning_default.py).
#include "gen/pq16_envelope.hpp"
#include "plan/tune.hpp"
#include "plan/tuning.hpp"
#include "region/region.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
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
    if (x.kind == tune_kind::unbal) {   // op tune-unbal[-wN], ver the candidate (whole: the route by the total), x [an, bn]
        static const char *kernel[] = {"none", "rows", "u52", "pq16", "ntt48"};
        char op[32];
        std::snprintf(op, sizeof op, "tune-unbal%s", x.width == 2 ? "-w2" : x.width == 4 ? "-w4" : x.width == 8 ? "-w8" : x.width == 16 ? "-w16" : "");
        if (!x.role) std::snprintf(ver, sizeof ver, "whole");
        else std::snprintf(ver, sizeof ver, "%s-m%u%s", kernel[(x.role >> 4) & 7], 1u << (x.role & 7), x.role & 8 ? "-team" : "");
        std::printf("{\"t\":\"m\",\"s\":\"%s.%s\",\"mode\":\"hot\",\"a\":{\"op\":\"%s\",\"lib\":\"libsbn/diag\",\"ver\":\"%s\"},"
                    "\"x\":[%llu,%llu],\"ns\":%.4f,\"clk\":\"wall\",\"reps\":[",
                    op, ver, op, ver, (unsigned long long)x.an, (unsigned long long)x.bn, x.ns);
        for (unsigned i = 0; i < x.nreps; ++i) std::printf("%s%.4f", i ? "," : "", x.reps[i]);
        std::printf("]}\n");
        return;
    }
    if (x.kind == tune_kind::cost) {   // op tune-cost, ver the shape and chunks (folded: -fqN; whole: the route by the total;
                                       // mullo: the k x k short product), x [an, bn]
        if (x.role == 1) std::snprintf(ver, sizeof ver, "whole");
        else if (x.role == 3) std::snprintf(ver, sizeof ver, "mullo");
        else if (x.role == 4) std::snprintf(ver, sizeof ver, "ntt48-q%u", unsigned(x.np));
        else if (x.role == 7) std::snprintf(ver, sizeof ver, "whole-w%u", unsigned(x.width));
        else {
            shape_name(ver, sizeof ver, x.shape);
            const size_t n = std::strlen(ver);
            if (x.role >= 5)   // on a team: whole chunks per rank (c) or each chunk's product on the team (p)
                std::snprintf(ver + n, sizeof ver - n, "-w%u%sq%u", unsigned(x.width), x.role == 6 ? "p" : "c", unsigned(x.np));
            else std::snprintf(ver + n, sizeof ver - n, "-%sq%u", x.role == 2 ? "f" : "", unsigned(x.np));
        }
        std::printf("{\"t\":\"m\",\"s\":\"tune-cost.%s\",\"mode\":\"hot\",\"a\":{\"op\":\"tune-cost\",\"lib\":\"libsbn/diag\",\"ver\":\"%s\"},"
                    "\"x\":[%llu,%llu],\"ns\":%.4f,\"clk\":\"wall\",\"reps\":[",
                    ver, ver, (unsigned long long)x.an, (unsigned long long)x.bn, x.ns);
        for (unsigned i = 0; i < x.nreps; ++i) std::printf("%s%.4f", i ? "," : "", x.reps[i]);
        std::printf("]}\n");
        return;
    }
    if (x.kind >= tune_kind::fp_mul) {   // op tune-fmul / tune-fsqr / tune-inv / tune-rsqrt / tune-fdiv / tune-fsqrt, ver the method
        const char *ops[] = {"tune-fmul", "tune-fsqr", "tune-inv", "tune-rsqrt", "tune-fdiv", "tune-fsqrt"};
        const char *op = ops[unsigned(x.kind) - unsigned(tune_kind::fp_mul)];
        const char *m = x.role == 0 ? "s-kernel" : x.role == 1 ? "full" : x.role == 2 ? "middle" : x.role == 3 ? "newton"
                      : x.role == 4 ? "km" : x.role == 5 ? "halley" : x.role == 6 ? "km-root" : x.role == 7 ? "newton-spec"
                      : "km-spec";
        std::printf("{\"t\":\"m\",\"s\":\"%s.%s\",\"mode\":\"hot\",\"a\":{\"op\":\"%s\",\"lib\":\"libsbn/diag\",\"ver\":\"%s\"},"
                    "\"x\":[%llu],\"ns\":%.4f,\"clk\":\"wall\",\"reps\":[",
                    op, m, op, m, (unsigned long long)x.an, x.ns);
        for (unsigned i = 0; i < x.nreps; ++i) std::printf("%s%.4f", i ? "," : "", x.reps[i]);
        std::printf("]}\n");
        return;
    }
    if (x.kind >= tune_kind::mid_small) {   // the middle product's candidates: op tune-mulmid[-wN][-short-bn|-short-len]
        char op[48];
        std::snprintf(op, sizeof op, "tune-mulmid%s%s", x.width > 1 ? (x.width == 2 ? "-w2" : x.width == 4 ? "-w4" : x.width == 8 ? "-w8" : "-w16") : "",
                      x.role & 2 ? "-short-bn" : x.role & 4 ? "-short-len" : x.role & 16 ? "-short-ref" : "");
        if (x.kind == tune_kind::mid_small) std::snprintf(ver, sizeof ver, "%s", x.role & 1 ? "u52" : "basecase");
        else if (x.kind == tune_kind::mid_pq16) {
            shape_name(ver, sizeof ver, x.shape);
            std::strncat(ver, "-ring", sizeof ver - std::strlen(ver) - 1);
        } else if (x.kind == tune_kind::mid_pq16f) {
            shape_name(ver, sizeof ver, x.shape);
            std::strncat(ver, "-fold", sizeof ver - std::strlen(ver) - 1);
        } else if (x.kind == tune_kind::mid_ntt48) std::snprintf(ver, sizeof ver, "ntt48-np%u-ring", unsigned(x.np));
        else if (x.kind == tune_kind::mid_ntt48m) std::snprintf(ver, sizeof ver, "ntt48-np%u-middle", unsigned(x.np));
        else if (x.kind == tune_kind::mid_ntt48mb) std::snprintf(ver, sizeof ver, "ntt48-np%u-middle-bailey", unsigned(x.np));
        else std::snprintf(ver, sizeof ver, "%s", x.role & 16 ? "route" : "full");
        std::printf("{\"t\":\"m\",\"s\":\"%s.%s\",\"mode\":\"hot\",\"a\":{\"op\":\"%s\",\"lib\":\"libsbn/diag\",\"ver\":\"%s\"},"
                    "\"x\":[%llu,%llu],\"ns\":%.4f,\"clk\":\"wall\",\"reps\":[",
                    op, ver, op, ver, (unsigned long long)x.an, (unsigned long long)x.bn, x.ns);
        for (unsigned i = 0; i < x.nreps; ++i) std::printf("%s%.4f", i ? "," : "", x.reps[i]);
        std::printf("]}\n");
        return;
    }
    const char *base = x.kind == tune_kind::small ? "tune-short"
                       : x.kind == tune_kind::mullo ? (x.square ? "tune-sqrlo" : "tune-mullo")
                       : x.square ? "tune-sqr" : "tune-mul";
    char op[32];
    if (x.width > 1) std::snprintf(op, sizeof op, "%s-w%u", base, unsigned(x.width));
    else std::snprintf(op, sizeof op, "%s", base);
    if (x.kind == tune_kind::pq16 || x.kind == tune_kind::fold) {
        shape_name(ver, sizeof ver, x.shape);
        if (x.kind == tune_kind::fold) std::strncat(ver, x.role ? "-probe" : "-ring", sizeof ver - std::strlen(ver) - 1);
    } else if (x.kind == tune_kind::mullo) {
        const auto m = sbn4::plan::mullo_method(x.lo.method);
        if (m == sbn4::plan::mullo_method::mulders) std::snprintf(ver, sizeof ver, "mulders-%u", unsigned(x.lo.beta));
        else std::snprintf(ver, sizeof ver, "%s", m == sbn4::plan::mullo_method::u52 ? "u52-low" : m == sbn4::plan::mullo_method::rows ? "rows" : "full");
    } else
        std::snprintf(ver, sizeof ver, "%s", x.kind == tune_kind::u52 ? "u52" : x.kind == tune_kind::ntt48 ? "ntt48" : x.role ? "route" : "small");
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
        else std::snprintf(what, sizeof what, "%s", m == sbn4::plan::mullo_method::u52 ? "u52 low" : m == sbn4::plan::mullo_method::rows ? "rows" : "full");
        if (t.key[i] == UINT32_MAX) std::printf(" %llu..: %s", (unsigned long long)lo, what);
        else std::printf(" %llu..%u: %s;", (unsigned long long)lo, t.key[i], what);
        lo = uint64_t(t.key[i]) + 1;
    }
    std::printf("\n");
}

void show_mulmid(const char *name, const sbn4::plan::mulmid_route &r) {
    using sbn4::plan::mulmid_tune_tier;
    const auto &t = r.key;
    std::printf("%s: from key %u (an + 1), basecase band to bn %u, %u intervals\n", name, r.first_key, r.basecase_bn,
                unsigned(t.count));
    uint64_t lo = r.first_key;
    for (uint32_t i = 0; i < t.count; ++i) {
        const auto &e = t.data[i];
        char what[96];
        switch (mulmid_tune_tier(e.tier)) {
        case mulmid_tune_tier::pq16_ring: {
            char sh[48];
            shape_name(sh, sizeof sh, sbn4::plan::mulmid_shape(e));
            std::snprintf(what, sizeof what, "ring %s (%zu limbs, totals to %u)", sh,
                          sbn4::core::pq16_ring_limbs(sbn4::plan::mulmid_shape(e)), e.hi);
            break;
        }
        case mulmid_tune_tier::pq16_fold: {
            char sh[48];
            shape_name(sh, sizeof sh, sbn4::plan::mulmid_shape(e));
            std::snprintf(what, sizeof what, "ring folded %s (%zu limbs, keys to %u)", sh,
                          sbn4::core::pq16_ring_limbs(sbn4::plan::mulmid_shape(e)), e.hi);
            break;
        }
        case mulmid_tune_tier::ntt48_ring: std::snprintf(what, sizeof what, "NTT48 ring np %u", e.np); break;
        case mulmid_tune_tier::ntt48_middle: std::snprintf(what, sizeof what, "NTT48 middle np %u", e.np); break;
        case mulmid_tune_tier::ntt48_middle_bailey: std::snprintf(what, sizeof what, "NTT48 middle Bailey np %u", e.np); break;
        case mulmid_tune_tier::full: std::snprintf(what, sizeof what, "full"); break;
        default: std::snprintf(what, sizeof what, "small"); break;
        }
        if (e.width) {   // an NTT48 entry on fewer ranks than its class
            const size_t at = std::strlen(what);
            std::snprintf(what + at, sizeof what - at, " on %u ranks", unsigned(e.width));
        }
        if (t.key[i] == UINT32_MAX) std::printf("  %8llu ..          %s\n", (unsigned long long)lo, what);
        else std::printf("  %8llu .. %8llu %s\n", (unsigned long long)lo, (unsigned long long)t.key[i], what);
        lo = t.key[i] + 1;
    }
    for (int w = 0; w < 2; ++w) {
        const auto &s = w ? r.short_window : r.short_side;
        std::printf(w ? "  narrow window (bn .. bound):" : "  short bn (len .. bound):");
        for (uint32_t i = 0; i < s.count; ++i) {
            if (s.key[i] == UINT32_MAX) std::printf(" ..: %u", s.data[i]);
            else std::printf(" ..%llu: %u", (unsigned long long)s.key[i], s.data[i]);
        }
        std::printf("\n");
    }
}

// Installs the blob at path into `tables` (buf holds it); null when unreadable or refused.
const sbn4::plan::tuning *load(const char *path, std::vector<uint64_t> &buf, sbn4::frame &tables) {
    FILE *f = std::fopen(path, "rb");
    if (!f) return nullptr;
    buf.assign(1 << 17, 0);
    const size_t n = std::fread(buf.data(), 1, buf.size() * 8, f);
    std::fclose(f);
    const sbn4::plan::tuning *t = nullptr;
    const sbn4::status s = sbn4::plan::tuning_install(tables, buf.data(), n, t);
    if (!s.ok()) std::fprintf(stderr, "tune: %s refused (code %u)\n", path, unsigned(s.c));
    return s.ok() ? t : nullptr;
}

}  // namespace

int main(int argc, char **argv) {
    std::vector<uint64_t> mem(1 << 18);
    sbn4::frame tables(mem.data(), mem.size() * 8);
    if (argc >= 3 && !std::strcmp(argv[1], "show")) {
        std::vector<uint64_t> buf;
        const sbn4::plan::tuning *t = load(argv[2], buf, tables);
        if (!t) return 1;
        show_route("mul", t->mul);
        show_route("sqr", t->sqr);
        show_mullo("mullo", t->mullo);
        show_mullo("sqrlo", t->sqrlo);
        for (unsigned w : sbn4::plan::tune_widths) {
            const int i = sbn4::plan::tune_width_index(w);
            char name[16];
            if (!t->mul_w[i].total.count) continue;
            std::snprintf(name, sizeof name, "mul w%u", w);
            show_route(name, t->mul_w[i]);
            std::snprintf(name, sizeof name, "sqr w%u", w);
            show_route(name, t->sqr_w[i]);
        }
        for (unsigned w : sbn4::plan::tune_widths) {
            const int i = sbn4::plan::tune_width_index(w);
            char name[16];
            if (!t->mullo_w[i].count) continue;
            std::snprintf(name, sizeof name, "mullo w%u", w);
            show_mullo(name, t->mullo_w[i]);
            std::snprintf(name, sizeof name, "sqrlo w%u", w);
            show_mullo(name, t->sqrlo_w[i]);
        }
        const char *fp_names[] = {"fp mul", "fp sqr", "fp inv", "fp rsqrt", "fp div", "fp sqrt"};
        for (unsigned i = 0; i < sbn4::plan::fp_route_count; ++i) {
            const auto &r = t->fp[i];
            if (!r.key.count) continue;
            std::printf("%s: from k %u, %u intervals\n", fp_names[i], r.first_k, unsigned(r.key.count));
            uint64_t lo = r.first_k;
            for (uint32_t j = 0; j < r.key.count; ++j) {
                const unsigned m = r.key.data[j].method;
                const char *what = m == 0 ? "S kernel" : m == 1 ? "full product" : m == 2 ? "middle product" : m == 3 ? "Newton ladder"
                                 : m == 4 ? "Karp-Markstein" : m == 5 ? "Halley ladder" : m == 6 ? "Karp-Markstein on the S roots"
                                 : m == 7 ? "Newton ladder, stored spectra" : m == 8 ? "Karp-Markstein, stored spectra" : "?";
                if (r.key.key[j] == UINT32_MAX) std::printf("  %8llu ..          %s\n", (unsigned long long)lo, what);
                else std::printf("  %8llu .. %8llu %s\n", (unsigned long long)lo, (unsigned long long)r.key.key[j], what);
                lo = uint64_t(r.key.key[j]) + 1;
            }
        }
        for (unsigned i = 0; i < 5; ++i) {   // the unbalanced routes
            static const char *kernel[] = {"none", "rows", "u52", "pq16", "ntt48"};
            const auto &u = i ? t->unbal_w[i - 1] : t->unbal;
            if (!u.row.count) continue;
            std::printf("unbalanced%s: %u intervals by bn, %u further bands\n",
                        i == 1 ? " w2" : i == 2 ? " w4" : i == 3 ? " w8" : i == 4 ? " w16" : "", unsigned(u.row.count), unsigned(u.nmore));
            uint64_t lo = 1;
            for (uint32_t j = 0; j < u.row.count; ++j) {
                const auto &e = u.row.data[j];
                char what[512];
                int at = 0;
                if (e.ratio16 == UINT32_MAX) at = std::snprintf(what, sizeof what, "by the total");
                for (unsigned k = 0; e.ratio16 != UINT32_MAX && k <= e.more && at < int(sizeof what) - 64; ++k) {
                    const auto &x = k ? u.more[u.more_at[j] + k - 1] : e;
                    if (x.kernel) at += std::snprintf(what + at, sizeof what - at, "%sfrom %.4g %s m %u%s", k ? ", " : "", x.ratio16 / 16.0,
                                                      kernel[x.kernel & 7], x.m, x.team ? " (each chunk's product on the team)" : "");
                    else at += std::snprintf(what + at, sizeof what - at, ", from %.4g by the total", x.ratio16 / 16.0);
                }
                if (u.row.key[j] == UINT32_MAX) std::printf("  %8llu ..          %s\n", (unsigned long long)lo, what);
                else std::printf("  %8llu .. %8llu %s\n", (unsigned long long)lo, (unsigned long long)u.row.key[j], what);
                lo = uint64_t(u.row.key[j]) + 1;
            }
        }
        if (t->bcost.nshape) {   // the cost planner
            const auto &bc = t->bcost;
            unsigned priced = 0;
            for (unsigned i = 0; i < bc.nshape; ++i) priced += bc.shape[i].apply_ns > 0;
            unsigned folded = 0;
            for (unsigned i = 0; bc.fold && i < bc.nshape; ++i) folded += bc.fold[i].base_ns > 0;
            std::printf("blocked costs: bn %u .. %u, %u of %u shapes priced (%u folded), frontier %u intervals, holder %u, "
                        "fold holder %u, by the total %u lines, short product %u lines\n",
                        bc.bn_lo, bc.bn_hi, priced, bc.nshape, folded, unsigned(bc.frontier.count), unsigned(bc.holder.count),
                        bc.fold ? unsigned(bc.fold_holder.count) : 0u, unsigned(bc.total.count), bc.fold ? unsigned(bc.mullo.count) : 0u);
            for (const auto &w : t->bcost_w) {   // the team widths' costs
                if (!w.shape) continue;
                unsigned nr = 0, nsp = 0;
                for (unsigned i = 0; i < bc.nshape; ++i) nr += w.shape[i].round_ns > 0, nsp += w.shape[i].split_ns > 0;
                std::printf("  width %u: %u shapes in rounds, %u split, holders %u / %u, by the total %u lines\n", w.width, nr, nsp,
                            unsigned(w.round_holder.count), unsigned(w.split_holder.count), unsigned(w.total.count));
            }
            for (uint32_t j = 0; bc.ntt && j < bc.ntt_row.count; ++j) {   // the NTT48 rows: ns per chunk limb at c / bn = 2^(i/2)
                const uint32_t r = bc.ntt_row.data[j];
                if (r >= bc.nntt) continue;
                std::printf("  NTT48 row %u to bn %u (ratio %.4g):", r, bc.ntt_row.key[j], bc.ntt[r].ratio16 / 16.0);
                for (unsigned i = 0; i < sbn4::plan::blocked_ntt_ratios && bc.ntt[r].apply[i] > 0; ++i)
                    std::printf(" %.2f/%.2f", bc.ntt[r].apply[i], bc.ntt[r].forward[i]);
                std::printf("\n");
            }
            uint64_t lo = 1;
            for (uint32_t j = 0; j < bc.frontier.count; ++j) {
                const auto &f = bc.frontier.data[j];
                std::printf("  bn %8llu .. (ratio %.4g)", (unsigned long long)lo, f.ratio16 / 16.0);
                for (unsigned k = 0; k < sbn4::plan::blocked_frontier_width && f.shape[k] != 0xff; ++k) {
                    const auto &g = sbn4::gen::pq16_envelope_worst[f.shape[k]];
                    std::printf(" %u:%ub%u(A %u F %u)", g.nfull, unsigned(g.bits), unsigned(g.radix), bc.shape[f.shape[k]].apply_ns,
                                bc.shape[f.shape[k]].forward_ns);
                }
                std::printf("\n");
                lo = uint64_t(bc.frontier.key[j]) + 1;
            }
        }
        if (t->mulmid.key.count) show_mulmid("mulmid", t->mulmid);
        for (unsigned w : sbn4::plan::mulmid_widths) {
            const int i = sbn4::plan::mulmid_width_index(w);
            char name[16];
            if (!t->mulmid_w[i].key.count) continue;
            std::snprintf(name, sizeof name, "mulmid w%u", w);
            show_mulmid(name, t->mulmid_w[i]);
        }
        return 0;
    }
    if (argc >= 5 && !std::strcmp(argv[1], "merge")) {
        std::vector<uint64_t> b0, b1;
        const sbn4::plan::tuning *base = load(argv[2], b0, tables), *add = load(argv[3], b1, tables);
        if (!base || !add) return 1;
        sbn4::plan::tuning t = *base;
        const bool midw = argc >= 6 && !std::strcmp(argv[5], "midw");
        const bool routes = !midw && (argc < 6 || !std::strcmp(argv[5], "routes")),
                   lows = !midw && (argc < 6 || !std::strcmp(argv[5], "lows"));
        for (int i = 0; i < 3; ++i) {
            if (routes) t.mul_w[i] = add->mul_w[i], t.sqr_w[i] = add->sqr_w[i];
            if (lows) t.mullo_w[i] = add->mullo_w[i], t.sqrlo_w[i] = add->sqrlo_w[i];
        }
        if (midw)
            for (int i = 0; i < 4; ++i) {
                t.mulmid_w[i] = add->mulmid_w[i];
                if (t.mulmid_w[i].key.count)
                    t.mulmid_w[i].short_side = base->mulmid.short_side, t.mulmid_w[i].short_window = base->mulmid.short_window;
            }
        const char *label = reinterpret_cast<const char *>(b0.data()) + 32;   // the base's machine label
        std::vector<uint64_t> out(1 << 17);
        const size_t bytes = sbn4::plan::tuning_serialize(t, label, out.data(), out.size() * 8);
        FILE *f = std::fopen(argv[4], "wb");
        if (bytes > out.size() * 8 || !f || std::fwrite(out.data(), 1, bytes, f) != bytes || std::fclose(f)) return 1;
        std::vector<uint64_t> check;
        if (!load(argv[4], check, tables)) return 1;
        std::fprintf(stderr, "tune merge: wrote %zu bytes to %s\n", bytes, argv[4]);
        return 0;
    }
    const bool mulmid = argc >= 4 && !std::strcmp(argv[1], "mulmid"), fp = argc >= 4 && !std::strcmp(argv[1], "fp"),
               unbal = argc >= 4 && !std::strcmp(argv[1], "unbal"), shortm = argc >= 4 && !std::strcmp(argv[1], "short"),
               costs = argc >= 4 && !std::strcmp(argv[1], "costs");
    std::vector<uint64_t> base_buf;
    const sbn4::plan::tuning *base = &sbn4::plan::default_tuning();
    const bool based = mulmid || fp || unbal || shortm || costs;
    if (based && std::strcmp(argv[2], "default") && !(base = load(argv[2], base_buf, tables))) return 1;
    if (based) argv += 1, argc -= 1;   // then as run: OUT and the options
    if (argc < 3 || (std::strcmp(argv[1], "run") && !based)) {
        std::fprintf(stderr, "usage: tune run OUT.bin [rounds=R] [sample=US] [calls=K] [nofold] [mullofull] [cpus=LIST] | "
                             "tune merge BASE NEW OUT | tune show BLOB | tune mulmid BASE|default OUT.bin [options] | "
                             "tune fp BASE|default OUT.bin [options] | tune unbal BASE|default OUT.bin [options] | "
                             "tune short BASE|default OUT.bin [options] | tune costs BASE|default OUT.bin [options]\n");
        return 2;
    }
    sbn4::plan::tune_options o;
    std::vector<int> cpus;
    for (int i = 3; i < argc; ++i) {   // rounds=R, sample=US, nofold, cpus=LIST
        if (!std::strncmp(argv[i], "rounds=", 7)) o.rounds = unsigned(std::strtoul(argv[i] + 7, nullptr, 10));
        else if (!std::strncmp(argv[i], "sample=", 7)) o.sample_ns = 1e3 * std::strtod(argv[i] + 7, nullptr);
        else if (!std::strncmp(argv[i], "calls=", 6)) o.min_calls = unsigned(std::strtoul(argv[i] + 6, nullptr, 10));
        else if (!std::strcmp(argv[i], "nofold")) o.fold = false;
        else if (!std::strncmp(argv[i], "middle_lo=", 10)) o.middle_lo = std::strtoull(argv[i] + 10, nullptr, 10);
        else if (!std::strncmp(argv[i], "width=", 6)) o.unbal_width = unsigned(std::strtoul(argv[i] + 6, nullptr, 10));
        else if (!std::strncmp(argv[i], "rows_to=", 8)) o.unbal_rows_hi = std::strtoull(argv[i] + 8, nullptr, 10);
        else if (!std::strncmp(argv[i], "rows_from=", 10)) o.unbal_rows_lo = std::strtoull(argv[i] + 10, nullptr, 10);
        else if (!std::strcmp(argv[i], "coarse")) o.unbal_dense = false;
        else if (mulmid && !std::strcmp(argv[i], "short")) o.mid_short = true;
        else if (!std::strcmp(argv[i], "mullofull")) o.mullo_kernels = false;
        else if (!std::strncmp(argv[i], "ops=", 4)) {
            o.fp_ops = 0;
            const char *names[] = {"mul", "sqr", "inv", "rsqrt", "div", "sqrt"};
            for (const char *c = argv[i] + 4; *c;) {
                const char *e = std::strchr(c, ',');
                const size_t len = e ? size_t(e - c) : std::strlen(c);
                unsigned j = 0;
                while (j < 6 && (std::strlen(names[j]) != len || std::strncmp(c, names[j], len))) ++j;
                if (j == 6) {
                    std::fprintf(stderr, "tune: unknown fp operation in %s\n", argv[i]);
                    return 2;
                }
                o.fp_ops |= 1u << j;
                c = e ? e + 1 : c + len;
            }
        }
        else if (!std::strncmp(argv[i], "cpus=", 5)) {
            for (const char *c = argv[i] + 5; *c;) {
                char *e;
                cpus.push_back(int(std::strtol(c, &e, 10)));
                c = *e == ',' ? e + 1 : e;
                if (e == c && *c) break;
            }
        } else {
            std::fprintf(stderr, "tune: unknown option %s\n", argv[i]);
            return 2;
        }
    }
    sbn4::region reg;
    sbn4::region_options opt;
    opt.bytes = uint64_t(unbal || costs ? 32 : 4) << 30;   // address space; pages commit on demand
    if (cpus.size() > 1) {   // the caller runs on the first CPU (team.hpp)
        cpu_set_t self;
        CPU_ZERO(&self);
        CPU_SET(cpus[0], &self);
        if (sched_setaffinity(0, sizeof self, &self) != 0) return 2;
        opt.team.cpus = cpus.data();
        opt.team.width = unsigned(cpus.size());
    }
    if (!reg.create(opt).ok()) return 2;
    o.team = reg.exec().team;
    if (unbal)
        std::printf("{\"t\":\"run\",\"bench\":\"tune\",\"harness\":\"v4-tune-unbal-4\",\"dims\":[\"an\",\"bn\"],\"units\":{},"
                    "\"modes\":{\"hot\":\"plan::tune_unbal: per row bn (the quarter-octave grid 8..2^20) every blocked "
                    "candidate (kernel, chunk m bn, on a team its mode) forced by a one-row table at the largest ratio within an "
                    "an of 2^22, then the fastest and the route by the total (ver whole) on the ratio grid 2..4096; PQ16 rows: "
                    "at each 1/16-octave short side, the route by the total and PQ16 chunks of at most 2, 4, 8 bn on the "
                    "1/16-octave ratio grid from half the first win to 64 (the threshold within the tolerance at every larger "
                    "point, above it at most three bands of m of the least summed loss; a deciding point re-timed with twice "
                    "the rounds); the one-call path (mul_fresh), serially and at each width within the team; %u rounds "
                    "of about %.0f us; median ns per call\"}}\n", o.rounds, o.sample_ns / 1e3);
    else if (costs)
        std::printf("{\"t\":\"run\",\"bench\":\"tune\",\"harness\":\"v4-tune-cost-2\",\"dims\":[\"an\",\"bn\"],\"units\":{},"
                    "\"modes\":{\"hot\":\"plan::tune_costs: per admitted PQ16 shape its blocked loop (the tables, b's spectrum, "
                    "each chunk's application) at bn = ring / 6 with chunks at capacity, at 2 and 6 chunks (ver shape-qN), folded at total ring + ring / 16 (ver shape-fqN); the k x k short product (ver mullo, x [k, k]); per 1/2-octave row of bn from 32768 the blocked NTT48 loop at chunks of 2^(j/2) bn at 2 and 3 chunks (ver ntt48-qN); with cpus=LIST only the team widths: per shape whole chunks per rank at w and 2 w chunks (ver shape-wWcqN), each chunk's product on the team at 2 and 6 (shape-wWpqN), the route by the total on the w ranks (whole-wW); the "
                    "route by the total (ver whole: the base tables without the unbalanced routes and the short-side bound) at "
                    "both ends of each of its intervals cut at every 1/8 octave, at an = 3 bn; each at three frame layouts (ns their median, reps the last one's); the one-call path, serially; "
                    "%u rounds of about %.0f us; median ns per call\"}}\n", o.rounds, o.sample_ns / 1e3);
    else if (shortm)
        std::printf("{\"t\":\"run\",\"bench\":\"tune\",\"harness\":\"v4-tune-short-1\",\"dims\":[\"an\",\"bn\"],\"units\":{},"
                    "\"modes\":{\"hot\":\"plan::tune_short: per quarter octave of the longer side a from 128 to 2^17, the small "
                    "dispatch (ver small: u52 within its range, else the basecase rows) and the route by the total (ver route: the "
                    "base tables without the short-side bound and the unbalanced routes) on a x b, b on the grid 1..32 then every "
                    "1/16 octave to 256 (64 above the u52 range) until the small dispatch loses; the one-call path (mul_fresh), "
                    "serially; %u rounds of about %.0f us; median ns per call\"}}\n", o.rounds, o.sample_ns / 1e3);
    else if (fp)
        std::printf("{\"t\":\"run\",\"bench\":\"tune\",\"harness\":\"v4-tune-fp-2\",\"dims\":[\"k\"],\"units\":{},"
                    "\"modes\":{\"hot\":\"plan::tune_fp items in turn: fmul and fsqr on the high shape (k x k operands, k result "
                    "limbs) at every k of the 1/16-octave grid from 201 to 2^22, each method (the S kernel to 512, the full "
                    "product, fmul's middle product window); inv, rsqrt, fdiv, fsqrt of k-limb operands from 201 to 513 (the "
                    "S kernel to 512, the Newton ladder or Karp-Markstein; a second pass for ladders whose seed the new route "
                    "moves); by its plan, serial; "
                    "%u rounds of about %.0f us; median ns per call\"}}\n", o.rounds, o.sample_ns / 1e3);
    else if (mulmid && o.mid_short)
        std::printf("{\"t\":\"run\",\"bench\":\"tune\",\"harness\":\"v4-tune-mulmid-short-1\",\"dims\":[\"an\",\"bn\"],\"units\":{},"
                    "\"modes\":{\"hot\":\"plan::tune_mulmid short: per quarter octave of the longer side L from 128 to 2^17, "
                    "the S tier with a short side s (1..256, steps of at most 1.25 from 32, s L <= 2^23) as bn and as the window, "
                    "and the base route on the same shape with no S-tier bound (ver route; none where it takes the S tier); "
                    "%u rounds of about %.0f us; median ns per call\"}}\n", o.rounds, o.sample_ns / 1e3);
    else if (mulmid)
        std::printf("{\"t\":\"run\",\"bench\":\"tune\",\"harness\":\"v4-tune-mulmid-1\",\"dims\":[\"an\",\"bn\"],\"units\":{},"
                    "\"modes\":{\"hot\":\"plan::tune_mulmid items in turn: the S tier (basecase band, u52) at bn 4..64 "
                    "and on the 1/16-octave grid of keys an + 1, PQ16 minus rings at their largest Newton key, NTT48 Flat "
                    "rings once each, the full product on the 1/16-octave grid of keys, the S tier for short sides; "
                    "%u rounds of about %.0f us; median ns per call\"}}\n", o.rounds, o.sample_ns / 1e3);
    else
        std::printf("{\"t\":\"run\",\"bench\":\"tune\",\"harness\":\"v4-tune-5\",\"dims\":[\"an\",\"bn\"],\"units\":{},"
                    "\"modes\":{\"hot\":\"plan::tune items in turn: PQ16 shapes at capacity (tables prepared then mul_pq16), "
                    "fold shapes at their ring (mul_folded, k = 0) and the fold correction C(k) (mullo k x k plus the assembly) "
                    "on the 1/16-octave grid of k, u52 and NTT48 on the 1/16-octave grid, the small dispatch for short sides; "
                    "%u rounds of about %.0f us; median ns per call\"}}\n", o.rounds, o.sample_ns / 1e3);
    std::vector<uint64_t> out(1 << 16);
    size_t bytes = 0;
    const std::string m = machine();
    const sbn4::status s = costs ? sbn4::plan::tune_costs(reg.stack(), o, *base, m.c_str(), out.data(), out.size() * 8, bytes,
                                                          report, nullptr)
                           : unbal ? sbn4::plan::tune_unbal(reg.stack(), o, *base, m.c_str(), out.data(), out.size() * 8, bytes,
                                                          report, nullptr)
                           : shortm ? sbn4::plan::tune_short(reg.stack(), o, *base, m.c_str(), out.data(), out.size() * 8, bytes,
                                                             report, nullptr)
                           : fp ? sbn4::plan::tune_fp(reg.stack(), o, *base, m.c_str(), out.data(), out.size() * 8, bytes,
                                                    report, nullptr)
                           : mulmid ? sbn4::plan::tune_mulmid(reg.stack(), o, *base, m.c_str(), out.data(), out.size() * 8, bytes,
                                                            report, nullptr)
                                  : sbn4::plan::tune(reg.stack(), o, m.c_str(), out.data(), out.size() * 8, bytes, report, nullptr);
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
