# (README.md 7) the instrumented copy of src/plan/fexp.cpp for the stage probes: timers around dioph_exp's stages
# (sbt), Babai's levels (sbc), sb_babai / sb_dot / sb_dot2 (the residual by core::submul_1 / addmul_1 passes) for the
# probes. usage (from the repository root): python3 -I stage_patch.py src/plan/fexp.cpp OUT.cpp
import sys
s = open(sys.argv[1]).read()
def rep(a, b, n=1):
    global s
    c = s.count(a)
    if c != n: sys.exit(f"count {c} != {n}: {a[:60]!r}")
    s = s.replace(a, b)
rep('namespace sbn4::plan {\n\nnamespace {\n',
    '#include <ctime>\nextern "C" { double sbt[8]; long sbc[4]; }\n'
    'static inline double sbnow() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }\n'
    'namespace sbn4::plan {\n\nnamespace {\n')
rep('    limb a[WL + 2];\n    for (uint32_t li = 0; li < b.head->levels; ++li) {\n        const level_view lv = level_of(b, li);\n',
    '    limb a[WL + 2];\n    sbc[0] = sbc[1] = sbc[2] = 0;\n    for (uint32_t li = 0; li < b.head->levels; ++li) {\n        const level_view lv = level_of(b, li);\n        sbc[0] = li + 1;\n')
rep('        for (int j = 0; j < n; ++j) c[j] = cur[j];\n    }\n}\n',
    '        for (int j = 0; j < n; ++j) c[j] = cur[j];\n        sbc[1] = li + 1, sbc[2] = long(w);\n    }\n}\n')
rep('status dioph_exp(ctx &c, limb *z, const fx &x, int64_t L2, int64_t k, fxr &out, const fp_exp_basis *bs) noexcept {\n',
    'status dioph_exp(ctx &c, limb *z, const fx &x, int64_t L2, int64_t k, fxr &out, const fp_exp_basis *bs) noexcept {\n    double t0 = sbnow();\n')
rep('    const int64_t s = q - 64 * L2;\n    if (s < -1) {\n',
    '    const int64_t s = q - 64 * L2;\n    double t1 = sbnow(); sbt[0] += t1 - t0;\n    if (s < -1) {\n')
rep('        babai(*bs, tw, Wd, double(std::min<int64_t>(64 * Wd, fp_exp_basis_wcap)), cr);\n        dot(c.b.acc, tw, Wd, cr, src);\n        tneg = negate_if(c.b.acc, Wd);\n',
    '        babai(*bs, tw, Wd, double(std::min<int64_t>(64 * Wd, fp_exp_basis_wcap)), cr);\n        double t2 = sbnow(); sbt[1] += t2 - t1;\n        dot(c.b.acc, tw, Wd, cr, src);\n        tneg = negate_if(c.b.acc, Wd);\n        sbt[2] += sbnow() - t2;\n')
rep('    int64_t ep[PMAX] = {}, eq[PMAX] = {};\n', '    double t3 = sbnow();\n    int64_t ep[PMAX] = {}, eq[PMAX] = {};\n')
rep('    std::memcpy(DEN.p, c.b.Q, size_t(qn) * 8);\n    val &up', '    std::memcpy(DEN.p, c.b.Q, size_t(qn) * 8);\n    double t4 = sbnow(); sbt[3] += t4 - t3; sbc[3] = pn + qn;\n    val &up')
rep('bs ? burst_stop(Wd) : Wd, up, dn);\n    status st = exp_sinh(c, c.b.acc, Wd, c.b.y);\n',
    'bs ? burst_stop(Wd) : Wd, up, dn);\n    double t5 = sbnow(); sbt[4] += t5 - t4;\n    status st = exp_sinh(c, c.b.acc, Wd, c.b.y);\n    double t6 = sbnow(); sbt[5] += t6 - t5;\n')
rep('        vmul(c, up, up, Y);\n    }\n    // Yq', '        vmul(c, up, up, Y);\n    }\n    double t7 = sbnow(); sbt[6] += t7 - t6;\n    // Yq')
rep('    out = xp::exp_cut(z, y, W, s, L2, k);\n    return ok_status();\n}\n\n// rq, c.b.div',
    '    out = xp::exp_cut(z, y, W, s, L2, k);\n    sbt[7] += sbnow() - t7;\n    return ok_status();\n}\n\n// rq, c.b.div')
s += ('\nextern "C" void sb_babai(const sbn4::plan::fp_exp_basis *b, const sbn4::core::limb *tw, int64_t Wd, double maxw, int64_t *c) {\n'
      '    sbn4::plan::babai(*b, tw, Wd, maxw, c);\n}\n'
      'extern "C" void sb_dot(sbn4::core::limb *acc, const sbn4::core::limb *tw, int64_t Wd, const int64_t *c, const sbn4::plan::fp_exp_basis *b) {\n'
      '    sbn4::plan::dot(acc, tw, Wd, c, sbn4::plan::basis_src(*b));\n}\n')
DOT2 = 'extern "C" void sb_dot2(sbn4::core::limb *acc, const sbn4::core::limb *tw, int64_t w, const int64_t *c, const sbn4::plan::fp_exp_basis *b) {\n    const sbn4::plan::logsrc src = sbn4::plan::basis_src(*b);\n    for (int64_t i = 0; i < w; ++i) acc[i] = tw[i];\n    acc[w] = acc[w + 1] = 0;\n    for (int j = 0; j < src.n; ++j) {\n        if (!c[j]) continue;\n        const sbn4::core::limb *L = src.row(j) + (src.L - w);\n        const sbn4::core::limb a = sbn4::core::limb(c[j] < 0 ? -c[j] : c[j]);\n        if (c[j] > 0) acc[w + 1] -= sbn4::core::submul_1(acc, L, size_t(w + 1), a);\n        else acc[w + 1] += sbn4::core::addmul_1(acc, L, size_t(w + 1), a);\n    }\n}\n'
rep('#include "plan/slot.hpp"\n', '#include "plan/slot.hpp"\n#include "core/word.hpp"\n')
rep('        tneg = reduce_primes(tw, Wd, cr, c.b.acc);\n', '        tneg = reduce_primes(tw, Wd, cr, c.b.acc);\n        sbt[1] += sbnow() - t1;\n')
s += DOT2
open(sys.argv[2], 'w').write(s)
