# inst3.py FILE: the GCD's NTT48 forwards and two-term dots timed per call, the team dots' phases from the
# instance's stamps (SBN4_NTT48_TEAM_TRACE build of np4..np10; scratch)
import sys
f = sys.argv[1]
src = open(f).read()
n1, n2 = src.count('ntt48_forward('), src.count('ntt48_mac(')
src = src.replace('ntt48_forward(', 'PF_fwd(').replace('ntt48_mac(', 'PF_mac(').replace('ntt48_prepare(', 'PF_prep(')
print('calls', n1, n2)
wrap = '''
}  // namespace
extern "C" uint64_t sbn4_ntt48_trace[64][8];
struct pf_t { double fw_wall[16], fw_ideal[16], fw_calls[16], mc_wall[16], mc_P[16], mc_E[16], mc_busyP[16], mc_busyE[16],
  mc_calls[16], w1_prod[16], w1_emit[16], prep[16]; };
pf_t pf{};
namespace {
inline unsigned pf_width(const ntt48_plan &p, team_view tv) { return std::min<unsigned>(p.width > 1 ? p.width : 1, tv.t ? tv.width : 1); }
inline const void *PF_prep(const ntt48_plan &p, frame &tf, team_view tv) {
    const uint64_t t0 = __rdtsc();
    const void *r = ntt48_prepare(p, tf, tv);
    pf.prep[p.np] += double(__rdtsc() - t0);
    return r;
}
inline void PF_fwd(const ntt48_plan &p, const void *t, void *s, const limb *b, void *w, team_view tv) {
    const unsigned fw = pf_width(p, tv);
    const uint64_t t0 = __rdtsc();
    ntt48_forward(p, t, s, b, w, tv);
    const double d = double(__rdtsc() - t0);
    pf.fw_wall[p.np] += d, pf.fw_calls[p.np] += 1;
    pf.fw_ideal[p.np] += fw > 1 ? d * p.np / (8.0 * ((p.np + fw - 1) / fw)) : d;
}
inline void PF_mac(const ntt48_plan &p, const void *t, limb *r, const limb *a0, const void *s0, const limb *a1,
                   const void *s1, void *w, team_view tv) {
    const unsigned fw = pf_width(p, tv);
    const uint64_t t0 = __rdtsc();
    ntt48_mac(p, t, r, a0, s0, a1, s1, w, tv);
    const double d = double(__rdtsc() - t0);
    pf.mc_wall[p.np] += d, pf.mc_calls[p.np] += 1;
    if (fw > 1) {
        uint64_t lo = ~uint64_t(0), m1 = 0, m5 = 0; double bp = 0, be = 0;
        for (unsigned k = 0; k < fw; ++k) {
            const uint64_t *x = sbn4_ntt48_trace[k];
            lo = std::min(lo, x[0]), m1 = std::max(m1, x[1]), m5 = std::max(m5, x[5]);
            bp += double(x[1] - x[0]), be += double(x[5] - x[4]);
        }
        pf.mc_P[p.np] += double(m1 - lo), pf.mc_E[p.np] += double(m5 - m1), pf.mc_busyP[p.np] += bp, pf.mc_busyE[p.np] += be;
    } else {
        const uint64_t *x = sbn4_ntt48_trace[62];
        pf.w1_prod[p.np] += double(x[1] - x[0]), pf.w1_emit[p.np] += double(x[2] - x[1]);
    }
}
struct dot_tasks {'''
assert src.count('\nstruct dot_tasks {') == 1
src = src.replace('\nstruct dot_tasks {', wrap, 1)
open(f, 'w').write(src)
print('inst3 ok')
