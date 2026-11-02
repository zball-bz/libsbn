# timers in plan/fp.cpp's div_run and inv_run (a scratch copy linked before the archive)
import sys
f = sys.argv[1]
s = open(f).read()
def rep(old, new):
    global s
    assert old in s, old[:80]
    s = s.replace(old, new, 1)
rep('namespace sbn4::plan {', '''#include <ctime>
namespace sbn4::plan {
double probe_div[8], probe_inv[70][4];
long probe_inv_n[70];
static double pnow() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }''')
# inv_run levels (the non-spec path)
rep('''        bool pos;
        status st;
        if (nb <= n) {   // e exact: X b''', '''        bool pos;
        status st;
        const double tl0 = pnow();
        probe_inv_n[i] = long(n);
        if (nb <= n) {   // e exact: X b''')
rep('''            pos = residual_window(e, F, w + 4);
        }
        frame_scope correction(e.stack);
        limb *H = e.stack.take<limb>(size_t(kt));
        st = high_fresh(high_method(kt, tu), e, H, xn + (n - kt), F + 2, kt, tu);
        if (!st.ok()) return st;
        if (i == L) exec_copy(e, z + w, xn, size_t(n));
        newton_update(e, xp, n, w, H, pos);''', '''            const double tm = pnow();
            pos = residual_window(e, F, w + 4);
            probe_inv[i][2] += pnow() - tm;
        }
        const double tl1 = pnow();
        frame_scope correction(e.stack);
        limb *H = e.stack.take<limb>(size_t(kt));
        st = high_fresh(high_method(kt, tu), e, H, xn + (n - kt), F + 2, kt, tu);
        if (!st.ok()) return st;
        const double tl2 = pnow();
        if (i == L) exec_copy(e, z + w, xn, size_t(n));
        newton_update(e, xp, n, w, H, pos);
        probe_inv[i][0] += tl1 - tl0, probe_inv[i][1] += tl2 - tl1, probe_inv[i][3] += pnow() - tl2;''')
# div_run steps
rep('''    frame_scope scope(e.stack);
    limb *Y = opt_take(e.stack, sz.y);
    status st = inv_into(e, Y, b, h, tu);   // y = 1/|b| at grid 1 - eb - h
    if (!st.ok()) return st;''', '''    frame_scope scope(e.stack);
    const double d0 = pnow();
    limb *Y = opt_take(e.stack, sz.y);
    status st = inv_into(e, Y, b, h, tu);   // y = 1/|b| at grid 1 - eb - h
    if (!st.ok()) return st;
    const double d1 = pnow();
    probe_div[0] += d1 - d0;''')
rep('''        st = high_fresh(high_method(h, tu), e, Q0, at, Y, h, tu);
        if (!st.ok()) return st;
    }
    if (nb <= h) {''', '''        st = high_fresh(high_method(h, tu), e, Q0, at, Y, h, tu);
        if (!st.ok()) return st;
    }
    const double d2 = pnow();
    probe_div[1] += d2 - d1;
    if (nb <= h) {''')
rep('''    // the residual r = a - b q0 at the window (a's limbs from na - K), signed; its top kt limbs times y
    (void)sub_from_on(e, W, a.d, na, na - K, len);
    const bool pos = !(W[len - 1] >> 63);
    if (!pos) negate_on(e, W, len);''', '''    const double d3 = pnow();
    probe_div[2] += d3 - d2;
    // the residual r = a - b q0 at the window (a's limbs from na - K), signed; its top kt limbs times y
    (void)sub_from_on(e, W, a.d, na, na - K, len);
    const bool pos = !(W[len - 1] >> 63);
    if (!pos) negate_on(e, W, len);
    const double d4 = pnow();
    probe_div[3] += d4 - d3;''')
rep('''    const int64_t w = k + 1 - h;
    (void)Q;''', '''    const double d5 = pnow();
    probe_div[4] += d5 - d4;
    const int64_t w = k + 1 - h;
    (void)Q;''')
rep('''        (void)bw;
    }
    int64_t zn = k, ze = e_q;
    while (zn && !z[zn - 1]) --zn, --ze;
    out = zn ? fxr{ze, uint64_t(zn) | ((a.ns ^ b.ns) & fp::sign_bit)} : fxr{0, 0};
    return ok_status();''', '''        (void)bw;
    }
    probe_div[5] += pnow() - d5;
    int64_t zn = k, ze = e_q;
    while (zn && !z[zn - 1]) --zn, --ze;
    out = zn ? fxr{ze, uint64_t(zn) | ((a.ns ^ b.ns) & fp::sign_bit)} : fxr{0, 0};
    return ok_status();''')
rep('''    if (bailey && (w < 2 || w > 8)) return false;''', '''    if (bailey && (w < 2 || w > 8) && !getenv("BSPEC")) return false;   // probe: Bailey spectra at every width''')
rep('''bool km_spec_plan(int64_t h, const int64_t *kts, unsigned nkt, unsigned width, spectrum_plan &sp, const tuning &tu) noexcept {
''', '''bool km_spec_plan(int64_t h, const int64_t *kts, unsigned nkt, unsigned width, spectrum_plan &sp, const tuning &tu) noexcept {
    if (getenv("NOSPEC_DIV") && h > 1000000) return false;
''')
rep('''bool inv_spec(int64_t n, int64_t np, int64_t nb, unsigned width, spectrum_plan &sp, const tuning &tu) noexcept {
''', '''bool inv_spec(int64_t n, int64_t np, int64_t nb, unsigned width, spectrum_plan &sp, const tuning &tu) noexcept {
    if (getenv("NOSPEC_INV") && n > (getenv("NOSPEC_MIN") ? atol(getenv("NOSPEC_MIN")) : 1000000)) return false;
''')
s = s.replace('#include <ctime>', '#include <ctime>\n#include <cstdlib>', 1)
open(f, 'w').write(s)
