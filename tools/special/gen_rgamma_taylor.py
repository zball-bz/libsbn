#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The Taylor coefficients of 1/Gamma(1 + u) for the Gamma family's small precisions (docs/design/special-gamma.md
4.4, docs/proofs/gamma-fn.md 11) into src/special/gen/rgamma_taylor.hpp (the sizes, the entry type) and
src/special/gen/rgamma_taylor.cpp (the data, at most 64 KiB: the owner's cap, 2026-11-09):

  1/Gamma(1 + u) = sum_i c_i u^i, c_0 = 1, i c_i = gamma c_(i-1) + sum_{j=1}^{i-1} (-1)^j zeta(j + 1) c_(i-1-j)
  (the derivative of log(1/Gamma(1 + u)) = gamma u + sum_{k>=2} (-1)^(k+1) zeta(k) u^k / k)

Entry i (1 <= i < COUNT): floor(|c_i| B^F_i), B = 2^64, F_i = ceil((PREC + GUARD - i) / 64) fraction limbs (the grid
a term c_i u^i needs at |u| <= 1/2), leading zero limbs dropped (len limbs, the top limb at position hi: |c_i| < B^hi),
the sign; te_i (i = 1 .. COUNT) an integer >= log2 sum_{j>=i} (j/i) |c_j| 2^-(j-i), so for |u| <= 1/2 both tails
sum_{j>=i} |c_j| |u|^j <= |u|^i 2^te_i and sum_{j>=i} j |c_j| |u|^(j-1) <= i |u|^(i-1) 2^te_i (the derivative's, for psi). COUNT is the least N with te_N - N <= -(PREC + GUARD) - 2. Each entry is an exact floor: its top
limbs are floor(|c_i| B^F) for every F <= F_i (the evaluation reads prefixes).

Computed in Python integers at W = PREC + GUARD + 128 fraction bits with every error counted:
  zeta(s), s >= 2   Borwein's algorithm 2 (P. Borwein, An efficient algorithm for the Riemann zeta function, 2000):
                    zeta(s) = sum_{k<n} (-1)^k e_k (k + 1)^-s / (1 - 2^(1-s)) within 3 / ((3 + sqrt 8)^n (1 - 2^(1-s))),
                    e_k = (d_n - d_k) / d_n; the floors of e_k and of (k + 1)^-s, one more for the division
  gamma             Brent and McMillan's B1 (as tools/series/gen_constant_tables.py): A / B - log m, m = 2^t, within
                    pi e^(-4m) < 2^-(W + 4); log 2 by 18 acoth 26 - 2 acoth 4801 + 8 acoth 8749
  c_i, i < J        the recurrence in floors; the error D_i (ulps) by D_i <= (D (i + gamma) + eps S_c + 0.01) / i + 1
                    (D the largest earlier one, eps the inputs' error, S_c >= sum |c_m|; sum_{j<i} |l_j| <= i + gamma
                    since sum_{s>=2} (zeta(s) - 1) = 1)
  the tail j >= J   Cauchy on |u| = 16: |c_j| <= M 16^-j (so sum_{j>=J} j |c_j| 2^-(j-J) <= M 16^-J (J 32/31 +
                    32/961)), M >= max |1/Gamma(1 + u)| from the Weierstrass product
                    e^(gamma u) prod (1 + u/k) e^(-u/k): M <= exp(16 gamma + sum_{k<32} (ln(1 + 16/k) + 16/k) +
                    256/31) (|(1 + w) e^-w| <= e^(|w|^2) for |w| <= 1/2)
the floor taken only where the guard bits lie farther than the error bound from a boundary (else the script fails).

--check: fail if the files are stale.
"""
import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_H = ROOT / 'src/special/gen/rgamma_taylor.hpp'
OUT_C = ROOT / 'src/special/gen/rgamma_taylor.cpp'
PREC = 2272        # the evaluations' absolute bits on R(u) - 1 (plus the bits of |u| below 1/2): the most within 64 KiB
GUARD = 16         # the evaluation's guard bits (its grids f_i = a + g - i lu, g <= GUARD)
W = PREC + GUARD + 128
ONE = 1 << W
CAP = 65536        # bytes (entries and limbs)


def borwein_zetas(smax):
    """zeta(s) 2^W for s = 2 .. smax (index s) and the error bound (ulps)"""
    n = math.ceil((W + 4) / 2.5431) + 1          # 6 / (3 + sqrt 8)^n < 2^-(W + 1)
    t, d = 1, [1]
    for i in range(1, n + 1):
        num = t * (n + i - 1) * (n - i + 1) * 4
        den = (2 * i) * (2 * i - 1)
        assert num % den == 0
        t = num // den
        d.append(d[-1] + t)
    dn = d[n]
    E = [((dn - d[k]) << W) // dn for k in range(n)]          # floor(e_k 2^W), 0 <= e_k <= 1
    T = [ONE // (k + 1) for k in range(n)]                    # floor(2^W / (k + 1)^s), s = 1
    active = n
    Z = [0, 0]
    for s in range(2, smax + 1):
        eta = 0
        for k in range(active):
            T[k] //= k + 1                                    # floor(floor(y) / m) = floor(y / m)
            if T[k]:
                eta += -E[k] * T[k] if k & 1 else E[k] * T[k]
        while active and not T[active - 1]:
            active -= 1
        # eta / 2^(2W) within n (2^(W+1) + 1) / 2^(2W) of the weighted sum; times 2^(s-1) / (2^(s-1) - 1) <= 2
        Z.append((eta << (s - 1)) // (((1 << (s - 1)) - 1) << W))
    return Z, 4 * n + 3


def acoth_fixed(m):
    t, m2, s, k = ONE // m, m * m, 0, 0
    while t:
        s += t // (2 * k + 1)
        t //= m2
        k += 1
    return s, 2 * k + 2


def gamma_fixed():
    v2, e2 = 0, 0
    for c, m in [(18, 26), (-2, 4801), (8, 8749)]:
        v, e = acoth_fixed(m)
        v2 += c * v
        e2 += abs(c) * e
    t = max(1, math.ceil(math.log2((W + 8) * math.log(2) / 4)))   # m = 2^t: pi e^(-4m) < 2^-(W + 4)
    m = 1 << t
    a, h, U, V, k = ONE, 0, 0, ONE, 0
    m2 = m * m
    while True:
        k += 1
        a = a * m2 // (k * k)
        if not a and k > 2 * m:
            break
        h += ONE // k
        U += a * h
        V += a
    # (tools/series/gen_constant_tables.py's count: U / V within some 9 k ulps, H's floors k, the division 1, B1 and the
    # tail below 1; log m = t log 2)
    return U // V - t * v2, 12 * k + 4 + t * e2


def coefficients():
    J = 1
    Mlog = (16 * 0.5772156649015329 + sum(math.log1p(16 / k) + 16 / k for k in range(1, 32)) + 256 / 31) / math.log(2) + 1
    while Mlog - 5 * J > -(W + 16):                           # M 32^-J far below the last grid
        J += 1
    Z, ez = borwein_zetas(J + 1)
    G, eg = gamma_fixed()
    eps = max(ez, eg)
    L = [G] + [(-Z[j + 1] if j & 1 else Z[j + 1]) for j in range(1, J)]
    C, D = [ONE], [0.0]
    Dmax, Sc = 0.0, 1.0
    for i in range(1, J):
        acc = 0
        for j in range(i):
            acc += L[j] * C[i - 1 - j]
        C.append(acc // (i << W))
        Di = (Dmax * (i + 0.5773) + eps * Sc + 0.01) / i + 1
        D.append(Di)
        Dmax = max(Dmax, Di)
        Sc += ((abs(C[i]) + math.ceil(Di) + 1) >> (W - 64)) / 2.0 ** 64 + 2.0 ** -63
    assert Dmax < 2.0 ** 64 and math.log2(eps * Dmax * J + 1) < W - 8   # (the products of two errors negligible)
    # the weighted tail sums at scale 2^W, rounded up: V_i = sum_{j>=i} j |c_j| 2^-(j-i) = i U_i + ceil(V_(i+1) / 2),
    # V_J <= M 16^-J (J 32/31 + 32/961) (Cauchy); te_i = ceil(log2(V_i / i)): both tails below (the derivative's too)
    VJ = 1 << max(0, math.ceil(Mlog - 4 * J + math.log2(J * 32 / 31 + 32 / 961)) + W + 1)
    V = [0] * (J + 1)
    V[J] = VJ
    for i in range(J - 1, 0, -1):
        V[i] = i * (abs(C[i]) + math.ceil(D[i]) + 1) + (V[i + 1] + 1) // 2
    te = [0] * (J + 1)
    for i in range(1, J + 1):
        q = -(-V[i] // i)                                     # ceil(V_i / i)
        te[i] = (q - 1).bit_length() - W                      # V_i / i <= 2^(W + te_i)
    count = next(i for i in range(1, J) if te[i] - i <= -(PREC + GUARD) - 2)
    return C, D, te, count


def generate():
    C, D, te, count = coefficients()
    entries, limbs = [(0, 0, 0, 0, te[0])], []
    for i in range(1, count):
        F = (PREC + GUARD - i + 63) // 64
        sh = W - 64 * F
        mag = abs(C[i])
        dm = math.ceil(D[i])
        rem = mag & ((1 << sh) - 1)
        if mag <= dm or rem < dm or rem + dm >= (1 << sh):
            raise SystemExit(f'c_{i}: the floor at {64 * F} bits is not certain (error bound {dm} ulps)')
        q = mag >> sh
        ls = []
        while q:
            ls.append(q & ((1 << 64) - 1))
            q >>= 64
        hi = len(ls) - F
        entries.append((len(limbs), len(ls), hi, 1 if C[i] < 0 else 0, te[i]))
        limbs += ls
    entries.append((len(limbs), 0, 0, 0, te[count]))
    total = 8 * len(entries) + 8 * len(limbs)
    assert total <= CAP, f'{total} bytes over the cap {CAP}'
    assert len(limbs) < 65536 and all(-128 <= e[2] <= 127 and -32768 <= e[4] <= 32767 for e in entries)
    gen = f'tools/special/gen_rgamma_taylor.py'
    h = [
        '// SPDX-License-Identifier: LGPL-3.0-or-later',
        f'// Generated by {gen} (do not edit): the Taylor coefficients of 1/Gamma(1 + u) = sum c_i u^i (c_0 = 1)',
        '// for the Gamma family at small precisions (docs/proofs/gamma-fn.md 11). Entry i (1 <= i < rgamma_count): floor(|c_i|',
        '// B^F_i), B = 2^64, F_i = ceil((rgamma_prec + rgamma_guard - i) / 64) fraction limbs, low limb first from',
        '// rgamma_limbs[off], len limbs, the top at position hi (|c_i| < B^hi), neg its sign; te (i = 1 .. rgamma_count): an',
        '// integer with sum_{j>=i} |c_j| |u|^j <= |u|^i 2^te for |u| <= 1/2. Every entry an exact floor (its prefixes too).',
        '#pragma once',
        '#include <cstdint>',
        '',
        'namespace sbn4::special::gen {',
        '',
        f'inline constexpr int rgamma_prec = {PREC}, rgamma_guard = {GUARD}, rgamma_count = {count};',
        f'inline constexpr int rgamma_total_limbs = {len(limbs)};   // {total} bytes with the entries',
        'struct rgamma_coef {',
        '    uint16_t off, len;',
        '    int8_t hi;',
        '    uint8_t neg;',
        '    int16_t te;',
        '};',
        'static_assert(sizeof(rgamma_coef) == 8);',
        'extern const rgamma_coef rgamma_coefs[rgamma_count + 1];',
        'extern const uint64_t rgamma_limbs[rgamma_total_limbs];',
        '',
        '}  // namespace sbn4::special::gen',
        '',
    ]
    c = [
        '// SPDX-License-Identifier: LGPL-3.0-or-later',
        f'// Generated by {gen} (do not edit): see rgamma_taylor.hpp.',
        '#include "special/gen/rgamma_taylor.hpp"',
        '',
        'namespace sbn4::special::gen {',
        '',
        'alignas(64) const rgamma_coef rgamma_coefs[rgamma_count + 1] = {',
    ]
    for k in range(0, len(entries), 4):
        c.append('    ' + ' '.join(f'{{{o}, {n}, {hh}, {s}, {t}}},' for o, n, hh, s, t in entries[k:k + 4]))
    c += ['};', '', 'alignas(64) const uint64_t rgamma_limbs[rgamma_total_limbs] = {']
    for k in range(0, len(limbs), 4):
        c.append('    ' + ' '.join(f'0x{v:016x},' for v in limbs[k:k + 4]))
    c += ['};', '', '}  // namespace sbn4::special::gen', '']
    return '\n'.join(h), '\n'.join(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    th, tc = generate()
    if a.check:
        for p, t in ((OUT_H, th), (OUT_C, tc)):
            if not p.exists() or p.read_text() != t:
                print(f'{p.relative_to(ROOT)} is stale: run {Path(__file__).relative_to(ROOT)}', file=sys.stderr)
                return 1
        print(f'OK: {OUT_H.relative_to(ROOT)}, {OUT_C.relative_to(ROOT)}')
        return 0
    OUT_H.parent.mkdir(parents=True, exist_ok=True)
    OUT_H.write_text(th)
    OUT_C.write_text(tc)
    print(f'wrote {OUT_H.relative_to(ROOT)}, {OUT_C.relative_to(ROOT)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
