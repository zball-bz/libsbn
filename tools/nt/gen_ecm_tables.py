#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate src/nt/gen/ecm_tables.hpp: the ECM tables of the word factorization (docs/design/factor.md 4.4).

  - PRAC (Montgomery, "Evaluating recurrences of form X_{m+n} = f(X_m, X_n, X_{m-n}) via Lucas chains", 1983): for
    every odd prime p up to PRAC_MAX the start r = round(p v) for the v (of the ten in V, the golden ratio's inverse
    and nearby values) whose chain takes the fewest additions and doublings; the chain itself follows from p and r
    (nt/ecm_lanes.hpp, prac). Every chain is checked here on integers standing for points (x-only: an addition
    returns the other of P + Q, P - Q given one of them) to compute p, and its operation count is listed;
  - stage 2 (baby step giant step, D = 60 and D = 210):
    * D = 60: for j = 0 .. J_MAX the babies i in (1, 7, 11, 13, 17, 19, 23, 29) for which 60 j - i or 60 j + i is
      prime (bit b for baby b);
    * D = 210: for j = 0 .. J_MAX_210 the 24 babies coprime to 210 in (1..103) for which 210 j - i or 210 j + i
      is prime (bit b for baby b);
    a plan uses the rows for its giants, and primes at or below B1 or just above B2 that share a row cost a
    product each and change nothing.
--check: fail if the header is stale.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'src/nt/gen/ecm_tables.hpp'
PRAC_MAX = 5000
J_MAX = 3000          # B2 up to 180000
J_MAX_210 = 1200      # B2 up to 252000
BABIES = [1, 7, 11, 13, 17, 19, 23, 29]
BABIES_210 = [1, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103]
V = [0.6180339887498949, 0.7236067977499790, 0.5801787282954641, 0.6328398060887063, 0.6124299495094950,
     0.6201819808074158, 0.6172146165344039, 0.6182476267974057, 0.6178125117983799, 0.6179185089072857]


def sieve(n):
    s = bytearray([1]) * (n + 1)
    s[0] = s[1] = 0
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = bytearray(len(s[i * i::i]))
    return s


def prac(n, r):
    """The chain of nt::prac for n from r on integers (points up to sign): (result, additions + doublings)."""
    ops = 0

    def add3(P, Q, D):
        nonlocal ops
        ops += 1
        if abs(P - Q) == abs(D):
            return abs(P + Q)
        assert abs(P + Q) == abs(D), (n, r, P, Q, D)
        return abs(P - Q)

    def dup(P):
        nonlocal ops
        ops += 1
        return 2 * P

    d, e = n - r, 2 * r - n
    A = B = C = 1
    A = dup(A)
    while d != e:
        if d < e:
            d, e = e, d
            A, B = B, A
        if 4 * d <= 5 * e and (d + e) % 3 == 0:
            d, e = (2 * d - e) // 3, (2 * e - d) // 3
            T = add3(A, B, C)
            T2 = add3(T, A, B)
            B = add3(B, T, A)
            A = T2
        elif 4 * d <= 5 * e and (d - e) % 6 == 0:
            d = (d - e) // 2
            B = add3(A, B, C)
            A = dup(A)
        elif d <= 4 * e:
            d -= e
            T = add3(B, A, C)
            C, B = B, T
        elif (d + e) % 2 == 0:
            d = (d - e) // 2
            B = add3(B, A, C)
            A = dup(A)
        elif d % 2 == 0:
            d //= 2
            C = add3(C, A, B)
            A = dup(A)
        elif d % 3 == 0:
            d = d // 3 - e
            T = dup(A)
            T2 = add3(A, B, C)
            A = add3(T, A, A)
            T = add3(T, T2, C)
            C, B = B, T
        elif (d + e) % 3 == 0:
            d = (d - 2 * e) // 3
            T = add3(A, B, C)
            B = add3(T, A, B)
            T = dup(A)
            A = add3(A, T, A)
        elif (d - e) % 3 == 0:
            d = (d - e) // 3
            T = add3(A, B, C)
            C = add3(C, A, B)
            B = T
            T = dup(A)
            A = add3(A, T, A)
        else:
            assert e % 2 == 0
            e //= 2
            C = add3(C, B, A)
            B = dup(B)
    A = add3(A, B, C)
    return A, ops


def generate():
    s = sieve(max(PRAC_MAX, 60 * J_MAX + 30, 210 * J_MAX_210 + 104))
    primes = [p for p in range(3, PRAC_MAX + 1) if s[p]]
    rows = []
    for p in primes:
        best = None
        for v in V:
            r = int(p * v + 0.5)
            if not (p / 2 < r < p):
                continue
            try:
                val, ops = prac(p, r)
            except AssertionError:
                continue
            if val == p and (best is None or ops < best[1]):
                best = (r, ops)
        assert best, p
        rows.append((p, best[0], best[1]))
    masks = []
    for j in range(J_MAX + 1):
        m = 0
        for b, i in enumerate(BABIES):
            lo, hi = 60 * j - i, 60 * j + i
            if (lo > 1 and s[lo]) or s[hi]:
                m |= 1 << b
        masks.append(m)
    masks210 = []
    for j in range(J_MAX_210 + 1):
        m = 0
        for b, i in enumerate(BABIES_210):
            lo, hi = 210 * j - i, 210 * j + i
            if (lo > 7 and s[lo]) or s[hi]:
                m |= 1 << b
        masks210.append(m)
    ladder = sum(2 * (p.bit_length() - 1) + 1 for p, _, _ in rows)
    prac_ops = sum(o for _, _, o in rows)
    out = [
        '// SPDX-License-Identifier: LGPL-3.0-or-later',
        '// Generated by tools/nt/gen_ecm_tables.py (do not edit): the ECM tables of nt/factor_word.cpp.',
        f'// PRAC starts for the {len(rows)} odd primes to {PRAC_MAX}: {prac_ops} additions and doublings in all,',
        f'// against {ladder} for a ladder per prime ({prac_ops / ladder:.3f}).',
        '#pragma once',
        '#include <cstdint>',
        '',
        'namespace sbn4::nt::gen {',
        '',
        f'inline constexpr unsigned prac_count = {len(rows)};',
        f'inline constexpr unsigned prac_max = {PRAC_MAX};',
        '// odd primes p ascending, the start r of each one\'s chain, its additions and doublings',
    ]
    def table(name, typ, vals, per=16):
        out.append(f'inline constexpr {typ} {name}[] = {{')
        for i in range(0, len(vals), per):
            out.append('    ' + ', '.join(str(v) for v in vals[i:i + per]) + ',')
        out.append('};')
    table('prac_p', 'uint16_t', [p for p, _, _ in rows])
    table('prac_r', 'uint16_t', [r for _, r, _ in rows])
    table('prac_ops', 'uint8_t', [o for _, _, o in rows], 32)
    out.append('')
    out.append(f'inline constexpr unsigned stage2_j_max = {J_MAX};')
    out.append('// row j: bit b set when 60 j - i or 60 j + i is prime, i the babies 1, 7, 11, 13, 17, 19, 23, 29')
    table('stage2_mask', 'uint8_t', masks, 32)
    out.append('')
    out.append(f'inline constexpr unsigned stage2_210_j_max = {J_MAX_210};')
    out.append(f'inline constexpr unsigned stage2_210_babies_count = {len(BABIES_210)};')
    table('stage2_210_baby', 'uint8_t', BABIES_210, 24)
    out.append('// row j: bit b set when 210 j - i or 210 j + i is prime, i the 24 babies coprime to 210 in 1..103')
    table('stage2_mask210', 'uint32_t', masks210, 16)
    out += ['', '}  // namespace sbn4::nt::gen', '']
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    text = generate()
    if a.check:
        if not OUT.exists() or OUT.read_text() != text:
            print(f'{OUT.relative_to(ROOT)} is stale: run {Path(__file__).relative_to(ROOT)}', file=sys.stderr)
            return 1
        print(f'OK: {OUT.relative_to(ROOT)}')
        return 0
    OUT.write_text(text)
    print(f'wrote {OUT.relative_to(ROOT)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
