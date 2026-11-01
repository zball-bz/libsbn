#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate src/gen/sieve_wheel.hpp: the wheel tables and the small primes' crossing-off kernel of the prime sieve
(docs/design/sieve.md section 4; the layout and the three classes of sieving primes follow primesieve's design,
Kim Walisch, BSD-2-Clause, https://github.com/kimwalisch/primesieve; the tables here are derived afresh from the
arithmetic below and checked against direct multiplication).

The sieve array: byte i of a segment whose low end L is a multiple of 30 stands for the numbers L + 30 i + W[b],
W = 7, 11, 13, 17, 19, 23, 29, 31, bit b set while the number may be prime. A sieving prime p >= 7 is p = 30 s + r,
r = p mod 30 in R = 1, 7, 11, 13, 17, 19, 23, 29; its multiples p m with m coprime to 30 are crossed off. For
m = 30 t + M[j] (M = W, the same 8 residues; j = 0..7) the byte of p m is
    byte(p m) = s m + r t + floor((r M[j] - 7) / 30),
so consecutive multiples are s * gap + a constant bytes apart: the kernel and the tables are those constants.
  - small: the unrolled kernel per (class c of r, position j): 8 crossings per turn of the wheel (p bytes), then
    single steps to the segment's end, the position kept for the next segment (64 cases, as primesieve's EratSmall);
  - wheel 210: multipliers coprime to 210 (48 per turn), for the medium and big primes: per (class, position) the
    bit to clear, the gap (times s), the correction and the next position (8 x 48 entries);
  - pre-sieve: the patterns of the primes 7 .. 163 over their periods (a prime's pattern repeats every p bytes),
    grouped so that each table's period is a product of a few primes (each stored with its first 64 bytes repeated).
--check: fail if the header is stale.
"""
import argparse
import sys
from math import gcd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'src/gen/sieve_wheel.hpp'
W = [7, 11, 13, 17, 19, 23, 29, 31]
R = [1, 7, 11, 13, 17, 19, 23, 29]
M210 = [m for m in range(1, 211) if gcd(m, 210) == 1]
M210 = M210[1:] + [211]   # multipliers 11 .. 211 (211 = 210 + 1): every m coprime to 210 in (1, 211]
assert len(M210) == 48
# products up to ~5 KB grouped, the rest one prime per table (each table also repeats its first 64 bytes, so a 64-byte
# load from any offset of the period stays inside): about 19 KB in all.
PRESIEVE_GROUPS = [[7, 11, 13], [17, 19], [23, 29], [31, 37], [41, 43], [47, 53], [59, 61], [67, 71]] + \
                  [[p] for p in (73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163)]
PRESIEVE_PAD = 64
PRESIEVE_MAX = 163


def byte_of(q):
    return (q - 7) // 30


def bit_of(q):
    return W.index((q - 7) % 30 + 7)


def small_case(r, j, s):
    """bytes from the multiple at position j to the one at j + 1 (the next turn after j = 7), for p = 30 s + r"""
    m0, m1 = M_at(j), M_at(j + 1)
    return byte_of((30 * s + r) * m1) - byte_of((30 * s + r) * m0)


def M_at(j):   # the j-th multiplier coprime to 30 counting from 7 (j may pass 7: the next turns)
    return 30 * (j // 8) + W[j % 8]


def check_linear(f, gap, name):
    """f(s) == gap * s + c for every s: returns c"""
    c = f(0)
    for s in range(1, 9):
        assert f(s) == gap * s + c, name
    return c


def small_tables():
    """per class c and position j: (bit cleared at j, gap to j+1, correction to j+1); and per class the unrolled
    turn's offsets from position 0: 8 (s coefficient, constant, bit)"""
    steps, turns = [], []
    for c, r in enumerate(R):
        row = []
        for j in range(8):
            gap = M_at(j + 1) - M_at(j)
            corr = check_linear(lambda s: small_case(r, j, s), gap, f'small {r} {j}')
            row.append((bit_of(r * W[j]), gap, corr))
        steps.append(row)
        turn = []
        for k in range(8):
            coef = M_at(k) - M_at(0)
            const = check_linear(lambda s: byte_of((30 * s + r) * M_at(k)) - byte_of((30 * s + r) * M_at(0)), coef,
                                 f'turn {r} {k}')
            turn.append((coef, const, bit_of(r * W[k])))
        whole = check_linear(lambda s: byte_of((30 * s + r) * M_at(8)) - byte_of((30 * s + r) * M_at(0)), 30, 'whole')
        assert whole == r, (r, whole)   # a turn is p = 30 s + r bytes
        turns.append(turn)
    return steps, turns


def wheel210_table():
    """per class c and position j (multiplier M210[j]): (mask, gap, correction, next) to the next multiplier coprime
    to 210"""
    table = []
    for c, r in enumerate(R):
        for j in range(48):
            m0 = M210[j]
            m1 = M210[j + 1] if j + 1 < 48 else M210[0] + 210
            gap = m1 - m0
            corr = check_linear(lambda s: byte_of((30 * s + r) * m1) - byte_of((30 * s + r) * m0), gap, f'w210 {r} {j}')
            bit = bit_of(r * m0)
            table.append((0xff ^ (1 << bit), gap, corr, c * 48 + (j + 1) % 48))
    return table


def presieve_tables():
    """per group: the byte pattern over the period prod(group) bytes, starting at L = 0 (byte i: 30 i + W[b])"""
    out = []
    for g in PRESIEVE_GROUPS:
        period = 1
        for p in g:
            period *= p
        pat = bytearray(period)
        for i in range(period):
            v = 0
            for b, w in enumerate(W):
                n = 30 * i + w
                if all(n % p for p in g):
                    v |= 1 << b
            pat[i] = v
        out.append((g, pat + pat[:PRESIEVE_PAD] if len(pat) >= PRESIEVE_PAD else pat * (PRESIEVE_PAD // len(pat) + 2)))
    return out


def verify(steps, turns, w210):
    """walk real primes' multiples with the tables against direct multiplication"""
    from itertools import islice
    primes = [p for p in range(7, 4000) if all(p % d for d in range(2, int(p ** .5) + 1))]
    for p in primes:
        s, r = divmod(p, 30)
        c = R.index(r)
        # small: from m = p (its position) for 40 steps
        m = p
        j = W.index((m - 7) % 30 + 7) if m % 30 != 1 else 7
        q = p * m
        for _ in range(40):
            bit, gap, corr = steps[c][j]
            assert bit_of(q) == bit
            nq = q + gap * p
            assert byte_of(nq) - byte_of(q) == gap * s + corr
            q, j = nq, (j + 1) % 8
        # wheel 210: from the first multiplier >= 11 coprime to 210
        j = 0
        q = p * M210[0]
        for _ in range(100):
            mask, gap, corr, nxt = w210[c * 48 + j]
            assert mask == 0xff ^ (1 << bit_of(q))
            nq = q + gap * p
            assert byte_of(nq) - byte_of(q) == gap * s + corr
            q, j = nq, nxt - c * 48


def emit(steps, turns, w210, pre):
    L = []
    a = L.append
    a('// SPDX-License-Identifier: LGPL-3.0-or-later')
    a('// Generated by tools/generate_sieve_wheel.py (do not edit): the prime sieve\'s wheel tables, its small primes\'')
    a('// kernel and the pre-sieve patterns (docs/design/sieve.md section 4).')
    a('#pragma once')
    a('#include <cstddef>')
    a('#include <cstdint>')
    a('')
    a('namespace sbn4::sieve::gen {')
    a('')
    a('// byte i of a segment (low end a multiple of 30) stands for low + 30 i + wheel_offset[b], bit b.')
    a('inline constexpr uint8_t wheel_offset[8] = {' + ', '.join(map(str, W)) + '};')
    a('// a sieving prime p = 30 s + r: its class is the index of r here.')
    a('inline constexpr uint8_t prime_residue[8] = {' + ', '.join(map(str, R)) + '};')
    a('// the multipliers coprime to 210 in (1, 211], one turn of the wheel 210')
    a('inline constexpr uint8_t wheel210_multiplier[48] = {' + ', '.join(map(str, M210)) + '};')
    a('')
    a('// wheel 210 (medium and big primes): entry c * 48 + j for class c at multiplier position j: the mask clearing')
    a('// the multiple\'s bit, then the next multiple is gap * s + correct bytes on, at entry next.')
    a('struct wheel210_entry {')
    a('    uint8_t mask, gap, correct, reserved;')
    a('    uint16_t next;')
    a('    uint16_t reserved2;')
    a('};')
    a('inline constexpr wheel210_entry wheel210[8 * 48] = {')
    for i in range(0, len(w210), 4):
        a('    ' + ' '.join(f'{{0x{m:02x}, {g}, {c}, 0, {n}, 0}},' for m, g, c, n in w210[i:i + 4]))
    a('};')
    a('')
    a('// pre-sieve: the patterns of the primes 7 .. %d, grouped; table k repeats every presieve_period[k] bytes.' % PRESIEVE_MAX)
    a(f'inline constexpr unsigned presieve_tables = {len(pre)};')
    a(f'inline constexpr uint32_t presieve_max_prime = {PRESIEVE_MAX};')
    periods = []
    for g, pat in pre:
        per = 1
        for q in g:
            per *= q
        periods.append(per)
    a('// each table holds its period plus at least 64 bytes (the pattern continued)')
    a('inline constexpr uint32_t presieve_period[presieve_tables] = {' + ', '.join(map(str, periods)) + '};')
    for k, (g, pat) in enumerate(pre):
        a(f'// primes {", ".join(map(str, g))}')
        a(f'alignas(64) inline constexpr uint8_t presieve_{k}[{len(pat)}] = {{')
        for i in range(0, len(pat), 24):
            a('    ' + ', '.join(f'0x{v:02x}' for v in pat[i:i + 24]) + ',')
        a('};')
    a('inline constexpr const uint8_t *presieve_table[presieve_tables] = {' +
      ', '.join(f'presieve_{k}' for k in range(len(pre))) + '};')
    a('')
    a('// The small primes\' kernel (one prime, one segment chunk): cross off its multiples in sieve[0 .. bytes) from byte')
    a('// i at position j (0 .. 7 of its class c), s = p / 30; returns the state for the next chunk: the byte past')
    a('// the chunk (minus bytes) in *i and the position in *j. Case 8 c + j; each class\'s turn crosses 8 multiples')
    a('// at fixed offsets and moves p = 30 s + r bytes, then single steps (the multiples of the turn\'s positions).')
    a('[[gnu::always_inline]] inline void small_cross(uint8_t *sieve, size_t bytes, size_t s, size_t &i_io, unsigned &j_io,')
    a('                                             unsigned c) noexcept {')
    a('    size_t i = i_io;')
    a('    switch (c * 8 + j_io) {')
    for c, r in enumerate(R):
        turn = turns[c]
        a('        for (;;) {')
        maxc, maxk = max((t[0], t[1]) for t in turn)
        a(f'            case {c * 8 + 0}: {{')
        a(f'                const size_t reach = s * {maxc} + {maxk}, limit = bytes > reach ? bytes - reach : 0;')
        a(f'                for (; i < limit; i += s * 30 + {r}) {{')
        for coef, const, bit in turn:
            a(f'                    sieve[i + s * {coef} + {const}] &= uint8_t(~(1u << {bit}));')
        a('                }')
        a('            }')
        for j in range(8):
            bit, gap, corr = steps[c][j]
            lead = '' if j == 0 else f'            case {c * 8 + j}: '
            pre_ = '            ' if j == 0 else ''
            line = f'{lead}{pre_}if (i >= bytes) {{ i_io = i - bytes; j_io = {j}; return; }} sieve[i] &= uint8_t(~(1u << {bit})); i += s * {gap} + {corr};'
            if j < 7:
                line += ' [[fallthrough]];'
            a(line)
        a('        }')
    a('    }')
    a('}')
    a('')
    a('}  // namespace sbn4::sieve::gen')
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    steps, turns = small_tables()
    w210 = wheel210_table()
    pre = presieve_tables()
    verify(steps, turns, w210)
    text = emit(steps, turns, w210, pre)
    if args.check:
        if not OUT.exists() or OUT.read_text() != text:
            print(f'stale: {OUT}', file=sys.stderr)
            return 1
        print(f'OK: {OUT.relative_to(ROOT)} is tools/generate_sieve_wheel.py\'s output')
        return 0
    OUT.write_text(text)
    print(f'wrote {OUT.relative_to(ROOT)} ({len(text)} bytes)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
