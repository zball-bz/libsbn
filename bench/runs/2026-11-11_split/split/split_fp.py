#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
# Split src/plan/fp.cpp (layout.md L4) into fp.cpp (route, entries, description), fp_mul, fp_inv, fp_rsqrt, fp_km,
# fp_root, fp_cbrt and the shared internal header fp_parts.hpp. Lines verbatim from the original (build/scratch copy).
import re, sys
from pathlib import Path

ROOT = Path('/home/dev/bigint/libsbn_v4')
ORIG = ROOT / 'build/scratch/fp.cpp.orig'
L = ORIG.read_text().split('\n')
assert L[-1] == ''
L = L[:-1]


USED = []


def ln(a, b=None):
    b = a if b is None else b
    USED.extend(range(a, b + 1))
    return L[a - 1:b]


def chk(n, prefix):
    assert L[n - 1].startswith(prefix), (n, L[n - 1], prefix)


chk(17, 'using fp::fx;'); chk(23, 'constexpr int64_t rule_s_mul'); chk(34, 'constexpr int64_t middle_room')
chk(60, 'bool fp_entry_runs'); chk(98, 'fp_method fp_route_method'); chk(111, 'status fp_mul_query_method')
chk(269, '}'); chk(271, '// ---- inv above'); chk(275, 'constexpr int inv_levels_max'); chk(278, 'fp_method high_method')
chk(289, 'status high_fresh'); chk(324, 'int inv_ladder'); chk(342, 'void place_seed'); chk(354, 'struct quotes')
chk(393, 'quotes &add_high'); chk(403, 'struct inv_bufs'); chk(423, 'unsigned pq16_ranks'); chk(470, 'bool inv_spec')
chk(483, 'void window_floor'); chk(488, 'bool spec_product_in_a'); chk(499, 'status inv_level_quote')
chk(518, 'void negate('); chk(525, 'void negate_on(const exec &e, limb *x, int64_t n) noexcept;')
chk(526, 'bool residual_window'); chk(534, 'bool residual_exact'); chk(550, 'struct not_job'); chk(555, 'void not_part')
chk(561, 'void not_copy'); chk(570, 'void negate_on'); chk(575, 'void newton_update'); chk(593, 'status inv_run')
chk(679, '}  // namespace'); chk(681, '// ---- short divisors'); chk(685, 'fxr fp_inv_short'); chk(702, 'fxr fp_div_short')
chk(715, 'status fp_inv_query_method'); chk(814, '}'); chk(816, '// ---- rsqrt above'); chk(819, 'namespace {')
chk(824, 'int rsqrt_ladder'); chk(847, 'struct rsqrt_bufs'); chk(879, 'uint64_t opt_take'); chk(883, 'status rsqrt_level_quote')
chk(904, 'void halve'); chk(912, 'status halley_level'); chk(980, 'status rsqrt_run'); chk(1042, '}  // namespace')
chk(1044, 'status fp_rsqrt_query_method'); chk(1135, '}'); chk(1137, '// ---- div and sqrt above'); chk(1139, 'namespace {')
chk(1143, 'status inv_into'); chk(1183, 'limb sub_from('); chk(1197, 'limb sub_from_on'); chk(1215, 'struct div_bufs')
chk(1231, 'bool km_spec_plan'); chk(1242, 'int64_t km_spec_limbs'); chk(1256, 'bool div_spec'); chk(1262, 'const limb *km_spec_top')
chk(1277, 'template <class R> void add_held'); chk(1292, 'status div_quote'); chk(1316, 'status div_run')
chk(1414, 'struct sqrt_bufs'); chk(1432, 'status sqrt_quote'); chk(1454, 'status sqrt_run'); chk(1520, '// km_root')
chk(1525, 'struct sqrt_ext_bufs'); chk(1535, 'status sqrt_ext_quote'); chk(1543, 'status sqrt_ext_run')
chk(1581, '// The km query of either operation'); chk(1582, '// ---- sqrt of a short x'); chk(1585, 'uint64_t sqrt_short_own_bytes')
chk(1591, 'status sqrt_short_run'); chk(1611, 'template <class Q>'); chk(1652, '}  // namespace')
chk(1654, 'status fp_div_query_method'); chk(1794, '}'); chk(1796, '// ---- cbrt above'); chk(1798, 'namespace {')
chk(1937, '}  // namespace'); chk(1939, 'status fp_cbrt_query'); chk(1989, '}'); chk(1991, 'fp_info fp_describe')
chk(2102, '}'); chk(2104, '}  // namespace sbn4::plan')

SPDX = '// SPDX-License-Identifier: LGPL-3.0-or-later'
OPEN = ['namespace sbn4::plan {', '']
CLOSE = ['}  // namespace sbn4::plan', '']


def ns(kind, body):
    """body lines inside an anonymous (kind '') or fp_parts namespace block"""
    if kind == 'anon':
        return ['namespace {', ''] + body + ['', '}  // namespace', '']
    return ['namespace fp_parts {', ''] + body + ['', '}  // namespace fp_parts', '']


# ---- the internal header ----
def decl(first, last=None):
    """the declaration of the function whose signature starts at line `first` (ends with '{' on line `last`)"""
    last = last or first
    sig = L[first - 1:last]
    sig[-1] = re.sub(r'\s*\{\s*$', ';', sig[-1])
    return sig


decls = {
    'fp_inv.cpp': decl(278) + decl(289) + decl(324) + decl(393) + decl(470) + ln(525) + decl(526) + decl(561) +
                  decl(575) + decl(593),
    'fp_rsqrt.cpp': decl(824) + decl(980),
    'fp_km.cpp': decl(1197) + decl(1231),
    'fp_root.cpp': decl(1543) + decl(1591),
}
hdr = [SPDX,
       "// What the fp operations above the inline S range share (plan/fp.hpp; docs/design/fp-large.md, docs/proofs/fp-large.md),",
       "// internal to their files: plan/fp.cpp (the route, the entries a route runs, the plans' description), plan/fp_mul.cpp",
       "// (the products), plan/fp_inv.cpp (inv's Newton ladder and the steps the other ladders share), plan/fp_rsqrt.cpp",
       "// (rsqrt's Newton and Halley ladder), plan/fp_km.cpp (div and sqrt by one Karp-Markstein level, the division by a",
       "// short divisor), plan/fp_root.cpp (km_root and short_root) and plan/fp_cbrt.cpp. Namespace fp_parts: what one of",
       "// them defines and others call (each defined once); the anonymous namespace: the small helpers each file compiles",
       "// inline.",
       '#pragma once'] + ln(3, 11) + [''] + OPEN + ['namespace fp_parts {', ''] + ln(17, 19) + [''] + ln(352, 367) + ['']
for f, d in decls.items():
    hdr += [f'// plan/{f} (their comments there)'] + d + ['']
hdr += ['}  // namespace fp_parts', '', 'using namespace fp_parts;', '',
        '#pragma clang diagnostic push',
        '#pragma clang diagnostic ignored "-Wunused-function"',
        '#pragma clang diagnostic ignored "-Wunused-const-variable"',
        'namespace {', ''] + ln(17, 19) + [''] + ln(31, 56) + ['', ln(275)[0], ''] + ln(340, 350) + [''] + \
       ln(368, 392) + [''] + ln(400, 418) + [''] + ln(420, 462) + [''] + ln(481, 485) + [''] + ln(517, 521) + [''] + \
       ln(840, 881) + [''] + ln(903, 907) + [''] + ln(1212, 1227) + ln(1241, 1259) + [''] + ln(1410, 1430) + [''] + \
       ['// km_root\'s buffers (the method and its buffers: plan/fp_root.cpp sqrt_ext_run)'] + ln(1525, 1542) + [''] + \
       ln(1584, 1587) + ['', '}  // namespace', '#pragma clang diagnostic pop', ''] + CLOSE

INC = ['#include "plan/fp_parts.hpp"', '']

# ---- fp.cpp: the route, the entries, the description ----
fp = [SPDX,
      "// The fp operations above the inline S range (plan/fp.hpp, docs/design/fp-large.md, docs/proofs/fp-large.md): the",
      "// route (fp_route_method and its rule without a table), the entries a route may run (fp_entry_runs) and the plans'",
      "// description (fp_describe). The operations: plan/fp_mul.cpp, plan/fp_inv.cpp, plan/fp_rsqrt.cpp, plan/fp_km.cpp",
      "// (div, sqrt), plan/fp_root.cpp (km_root, short_root), plan/fp_cbrt.cpp; what they share: plan/fp_parts.hpp."] + \
     INC + OPEN + ns('anon', ln(21, 29)) + ln(60, 109) + [''] + ln(1991, 2102) + [''] + CLOSE

# ---- fp_mul.cpp ----
mul = [SPDX,
       "// fp mul and sqr above the inline S range (plan/fp.hpp; docs/design/fp-large.md): the S kernel, the full product's",
       "// top or the middle product's window, by fp_route_method (plan/fp.cpp); the rest of the fp operations: plan/fp_parts.hpp.",
       ] + INC + OPEN + ln(111, 269) + [''] + CLOSE

# ---- fp_inv.cpp ----
inv = [SPDX,
       "// fp inv above the inline S range: the Newton ladder (fp_method::newton, newton_spec; docs/proofs/fp-large.md §2) and",
       "// the level steps rsqrt's, div's and sqrt's ladders share (the high product, the residual's sign, the update), the",
       "// division by a short divisor's inverse (§8). The route and the other operations: plan/fp_parts.hpp.",
       ] + INC + OPEN + ln(271, 272) + \
      ns('fp', ln(277, 338)) + ns('fp', ln(393, 398)) + ns('fp', ln(464, 480)) + \
      ns('anon', ln(486, 515)) + ns('fp', ln(523, 524) + ln(526, 530)) + ns('anon', ln(532, 560)) + \
      ns('fp', ln(561, 677)) + ln(681, 697) + [''] + ln(715, 814) + [''] + CLOSE

# ---- fp_rsqrt.cpp ----
rsq = [SPDX,
       "// fp rsqrt above the inline S range: the ladder of Newton and Halley levels (fp_method::newton, halley;",
       "// docs/proofs/fp-large.md §3, §6). The shared level steps: plan/fp_inv.cpp; the rest: plan/fp_parts.hpp.",
       ] + INC + OPEN + ln(816, 818) + ns('fp', ln(821, 838)) + ns('anon', ln(883, 901)) + ns('anon', ln(909, 978)) + \
      ns('fp', ln(980, 1040)) + ln(1044, 1135) + [''] + CLOSE

# ---- fp_km.cpp ----
km = [SPDX,
      "// fp div and sqrt above the inline S range: one Karp-Markstein level (fp_method::km, km_spec; docs/proofs/fp-large.md",
      "// §4, §5) on inv's or rsqrt's route, the query of either (km_query) and the entries of both (km_root and short_root's",
      "// runs: plan/fp_root.cpp), and the division by a short divisor (§8). The rest: plan/fp_parts.hpp.",
      ] + INC + OPEN + ln(1137, 1138) + ns('anon', ln(1141, 1193)) + ns('fp', ln(1194, 1210)) + \
     ns('fp', ln(1228, 1240)) + ns('anon', ln(1260, 1408) + [''] + ln(1431, 1518) + [''] + ln(1581, 1581) + ln(1611, 1650)) + \
     ['// ---- short divisors (fp_method::short_div; docs/proofs/fp-large.md §8; the inverse: plan/fp_inv.cpp fp_inv_short) ----', ''] + \
     ln(699, 713) + [''] + ln(1654, 1794) + [''] + CLOSE

# ---- fp_root.cpp ----
root = [SPDX,
        "// fp sqrt above 512 limbs to fp_sqrt_root_max (km_root) and of a short x (short_root): their runs, which the sqrt",
        "// entries in plan/fp_km.cpp take by the route; the buffers' sizes and quotes in plan/fp_parts.hpp.",
        ] + INC + OPEN + ns('fp', ln(1520, 1524) + ln(1543, 1579) + [''] + ln(1582, 1583) + ln(1589, 1609)) + CLOSE

# ---- fp_cbrt.cpp ----
cbrt = [SPDX,
        "// fp cbrt above the S kernel (docs/proofs/fp-cbrt.md section 7): Newton on the root on fp mul and div's routes",
        "// (plan/fp_mul.cpp, plan/fp_km.cpp); the shared quotes: plan/fp_parts.hpp.",
        ] + INC + OPEN + ln(1796, 1989) + [''] + CLOSE

out = {'fp_parts.hpp': hdr, 'fp.cpp': fp, 'fp_mul.cpp': mul, 'fp_inv.cpp': inv, 'fp_rsqrt.cpp': rsq, 'fp_km.cpp': km,
       'fp_root.cpp': root, 'fp_cbrt.cpp': cbrt}
for name, body in out.items():
    text = '\n'.join(body)
    text = re.sub(r'\n{3,}', '\n\n', text)
    if not text.endswith('\n'):
        text += '\n'
    (ROOT / 'src/plan' / name).write_text(text)
    print(f'{name}: {text.count(chr(10))} lines')

import collections
c = collections.Counter(USED)
dup = sorted(n for n, k in c.items() if k > 1 and n not in range(17, 20) and n not in range(3, 12))
miss = [n for n in range(1, len(L) + 1) if n not in c and L[n - 1].strip()]
print('lines used twice:', dup)
print('lines not used:', [(n, L[n - 1][:60]) for n in miss])
