# SPDX-License-Identifier: LGPL-3.0-or-later
# A spec for ../split_inc.py: the line ranges of the original file (f59f8a2a) that became its parts.
from pathlib import Path
SRC = 'src/plan/gcd.cpp'
_L = Path('/home/dev/bigint/libsbn_v4/build/scratch/gcd.cpp.orig').read_text().split('\n')
assert _L[0].startswith('/* hgcd.c') and _L[34].endswith('*/')
GMP = _L[0:35] + ['']   # the file's GNU MP notice, kept on each part ported from GNU MP
P = "Part of plan/gcd.cpp's translation unit (the GCD on the products: GNU MP's mpn_hgcd family through libsbn v3; plan/gcd.hpp, docs/design/gcd.md section 4), included there at its place"
PARTS = [
 (112, 315, 'src/plan/gcd_recursion.inc', P + " inside the file's anonymous namespace, after the small limb helpers. What the HGCD recursion is built on: the reduction matrices, the depths' levels, the linear passes around the large dots and the dots on a team, the leaves' matrix on a second rank, the dot plans' memo. After it: plan/gcd_engine.inc.", "matrices, levels, the dots and leaves on a team", GMP),
 (316, 1393, 'src/plan/gcd_engine.inc', P + " inside the file's anonymous namespace. The engine: the HGCD recursion's quotes, its matrices' products, the division step, the HGCD and the approximate HGCD (struct engine). Before it: plan/gcd_recursion.inc; after it: the GCD's loop and entries in plan/gcd.cpp.", "the HGCD engine", GMP),
 (1591, 2228, 'src/plan/gcd_ext.inc', P + " in namespace sbn4::plan, after the GCD's entries. The extended GCD (GMP mpn_gcdext, gcdext_lehmer_n, gcdext_hook, compute_v, gcdext_1; mpz_gcdext) on the engine of plan/gcd_engine.inc, the deferred column, its quote and entries. After it: plan/gcd_jacobi.inc.", "the extended GCD", GMP),
 (2229, 2363, 'src/plan/gcd_jacobi.inc', P + " in namespace sbn4::plan, after plan/gcd_ext.inc. The Jacobi symbol (GMP mpn_jacobi_n's structure, Moller's state as v3) on the same engine: its hook, quote and entries.", "the Jacobi symbol", GMP),
]
HEAD_EDIT = ("// libsbn's storage quotes (each depth's size bound, product slots).\n",
 "// libsbn's storage quotes (each depth's size bound, product slots).\n"
 "// One translation unit in parts, included in this order at their places: plan/gcd_recursion.inc (matrices, levels, the\n"
 "// dots and leaves on a team), plan/gcd_engine.inc (the HGCD engine), plan/gcd_ext.inc (the extended GCD),\n"
 "// plan/gcd_jacobi.inc (the Jacobi symbol); here the limb helpers, the shapes and quotes, the GCD's loop and entries.\n")
