# SPDX-License-Identifier: LGPL-3.0-or-later
# A spec for ../split_inc.py: the line ranges of the original file (f59f8a2a) that became its parts.
SRC = 'src/partitions/pn.cpp'
P = "Part of partitions/pn.cpp's translation unit (p(n) by the Hardy-Ramanujan-Rademacher series; partitions/pn.hpp, docs/design/partitions.md, docs/proofs/partitions.md), included there at its place inside the file's anonymous namespace (not a header of its own: it uses what the file and the parts before it define). "
PARTS = [
 (203, 402, 'src/partitions/pn_shared.inc', P + "The shared values (phase A, fixed point: proofs 3). Before it: the plan's numbers and the integers in partitions/pn.cpp; after it: partitions/pn_big.inc.", "phase A: the shared values"),
 (404, 700, 'src/partitions/pn_big.inc', P + "Phase B, one large term in fixed point (proofs 4b), and the mid terms' bound (proofs 6c). Before it: partitions/pn_shared.inc; after it: partitions/pn_small.inc.", "phase B: a large term; the mid terms' bound"),
 (702, 994, 'src/partitions/pn_small.inc', P + "Phase C, one small term in fp with the kernels inline (proofs 4), and the ranks' phase C. Before it: partitions/pn_big.inc; after it: the run and its meter in partitions/pn.cpp.", "phase C: a small term"),
]
HEAD_EDIT = ("// p(n) by the Hardy-Ramanujan-Rademacher series (partitions/pn.hpp; docs/design/partitions.md, docs/proofs/partitions.md).\n",
 "// p(n) by the Hardy-Ramanujan-Rademacher series (partitions/pn.hpp; docs/design/partitions.md, docs/proofs/partitions.md).\n"
 "// One translation unit in parts, included in this order at their places: partitions/pn_shared.inc (phase A),\n"
 "// pn_big.inc (phase B, the mid terms' bound), pn_small.inc (phase C); here the plan's numbers, the integers, the run\n"
 "// and its meter, the query and the execution.\n")
