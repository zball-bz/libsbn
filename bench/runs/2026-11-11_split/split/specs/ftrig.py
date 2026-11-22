# SPDX-License-Identifier: LGPL-3.0-or-later
# A spec for ../split_inc.py: the line ranges of the original file (f59f8a2a) that became its parts.
SRC = 'src/plan/ftrig.cpp'
P = "Part of plan/ftrig.cpp's translation unit (sin, cos, tan, atan, asin, acos, atan2 above the S tier; plan/ftrig.hpp, docs/proofs/fp-trig.md), included there at its place inside the file's anonymous namespace (not a header of its own: it uses what the file and the parts before it define). "
PARTS = [
 (251, 465, 'src/plan/ftrig_ring.inc', P + "The rotation ring: exp's binary splitting with u replaced by i u (sections 11, 24), one chunk's factor. Before it: the sizes, the run's context and the signed values in plan/ftrig.cpp; after it: plan/ftrig_atan.inc.", "the rotation ring"),
 (468, 674, 'src/plan/ftrig_atan.inc', P + "atan's angle read from V / U, the vector rotated back by each chunk (sections 14, 15), on one rank and on a team. Before it: plan/ftrig_ring.inc; after it: plan/ftrig_burst.inc.", "atan's readings"),
 (676, 911, 'src/plan/ftrig_burst.inc', P + "The reduction mod pi / 2 (section 12), the chunks on a team (section 24), exp(i t) by the bit-burst (section 11) and the result on grid L2. Before it: plan/ftrig_atan.inc; after it: plan/ftrig_sct.inc.", "the reduction, the chunks, exp(i t)"),
 (913, 1168, 'src/plan/ftrig_sct.inc', P + "sin, cos and tan on grid L2 (sections 10-13), the tiny arguments, atan on grid L2. Before it: plan/ftrig_burst.inc; after it: plan/ftrig_basis.inc.", "sin, cos, tan, tiny arguments, atan"),
 (1170, 1424, 'src/plan/ftrig_basis.inc', P + "The paths with a basis (sections 17-19): the Gaussian primes' power, Babai on the angle, sin / cos / tan and atan. Before it: plan/ftrig_sct.inc; after it: plan/ftrig_inverse.inc.", "with a basis"),
 (1426, 1571, 'src/plan/ftrig_inverse.inc', P + "asin, acos and atan2 (sections 21, 22). Before it: plan/ftrig_basis.inc; after it: the run's dispatch and the entries in plan/ftrig.cpp.", "asin, acos, atan2"),
]
HEAD_EDIT = ("// the divisions on their fp routes (plan/fexp_parts.hpp).\n",
 "// the divisions on their fp routes (plan/fexp_parts.hpp).\n"
 "// One translation unit in parts, included in this order at their places: plan/ftrig_ring.inc (the rotation ring),\n"
 "// ftrig_atan.inc (atan's readings), ftrig_burst.inc (the reduction, the chunks on a team, exp(i t)), ftrig_sct.inc\n"
 "// (sin, cos, tan, the tiny arguments, atan), ftrig_basis.inc (with a basis), ftrig_inverse.inc (asin, acos, atan2);\n"
 "// here the sizes, the run's context, the signed values, the run's dispatch and the entries.\n")
