# SPDX-License-Identifier: LGPL-3.0-or-later
# A spec for ../split_inc.py: the line ranges of the original file (f59f8a2a) that became its parts.
SRC = 'src/series/harmonic.cpp'
P = "Part of series/harmonic.cpp's translation unit (Brent-McMillan's A and B by the harmonic binary splitting; series/harmonic.hpp, docs/design/gamma.md 2-4), included there at its place inside the file's anonymous namespace (not a header of its own: it uses what the file and the parts before it define). "
PARTS = [
 (316, 441, 'src/series/harmonic_pair.inc', P + "Shared transforms: two products by one stored spectrum (gamma.md 13.4 item 4). Before it: the bounds, the context and the values in series/harmonic.cpp; after it: series/harmonic_lcm.inc.", "shared transforms"),
 (442, 611, 'src/series/harmonic_lcm.inc', P + "The lcm's exact divisions (gamma.md 13.4 item 5). Before it: series/harmonic_pair.inc; after it: series/harmonic_leaf.inc.", "the lcm's exact divisions"),
 (612, 848, 'src/series/harmonic_leaf.inc', P + "U's odd parts (gamma.md 2.3) and a leaf batch, term by term from the left. Before it: series/harmonic_lcm.inc; after it: series/harmonic_merge.inc.", "U's odd parts, a leaf batch"),
 (849, 1087, 'src/series/harmonic_merge.inc', P + "The merges and the exact tree of a block. Before it: series/harmonic_leaf.inc; after it: series/harmonic_fork.inc.", "the merges, a block's exact tree"),
 (1088, 1305, 'src/series/harmonic_fork.inc', P + "A block on a team: its top nodes forked onto halves of the team (gamma.md 13.4 items 2 and 3). Before it: series/harmonic_merge.inc; after it: series/harmonic_chain.inc.", "a block on a team"),
 (1306, 1612, 'src/series/harmonic_chain.inc', P + "The chain: blocks from the tail, the tail truncated (gamma.md 3.3), with and without the lcm. Before it: series/harmonic_fork.inc; after it: the blocks' tree over the team, its plan and the entries in series/harmonic.cpp.", "the chain"),
]
HEAD_EDIT = ("// Brent-McMillan's A and B by the harmonic binary splitting (series/harmonic.hpp; docs/design/gamma.md 2-4).\n",
 "Brent-McMillan's A and B by the harmonic binary splitting (series/harmonic.hpp; docs/design/gamma.md 2-4). One translation unit in parts, included in this order at their places: series/harmonic_pair.inc (shared transforms), harmonic_lcm.inc (the lcm's exact divisions), harmonic_leaf.inc (U's odd parts, a leaf batch), harmonic_merge.inc (the merges, a block's exact tree), harmonic_fork.inc (a block on a team), harmonic_chain.inc (the chain); here the bounds, the context and the values, the blocks' tree over the team and its plan, the entries.")
