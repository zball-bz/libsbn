#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
# Split src/plan/fexp_parts.hpp into four part headers and the umbrella (the old path), lines kept verbatim and in order.
from pathlib import Path

ROOT = Path('/home/dev/bigint/libsbn_v4')
src = ROOT / 'src/plan/fexp_parts.hpp'
L = src.read_text().split('\n')
assert L[-1] == ''
L = L[:-1]


def lines(a, b):   # 1-based inclusive
    return L[a - 1:b]


assert L[296].startswith('// ---- the binary splitting of exp(u 2^-sb)')
assert L[487].startswith('// ---- one chunk on w >= 2 ranks')
assert L[1102].startswith("// ---- the chunks' choices on a team")
assert L[2008].startswith("// ---- the real ring's calls")
assert L[2108] == '}  // namespace fparts' and L[2110] == '}  // namespace sbn4::plan'
assert L[24] == 'namespace sbn4::plan {' and L[26] == 'namespace fparts {'

OPEN = ['namespace sbn4::plan {', '', 'namespace fparts {']
CLOSE = ['', '}  // namespace fparts', '', '}  // namespace sbn4::plan', '']
SPDX = '// SPDX-License-Identifier: LGPL-3.0-or-later'

run = [SPDX,
       "// The parts plan/fexp.cpp, plan/flog.cpp and plan/ftrig.cpp share (plan/fexp_parts.hpp includes them all), part 1 of 4:",
       "// the measurement builds' switches, the run's numbers, sizes, buffers and context, the reduction by prime logs (greedy",
       "// over the relation table, Babai over a basis), the values cut to the run's limbs and the readings' loop. The binary",
       "// splitting and its chunks: plan/fexp_parts_bsplit.hpp; the tree's choices on a team: plan/fexp_parts_tree.hpp; the",
       "// chunks' choices on a team: plan/fexp_parts_chunks.hpp; the real ring's calls: plan/fexp_parts.hpp; the bodies:",
       "// plan/fexp_parts.cpp. Internal to the plan layer (namespace fparts)."] + lines(7, 296)
while run[-1] == '':
    run.pop()
run += CLOSE

bsplit = [SPDX,
          "// The parts exp, log and trig share (plan/fexp_parts.hpp), part 2 of 4: the binary splitting of exp(u 2^-sb), one",
          "// engine over a ring (bs, bs_rf), a run's chunks on its team (their specs, exp's tasks, the part tree's quotes) and",
          "// the parts' allocation (part_groups, chunk_split). Before it: plan/fexp_parts_run.hpp; after it: the tree's choices",
          "// (plan/fexp_parts_tree.hpp).",
          '#pragma once',
          '#include "plan/fexp_parts_run.hpp"',
          ''] + OPEN + [''] + lines(297, 487) + CLOSE

tree = [SPDX,
        "// The parts exp, log and trig share (plan/fexp_parts.hpp), part 3 of 4: one chunk on w >= 2 ranks, the tree's choices",
        "// on a team (a node forks or runs its subtree with the products on the team, by predicted times: tcost, tplan,",
        "// tframe, tree_state, the forked binary splitting). Before it: plan/fexp_parts_bsplit.hpp; after it: the chunks'",
        "// choices (plan/fexp_parts_chunks.hpp).",
        '#pragma once',
        '#include "plan/fexp_parts_bsplit.hpp"',
        ''] + OPEN + [''] + lines(488, 1102) + CLOSE

chunks = [SPDX,
          "// The parts exp, log and trig share (plan/fexp_parts.hpp), part 4 of 4: the chunks' choices on a team (a part runs",
          "// its chunks one after the other, its one chunk's tree, or splits in two; exp's tasks among them: pplan, pctx,",
          "// part_plan, chunks_part, the quotes' tie, run_parts). Before it: plan/fexp_parts_tree.hpp; the real ring's calls",
          "// that use it: plan/fexp_parts.hpp.",
          '#pragma once',
          '#include "plan/fexp_parts_tree.hpp"',
          ''] + OPEN + [''] + lines(1103, 2008) + CLOSE

umbrella = lines(1, 6) + [
    "// The parts are in four headers, in this order: plan/fexp_parts_run.hpp (switches, numbers, the run's sizes and",
    "// context, the reductions, cut values, readings), plan/fexp_parts_bsplit.hpp (the binary splitting and its chunks),",
    "// plan/fexp_parts_tree.hpp (the tree's choices on a team) and plan/fexp_parts_chunks.hpp (the chunks' choices on a",
    "// team); this header includes them and declares the real ring's calls.",
    '#pragma once',
    '#include "plan/fexp_parts_run.hpp"',
    '#include "plan/fexp_parts_bsplit.hpp"',
    '#include "plan/fexp_parts_tree.hpp"',
    '#include "plan/fexp_parts_chunks.hpp"',
    ''] + OPEN + [''] + lines(2009, 2111) + ['']

for name, body in (('fexp_parts_run.hpp', run), ('fexp_parts_bsplit.hpp', bsplit), ('fexp_parts_tree.hpp', tree),
                   ('fexp_parts_chunks.hpp', chunks), ('fexp_parts.hpp', umbrella)):
    text = '\n'.join(body)
    if not text.endswith('\n'):
        text += '\n'
    (ROOT / 'src/plan' / name).write_text(text)
    print(name, text.count('\n'))
