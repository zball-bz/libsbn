SRC = 'src/plan/mul.cpp'
P = "Part of plan/mul.cpp's translation unit (the integer product above the S tier: its routes, quotes and runs; plan/mul.hpp), included there at its place"
PARTS = [
 (26, 299, 'src/plan/mul_route.inc', P + " inside the file's anonymous namespace (not a header of its own); it ends outside that namespace, with route_mul in sbn4::plan. The route by the measured tables: the small dispatch, the route by the total, and for unbalanced shapes the cost-planned blocked chunks (tuning::bcost; docs/design/unbalanced.md 14), serial and on a team. After it: plan/mul_ntt48.inc.", "the route by the measured tables (route_mul)"),
 (303, 421, 'src/plan/mul_ntt48.inc', P + " inside the file's anonymous namespace (not a header of its own). The L tier (NTT48; Bailey plans on a team): its quote with this entry's takes, its run, the fold-back plans, the plan inside a composite. Before it: plan/mul_route.inc; after it: the route types in plan/mul.cpp, then plan/mul_blocked.inc.", "the L tier (NTT48)"),
 (451, 786, 'src/plan/mul_blocked.inc', P + " inside the file's anonymous namespace (not a header of its own: it uses the route types and the parts before it). The blocked products (docs/design/unbalanced.md 5-7): the chunks' setup by the entry, what they take, their run on one rank and on a team. Before it: the route types in plan/mul.cpp; after it: the rule's route, the linear PQ16 run and the entries in plan/mul.cpp.", "the blocked products"),
]
HEAD_EDIT = ('// SPDX-License-Identifier: LGPL-3.0-or-later\n#include "plan/mul.hpp"\n',
 '// SPDX-License-Identifier: LGPL-3.0-or-later\n'
 '// The integer product above the S tier (plan/mul.hpp): routes, quotes and runs. One translation unit in parts, included\n'
 '// in this order at their places: plan/mul_route.inc (the route by the measured tables, route_mul), plan/mul_ntt48.inc\n'
 '// (the L tier), plan/mul_blocked.inc (the blocked products); here the route types, the rule\'s route, the linear PQ16\n'
 '// run and the entries (query, execute, fresh, by rule, need, describe, the cost model).\n'
 '#include "plan/mul.hpp"\n')
