# A probe copy of src/series/engine.cpp whose forks stop at parts of MINW ranks (env, default 1 = the library's):
# serial subtrees on teams of MINW ranks instead of single ranks.
import sys
f = sys.argv[1]
s = open(f).read()
old = "    if (!c.opt.forks || threads < 2 || b - a < 4 * c.leaf || ser < fork_min_ns) return ser;\n"
new = "    if (!c.opt.forks || threads < 2 * probe_minw() || b - a < 4 * c.leaf || ser < fork_min_ns) return ser;\n"
assert old in s
s = s.replace(old, new, 1)
anchor = "double best_ns(const ctx &c, uint64_t a, uint64_t b, unsigned need, unsigned threads, fork_plan *fp, int *idx) noexcept {\n"
assert anchor in s
s = s.replace(anchor, "unsigned probe_minw() { static const unsigned w = getenv(\"MINW\") ? unsigned(atoi(getenv(\"MINW\"))) : 1u; return w ? w : 1u; }\n" + anchor, 1)
if '#include <cstdlib>' not in s: s = '#include <cstdlib>\n' + s
open(f, 'w').write(s)
