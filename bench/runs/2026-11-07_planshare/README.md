# Contract 05 "一次规划": the cost of sub-queries (owner 2026-11-07: measure first)

Counters in the checked build (common/query_count.hpp, plan_once_gate report mode) showed composites calling public
sub-queries many times, at planning and inside execution (format 200000 limbs: 3571 mulmid queries; gcd 30000: 457
spectrum; 17 of 20 executions of ready plans query something; only mul_execute does not). Owner: measure the cost;
refactor where it is material (>= 1 %) to plan each distinct sub-shape once; then gate "each distinct sub-plan once per
call".

Method: the qtime build (tools/build.py --variant qtime, -DSBN4_QUERY_TIMING=1): each counted public query a timed scope,
the outermost per nesting (own: the operation's own query with what it calls inside; sub: queries made outside it).
qshare.cpp, one thread, pinned (longpin.py 3, CPU 3), each point >= 0.25 s of fresh calls; the same calls against the
native library (no instrumentation) give the uninstrumented time. The timed scopes' clock reads (two per outermost
query) inflate the share; the table gives sub / native as a range: [sub - overhead/2, sub].

Files: share.jsonl (qtime), native.jsonl (native), qshare.cpp, longpin.log.

Material (>= 1 % of a fresh call):
- format (base 10): 2.7-4.9 % at 1024 limbs, 2.3-3.8 % at 4096, 0.7-2.1 % at 16384, 0.55-1.4 % at 65536, 0.5-1.1 %
  at 262144, 0.34-0.71 % at 1M (mulmid queried per tree node: 50 .. 29700 a call).
- gcd: 1.11 % at 4096, 0.01-1.14 % at 16384, 0.67-0.92 % at 65536, 0.44-0.80 % at 262144 (spectrum queries per matrix
  product: 70 .. 3904 a call).
Below 1 %: divrem, sqrtrem, parse (<= 0.5 %), fp div/exp/log/sin/pow (<= 0.91 %, fp_div at 4096), pi (<= 0.1 %).
The operation's own query (not a sub-query; 05-11's cost target, batch 6): sqrtrem 3.8 % at 1024 limbs, divrem 1.8 %,
pi 2.4 % at 4096 limbs, falling with size.

After ffd7bd19 (format: middle products planned once per shape and width; gcd: the dots' plans memoised; native_after.jsonl,
same pin): format 0.994-0.999 and gcd 0.986-1.007 of before at 1024 .. 1M limbs, within the run-to-run spread of the
unchanged operations in the same pair of runs (mul 0.983-1.024, divrem 0.994-1.017, parse 0.982-1.014): no regression,
and no gain above the noise (the small middle products' queries were tens of ns each; the qtime share overstated them).
Still repeating a direct sub-plan within a phase (plan_once_gate report, all below 1 % of their calls): division's query
at 200000 limbs (7 NTT48 ring candidates), fp exp/log/sin/pow at 16384 limbs (spectra of repeated divisions and Newton
levels: 1-143), pi's execution (1 spectrum).
