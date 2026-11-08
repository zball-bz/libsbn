import re, subprocess, sys
# perf report lines -> shares: bounds (the series' bit / log bounds), plan (the engine's and products' planning), arith
B = re.compile(r'bit_sweep|log2_linear_sum|__log|log2@|log@|log1p|__ieee754_log|scalbn|ldexp|exp2|expm1|series_bits|series_range_log2|series_tail_bits|series_attenuation|series_twos|product_twos|poly_log2|poly_bits|product_log2|__udivti3|__umodti3|__divti3|xflow|series_abs_tail|series_kept_words|series_exact_room|share_log2|harmonic_terms|lgsum|node_bits|gbits|log2_lo|excess_lo|log2_add|bitlen')
P = re.compile(r'serial_ns|levels_of|words_fit|store_room|level_room|product_ns|merge_ns|plan::|fill_plan|table_bytes|blocked|admits|route_|mul_need|mullo|folded_need|query|split_point|best_ns|slots_of|series_limited|sort|memset|leaf_words|diff_part_bits|block_cost|group_|fork_|account|tuning|need_of|quote|frame_k|div_frame')
f = sys.argv[1]
out = subprocess.run(['perf', 'report', '-i', f, '--sort', 'symbol', '--stdio'], capture_output=True, text=True).stdout
s = {'bounds': 0.0, 'plan': 0.0, 'arith': 0.0}
for l in out.splitlines():
    m = re.match(r'\s+([0-9.]+)%\s+\[[.k]\]\s+(.*)', l)
    if not m: continue
    v, sym = float(m.group(1)), m.group(2)
    s['bounds' if B.search(sym) else 'plan' if P.search(sym) else 'arith'] += v
print(' '.join(f'{k} {v:5.1f}%' for k, v in s.items()))
