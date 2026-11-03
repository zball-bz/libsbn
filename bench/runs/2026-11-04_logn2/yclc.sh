#!/bin/sh
# y-cruncher v0.8.7.9547 (dynamic) by one of its Custom Formulas files ("Log(p) - Zuniga (2025).cfg": one Zuniga
# series and y-cruncher's own log of a power of 2) on SBN_PERF_CPUS (pushpool on those cores) or one thread: the time
# from "Begin Computation" to "Processing Hexadecimal Digits", its total, its series. Run from the libsbn_v4 root, the
# caller holding the benchmark locks; scratch in build/scratch/yclc (deleted).
#   usage: yclc.sh <out.jsonl> <n> <digits> <threads> <formula file name>
set -e
OUT=$(pwd)/$1
D=$(pwd)/build/scratch/yclc
YD="/home/dev/Downloads/y-cruncher v0.8.7.9547-dynamic"
F="$YD/Custom Formulas/$5"
mkdir -p $D
cd $D
if [ "$4" = 1 ]; then
  taskset -c 3 "$YD/y-cruncher" skip-warnings pause:-2 custom custom:"$F" -dec:$3 -hex:0 -o "$D" -verify:0 -mode:ram -TD:1 -PF:none > out.txt 2>&1
else
  taskset -c "$SBN_PERF_CPUS" "$YD/y-cruncher" skip-warnings pause:-2 custom custom:"$F" -dec:$3 -hex:0 -o "$D" -verify:0 -mode:ram -TD:$4 -PF:pushpool > out.txt 2>&1
fi
V=$(ls -t "$D"/*" - "*.txt 2>/dev/null | head -1)
B=$(grep -a -E '^\S+ \S+ +[0-9]+ [0-9:]+ [0-9]+	[0-9.]+	Begin Computation' "$V" | tr -d '\r' | awk -F'\t' '{print $2}')
H=$(grep -a -E '^\S+ \S+ +[0-9]+ [0-9:]+ [0-9]+	[0-9.]+	Processing Hexadecimal Digits' "$V" | tr -d '\r' | awk -F'\t' '{print $2}')
T=$(grep -a -h -E 'Total Computation Time' "$V" | tr -s ' ' | tr -d '\r' | awk '{print $4}')
S=$(grep -a -c -E '	Series ' "$V")
printf '{"n":%s,"digits":%s,"threads":%s,"compute_s":%.4f,"total_s":%s,"series":%s,"formula":"%s"}\n' "$2" "$3" "$4" "$(echo "$H - $B" | bc -l)" "$T" "$S" "$5" >> "$OUT"
cd - > /dev/null
rm -rf $D
