#!/bin/sh
# y-cruncher: one constant, digits, threads; prints its algorithm and total computation time
# usage: yc.sh constant digits threads
cd /home/dev/bigint/libsbn_v4/build/scratch/s5/yc
YC="/home/dev/Downloads/y-cruncher v0.8.7.9547-dynamic/y-cruncher"
if [ "$3" = 1 ]; then T="-TD:1 -PF:none"; else T="-TD:$3 -PF:${YCPF:-cppasync}"; fi
${SBN_PERF_CPUS:+taskset -c $SBN_PERF_CPUS} "$YC" skip-warnings pause:-2 custom $1 -dec:$2 -od:0 -o . $T > out.txt 2>&1
printf "yc %s %s digits threads %s: " "$1" "$2" "$3"
grep -a -h -E 'Algorithm:|Total Computation Time' out.txt | sed "s/\x1b\[[0-9;]*m//g" | tr -d "\r" | tr -s " " | tr "\n" " "
echo
rm -f *.txt
