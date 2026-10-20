#!/bin/sh
for s in pfa-16u-M1-512 ct-18u-M1-512 pfa-16u-M5-640 ct-16b-M3-768 ct-18u-M3-768 ct-16u-M7-896 pfa-16u-M1-1024 ct-17b-M1-1024 pfa-16u-M5-1280 ct-18b-M5-1280 ct-16b-M3-1536 ct-16u-M7-1792 ct-16b-M1-2048 pfa-16u-M5-2560 ct-16u-M3-3072 ct-16b-M7-3584 ct-17u-M7-3584 pfa-16u-M1-4096 ct-16b-M5-5120 pfa-16u-M7-7168 ct-16u-M5-10240 ct-16u-M3-12288 ct-16b-M1-16384 ct-16b-M5-20480 pfa-16u-M3-24576 ct-16b-M7-28672 ct-16b-M1-32768 ct-16b-M5-40960 pfa-16u-M7-57344; do
  printf "%-18s" $s
  for off in 0 256 512 768 1024 1280 1536 1792 2048 2304 2560 2816 3072 3328 3584 3840; do SOFF=$off taskset -c 3 ./$1 $s 0.2 2>&1 | awk '{printf " %s", $2}'; done; echo
done
