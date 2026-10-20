// Throughput and counting of zmm add / mul / fma on this core: 8 independent chains per kind.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
    const char *k = argv[1]; long n = atol(argv[2]);
    if (!strcmp(k, "add")) for (long i = 0; i < n; ++i) __asm__ volatile(
        "vaddpd %%zmm0,%%zmm1,%%zmm1\n vaddpd %%zmm0,%%zmm2,%%zmm2\n vaddpd %%zmm0,%%zmm3,%%zmm3\n vaddpd %%zmm0,%%zmm4,%%zmm4\n"
        "vaddpd %%zmm0,%%zmm5,%%zmm5\n vaddpd %%zmm0,%%zmm6,%%zmm6\n vaddpd %%zmm0,%%zmm7,%%zmm7\n vaddpd %%zmm0,%%zmm8,%%zmm8\n" ::: "memory");
    if (!strcmp(k, "fma")) for (long i = 0; i < n; ++i) __asm__ volatile(
        "vfmadd231pd %%zmm0,%%zmm0,%%zmm1\n vfmadd231pd %%zmm0,%%zmm0,%%zmm2\n vfmadd231pd %%zmm0,%%zmm0,%%zmm3\n vfmadd231pd %%zmm0,%%zmm0,%%zmm4\n"
        "vfmadd231pd %%zmm0,%%zmm0,%%zmm5\n vfmadd231pd %%zmm0,%%zmm0,%%zmm6\n vfmadd231pd %%zmm0,%%zmm0,%%zmm7\n vfmadd231pd %%zmm0,%%zmm0,%%zmm8\n" ::: "memory");
    if (!strcmp(k, "mix")) for (long i = 0; i < n; ++i) __asm__ volatile(
        "vaddpd %%zmm0,%%zmm1,%%zmm1\n vfmadd231pd %%zmm0,%%zmm0,%%zmm2\n vaddpd %%zmm0,%%zmm3,%%zmm3\n vfmadd231pd %%zmm0,%%zmm0,%%zmm4\n"
        "vaddpd %%zmm0,%%zmm5,%%zmm5\n vfmadd231pd %%zmm0,%%zmm0,%%zmm6\n vaddpd %%zmm0,%%zmm7,%%zmm7\n vfmadd231pd %%zmm0,%%zmm0,%%zmm8\n" ::: "memory");
    return 0;
}
