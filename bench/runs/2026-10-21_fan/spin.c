// AVX-512 FMA load for SECONDS on the current CPU (8 independent chains, like an FFT kernel's FP mix).
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
int main(int argc, char **argv) {
    double secs = argc > 1 ? atof(argv[1]) : 60;
    __m512d a[8], m = _mm512_set1_pd(0.999999), c = _mm512_set1_pd(1e-9);
    for (int i = 0; i < 8; ++i) a[i] = _mm512_set1_pd(1.0 + i);
    struct timespec t0, t;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    long it = 0;
    do {
        for (int k = 0; k < 4096; ++k)
            for (int i = 0; i < 8; ++i) a[i] = _mm512_fmadd_pd(a[i], m, c);
        ++it;
        clock_gettime(CLOCK_MONOTONIC, &t);
    } while ((t.tv_sec - t0.tv_sec) + 1e-9 * (t.tv_nsec - t0.tv_nsec) < secs);
    double s = 0;
    for (int i = 0; i < 8; ++i) s += _mm512_reduce_add_pd(a[i]);
    printf("%ld %g\n", it, s);
    return 0;
}
