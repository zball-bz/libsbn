#!/usr/bin/env python3
# Brent-McMillan's error (docs/design/gamma.md 1): gamma - (A/B - ln n) and gamma - (A/B - C/B^2 - ln n) against
# mpmath's gamma for n = 1 .. 60 (A, B summed to convergence, C to k = 2n), scaled by e^-4n and e^-8n.
import mpmath as mp
mp.mp.dps = 600
def sums(n):
    t, H, A, B, k = mp.mpf(1), mp.mpf(0), mp.mpf(0), mp.mpf(1), 0
    while True:
        k += 1
        t *= mp.mpf(n) ** 2 / k ** 2
        H += mp.mpf(1) / k
        A += t * H
        B += t
        if k > 2 * n and t * H < mp.mpf(10) ** (-580) * A:
            return A, B
def refinement(n):
    c, C = mp.mpf(1), mp.mpf(1)
    for k in range(1, 2 * n + 1):
        c *= mp.mpf(2 * k - 1) ** 3 / (32 * k * mp.mpf(n) ** 2)   # c_k / c_(k-1) = (2k-1)^3 / (32 k n^2)
        C += c
    return C / (4 * n)
worst4 = worst8 = 0
for n in list(range(1, 21)) + [24, 32, 40, 48, 60]:
    A, B = sums(n)
    C = refinement(n)
    e1 = mp.euler - (A / B - mp.log(n))
    e2 = mp.euler - (A / B - C / B ** 2 - mp.log(n))
    r1, r2 = e1 / mp.exp(-4 * n), e2 / mp.exp(-8 * n)
    worst4, worst8 = max(worst4, abs(r1)), max(worst8, abs(r2))
    if n in (1, 2, 5, 10, 20, 40, 60):
        print('n %2d  (gamma - A/B + ln n) e^4n = %+.6f   refined: e^8n = %+.6f' % (n, float(r1), float(r2)))
print('max |error| e^4n = %.4f (pi = 3.1416), refined max |error| e^8n = %.4f' % (float(worst4), float(worst8)))
