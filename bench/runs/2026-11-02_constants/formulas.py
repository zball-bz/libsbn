# check y-cruncher-format hypergeometric formulas: factor Q, R over the integers, evaluate the value
import sympy as sp, mpmath as mp
mp.mp.dps = 60
k = sp.symbols('k')
def poly(c): return sum(sp.Integer(x) * k**i for i, x in enumerate(c))
F = {
 'catalan pilehrood short': (1, 0, 2, [15, -184, 580], [225, -3240, 14904, -23328, 11664], [0, 0, 0, -32, 64], mp.catalan),
 'log2 zuniga ii': (1, 0, 2, [-297, 1794], [1080, -7776, 7776], [0, -1, 2], mp.log(2)),
 'log2 zuniga i': (1, 0, 3, [-13858, 223397, -742257, 686430], [73920, -1271808, 5253120, -7962624, 3981312], [0, -2, 13, -27, 18], mp.log(2)),
 'log2 xiao': (1, 0, 4, [-81891, 1209726, -4300512, 3927264], [272160, -4320000, 18720000, -28800000, 14400000], [0, -3, 22, -48, 32], mp.log(2)),
 'zeta3 az': (1, 77, 64, [0, 0, 0, 0, 0, 77, 250, 205], [-32, -320, -1280, -2560, -2560, -1024], [0, 0, 0, 0, 0, 1], mp.zeta(3)),
}
for name, (cp, cq, cd, P, Q, R, want) in F.items():
    p, q, r = poly(P), poly(Q), poly(R)
    s, t, term = mp.mpf(0), mp.mpf(1), None
    for j in range(1, 400):
        pv, qv, rv = [mp.mpf(int(x.subs(k, j))) for x in (p, q, r)]
        s += t * pv / qv
        t *= rv / qv
    val = (cp * s + cq) / cd
    lead = float(R[-1]) / float(Q[-1])
    print(name, 'Q =', sp.factor(q), ' R =', sp.factor(r), ' P =', sp.factor(p))
    print('   value error', mp.nstr(val - want, 5), ' bits/term', round(-float(mp.log(abs(lead), 2)), 2))
