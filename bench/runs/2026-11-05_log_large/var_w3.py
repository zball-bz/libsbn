# WFAC 1 against 2, each twice in swapped order (variants 1..4: 2, 1, 1, 2)
OLD = 'constexpr double WFAC = 1.0;'
VARIANTS = [[(OLD, 'constexpr double WFAC = %s;' % f)] for f in ('2.0', '1.0', '1.0', '2.0')]
