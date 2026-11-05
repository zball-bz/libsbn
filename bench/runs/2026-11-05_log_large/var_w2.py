# the reduction's weight bound with P and Q cut (variants 1..5: WFAC = 1, 2, 4, 8, 16)
OLD = 'constexpr double WFAC = 1.0;'
VARIANTS = [[(OLD, 'constexpr double WFAC = %s;' % f)] for f in ('1.0', '2.0', '4.0', '8.0', '16.0')]
