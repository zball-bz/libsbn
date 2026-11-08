# the reduction's weight bound maxw = f 64 Wd (variants 1..4: f = 1/4, 1/2, 1, 2) and the series' block length m = g
# blocks_of(N) (variants 5..8: g = 0.5, 0.75, 1.5, 2)
OLDW = '        const double maxw = 64.0 * double(Wd);'
OLDM = '        const int m = int(std::max<int64_t>(1, std::min<int64_t>(blocks_of(N), mfit)));'
VARIANTS = [[(OLDW, '        const double maxw = %s * 64.0 * double(Wd);' % f)] for f in ('0.25', '0.5', '1.0', '2.0')]
VARIANTS += [[(OLDM, '        const int m = int(std::max<int64_t>(1, std::min<int64_t>(int64_t(%s * blocks_of(N) + 0.5), mfit)));' % g)]
             for g in ('0.5', '0.75', '1.5', '2.0')]
