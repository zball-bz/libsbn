# the weight bound in 2304 .. 3584: 64 Wd (variants 1, 4), 64 min(2 Wd, 4096) (2, 3)
OLD = '        const double maxw = WFAC * 64.0 * double(Wd);'
A = '        const double maxw = 64.0 * double(Wd);'
B = '        const double maxw = 64.0 * double(std::max<int64_t>(Wd, std::min<int64_t>(2 * Wd, 4096)));'
W = ('constexpr double WFAC = 1.0;', '[[maybe_unused]] constexpr double WFAC = 1.0;')
VARIANTS = [[(OLD, A), W], [(OLD, B), W], [(OLD, B), W], [(OLD, A), W]]
