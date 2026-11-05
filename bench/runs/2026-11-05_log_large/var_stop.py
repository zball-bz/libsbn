# the burst method's stop depth: Wd >> s (variants 1..4: s = 6, 7, 8, 9; 7 = exp's burst_stop)
OLD = '    const int64_t Dend = method == M_DIOPH ? Wd : burst_stop(Wd);'
VARIANTS = [[(OLD, '    const int64_t Dend = method == M_DIOPH ? Wd : std::max<int64_t>(1, Wd >> %d);' % s)] for s in (6, 7, 8, 9)]
