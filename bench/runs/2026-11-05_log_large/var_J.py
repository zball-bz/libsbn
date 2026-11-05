# dioph's chunks after the reduction: J fixed (variants 1..5: J = 0 .. 4)
OLD = 'int log_chunks_of(int64_t W) noexcept { return W <= 1120 ? 0 : W <= 1360 ? 2 : 3; }'
VARIANTS = [[(OLD, 'int log_chunks_of(int64_t) noexcept { return %d; }' % j)] for j in range(5)]
