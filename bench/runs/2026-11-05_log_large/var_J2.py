# dioph's chunks: J = 0 against 2 and 3 between 768 and 1120 (variants 1..3: J = 0, 2, 3)
OLD = 'int log_chunks_of(int64_t W) noexcept { return W <= 1120 ? 0 : W <= 1360 ? 2 : 3; }'
VARIANTS = [[(OLD, 'int log_chunks_of(int64_t) noexcept { return %d; }' % j)] for j in (0, 2, 3)]
