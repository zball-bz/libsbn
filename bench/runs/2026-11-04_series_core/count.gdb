set pagination off
set breakpoint pending on
rbreak bit_sweep[(]
rbreak series::log2_linear_sum[(]
rbreak series::series_tail_bits[(]
rbreak series::series_range_log2[(]
rbreak series::series_attenuation[(]
rbreak twos_sum[(]
rbreak poly_log2_upper[(]
rbreak plan::mul_need_of[(]
rbreak engine::levels_of[(]
rbreak plan::fp_[a-z_]*query[(]
rbreak plan::format_query[(]
rbreak series::series_query[(]
commands 1-40
silent
continue
end
run
info breakpoints
