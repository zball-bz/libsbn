# 函数家族与实现（生成，tools/implementations.py；契约 03 "一份实现"）

src/ 下每个源文件恰好属于 config/families.json 的一个家族；每个家族写明它按函数、按级有哪些实现，并点出同一函数的
第二份实现（现在没有）。新文件不归类，构建就失败。

24 个家族，453 个文件。

## infrastructure（28 个文件）

Not a function family: status, frame, checks and plan shapes (common), the CPU check, the team runtime, the optional dual-backend GPU runtime/primitives/code-object loader (gpu), the memory region, and the entry specification generated from spec/entries.json.

`common/algo.hpp`, `common/check.cpp`, `common/check.hpp`, `common/f64.hpp`, `common/frame.hpp`, `common/machine.hpp`, `common/overlap.hpp`, `common/plan_shape.hpp`, `common/query_count.cpp`, `common/query_count.hpp`, `common/status.hpp`, `common/x86_64/machine.hpp`, `cpu/cpu.hpp`, `cpu/x86_64/cpu.cpp`, `gen/entries.hpp`, `gpu/compat.hpp`, `gpu/prim/gcn_gfx1151.hpp`, `gpu/prim/generic.hpp`, `gpu/prim/prim.hpp`, `gpu/prim/ptx_sm89.hpp`, `gpu/runtime.gpu.cpp`, `gpu/runtime.hpp`, `region/region.cpp`, `region/region.hpp`, `team/exec.hpp`, `team/team.cpp`, `team/team.hpp`, `team/x86_64/wait.inc`

## linear word kernels（9 个文件）

add_n, sub_n, mul_1, addmul_1, addmul_2, submul_1: one assembly kernel each (GMP-derived, LGPL notices kept); word.hpp declares them with the small inline word helpers. plan/linear: the same kernels split over a team (chunks, carries joined), no second arithmetic.

`core/word.hpp`, `core/x86_64/add_n.s`, `core/x86_64/addmul_1.s`, `core/x86_64/addmul_2.s`, `core/x86_64/mul_1.s`, `core/x86_64/sub_n.s`, `core/x86_64/submul_1.s`, `plan/linear.cpp`, `plan/linear.hpp`

## integer product, S tier（23 个文件）

Full products and squares: scalar schoolbook (generated basecases to 16, rows above), then u52 (IFMA ladder) to the PQ16 handover. High halves (mulhigh / sqrhigh n = 5..20): high_fixed.S, whose bodies the fp multiplication enters too (one copy).

`core/basecase.cpp`, `core/u52/avx512/addsub_nc.inc`, `core/u52/avx512/bdiv.cpp`, `core/u52/avx512/canon.hpp`, `core/u52/avx512/cvt.hpp`, `core/u52/avx512/interp.hpp`, `core/u52/avx512/lane.hpp`, `core/u52/avx512/mul.hpp`, `core/u52/avx512/mul_small.hpp`, `core/u52/avx512/mulhigh.hpp`, `core/u52/avx512/mulmid.hpp`, `core/u52/avx512/mulmid_kara.hpp`, `core/u52/avx512/mulmid_win.hpp`, `core/u52/avx512/u52.cpp`, `core/u52/mparam.hpp`, `core/u52/u52.hpp`, `core/x86_64/gen/mulfull.hpp`, `core/x86_64/gen/mulhigh_l0.hpp`, `core/x86_64/high_fixed.S`, `core/x86_64/mul_basecase_le16.S`, `core/x86_64/mul_rows.S`, `core/x86_64/sqr_2_3.s`, `core/x86_64/sqr_small.S`

## integer product, M tier（16 个文件）

PQ16: the double-precision FFT products (flat and blocked transforms, folds), its root tables (tools/gen_pq_roots.py) and its measured envelope and rules (generated).

`core/pq16/avx512/ct.hpp`, `core/pq16/avx512/engine.hpp`, `core/pq16/avx512/mt.hpp`, `core/pq16/avx512/pq16.cpp`, `core/pq16/avx512/variable.hpp`, `core/pq16/cost_model.hpp`, `core/pq16/kernels.hpp`, `core/pq16/numeric_domain.hpp`, `core/pq16/pq16.hpp`, `core/pq16/root_bank.cpp`, `core/pq16/root_bank.hpp`, `core/pq16/roots.hpp`, `core/pq16/segcarry.hpp`, `gen/znver5/pq16_envelope.hpp`, `gen/znver5/pq16_fold.hpp`, `gen/znver5/pq16_rest.hpp`

## integer product, L tier（32 个文件）

NTT48: number-theoretic transforms over primes a 2^36 + 1 (Flat and Bailey, on a team), its plan and the measured rules (generated).

`core/ntt48/avx512/arith.hpp`, `core/ntt48/avx512/codec.hpp`, `core/ntt48/avx512/col.hpp`, `core/ntt48/avx512/emit.hpp`, `core/ntt48/avx512/engine.hpp`, `core/ntt48/avx512/flat.hpp`, `core/ntt48/avx512/fuse.hpp`, `core/ntt48/avx512/instance.hpp`, `core/ntt48/avx512/np10.cpp`, `core/ntt48/avx512/np4.cpp`, `core/ntt48/avx512/np5.cpp`, `core/ntt48/avx512/np6.cpp`, `core/ntt48/avx512/np7.cpp`, `core/ntt48/avx512/np8.cpp`, `core/ntt48/avx512/np9.cpp`, `core/ntt48/avx512/rows.hpp`, `core/ntt48/avx512/tables.hpp`, `core/ntt48/avx512/tile.hpp`, `core/ntt48/build_contract.hpp`, `core/ntt48/coefficient_bound.hpp`, `core/ntt48/geom.hpp`, `core/ntt48/geometry_policy.hpp`, `core/ntt48/instances.hpp`, `core/ntt48/plan.hpp`, `core/ntt48/root_bank.cpp`, `core/ntt48/root_bank.hpp`, `core/ntt48/scratch_adapter.hpp`, `gen/znver5/ntt48_loaded_rule.hpp`, `gen/znver5/ntt48_rule.hpp`, `gen/znver5/ntt48_team_rule.hpp`, `plan/ntt48.cpp`, `plan/ntt48.hpp`

## integer product, routing and spectra（15 个文件）

One router for every product (sbn4::mul / sqr and the planned callers): the tier by the measured route table, unbalanced shapes, folds with a short product, product slots for composites, and stored spectra (PQ16 and NTT48). It runs the tiers above; it has no arithmetic of its own.

`gen/znver5/route_mul.hpp`, `gen/znver5/team_load_cost.hpp`, `plan/avx512/route_lookup.hpp`, `plan/backend.hpp`, `plan/fold.cpp`, `plan/fold.hpp`, `plan/mul.cpp`, `plan/mul.hpp`, `plan/mul_blocked.inc`, `plan/mul_ntt48.inc`, `plan/mul_route.inc`, `plan/slot.cpp`, `plan/slot.hpp`, `plan/spectrum.cpp`, `plan/spectrum.hpp`

## middle product（3 个文件）

Bounded-error middle product: register-window basecases (mulmid_rows.S), the transposed transforms of PQ16 and NTT48 (in those tiers' files) and the plan.

`core/x86_64/mulmid_rows.S`, `plan/mulmid.cpp`, `plan/mulmid.hpp`

## division（13 个文件）

Quotient and remainder: word division, short division (one or two limbs), schoolbook, Newton reciprocal blocks with fdiv residues (plan/div, plan/residue), Hensel (exact, binary) division (bdiv). The fp division is a separate function (fp kernels).

`core/bdiv.cpp`, `core/bdiv.hpp`, `core/div_school.cpp`, `core/div_school.hpp`, `core/div_short.cpp`, `core/div_short.hpp`, `core/div_word.hpp`, `plan/bdiv.cpp`, `plan/bdiv.hpp`, `plan/div.cpp`, `plan/div.hpp`, `plan/residue.cpp`, `plan/residue.hpp`

## square root（2 个文件）

Integer sqrtrem / sqrt / exact square root by the fp inverse root (Newton) on the product tiers; one implementation.

`plan/sqrt.cpp`, `plan/sqrt.hpp`

## gcd（13 个文件）

gcd, gcdext, jacobi, kronecker: the small (Lehmer, AVX-512) core and the subquadratic recursion on the product tiers (team dots).

`core/gcd/avx512/rows.cpp`, `core/gcd/avx512/small.cpp`, `core/gcd/head.hpp`, `core/gcd/jacobi.hpp`, `core/gcd/odd.hpp`, `core/gcd/rows.hpp`, `core/gcd/small.hpp`, `plan/gcd.cpp`, `plan/gcd.hpp`, `plan/gcd_engine.inc`, `plan/gcd_ext.inc`, `plan/gcd_jacobi.inc`, `plan/gcd_recursion.inc`

## modular arithmetic（11 个文件）

Multi-limb Montgomery rings (S tier generated ADX/BMI2 ASM mul/sqr/redc n=2..8 and C++ CIOS up to 16 limbs, and 8-lane IFMA 52-bit wide rings up to 20 digits) and planned modular/number-theoretic primitives (plan/mod.*: big_mont with exact core::mulhigh REDC and PQ16 stored-spectrum REDC >= 384 limbs, Pornin u128 small odd invmod for nm=2, invmod, batch_inv, CRT, Baillie-PSW is_prime, 2-adic Newton is_perfect_power, sqrtmod/cbrtmod/rootmod).

`core/mont/avx512/ring8_wide.hpp`, `core/mont/backend.hpp`, `core/mont/mont.cpp`, `core/mont/mont.hpp`, `core/mont/ring8_wide.hpp`, `core/mont/x86_64/cios.cpp`, `core/mont/x86_64/mont_cios.S`, `plan/mod.cpp`, `plan/mod.hpp`, `plan/mod_prime.inc`, `plan/mod_roots.inc`

## modular polynomials（12 个文件）

Univariate modular polynomial arithmetic over (Z/NZ)[x] (composite or prime N >= 2, zero heap allocation, zero TLS): coarse-grained extensible ntt_port interface (p48_ifma AVX-512 IFMA 1D NTT/TFT/ITFT + 64-prime p48 bank + streaming Multi-Mod & zero-spill 10-digit GEMM Explicit-CRT + batch-8 ring8_wide leaves, and portable scalar fallback), delayed-REDC small/Karatsuba basecases, Harvey KS2 / guarded KS1 for huge moduli (> 1520 bits), Newton + fused-spectrum mulmid inv_series, monic divrem/rem, subproduct tree with precomputed inv_root, and Bostan-Lecerf-Schost Tellegen multipoint evaluation.

`poly/avx512/crt_ifma.cpp`, `poly/avx512/ntt1d_p48.cpp`, `poly/avx512/p48_internal.hpp`, `poly/crt_portable.cpp`, `poly/gen/p48_primes.hpp`, `poly/mul_ks.cpp`, `poly/mul_small.cpp`, `poly/multipoint.cpp`, `poly/ntt_port.hpp`, `poly/ops.cpp`, `poly/poly.hpp`, `poly/ring.hpp`

## radix conversion（28 个文件）

Base conversion both ways (bases 2..64, decimal specialised): leaves (word, AVX-512), divide-and-conquer trees with planned powers, the reciprocal and logarithm tables (generated).

`core/radix/avx512/decimal_tiny.hpp`, `core/radix/avx512/decimal_words.hpp`, `core/radix/avx512/leaf.cpp`, `core/radix/avx512/leaf_bits.hpp`, `core/radix/avx512/leaf_decimal.hpp`, `core/radix/avx512/leaf_emit.hpp`, `core/radix/avx512/leaf_serial.hpp`, `core/radix/avx512/leaf_tree.hpp`, `core/radix/decimal.cpp`, `core/radix/decimal.hpp`, `core/radix/gen/log2_bounds.hpp`, `core/radix/gen/radix_recip10.hpp`, `core/radix/geometry.hpp`, `core/radix/leaf.hpp`, `core/radix/leaf_constants.hpp`, `core/radix/leaf_limb.hpp`, `core/radix/leaf_parse.hpp`, `core/radix/word_base.hpp`, `plan/radix.cpp`, `plan/radix.hpp`, `plan/radix_format.cpp`, `plan/radix_format.hpp`, `plan/radix_parse.cpp`, `plan/radix_parse.hpp`, `plan/radix_powers.cpp`, `plan/radix_powers.hpp`, `plan/radix_small.cpp`, `plan/radix_small.hpp`

## fp kernels（32 个文件）

S-tier fp functions to 512 limbs (add / sub, mul / sqr, inv, div, sqrt, rsqrt, cbrt, exp, expm1, log, log1p, sin, cos, tan, atan, asin, acos, atan2): one kernel per function; the IFMA levels and the scalar entries are one function's tiers by k, not two implementations. Their tables are generated.

`core/fp/avx512/addsub.S`, `core/fp/avx512/div_km.cpp`, `core/fp/avx512/gen/div_entry.S`, `core/fp/avx512/gen/ifma_kit.S`, `core/fp/avx512/gen/inv_chain.S`, `core/fp/avx512/gen/inv_entry.S`, `core/fp/avx512/gen/rsqrt_chain.S`, `core/fp/avx512/gen/rsqrt_mid.S`, `core/fp/avx512/gen/sqrt_entry.S`, `core/fp/avx512/inv_ifma.cpp`, `core/fp/avx512/inv_sched.hpp`, `core/fp/avx512/rsqrt_entry.S`, `core/fp/avx512/rsqrt_ifma.S`, `core/fp/avx512/sqrt_block.cpp`, `core/fp/avx512/sqrt_block_digits.hpp`, `core/fp/cbrt.cpp`, `core/fp/exp.cpp`, `core/fp/exp_parts.hpp`, `core/fp/format.hpp`, `core/fp/gen/elem_tables.cpp`, `core/fp/gen/elem_tables.hpp`, `core/fp/gen/trig_tables.cpp`, `core/fp/gen/trig_tables.hpp`, `core/fp/kernel.hpp`, `core/fp/log.cpp`, `core/fp/mul_glue.cpp`, `core/fp/sqrt_km.cpp`, `core/fp/trig.cpp`, `core/fp/x86_64/gen/mul.S`, `core/fp/x86_64/recip_u1024.s`, `core/fp/x86_64/shift_add.s`, `core/fp/x86_64/sqrt_fix.cpp`

## fp routes（32 个文件）

The fp functions above 512 limbs and the composites: Newton / Karp-Markstein routes (fp.cpp and its parts fp_*.cpp), the exp burst engine (one engine for exp, log and trig since the 2026-11-06 dedup, fexp_parts), log, trig and inverse trig, hyperbolic, pow and n-th root.

`plan/fcompose.hpp`, `plan/fexp.cpp`, `plan/fexp.hpp`, `plan/fexp_parts.cpp`, `plan/fexp_parts.hpp`, `plan/fexp_parts_bsplit.hpp`, `plan/fexp_parts_chunks.hpp`, `plan/fexp_parts_run.hpp`, `plan/fexp_parts_tree.hpp`, `plan/fhyp.cpp`, `plan/fhyp.hpp`, `plan/flog.cpp`, `plan/flog.hpp`, `plan/fp.cpp`, `plan/fp.hpp`, `plan/fp_cbrt.cpp`, `plan/fp_inv.cpp`, `plan/fp_km.cpp`, `plan/fp_mul.cpp`, `plan/fp_parts.hpp`, `plan/fp_root.cpp`, `plan/fp_rsqrt.cpp`, `plan/fpow.cpp`, `plan/fpow.hpp`, `plan/ftrig.cpp`, `plan/ftrig.hpp`, `plan/ftrig_atan.inc`, `plan/ftrig_basis.inc`, `plan/ftrig_burst.inc`, `plan/ftrig_inverse.inc`, `plan/ftrig_ring.inc`, `plan/ftrig_sct.inc`

## tuning（5 个文件）

The measured tuning table (default compiled in, a binary file at run time) and the library's tuner that measures it.

`gen/znver5/tuning_default.hpp`, `plan/tune.cpp`, `plan/tune.hpp`, `plan/tuning.cpp`, `plan/tuning.hpp`

## public interface（10 个文件）

One header per operation, inline forwarders to the plan layer (docs/design/layout.md 2.1).

`api/div.hpp`, `api/factor.hpp`, `api/fp.hpp`, `api/gcd.hpp`, `api/mod.hpp`, `api/mul.hpp`, `api/mulmid.hpp`, `api/poly.hpp`, `api/radix.hpp`, `api/sqrt.hpp`

## number theory（23 个文件）

Word number theory (Montgomery arithmetic, Miller-Rabin, kronecker, modular inverse and square/cube/k-th roots: nt/word.hpp, the only copies; series uses them), factorization (trial division, ECM lanes), the prime and polynomial sieves.

`nt/avx512/lanes.hpp`, `nt/avx512/sieve.hpp`, `nt/avx512/trial.hpp`, `nt/backend.hpp`, `nt/buckets.hpp`, `nt/ecm_lanes.hpp`, `nt/factor.hpp`, `nt/factor_tune.hpp`, `nt/factor_word.cpp`, `nt/gen/ecm_tables.hpp`, `nt/gen/sieve_wheel.hpp`, `nt/hrr.cpp`, `nt/hrr.hpp`, `nt/lane_moduli.hpp`, `nt/lanes.hpp`, `nt/poly_sieve.cpp`, `nt/poly_sieve.hpp`, `nt/prime_lanes.hpp`, `nt/prime_sieve.cpp`, `nt/prime_sieve.hpp`, `nt/prime_word.cpp`, `nt/word.cpp`, `nt/word.hpp`

## general factorization（61 个文件）

Pollard P-1, General EECM/ECM (BBLP Theorem 5.3 a = +1 Edwards Stage 1 in 8-lane AVX-512 IFMA ring8_wide plus arbitrary-precision fallback, birational map to Montgomery x-only, dual-tier Stage 2 with 8-lane SIMD affine BSGS and src/poly/ Bostan-Lecerf-Schost multipoint evaluation with two-level zero-collision factor fallback), and SIQS with shared GNFS-ready index-calculus backend (canonical relation pool, unified Purge + Cavallar Markowitz k-way Merge, multi-threaded 64-bit Montgomery Block Lanczos over GF(2) on sbn4::team, Gray-code Q/Q2 self-initializing polynomials, ISA-isolated AVX-512BW/VL 32 KB L1 block sieve + 64-prime batched vpcompressd 32-bit bucket scatter + zero-branch cmov medium sieve + 32-lane 16-bit & 16-lane 32-bit Hensel resieve + 64-way AVX-512 IFMA batched 2LP/3LP cofactorizer built on nt::factor_words_with, and core::mont square root).

`factor/avx512/ecm_edwards8.cpp`, `factor/avx512/filter_avx512.cpp`, `factor/avx512/gnfs_avx512.cpp`, `factor/avx512/siqs_avx512.cpp`, `factor/avx512/siqs_avx512.hpp`, `factor/cofact.cpp`, `factor/cofact.hpp`, `factor/ecm.cpp`, `factor/ecm.hpp`, `factor/ecm_curves.cpp`, `factor/ecm_internal.hpp`, `factor/ecm_stage2_poly.cpp`, `factor/factor_common.cpp`, `factor/factor_common.hpp`, `factor/filter.cpp`, `factor/filter.hpp`, `factor/filter_simd.hpp`, `factor/gf2.cpp`, `factor/gf2.hpp`, `factor/gnfs.hpp`, `factor/gnfs/batch_smooth.cpp`, `factor/gnfs/batch_smooth.hpp`, `factor/gnfs/driver.cpp`, `factor/gnfs/fb.cpp`, `factor/gnfs/fb.hpp`, `factor/gnfs/lattice.cpp`, `factor/gnfs/lattice.hpp`, `factor/gnfs/poly.hpp`, `factor/gnfs/poly_select.cpp`, `factor/gnfs/rels.cpp`, `factor/gnfs/rels.hpp`, `factor/gnfs/sieve.cpp`, `factor/gnfs/sieve.hpp`, `factor/gnfs/sieve_simd.hpp`, `factor/gnfs/sqrt.cpp`, `factor/gnfs/sqrt.hpp`, `factor/gpu/gf2_gpu.hpp`, `factor/gpu/gf2_gpu_driver.cpp`, `factor/gpu/gf2_gpu_ops.hpp`, `factor/gpu/gnfs_gpu.hpp`, `factor/gpu/gnfs_gpu_driver.cpp`, `factor/gpu/gnfs_gpu_ops.hpp`, `factor/gpu/gnfs_poly_gpu.hpp`, `factor/gpu/gnfs_poly_gpu_driver.cpp`, `factor/gpu/gnfs_poly_gpu_ops.hpp`, `factor/gpu/kernels/gf2_lanczos.gpu.cpp`, `factor/gpu/kernels/gnfs_poly.gpu.cpp`, `factor/gpu/kernels/gnfs_sieve.gpu.cpp`, `factor/gpu/kernels/siqs_generic.gpu.cpp`, `factor/gpu/siqs_gpu.hpp`, `factor/gpu/siqs_gpu_driver.cpp`, `factor/gpu/siqs_gpu_ops.hpp`, `factor/pm1.cpp`, `factor/pm1.hpp`, `factor/relations.hpp`, `factor/siqs.cpp`, `factor/siqs.hpp`, `factor/siqs_internal.hpp`, `factor/siqs_poly.cpp`, `factor/siqs_sieve.cpp`, `factor/siqs_sqrt.cpp`

## binary splitting and constants（54 个文件）

The series engine (trees, leaves, exact leaf batches, cancellation), the constants catalog (pi, e, log 2, zeta 3, Catalan, gamma, log n), the exp and trig bases.

`series/basis_lattice.hpp`, `series/cancel/avx512/vectors.cpp`, `series/cancel/cancel.cpp`, `series/cancel/cancel.hpp`, `series/cancel/factored.cpp`, `series/cancel/factored.hpp`, `series/catalog.cpp`, `series/catalog.hpp`, `series/chain.cpp`, `series/constant.cpp`, `series/constant.hpp`, `series/engine.hpp`, `series/engine/account.cpp`, `series/engine/internal.hpp`, `series/engine/limited.cpp`, `series/engine/merge.cpp`, `series/engine/product.cpp`, `series/engine/serial.cpp`, `series/engine/tree.cpp`, `series/engine/values.cpp`, `series/exp_basis.cpp`, `series/exp_basis.hpp`, `series/facts.cpp`, `series/facts.hpp`, `series/gen/constant_tables.hpp`, `series/gen/exp_basis_pairs.hpp`, `series/gen/log_relations.hpp`, `series/harmonic.cpp`, `series/harmonic.hpp`, `series/harmonic_chain.inc`, `series/harmonic_fork.inc`, `series/harmonic_lcm.inc`, `series/harmonic_leaf.inc`, `series/harmonic_merge.inc`, `series/harmonic_pair.inc`, `series/leaf/avx512/diff.hpp`, `series/leaf/backend.hpp`, `series/leaf/batch.cpp`, `series/leaf/diff.cpp`, `series/leaf/diff.hpp`, `series/leaf/exact.cpp`, `series/leaf/exact.hpp`, `series/leaf/values.cpp`, `series/leaf/values.hpp`, `series/leaf/words.cpp`, `series/logn.cpp`, `series/logn.hpp`, `series/merge.hpp`, `series/ops.hpp`, `series/plan.cpp`, `series/plan.hpp`, `series/term.hpp`, `series/trig_basis.cpp`, `series/trig_basis.hpp`

## balls（4 个文件）

The radius type (mag) and the real ball operations and elementary functions over the fp functions; no arithmetic of their own beyond the radius.

`ball/ball.hpp`, `ball/elem.cpp`, `ball/elem.hpp`, `ball/mag.hpp`

## partition numbers（9 个文件）

p(n) by the Hardy-Ramanujan-Rademacher series over the fp functions, the constants engine, the polynomial sieve and nt/hrr's A_k(n); exact fixed-point accumulation of the terms; Euler's recurrence for small n.

`partitions/cospi.cpp`, `partitions/cospi.hpp`, `partitions/fixed.hpp`, `partitions/pn.cpp`, `partitions/pn.hpp`, `partitions/pn_big.inc`, `partitions/pn_double.hpp`, `partitions/pn_shared.inc`, `partitions/pn_small.inc`

## special functions（12 个文件）

Bernoulli numbers (exact and fixed point, by the zeta series run backwards), the Gamma family and real zeta over the fp functions, the constants engine and the integer products (docs/design/special-gamma.md).

`special/bernoulli.cpp`, `special/bernoulli.hpp`, `special/gamma.cpp`, `special/gamma.hpp`, `special/gamma_context.inc`, `special/gamma_factorial.inc`, `special/gamma_int.inc`, `special/gamma_low.inc`, `special/gamma_stirling.inc`, `special/gamma_table.inc`, `special/gen/rgamma_taylor.cpp`, `special/gen/rgamma_taylor.hpp`

## C++ types（6 个文件）

sbn4::Integer and sbn4::Ball over the plan, fp and ball layers (contract 08); no arithmetic of their own beyond two-limb fast paths.

`cxx/ball.cpp`, `cxx/ball.hpp`, `cxx/block.hpp`, `cxx/integer.cpp`, `cxx/integer.hpp`, `cxx/scope.hpp`
