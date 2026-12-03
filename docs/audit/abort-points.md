# 库的 abort 点（生成，tools/abort_points.py；契约 02 "abort 审计"）

每个 abort 点都标明它守护什么：invariant（库的缺陷，每种构建都查）、precondition（调用者的前置条件，只在 checked
构建里查；release 里违反是未定义行为，契约 01、03）、trap（汇编的 ud2、__builtin_trap、std::abort，旁边的注释写明）。
按文件列出名字和次数，不带行号。

合计：invariant 367，precondition 377，trap 10，146 个文件。

## src/api/fp.hpp

- precondition: fp acos: an open basis
- precondition: fp acosh: an open basis
- precondition: fp asin: an open basis
- precondition: fp asinh: an open basis
- precondition: fp atan2: an open basis
- precondition: fp atanh: an open basis
- precondition: fp cosh: an open basis
- precondition: fp log1p: an open basis
- precondition: fp log: an open basis
- precondition: fp pow: an open basis
- precondition: fp root: an open basis
- precondition: fp sinh: an open basis
- precondition: fp tanh: an open basis

## src/common/frame.hpp

- invariant: frame take count without overflow
- invariant: frame take within the claimed bytes
- precondition: frame rewind to an earlier mark
- precondition: frame take_unchecked count without overflow
- precondition: frame take_unchecked within the claimed bytes

## src/core/basecase.cpp

- precondition: mul_basecase lengths >= 1
- precondition: mul_basecase: r apart from a and b
- precondition: mulmid_basecase an >= bn >= 1
- precondition: mulmid_basecase: r apart from a and b
- precondition: sqr_basecase length >= 1
- precondition: sqr_basecase: r apart from a

## src/core/bdiv.cpp

- precondition: bdiv_q_school: odd divisor

## src/core/div_school.cpp

- precondition: div_school: a divisor of at least three limbs

## src/core/div_short.cpp

- precondition: div_short: a one- or two-limb divisor
- precondition: div_short: the remainder in below the divisor (×2)

## src/core/fp/avx512/div_km.cpp

- trap: abort: the Karatsuba rows equal the reference rows (KM_KARA_CHECK only)

## src/core/fp/avx512/gen/div_entry.S

- trap: invariant: the first quotient limb does not overflow (the later steps correct in place)
- trap: precondition: k <= 512 (core/fp/kernel.hpp); the reciprocal above k = 34 goes to the IFMA levels

## src/core/fp/avx512/gen/inv_entry.S

- trap: invariant: the table's (w, m) keys reached by no k

## src/core/fp/avx512/gen/rsqrt_chain.S

- trap: invariant: the schedule reaches no other vector count

## src/core/fp/avx512/gen/sqrt_entry.S

- trap: precondition: k <= 512 (core/fp/kernel.hpp)

## src/core/fp/avx512/rsqrt_entry.S

- trap: precondition: the seed entry's ns in 5..8

## src/core/fp/avx512/rsqrt_ifma.S

- trap: precondition: k <= 512 (core/fp/kernel.hpp)

## src/core/fp/exp.cpp

- precondition: fp exp: k <= exp_max_limbs (the S tier)
- precondition: fp expm1: expm1_need <= exp_max_limbs, and exp_need <= exp_max_limbs or tiny (the S tier)

## src/core/fp/exp_parts.hpp

- invariant: fp tiny_cubic: \|x\| < 1 within the result's need

## src/core/fp/kernel.hpp

- precondition: fp acos: the S tier
- precondition: fp acos: z disjoint from the input
- precondition: fp acos: \|x\| <= 1 and leps
- precondition: fp add: inputs and leps
- precondition: fp add: z disjoint from the inputs
- precondition: fp asin: the S tier
- precondition: fp asin: z disjoint from the input
- precondition: fp asin: \|x\| <= 1 and leps
- precondition: fp atan2: inputs (not both zero) and leps
- precondition: fp atan2: the S tier
- precondition: fp atan2: z disjoint from the inputs
- precondition: fp atan: input and leps
- precondition: fp atan: the S tier
- precondition: fp atan: z disjoint from the input
- precondition: fp cbrt: input and leps
- precondition: fp cbrt: k <= 512 (the S tier)
- precondition: fp cbrt: z disjoint from the input
- precondition: fp cos: input and leps
- precondition: fp cos: the S tier
- precondition: fp cos: z disjoint from the input
- precondition: fp div: inputs and leps
- precondition: fp div: k <= 512 (the S tier)
- precondition: fp div: z disjoint from the inputs
- precondition: fp exp: input and leps
- precondition: fp exp: k <= exp_max_limbs (the S tier)
- precondition: fp exp: z disjoint from the input
- precondition: fp expm1: expm1_need <= exp_max_limbs, and exp_need <= exp_max_limbs or tiny (the S tier)
- precondition: fp expm1: input and leps
- precondition: fp expm1: z disjoint from the input
- precondition: fp inv: input and leps
- precondition: fp inv: k <= 512 (the S tier)
- precondition: fp inv: z disjoint from the input
- precondition: fp log1p: k <= log_max_limbs (the S tier)
- precondition: fp log1p: x > -1 and leps
- precondition: fp log1p: z disjoint from the input
- precondition: fp log: k <= log_max_limbs (the S tier)
- precondition: fp log: x > 0 and leps
- precondition: fp log: z disjoint from the input
- precondition: fp mul: inputs and leps
- precondition: fp mul: k <= 512 (the S tier)
- precondition: fp mul: z disjoint from the inputs
- precondition: fp rsqrt: k <= 512 (the S tier)
- precondition: fp rsqrt: x > 0 and leps
- precondition: fp rsqrt: z disjoint from the input
- precondition: fp sin: input and leps
- precondition: fp sin: the S tier
- precondition: fp sin: z disjoint from the input
- precondition: fp sqr: input and leps
- precondition: fp sqr: k <= 512 (the S tier)
- precondition: fp sqr: z disjoint from the input
- precondition: fp sqrt: k <= 512 (the S tier)
- precondition: fp sqrt: x > 0 and leps
- precondition: fp sqrt: z disjoint from the input
- precondition: fp sub: inputs and leps
- precondition: fp sub: z disjoint from the inputs
- precondition: fp tan: input and leps
- precondition: fp tan: the S tier
- precondition: fp tan: z disjoint from the input

## src/core/fp/log.cpp

- invariant: fp log: W within the table

## src/core/fp/trig.cpp

- invariant: fp trig: atan's rest below 2^-(8 L - 1)
- invariant: fp trig: the quotient's estimate not above q
- invariant: fp trig: the rest below 2^-(R - 1)

## src/core/gcd/avx512/rows.cpp

- invariant: gcd rows: a composed row fits its room
- invariant: gcd rows: a reduction's rows stay nonnegative
- invariant: gcd rows: a reduction's u52 rows stay nonnegative
- precondition: rows_compose: n >= 1, entries below 2^63
- precondition: rows_reduce52: n >= 1, entries below 2^63
- precondition: rows_reduce: n >= 1, entries below 2^63
- precondition: rows_reduce_stripe: n >= 1, entries below 2^63

## src/core/gcd/avx512/small.cpp

- invariant: gcd remainder: at most two add-backs
- invariant: gcd remainder: the window's top limb cancels
- invariant: gcd small: the larger u52 row minus the smaller
- precondition: gcd_small: operands of at most small_max limbs, or one of at most two
- precondition: jacobi_small: operands of at most small_max limbs, or one of at most two

## src/core/mont/mont.cpp

- invariant: core::mont::pow: n in [1, 16]
- precondition: core::mont::init: odd M > 1, 1 <= n <= max_limbs, top limb nonzero

## src/core/mont/x86_64/cios.cpp

- invariant: mul_cios: n in [1, 16]
- invariant: mul_u52_redc_13_16: n in [13, 16]
- invariant: redc: n in [1, 16]
- invariant: sqr_redc_5_16: n in [5, 16]

## src/core/ntt48/avx512/emit.hpp

- invariant: direct CRT table width

## src/core/ntt48/avx512/engine.hpp

- invariant: the reversed rows' wide decode

## src/core/ntt48/avx512/instance.hpp

- invariant: dual flat span base
- invariant: ntt48 bailey_forward_mac2: geometry replay
- invariant: ntt48 bailey_mac: a streamed fused Bailey MAC2 plan
- invariant: ntt48 bailey_mac: geometry replay
- invariant: ntt48 bailey_mac_mat: geometry replay
- invariant: ntt48 forward_mac2: a Flat MAC2 plan
- invariant: ntt48 forward_mac2: side indices in [0, 2)
- invariant: ntt48 forward_mac: the dot's sides among the forwarded (×2)
- invariant: ntt48 lean: a product's prime groups
- invariant: ntt48 mac: a Flat plan of two terms (×2)
- invariant: ntt48 mac_mat: a Flat MAC2 plan
- invariant: ntt48 plan geometry replay (×2)
- invariant: ntt48 scratch sizer
- invariant: ntt48 stored spectra: 1 .. ntt48_forward_max sides (×2)
- invariant: ntt48 stored spectrum: a linear Flat product
- invariant: ntt48 stored spectrum: a middle plan or a linear Flat product
- invariant: ntt48: actual_an within plan.an
- invariant: streamed E1 whole-line row unit

## src/core/ntt48/avx512/rows.hpp

- invariant: prepared inverse scale

## src/core/ntt48/avx512/tables.hpp

- invariant: p48 factor order
- invariant: p48 tower order

## src/core/ntt48/avx512/tile.hpp

- invariant: paired A writeback frontier

## src/core/pq16/avx512/engine.hpp

- invariant: pq16 immutable table build
- invariant: pq16 table construction only
- precondition: pq16 planned length
- precondition: pq16 prepared basis

## src/core/pq16/avx512/mt.hpp

- invariant: segment carry bridges to the front chain

## src/core/pq16/avx512/pq16.cpp

- invariant: CT numerical emit invariant
- invariant: pq16 cyclic numerical emit invariant
- invariant: pq16 dot numerical emit invariant
- invariant: pq16 dot rows: a 2 x 2 matrix's rows
- invariant: pq16 dot rows: a 2 x 2 matrix's rows, a part of them
- invariant: pq16 numerical emit/shape invariant
- invariant: pq16 spectrum: a CT shape's radix
- invariant: pq16 stored-spectrum numerical emit invariant
- invariant: variable FFT numerical emit invariant
- invariant: variable FFT numerical emit invariant (team)
- precondition: mul_pq16: pq16_supported(shape, an, bn) and its scratch
- precondition: mul_pq16: r apart from a and b
- precondition: mul_pq16_cyclic: pq16_cyclic_code_supported(shape, an, bn) and its scratch
- precondition: mul_pq16_cyclic: r apart from b, a or apart
- precondition: mul_pq16_team: pq16_supported(shape, an, bn)
- precondition: mul_pq16_team: r apart from a and b
- precondition: pq16 supported shape

## src/core/pq16/segcarry.hpp

- precondition: segment carry composition domain
- precondition: segment carry input span
- precondition: segment carry length fits size_t
- precondition: segment carry output span
- precondition: segment carry prefix spans
- precondition: segment carry raw summary domain
- precondition: segment carry repair domain
- precondition: segment carry transfer domain

## src/core/radix/avx512/leaf.cpp

- precondition: integer block shape
- precondition: radix chunk count
- precondition: radix emit word count
- precondition: radix parse word count

## src/core/radix/avx512/leaf_bits.hpp

- invariant: radix bit width (×2)

## src/core/radix/avx512/leaf_serial.hpp

- invariant: serial fraction leading carry
- precondition: serial fraction shape

## src/core/radix/avx512/leaf_tree.hpp

- invariant: block tree seam
- invariant: block tree terminal precision
- precondition: block tree base
- precondition: block tree homogeneous batch
- precondition: block tree lanes
- precondition: block tree shape

## src/core/radix/decimal.cpp

- precondition: decimal small: 1..8 limbs

## src/core/radix/geometry.hpp

- precondition: radix logarithm bound range

## src/core/u52/avx512/bdiv.cpp

- precondition: bdiv_q_u52: a dividend of a limb at least (×2)
- precondition: bdiv_q_u52: an odd divisor of at most 32 limbs, one to three dividends

## src/core/u52/avx512/interp.hpp

- precondition: u52: na > 0 && nb > 0 (×2)

## src/core/u52/avx512/mul.hpp

- precondition: u52: 0 < s && s <= n && 0 < t && t <= n && n >= 2
- precondition: u52: 0 < s && s <= n && 0 < t && t <= n && s + t > n && s + t >= 3
- precondition: u52: an >= bn (×2)
- precondition: u52: an >= bn && 0 < s && s <= n && 0 < t && t <= n && n >= 2
- precondition: u52: n >= 2 && twor >= 2

## src/core/u52/avx512/mulmid_kara.hpp

- precondition: u52 mulmid: MULMID_KARA_THRESHOLD >= 8 && MULMID_KARA_THRESHOLD <= 500 && n <= 1024

## src/core/u52/avx512/u52.cpp

- invariant: a thin middle strip carries nothing out
- precondition: mul_u52 range
- precondition: mulhigh range
- precondition: mullo_u52 range
- precondition: mulmid_u52 range

## src/core/word.hpp

- precondition: add_n carry_in <= 1
- precondition: add_n: r is a or b, or apart from them
- precondition: addmul_1: r apart from a
- precondition: addmul_2 n >= 2
- precondition: addmul_2: r apart from a and b
- precondition: mul_1: r is a, or apart from it
- precondition: sub_n borrow_in <= 1
- precondition: sub_n: r is a or b, or apart from them
- precondition: submul_1: r apart from a

## src/cxx/ball.cpp

- trap: abort: precondition, every build (contract 08): an inexact operator has an operand with a precision

## src/cxx/integer.cpp

- precondition: Integer crt: r and M_out distinct
- precondition: Integer divrem: q and r distinct
- precondition: Integer from_string: base 2..64
- precondition: Integer gcdext: g and x distinct
- precondition: Integer gcdext: g and y distinct
- precondition: Integer gcdext: x and y distinct
- precondition: Integer to_string: base 2..64
- trap: abort: precondition, every build (contract 08): an operator's divisor is not zero

## src/factor/avx512/ecm_edwards8.cpp

- invariant: mont8_ladder_pair: k >= 1

## src/factor/ecm_stage2_poly.cpp

- invariant: mont ladder_pair: k >= 1

## src/factor/factor_common.cpp

- invariant: encode_wnaf: positive odd top digit
- invariant: encode_wnaf: skip fits uint16_t
- invariant: prime_power_chunk: sieve cap
- invariant: stage1_wnaf_build: chunk cap

## src/factor/filter.cpp

- invariant: filter: CSC sparse_nnz mismatch (×2)
- invariant: filter: CSR sparse_nnz mismatch

## src/factor/gnfs/batch_smooth.cpp

- invariant: batch_smooth: zero divisor

## src/factor/gnfs/driver.cpp

- invariant: gnfs: rel_parity rewind alignment mismatch
- invariant: gnfs: selected polynomial failed verification

## src/factor/gnfs/fb.cpp

- invariant: gnfs_fb_build: prime count exceeded upper bound

## src/factor/gnfs/lattice.cpp

- precondition: plattice_reduce: invalid (p, R_p, W)

## src/factor/gnfs/poly_select.cpp

- invariant: gnfs::sbig_mul overflow
- invariant: gnfs::sbig_mul_u64 overflow
- invariant: ropt: vlen exceeds buffer
- precondition: sbig_divmod_abs: divisor zero
- precondition: sbig_mod_u64: m == 0

## src/factor/gnfs/sieve.cpp

- invariant: gnfs_sieve: special-q must divide F(a, b)

## src/factor/gnfs/sqrt.cpp

- invariant: zint_divexact_u64: inexact division
- invariant: zpoly_mul_mod_fhat: fhat-reduced coeff fits w_limbs
- invariant: zpoly_mul_mod_fhat: raw product fits w_limbs
- precondition: zint_divexact_barrett: requires positive odd M
- precondition: zpoly_mul_mod_fhat: dst and e.stack must be disjoint

## src/factor/pm1.cpp

- invariant: pm1: wheel baby count
- invariant: pm1_giant: monotonic j

## src/factor/siqs_poly.cpp

- invariant: siqs: med_pad within allocated cap
- invariant: siqs: sqrtmod32 failed for QR
- invariant: siqs: udivexact odd divisor

## src/factor/siqs_sqrt.cpp

- invariant: siqs_sqrt: X^2 != Y^2 mod N

## src/nt/buckets.hpp

- invariant: sieve: a bucket block within the quoted pool

## src/nt/poly_sieve.cpp

- invariant: poly sieve: the prepare window within its quoted frame
- invariant: poly sieve: the primes within the table's room
- invariant: poly sieve: the root table is the plan's
- precondition: poly sieve: the cursor's range within the plan's

## src/partitions/cospi.cpp

- precondition: cospi: 0 < a / b < 1/2
- precondition: cospi: a positive cosine

## src/partitions/fixed.hpp

- precondition: pn: a fixed-point sum within its limbs
- precondition: pn: a mid term's product within its slot
- precondition: pn: a planned product

## src/partitions/pn.cpp

- precondition: pn: a positive sum
- precondition: pn: a shared value truncated to nothing
- precondition: pn: a term within its accumulator
- precondition: pn: an accumulator without overflow
- precondition: pn: an fp call within the planned frame
- precondition: pn: the run as planned

## src/partitions/pn_big.inc

- precondition: pn: an angle's denominator below 2^40
- precondition: pn: k / C < 1
- precondition: pn: q R's window within sqrt 3's limbs
- precondition: pn: theta's window within pi's kept limbs
- precondition: pn: w's window within 1 / C's limbs
- precondition: pn: x's window within C's limbs

## src/partitions/pn_shared.inc

- precondition: pn: the prefactors' window within sqrt 3's limbs

## src/partitions/pn_small.inc

- precondition: pn: a mid term as planned
- precondition: pn: a phase C call inline
- precondition: pn: a phase C value within the bound

## src/plan/bdiv.cpp

- invariant: bdiv: the middle product's plan
- precondition: bdiv_q: an odd divisor
- precondition: binvert: an odd divisor

## src/plan/div.cpp

- invariant: div blocks pair: the fp inverse within the plan's quote
- invariant: div blocks: the fp inverse within the plan's quote
- invariant: div halves: the fp division within the plan's quote
- invariant: div single: the fp division within the plan's quote
- precondition: div execute: normalized operands
- precondition: div execute: q and r overlap neither each other nor a, b
- precondition: div execute: r for the remainder
- precondition: div pair query: na0, na1 >= nb >= 1
- precondition: div query: na >= nb >= 1
- precondition: divexact pair: lengths match plan
- precondition: divexact pair: normalized operands
- precondition: fdiv_residue: na >= nb >= 1, b's top limb nonzero
- precondition: fdiv_residue: q and r overlap neither each other nor a, b
- precondition: fdiv_residue: r for the remainder

## src/plan/fexp.cpp

- invariant: fp exp: W within the plan's
- invariant: fp exp: a plan's frame runs it
- invariant: fp exp: the chunks within the quote's
- invariant: fp exp: the limbs within the plan's
- invariant: fp expm1: exp's limbs within the plan's
- precondition: fp exp: the plan's basis

## src/plan/fexp.hpp

- precondition: fp exp: an open basis
- precondition: fp exp: input and leps (×2)
- precondition: fp exp: z disjoint from the input (×2)
- precondition: fp expm1: an open basis
- precondition: fp expm1: input and leps (×2)
- precondition: fp expm1: z disjoint from the input (×2)

## src/plan/fexp_parts.cpp

- invariant: fp burst: a leaf part's arena
- invariant: fp burst: a power on the arena's top within its bound (×2)
- invariant: fp exp: a leaf within its rooms
- invariant: fp exp: a leaf's T within its room
- invariant: fp exp: a quotient within the plan's
- invariant: fp exp: a sum within its room (×2)
- invariant: fp exp: e^n's division within its part's frame
- invariant: fp exp: the chunks' region is the frame's last take at a division
- invariant: fp exp: the chunks' region taken again at its place
- invariant: fp exp: the parts' allocation fits
- invariant: fp exp: the power table within the arena
- invariant: fp exp: the rest's square root within its part's frame
- invariant: fp exp: two groups of chunks at least

## src/plan/fexp_parts_bsplit.hpp

- invariant: fp burst: Q within its room (×2)
- invariant: fp burst: the arena within its bound
- invariant: fp burst: the arena within its bound (right first)

## src/plan/fexp_parts_chunks.hpp

- invariant: fp burst: the parts within the plan

## src/plan/fexp_parts_tree.hpp

- invariant: fp burst: Q within its room (×2)
- invariant: fp burst: a forked node's power in the chunk's table
- invariant: fp burst: a forked part's slot within its plan's
- invariant: fp burst: a tree's state of its length
- invariant: fp burst: the arena within its bound (a seq node)
- invariant: fp burst: the power table within its bound

## src/plan/fhyp.cpp

- invariant: fp hyperbolic: a basis of fp_hyp_basis_k(k) limbs serves the pieces
- invariant: fp hyperbolic: a piece within the plan's frame
- invariant: fp hyperbolic: a piece within the quoted limbs
- invariant: fp hyperbolic: a plan's frame runs it

## src/plan/fhyp.hpp

- precondition: fp hyperbolic: input and leps
- precondition: fp hyperbolic: z disjoint from the input

## src/plan/flog.cpp

- invariant: fp log: 2 atanh(t) within the accumulator
- invariant: fp log: a chunk within its limbs
- invariant: fp log: a plan's frame runs it
- invariant: fp log: a reading below its depth
- invariant: fp log: the chunks within the quote's
- invariant: fp log: the copies within s and sh
- invariant: fp log: the working limbs within the plan's
- precondition: fp log: the plan's basis

## src/plan/flog.hpp

- precondition: fp log1p: input and leps
- precondition: fp log1p: z disjoint from the input
- precondition: fp log: input and leps
- precondition: fp log: z disjoint from the input

## src/plan/fold.cpp

- precondition: fold geometry
- precondition: mullo_rows on 2, 4 or 8 ranks within its range

## src/plan/fp.hpp

- precondition: fp cbrt: input and leps
- precondition: fp cbrt: z disjoint from the input
- precondition: fp div: inputs and leps
- precondition: fp div: z disjoint from the inputs
- precondition: fp inv: input and leps
- precondition: fp inv: z disjoint from the input
- precondition: fp mul: inputs and leps
- precondition: fp mul: z disjoint from the inputs
- precondition: fp rsqrt: x > 0 and leps
- precondition: fp rsqrt: z disjoint from the input
- precondition: fp sqr: input and leps
- precondition: fp sqr: z disjoint from the input
- precondition: fp sqrt: x > 0 and leps
- precondition: fp sqrt: z disjoint from the input

## src/plan/fp_cbrt.cpp

- invariant: fp cbrt: a plan's frame runs it
- invariant: fp cbrt: the fresh path fails only where the query does

## src/plan/fp_inv.cpp

- invariant: fp inv: a Newton level stays positive
- invariant: fp inv: the fresh path fails only where the query does
- invariant: fp inv: the ladder within the plan's quote
- precondition: fp inv short: a short divisor
- precondition: fp inv: b of the plan's limbs

## src/plan/fp_km.cpp

- invariant: fp div: Karp-Markstein within the plan's quote
- invariant: fp div: the fresh path fails only where the query does
- invariant: fp div: the quotient stays positive
- invariant: fp sqrt: Karp-Markstein within the plan's quote
- invariant: fp sqrt: the fresh path fails only where the query does
- precondition: fp div short: a short divisor
- precondition: fp div: b of the plan's limbs
- precondition: fp sqrt: x of the plan's limbs

## src/plan/fp_mul.cpp

- invariant: fp mul: the middle product within the plan's quote
- invariant: fp mul: the product within the plan's quote

## src/plan/fp_parts.hpp

- invariant: fp: the seed at its grid

## src/plan/fp_root.cpp

- invariant: fp sqrt short: x y within k limbs at grid L2
- invariant: fp sqrt: the extension's correction within w + 2 limbs
- invariant: fp sqrt: the root seed's limbs

## src/plan/fp_rsqrt.cpp

- invariant: fp rsqrt: 4 \|F\| within its limbs
- invariant: fp rsqrt: C within its limbs
- invariant: fp rsqrt: the Halley correction within w + 2 limbs
- invariant: fp rsqrt: the fresh path fails only where the query does
- invariant: fp rsqrt: the ladder within the plan's quote
- precondition: fp rsqrt: x of the plan's limbs

## src/plan/fpow.cpp

- invariant: fp pow: a plan's frame runs it
- invariant: fp pow: exp's grid below the result's
- invariant: fp pow: the moved exponent within the format's
- invariant: fp pow: y of the plan's route and ye
- invariant: fp pow: \|y log x\| below 2^64 within the format
- invariant: fp root: a piece within the plan's frame
- invariant: fp root: a piece within the quoted limbs
- invariant: fp root: a plan's frame runs it

## src/plan/fpow.hpp

- precondition: fp pow: inputs and leps
- precondition: fp pow: z disjoint from the inputs
- precondition: fp root: input and leps
- precondition: fp root: z disjoint from the input

## src/plan/ftrig.cpp

- invariant: fp trig: a plan's frame runs it (×2)
- invariant: fp trig: an angle
- invariant: fp trig: the working limbs within the plan's
- precondition: fp atan2: an atan2 plan
- precondition: fp trig: an angle's integers
- precondition: fp trig: atan2 on fp_atan2_fresh
- precondition: fp trig: atan2's plan runs on fp_atan2_execute
- precondition: fp trig: the plan's basis (×2)

## src/plan/ftrig.hpp

- precondition: fp asin, acos: input and leps
- precondition: fp atan2: inputs and leps
- precondition: fp atan: an open basis
- precondition: fp atan: input and leps (×2)
- precondition: fp cos: an open basis
- precondition: fp cos: input and leps (×2)
- precondition: fp sin: an open basis
- precondition: fp sin: input and leps (×2)
- precondition: fp tan: an open basis
- precondition: fp tan: input and leps (×2)

## src/plan/ftrig_atan.inc

- invariant: fp trig: an angle below 4
- invariant: fp trig: atan's estimate below B^-D0

## src/plan/ftrig_basis.inc

- invariant: fp trig: the residual below 1
- invariant: fp trig: the rotated vector in the right half plane

## src/plan/ftrig_burst.inc

- invariant: fp trig: atan's copies within s and sh
- invariant: fp trig: the chunks within their array
- invariant: fp trig: the quotient's estimate not above q

## src/plan/ftrig_inverse.inc

- invariant: fp trig: the working limbs within the plan's (atan2's tiny bound, section 22)

## src/plan/ftrig_ring.inc

- invariant: fp trig: T within its room
- invariant: fp trig: a leaf within its rooms
- invariant: fp trig: a leaf's T within its room

## src/plan/ftrig_sct.inc

- invariant: fp trig: tan's denominator nonzero (×2)

## src/plan/gcd.cpp

- precondition: gcd: g overlaps neither input
- precondition: gcd_execute: g overlaps neither input
- precondition: gcd_execute: the queried lengths' top limbs nonzero

## src/plan/gcd_engine.inc

- invariant: gcd leaf stripe: zero carry overflow
- invariant: gcd: a composed matrix within its room (×2)
- invariant: gcd: a composed matrix within its room and the dot's ring
- invariant: gcd: a decremented quotient
- invariant: gcd: a folded pair the dot's stored side
- invariant: gcd: a head's composition within the matrix
- invariant: gcd: a long quotient's update within the matrix (×2)
- invariant: gcd: a piece's sum exact (×2)
- invariant: gcd: a piece's sums within its ring
- invariant: gcd: a quotient's update within the matrix
- invariant: gcd: a step's top limb (×2)
- invariant: gcd: an adjusted a stays nonnegative (×3)
- invariant: gcd: an adjusted b stays nonnegative (×3)
- invariant: gcd: an adjustment loses at most one limb
- invariant: gcd: an adjustment's low part below the reduced top
- invariant: gcd: an application by pieces within its level's room
- invariant: gcd: an application within its level's room
- invariant: gcd: an application's entries within its plan
- invariant: gcd: an applied pair nonzero (×4)
- invariant: gcd: an applied pair within its bound (×4)
- invariant: gcd: an entry's zero limb above its length
- invariant: gcd: an outer step within the pair's level
- invariant: gcd: the larger minus the smaller
- invariant: gcd: the pieces' sums within the pair's
- invariant: gcd: the recursion's depth
- invariant: gcd: two-window slice within bounds

## src/plan/gcd_ext.inc

- invariant: gcdext: a packed matrix stays in place
- invariant: gcdext: a row step within its room
- invariant: gcdext: g + \|u\| a fits
- invariant: gcdext: the Lehmer steps end on two nonzero words
- invariant: gcdext: the outer steps' history
- invariant: gcdext: u a >= g
- precondition: gcdext: g, x, y overlap neither the inputs nor each other
- precondition: gcdext_execute: g, x, y overlap neither the inputs nor each other
- precondition: gcdext_execute: the queried lengths' top limbs nonzero

## src/plan/gcd_jacobi.inc

- precondition: jacobi: n odd
- precondition: jacobi_execute: top limbs nonzero, n odd

## src/plan/mul.cpp

- invariant: a blocked plan's route at execution
- invariant: a checked table's PQ16 entry runs its interval
- invariant: a checked table's fold entry lies in its fold range
- precondition: a square's operands are one (×2)
- precondition: mul_execute: r overlaps neither operand
- precondition: mul_fresh operands
- precondition: mul_query operands
- precondition: mul_route_pq16 operands
- precondition: mul_rule_route: past the inline shapes
- precondition: the exec's team holds the plan's width
- precondition: the frame holds the plan's quote

## src/plan/mul.hpp

- precondition: mul: r overlaps neither operand
- precondition: sqr: r does not overlap a

## src/plan/mul_blocked.inc

- invariant: a blocked product within an + bn limbs (×3)

## src/plan/mul_ntt48.inc

- invariant: an NTT48 product inside a composite within the tier's limits

## src/plan/mulmid.cpp

- invariant: a checked table's ring runs its interval to hi
- invariant: mulmid: the ring's place as quoted
- precondition: mulmid operands an >= bn >= 1 (×3)
- precondition: mulmid: a spare for a plan quoted with one
- precondition: mulmid_execute: r overlaps neither operand
- precondition: mulmid_fresh actual_an: spare holds padded operand
- precondition: the exec's team holds the plan's width
- precondition: the frame holds the plan's quote

## src/plan/mulmid.hpp

- precondition: mulmid: r overlaps neither operand

## src/plan/ntt48.cpp

- precondition: ntt48 output limb aligned
- precondition: ntt48 stored rows: a Bailey plan (×3)
- precondition: ntt48 stored spectrum: a middle plan, a linear Bailey product, or a linear Flat product into 64-byte aligned r
- precondition: ntt48: actual_an within plan.an (×2)
- precondition: ntt48_forward_mac2: a two-term plan, r0/r1 64-byte aligned
- precondition: ntt48_forward_mac: 1 .. ntt48_forward_max sides, the dot's among them
- precondition: ntt48_forward_mac: a two-term plan, r 64-byte aligned
- precondition: ntt48_forward_n: 1 .. ntt48_forward_max sides
- precondition: ntt48_mac: a two-term plan, r 64-byte aligned
- precondition: ntt48_mac_mat: a two-term plan, r[0..3] 64-byte aligned
- precondition: ntt48_query_lean: 1 <= group < np, 4 <= np <= 10

## src/plan/radix.cpp

- precondition: format execute: out does not overlap m
- precondition: format: out does not overlap m
- precondition: parse execute: out does not overlap the digits
- precondition: parse: out does not overlap the digits

## src/plan/radix_format.cpp

- invariant: radix format: a below b^(64F) (×2)
- invariant: radix format: a node's middle product planned with the shape
- invariant: radix format: a part's width among the tree's
- invariant: radix format: a seam within the error budget
- invariant: radix format: spectrum power sizes are distinct
- invariant: radix format: the dividend within its room
- invariant: radix format: the integer root's division within the quote
- invariant: radix format: the integer root's operands within the quote
- invariant: radix format: the leaf shapes
- invariant: radix format: the middle products' shapes
- invariant: radix format: the parts' widths
- invariant: radix format: the reciprocal's exponent covers a
- invariant: radix format: the root below B^L
- invariant: radix format: the root's grid
- invariant: radix format: the tree's node sizes
- invariant: radix format: the tree's powers
- precondition: radix format: an >= 1, a base 3..63 not a power of two (×2)
- precondition: radix format: an integer of at least one limb (×2)
- precondition: radix format: digits and limbs
- precondition: radix format: digits, limbs, base

## src/plan/radix_parse.cpp

- invariant: radix parse: I 2^bits within the output
- invariant: radix parse: I within the output
- invariant: radix parse: a part's width among the tree's
- invariant: radix parse: a power within its capacity
- invariant: radix parse: b^f within X (×2)
- invariant: radix parse: the dividend is at least o^f 2^bits
- invariant: radix parse: the division within its quote (×2)
- invariant: radix parse: the merge within the value's limbs
- invariant: radix parse: the merge's carry
- invariant: radix parse: the parts' widths
- invariant: radix parse: the quotient in [2^bits, 2^(bits + 1)) (×2)
- precondition: radix parse: a base 3..63, not a power of two (×2)
- precondition: radix parse: a base 3..63, not a power of two; a digit (×2)

## src/plan/radix_powers.cpp

- invariant: radix power: within its capacity
- precondition: radix power: count >= 1, an odd part above 1
- precondition: radix power: m >= 1, an odd part above 1

## src/plan/radix_small.cpp

- invariant: radix words: within the word count (×2)
- precondition: radix words: at most 128 limbs, 2560 digits
- precondition: radix words: at most 128 limbs, a 64-digit area

## src/plan/residue.cpp

- invariant: grid_in_place: the result at the grid
- precondition: residue_ntt48_ring: a square of un = vn limbs
- precondition: residue_of: a split ring is an NTT48 one
- precondition: residue_of: a split ring's W holds its low limbs, u fits its ring
- precondition: residue_of: a square plan's u is v
- precondition: residue_prepare: stored NTT48 ring
- precondition: residue_ring: a square of un = vn limbs

## src/plan/slot.cpp

- invariant: gcd: a block product's carry within the result
- invariant: gcd: a block product's shorter side within its slot
- invariant: slot: a product within its slot's shape (×2)

## src/plan/spectrum.cpp

- precondition: ntt48 stored spectrum: its linear product
- precondition: ntt48 stored spectrum: its middle product
- precondition: ntt48 stored spectrum: the plan's short side
- precondition: pq16 spectrum_apply linear: full operand
- precondition: pq16 spectrum_apply middle fold: full operand
- precondition: pq16 spectrum_apply ring: full operand
- precondition: spectrum_apply: actual_an within an
- precondition: spectrum_dot: a PQ16 plan, r within its ring
- precondition: spectrum_dot_rows: a PQ16 plan, r within its ring, a 2 x 2 matrix's rows
- precondition: spectrum_dot_rows_pointwise: a PQ16 plan
- precondition: spectrum_dot_tail: a PQ16 plan, r within its ring

## src/plan/sqrt.cpp

- invariant: sqrt single: the fp root within the plan's quote
- precondition: fsqrt_residue: na >= 1
- precondition: fsqrt_residue: r for the remainder
- precondition: fsqrt_residue: s and r overlap neither each other nor a
- precondition: sqrt execute: a's top limb nonzero
- precondition: sqrt execute: r for the remainder
- precondition: sqrt execute: s and r overlap neither each other nor a
- precondition: sqrt query: na >= 1

## src/poly/avx512/crt_ifma.cpp

- invariant: batch8_product_roots: wide_setup_same
- invariant: batch8_product_roots_dispatch: D in 2..20
- invariant: crt_gemm_dispatch: cnt in 1..10
- invariant: u52_mul_window_aos_dispatch: unsupported bucket
- precondition: p48_crt_init: D <= 32

## src/poly/mul_ks.cpp

- invariant: ks2: P(+) >= P(-)
- invariant: ks2: P(+) >= \|P(-)\|
- invariant: mulmid_ks: guard limb error in [-1, 1]
- precondition: mulmid_ks_exec: na >= nb >= 1

## src/poly/mul_small.cpp

- precondition: mulmid_small_dispatch: na >= nb >= 1

## src/poly/multipoint.cpp

- invariant: poly_product_tree_build: exact layout

## src/poly/ops.cpp

- precondition: crt_ntt_mulmid: na >= nb >= 1

## src/poly/ring.hpp

- precondition: poly::mod_ring: modulus >= 2
- precondition: poly::mod_ring: normalized modulus
- precondition: poly::mod_ring::mul_small range

## src/series/cancel/cancel.cpp

- invariant: cancel: the progressions' count
- precondition: cancel_div: an odd divisor within the dividend
- precondition: cancel_div_many: a divisor within each dividend
- precondition: cancel_div_many: an odd divisor
- precondition: cancel_div_many: three values at most
- precondition: cancel_open: a start within the plan's terms
- precondition: cancel_rows: a run within the plan's

## src/series/cancel/factored.cpp

- invariant: factored divexact: odd g
- invariant: factored divexact: u, d >= g
- invariant: factored divexact: v >= g
- invariant: factored prog: big g_local divides leaf U and D
- invariant: factored prog: fd_cap med
- invariant: factored prog: fd_cap small
- invariant: factored prog: fu_cap med
- invariant: factored prog: fu_cap small
- invariant: factored prog: g_local divides leaf U and D
- invariant: factored prog: superblock slot_hit_cap
- invariant: factored: subtract g <= a

## src/series/chain.cpp

- invariant: series_chain: the recipe's tail merge
- precondition: series_chain: at least one block

## src/series/constant.cpp

- invariant: constant: a division within its quote (×2)
- invariant: constant: a positive value on its grid
- invariant: constant: a sum within its room
- invariant: constant: rsqrt within its quote
- invariant: constant: the digits within their quote
- invariant: constant: the division within its quote
- invariant: constant: the product within its quote
- invariant: gamma: 1 / B
- invariant: gamma: A / B
- invariant: gamma: C / B
- invariant: gamma: C / B^2
- invariant: gamma: C within its quote
- invariant: gamma: D Y
- invariant: gamma: D^2
- invariant: gamma: a component of ln n within its quote
- invariant: gamma: ln n's sum within its room
- invariant: gamma: q - C / B^2 within its room

## src/series/engine/account.cpp

- invariant: series: two lengths a level

## src/series/engine/limited.cpp

- invariant: series: a compacted handle keeps its base
- invariant: series: a product within its frame
- invariant: series: a product's operands within their bounds and rooms
- invariant: series: an assignment within its room
- invariant: series: borrowed handles are never compacted
- invariant: series: handles released in the reverse order of their making
- invariant: series: the last handle made compacts
- invariant: series: the resident backend's handles (×2)

## src/series/engine/merge.cpp

- invariant: series: a merge's operands within their plan-time bounds
- invariant: series: a sum within its room (×2)

## src/series/engine/product.cpp

- invariant: series: a product within its slot and room

## src/series/engine/serial.cpp

- invariant: factored divexact: parent fd_cap
- invariant: factored divexact: parent fu_cap
- invariant: series: a recorded subtree's levels
- invariant: series: a serial subtree's levels

## src/series/engine/tree.cpp

- invariant: series: a tree's fork nodes

## src/series/exp_basis.cpp

- invariant: exp basis: a log is positive
- invariant: exp basis: a pair's plan (×2)
- invariant: exp basis: the plan's shape
- precondition: exp basis: a 64-byte aligned block

## src/series/harmonic.cpp

- invariant: harmonic: a product within its rooms
- invariant: harmonic: a square within its rooms
- invariant: harmonic: the root within its rooms

## src/series/harmonic_lcm.inc

- invariant: harmonic: a dividend at least its divisor
- invariant: harmonic: an exact division within its rooms
- invariant: harmonic: g within its room

## src/series/harmonic_leaf.inc

- invariant: harmonic: a leaf batch's excess a word
- invariant: harmonic: a merge's odd power in the block's table
- invariant: harmonic: u within its room

## src/series/leaf/exact.cpp

- invariant: series: an exact batch in its work (×3)
- invariant: series: an exact batch's word leaf

## src/series/leaf/words.cpp

- invariant: series: a word batch in its rooms (×2)
- invariant: series: a word batch's leaf (×3)

## src/series/plan.cpp

- invariant: series: the plan's blocks by its rule

## src/series/trig_basis.cpp

- invariant: trig basis: the plan's shape
- precondition: trig basis: a 64-byte aligned block

## src/special/bernoulli.cpp

- precondition: bernoulli: N_n within its capacity
- precondition: bernoulli: a composite's power within its bound
- precondition: bernoulli: a factorial leaf within its bound
- precondition: bernoulli: a nonzero mantissa
- precondition: bernoulli: a planned division
- precondition: bernoulli: a planned product
- precondition: bernoulli: a power within its room
- precondition: bernoulli: j^-n below one
- precondition: bernoulli: pi as planned
- precondition: bernoulli: pi's limbs
- precondition: bernoulli: the fraction below the integer

## src/special/gamma_stirling.inc

- precondition: gamma: a denominator within its room
- precondition: gamma: the context's terms cover the call (×2)

## src/team/team.cpp

- invariant: team storage readable and writable again (its guards were protected)
- precondition: team fork split inside the view
- precondition: team view led by its first rank's thread (×2)
- precondition: team view within the team
- precondition: team view's ranks idle
- precondition: team worker stack within its bytes
