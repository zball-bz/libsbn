# Modular Arithmetic & Number-Theory Baseline (`v4-1126mod`) + `128b` & `invmod` Diagnostic Report

- **Date**: 2026-11-26
- **Branch / Base Commit**: `mod-nt` @ `a49fc5b8`
- **Library Archive (`libsbn4.a`)**: `sha256` `123ff90fe81717849d4991696f94c456603465fb055c57ecb5f3934ceeff0075` (`libsbn:v4-1126mod`, code `123ff90fe8171784`)
- **Driver (`perf_mod_v4`)**: `stripped_sha256` `a4f28de6ada744c6cb4cbc1b3ddc0893a79820e43fe4bcecfa9f1fbc2159716e`, 8 link layouts (`drivers/perf_mod_v4*.json`)
- **Competitors**:
  - `gmp/mpz:6.3.0-zen3` (`libgmp.a` sha256 `ea7e418c6060daf8`, code `gmp-6.3.0-zen3`)
  - `flint:3.7.0-dev-gmpzen3` (`libflint.a` sha256 `b816fa3d50635c0e`, code `flint-3.7.0-dev-657a283-gmpzen3`)
- **`bh` Repo Update**: `941a179a9a8e4d12ffa9c9ea89dd9f479ba40a65` (`powmod`, `invmod`, `batch_inv`, `is_prime`, `is_perfect_power`, `sqrtmod` schema/method support; `126/126` unit tests pass, `1` skipped).

## 1. Benchmark Methodology (`perfrun-v3`)

- **Condition**: `fresh` (`fresh_operation`), Zen 5 core `3` pinned at `4.55 GHz` (`k10temp/Tctl` thermal gating active).
- **Sampling Grid**: `octave_steps: 16` (`1/16`-octave dense logarithmic limb grid), `inputs: 4`, `point_procs: 3`, `repeats: 3`, `layouts: 8`.
- **Verification**: `oracle: "residue"` (standalone mathematical identities in `bench/ops/mod.cpp`: split-exponent homomorphism for `powmod`, exact product `a * r == 1 (mod m)` for `invmod` and `batch_inv`, Fermat witness `2^(p-1) == 1 (mod p)` for `is_prime`, base^exp equality for `is_perfect_power`, `r < p && r^2 % p == a` for `sqrtmod`), zero GMP oracle, `allocation_free: true` (`heap: 0`) on all `v4.*` runs.
- All 16 runs completed with `status done`, `0` refused/skipped/missing points, and clean hygiene.

## 2. `bh cmp` Band Summaries (`competitor / libsbn:v4-1126mod`, >1.0x = libsbn faster)

| Operation | `1..1` | `2..2` | `3..8` | `9..16` | `17..64` | `65..128` | `129..384` | `385..2048` (`..1024`) | `2049..8192` | Curves (`#v=`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`powmod`** vs GMP | **1.548x** | 0.841x | **1.356x** | 0.919x | **2.312x** | **3.819x** | `v4` only (`384`) | — | — | [view](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22powmod%3Alibsbn%3Av4-1126mod%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22powmod%3Agmp%2Fmpz%3A6.3.0-zen3%22%7D%2C%7B%22k%22%3A%22powmod%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C1%5D%2C%5B2%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%2C%5B65%2C128%5D%2C%5B129%2C384%5D%5D%2C%22rel%22%3Atrue%7D) |
| **`powmod`** vs FLINT | **1.576x** | 0.846x | **1.360x** | 0.921x | **2.311x** | **3.825x** | — | — | — | same |
| **`invmod`** vs GMP | **1.397x** | **1.787x** | 0.786x | 0.858x | **1.103x** | **1.630x** | **1.944x** | **2.710x** | **4.582x** (`5.64x`@8192) | [view](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22invmod%3Alibsbn%3Av4-1126mod%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22invmod%3Agmp%2Fmpz%3A6.3.0-zen3%22%7D%2C%7B%22k%22%3A%22invmod%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C1%5D%2C%5B2%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%2C%5B65%2C128%5D%2C%5B129%2C384%5D%2C%5B385%2C2048%5D%2C%5B2049%2C8192%5D%5D%2C%22rel%22%3Atrue%7D) |
| **`invmod`** vs FLINT | **1.409x** | **1.811x** | 0.789x | 0.860x | **1.100x** | **1.631x** | **1.947x** | **2.714x** | **4.585x** (`5.65x`@8192) | same |
| **`batch_inv` (32)** vs GMP | **5.182x** | **9.195x** | **7.765x** | **4.062x** | **9.249x** | **9.613x** | **8.992x** | **10.832x** (`1..512` GMP) | — | [view](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22batch_inv%3Alibsbn%3Av4-1126mod%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22batch_inv%3Agmp%2Fmpz%3A6.3.0-zen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C1%5D%2C%5B2%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%2C%5B65%2C128%5D%2C%5B129%2C384%5D%2C%5B385%2C2048%5D%5D%2C%22rel%22%3Atrue%7D) |
| **`is_prime`** vs GMP | **6.389x** | **2.736x** | **2.880x** | **1.700x** | **3.734x** (`5.64x`@64) | — | — | — | — | [view](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22is_prime%3Alibsbn%3Av4-1126mod%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22is_prime%3Agmp%2Fmpz%3A6.3.0-zen3%22%7D%2C%7B%22k%22%3A%22is_prime%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C1%5D%2C%5B2%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%5D%2C%22rel%22%3Atrue%7D) |
| **`is_prime`** vs FLINT | 0.735x | 0.973x | **1.706x** | **1.077x** | **2.684x** (`4.02x`@64) | — | — | — | — | same |
| **`is_perfect_power`** vs GMP | 0.862x | **1.393x** | **1.154x** | **1.379x** | **1.439x** | **1.225x** | 0.909x | 0.657x (`385..1024`) | 0.692x (`1025..4096`) | [view](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22is_perfect_power%3Alibsbn%3Av4-1126mod%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22is_perfect_power%3Agmp%2Fmpz%3A6.3.0-zen3%22%7D%2C%7B%22k%22%3A%22is_perfect_power%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C1%5D%2C%5B2%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%2C%5B65%2C128%5D%2C%5B129%2C384%5D%2C%5B385%2C1024%5D%2C%5B1025%2C4096%5D%5D%2C%22rel%22%3Atrue%7D) |
| **`is_perfect_power`** vs FLINT | 0.089x | **2.248x** | **2.557x** | **4.117x** | **7.143x** | **13.681x** | **20.073x** | **11.484x** (`385..1024`) | — | same |
| **`sqrtmod`** vs FLINT | **1.507x** | 0.902x | **1.397x** | 0.957x | **2.399x** (`3.61x`@64) | — | — | — | — | [view](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22sqrtmod%3Alibsbn%3Av4-1126mod%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22sqrtmod%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C1%5D%2C%5B2%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%5D%2C%22rel%22%3Atrue%7D) |
| *(Ref)* **`jacobi`** (`v4-1125opt`) vs GMP | 0.559x | 0.667x | 0.894x | 0.945x | **1.159x** | **1.668x** | **1.697x** | **2.144x** | **3.342x** (`5.03x`+) | [view](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22jacobi%3Alibsbn%3Av4-1125opt%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22jacobi%3Agmp%2Fmpz%3A6.3.0-zen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C1%5D%2C%5B2%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%2C%5B65%2C128%5D%2C%5B129%2C384%5D%2C%5B385%2C2048%5D%2C%5B2049%2C8192%5D%5D%2C%22rel%22%3Atrue%7D) |

## 3. Quantitative Root-Cause Analysis (`mod_diag` pinned on CPU 3, 4.55 GHz)

### A. Why `128b` (`n = 2`) Is Slower in `bh` (`powmod`, `sqrtmod`, `kronecker`)

1. **`powmod` at `nm = 2` (`128b`)** (`bh`: `1227 ns` vs GMP `1031 ns` [`0.841x`]; pulls `sqrtmod` at `n=2` to `1697 vs 1530 ns` [`0.902x`] and compresses `is_prime` vs FLINT to `0.973x`):
   - **Under `nin = 16` (hot branch predictor, matching `bh` `inputs=4`)**:
     - `sbn4::powmod` = `1120.7 ns` vs GMP `923.7 ns` (`0.824x`) / FLINT `947.6 ns` (`0.846x`).
     - Phase breakdown (`nm = 2`):
       - `core::mont::init(C, m, 2, true)` = **`49.8 ns`**, of which `init(no_r2)` = `6.1 ns` and **`r2_cost = 43.7 ns`** (`E = 128` requires 7 squarings `sbn4_mont_sqr_2` vs only `30.7 ns` at `nm = 3` where `E = 192` uses 6 squarings + 1 add; plus zeroing unused `C.m[2..15], C.one[2..15], C.r2[2..15]`).
       - `core::mont::to + from` = **`13.3 ns`**.
       - `core::mont::pow` (`w = 4`, ~160 out-of-line calls to `sbn4_mont_sqr_2`/`sbn4_mont_mul_2`) = **`919.1 ns`**. Every single out-of-line call saves/restores 4 callee-saved GPRs (`%rbx,%rbp,%r12,%r13`) in the red zone and reads/writes stack `acc[0..1]`, adding store-to-load forwarding latency across ~124 chained squarings.
       - Outer wrapper `powmod_one` (`src/plan/mod.cpp:713-724`) adds **`~138.5 ns`** (`1120.7 - (49.8 + 13.3 + 919.1)`): operand normalization, zero-padding/clearing 3 local `12`-limb buffers (`a_full[12]{}, am[12]{}, rm[12]{}` = 288 B), and non-inlined dispatch.
   - **Under `nin = 4096` (cold random inputs)**:
     - Current `sbn4::powmod` (`1315.5 ns`) **already beats GMP `mpz_powm` (`1394.1 ns`, `1.060x`)** because GMP suffers `~470 ns` of TAGE branch misprediction penalty across sliding windows and `tdiv_qr`/REDC branches.
   - **Verified inline register-resident ADX/BMI2 `powmod_u128` prototype (`pow2_adx<4>` with `mont_sqr2_adx` + `mont_mul2_adx` keeping `(r0, r1)` in GPRs and zero frame overhead)**:
     - `nin = 16`: **`886.4 ns`** (**`1.100x` faster than GMP `975.0 ns`**, **`1.233x` / `-206 ns` faster than `v4`**).
     - `nin = 4096`: **`907.4 ns`** (**`1.530x` faster than GMP `1388.6 ns`**, **`1.433x` / `-393 ns` faster than `v4`**).
   - *(Bonus finding on `powmod` `nm = 9..14`, `0.808x..0.946x`)*: `sbn4_mont_mul_2..8` only cover up to `n = 8`, so `n = 9..12` drops into C++ `mul_cios` / `sqr_mont` (`nm=8: 20.6 us [1.24x]` -> `nm=9: 47.0 us [0.839x]`), creating the `9..16` dip across `powmod`, `sqrtmod`, `is_prime`, and `batch_inv`.

2. **`kronecker` / `jacobi` at `n = 2` (`128b`)** (`bh`: `139.6 ns` vs GMP `93.1 ns`, `0.667x`):
   - `src/plan/gcd_jacobi.inc:70-108` (`jacobi_u128_fast`) runs a 1-bit-at-a-time swap-and-subtract loop while `(a | n) >> 64`.
   - On `nin = 4096` (cold random inputs), `sbn4::kronecker` = **`518.0 ns`** (`0.558x` vs GMP `289.2 ns`) and `sbn4::jacobi` = `517.4 ns`.
   - Meanwhile **`sbn4::core::gcd::jacobi_2` (already present in `src/core/gcd/jacobi.hpp:156-199`, currently uncalled at `n = 2`!)** drains same-sign high multiples without swapping and runs in **`232.6 ns`** at `nin = 4096` (**`1.243x` faster than GMP**, **`2.23x` faster than `sbn4::kronecker`**!). At `nin = 16`, GMP `__gmpn_jacobi_2` memorizes branches down to `79.5 ns` vs `jacobi_2` `113.8 ns` (`kronecker` `112.4 ns`).

### B. Why `invmod` Is Slower on Small/Medium Sizes (`n = 3..33` in `bh`) — Full-Range Breakdown

Measured across `n = 1..8192`:

1. **`n = 2` (`128b` `invmod_pornin_u128`)**:
   - In `bh` (`inputs = 4`) / `nin = 16`: **`134.3..151.2 ns`** (**`1.12x..1.79x` vs GMP**).
   - **Cold TAGE warning (`nin = 1024`)**: Pornin's data-dependent inner branches mispredict heavily, collapsing **5.2x** from `134.3 ns` to **`700.4 ns` (`0.257x` vs GMP `179.7 ns`)** — over 2.3x slower than even general `sbn4::gcdext` (`301.9 ns`)!

2. **Wasted `compute_v` + unnecessary setup in `gcdext` (`n = 3..8192`)**:
   - Across **every** tested `n = 3..8192`, `sbn4::gcdext(g, &sx, nullptr)` and `sbn4::gcdext(g, &sx, &sy)` take the **exact same time** (e.g., `n=16`: `2305.0` vs `2304.9 ns`; `n=32`: `5312.9` vs `5309.6 ns`; `n=112`: `24782.9` vs `24764.9 ns`; `n=4096`: `1907.5` vs `1907.4 us`).
   - Reason: `gcdext_pair` (`src/plan/gcd_ext.inc:557-566`) unconditionally copies `A, B` and invokes `compute_v` (`n * n` `mul` + `2n / n` `fdiv_residue(exact)`) **even when `ty == nullptr` (`invmod`)**!
   - Direct measurement of `sbn4::mul(n, n) + fdiv_residue(2n, n, exact)` confirms this wastes **`4.8%–5.6%` of `invmod`**: `25.4 ns` (`n=3`), `32.7 ns` (`n=4`), `59.7 ns` (`n=8`), `122.2 ns` (`n=16`), `292.1 ns` (`n=32`), `578.0 ns` (`n=64`), `1248.4 ns` (`n=112`).
   - Additionally, `gcdext_execute` always runs `3 * mul_query` in `ext_slots_of` (`28.4 ns` even at `n = 3..32`), and for `n > 112` `invmod_one` calls `gcdext_query` once (`mod.cpp:1178`) and `gcdext_one` calls `gcdext_query` a **second** time (`gcd_ext.inc:782`: `177 ns` at `n=128`, `509 ns` at `n=256`, `1471 ns` at `n=1024`, `3155 ns` at `n=4096`, `4281 ns` at `n=8192`).

3. **Core Lehmer gap at `n = 3..33` (`bh`: `0.716x..0.895x` vs GMP)**:
   - **Cold TAGE (`nin = 1024`) vs `bh` (`inputs = 4` / `nin = 16`)**: At `nin = 1024`, **`v4.invmod` ALREADY beats GMP everywhere for `n = 3..8192`** (`1.180x` at `n=3`, `1.316x` at `n=4`, `1.494x` at `n=16`, `1.463x` at `n=32`, `1.488x` at `n=64`, `1.670x` at `n=128`). Under `nin = 16` (`bh`'s `inputs = 4`), Zen 5 TAGE memorizes GMP `__gmpn_gcdext_lehmer_n` / `__gmpn_hgcd2` branches (including `q == 1` fast path), cutting GMP's time by **42%–46%** (`3926 -> 2056 ns` at `n=16`; `8666 -> 4723 ns` at `n=32`), whereas `v4` only drops ~10–11%.
   - Even after subtracting wasted `compute_v`, `(v4.inv - compute_v)` at `nin = 16` still trails GMP up to `n = 33` (`432 vs 336 ns` at `n=3`, `2201 vs 2056 ns` at `n=16`, `5045 vs 4723 ns` at `n=32`) and trails `v4.gcd` (`4195 ns` at `n=32`) by `+850 ns`, because:
     1. **`head_matrix<33>`** produces only **~31 bits/step** (vs GMP's `~62`-bit `__gmpn_hgcd2`), forcing roughly **2x as many** `rows_reduce` + `rows_compose` matrix passes.
     2. **`rows_vector_from = 48` (`src/core/gcd/rows.hpp:29`) keeps ALL of `n = 16..47` on scalar `rows_reduce`/`rows_compose`**: direct benchmarking shows AVX-512 `row_split::half32` already beats `scalar` by **`1.91x`** on `rows_compose` at `n = 16` (`6.81` vs `12.97 ns`) and **`1.63x` / `1.60x`** on `rows_reduce` / `rows_compose` at `n = 24` (`17.46` vs `28.54 ns`; `15.37` vs `24.58 ns`) and **`1.59x` / `1.57x`** at `n = 32` (`23.25` vs `37.06 ns`; `21.44` vs `33.72 ns`).
   - Above `n = 34` (where GMP switches from Lehmer to HGCD), `v4.inv` crosses cleanly ahead (`1.14x` at `35` -> `1.63x` at `112`). `gcdext_small_max = 112` is well-placed vs forced HGCD (`gcd_method::hgcd` at `leaf=16, fin=32` measured `0.86x..0.93x` across `n=48..112`), and from `113..8192` HGCD scales `1.73x -> 5.64x`.

## 4. Prioritized Optimization Plan

1. **Skip `compute_v` & cofactor-y setup when `ty == nullptr`** (`gcd_ext.inc` `gcdext_pair` / `invmod_one`): immediate `+5%` across `n = 3..112`, zero algorithmic risk; also pass `gcdext_plan` directly instead of calling `gcdext_query` twice for `n > 112`, and guard `ext_slots_of` against running 3x `mul_query` when `n <= 32`.
2. **Inline register-resident ADX/BMI2 `powmod_u128`** (`nm = 2`, e.g., specialized fast path in `powmod_one`): lifts `powmod 128b` (`0.84x -> 1.10x` hot, `1.06x -> 1.53x` cold) and automatically lifts `sqrtmod 128b` & `is_prime 128b`.
3. **Wire `sbn4::core::gcd::jacobi_2` for `n = 2` in `jacobi_one` / `kronecker_one`** (already implemented in `src/core/gcd/jacobi.hpp`): eliminates the `0.56x` cold (`0.67x` `bh`) penalty at `128b` (`2.23x` faster cold, `1.24x` over GMP).
4. **Lower `rows_vector_from` from `48` to `24` (or `16` for `rows_compose`, `24` for `rows_reduce`)** in `src/core/gcd/rows.hpp` and upgrade `gcdext_lehmer` from `head_matrix<33>` (~31b/step) to 62-bit `hgcd2`-style matrix steps (or branchless `jacobi_2`-style / Lehmer64): closes the `n = 3..33` hot-branch gap vs GMP.
5. **Investigate branchless `invmod_pornin_u128` (`n = 2`)** so cold random inputs don't regress 5.2x (`700 ns`), and consider `sbn4_mont_mul/sqr_9..12` (or CIOS register tuning) if `576b..768b` `powmod` matters.
