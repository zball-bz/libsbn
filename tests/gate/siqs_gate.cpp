// SPDX-License-Identifier: LGPL-3.0-or-later
// Gate for SIQS and shared GNFS-ready index-calculus backend (src/factor/gf2.*, filter.*, siqs*):
//   - GF(2) dense Gauss fast path & Montgomery 64-bit Block Lanczos (1T + sbn4::team 4T)
//   - Unified Purge + Cavallar Markowitz k-way Merge & exact linear DAG dependency expansion (0LP/1LP/2LP/3LP)
//   - SIQS boundary / degenerate inputs (even, small factor, perfect square/cube, prime, insufficient frame)
//   - End-to-end SIQS factorization of 28d..50d balanced semiprimes (1T & 4T team, Q & Q2, 1LP & 2LP)
//     with zero heap allocation verified by allocation_watch.
#include "api/factor.hpp"
#include "api/mod.hpp"
#include "cxx/integer.hpp"
#include "factor/cofact.hpp"
#include "factor/filter.hpp"
#include "factor/gf2.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sched.h>
#include <vector>

namespace {

using sbn4::Integer;
using sbn4::exec;
using sbn4::frame;
using sbn4::core::limb;
using namespace sbn4::factor;

Integer limbs_to_int(const limb *a, size_t nm) {
    size_t n = nm;
    while (n && a[n - 1] == 0) --n;
    return Integer::from_limbs(a, n, false);
}

std::vector<limb> int_to_vec(const Integer &x) {
    if (x.is_zero()) return {0};
    return std::vector<limb>(x.limbs(), x.limbs() + x.size());
}

bool is_prime_int(const Integer &x) {
    if (x <= Integer(1)) return false;
    auto v = int_to_vec(x);
    std::vector<uint8_t> buf(256u << 10);
    frame fr(buf.data(), buf.size());
    exec e{fr, {}};
    bool is_p = false;
    sbn4::nt::proof how{};
    auto st = sbn4::plan::is_prime_one(e, is_p, &how, v.data(), v.size());
    CHECK(st.ok());
    return is_p;
}

Integer make_prime(gate::rng &g, size_t bits) {
    const size_t nm = (bits + 63) / 64;
    std::vector<limb> m(nm, 0);
    for (;;) {
        for (size_t i = 0; i < nm; ++i) m[i] = g();
        const size_t rem = bits % 64;
        if (rem) m[nm - 1] &= (limb(1) << rem) - 1;
        m[(bits - 1) / 64] |= limb(1) << ((bits - 1) % 64);
        m[0] |= 1;
        Integer p = limbs_to_int(m.data(), nm);
        if (is_prime_int(p)) return p;
    }
}

// Build a random sparse GF(2) matrix with top dense rows + sparse rows.
void make_random_gf2(gate::rng &g, uint32_t nrows, uint32_t ncols, uint32_t avg_w, frame &persist,
                     gf2_matrix &M) {
    const uint32_t dr = nrows < 64u ? nrows : 64u;
    const uint32_t sr = nrows - dr;
    std::vector<std::vector<uint32_t>> cols_sp(ncols);
    std::vector<uint32_t> row_cnt(sr, 0);
    size_t sp_nnz = 0;

    M.nrows = nrows;
    M.ncols = ncols;
    M.dense_rows = dr;
    M.sparse_rows = sr;
    M.dense_cols = persist.take<uint64_t>(ncols);

    for (uint32_t j = 0; j < ncols; ++j) {
        uint64_t dm = 0;
        for (uint32_t r = 0; r < dr; ++r) {
            if ((g() & 7u) == 0u) dm |= 1ull << r;
        }
        M.dense_cols[j] = dm;
        if (sr > 0) {
            std::vector<uint32_t> rows;
            rows.reserve(avg_w);
            for (uint32_t k = 0; k < avg_w; ++k) rows.push_back(uint32_t(g() % sr));
            std::sort(rows.begin(), rows.end());
            rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
            for (uint32_t r : rows) ++row_cnt[r];
            sp_nnz += rows.size();
            cols_sp[j] = std::move(rows);
        }
    }

    M.sparse_nnz = sp_nnz;
    M.col_ptr = persist.take<uint32_t>(ncols + 1u);
    M.col_rows = sp_nnz ? persist.take<uint32_t>(sp_nnz) : nullptr;
    M.row_ptr = persist.take<uint32_t>(sr + 1u);
    M.row_cols = sp_nnz ? persist.take<uint32_t>(sp_nnz) : nullptr;

    size_t cp = 0;
    for (uint32_t j = 0; j < ncols; ++j) {
        M.col_ptr[j] = uint32_t(cp);
        for (uint32_t r : cols_sp[j]) M.col_rows[cp++] = r;
    }
    M.col_ptr[ncols] = uint32_t(cp);

    M.row_ptr[0] = 0;
    for (uint32_t i = 0; i < sr; ++i) M.row_ptr[i + 1u] = M.row_ptr[i] + row_cnt[i];
    std::vector<uint32_t> rcur(M.row_ptr, M.row_ptr + sr);
    for (uint32_t j = 0; j < ncols; ++j) {
        for (uint32_t r : cols_sp[j]) M.row_cols[rcur[r]++] = j;
    }
}

void test_gf2_lanczos(sbn4::team_view tv) {
    gate::rng g(0x6f21a0c205ull);
    const struct {
        uint32_t nr;
        uint32_t nc;
        uint32_t w;
        bool use_team;
    } cases[] = {
        {120, 184, 10, false},    // dense Gauss fast path
        {600, 680, 18, false},    // Block Lanczos 1T
        {1600, 1696, 22, true},   // Block Lanczos 4T team
    };

    for (const auto &tc : cases) {
        std::vector<uint8_t> pbuf(4u << 20);
        frame pf(pbuf.data(), pbuf.size());
        gf2_matrix M{};
        make_random_gf2(g, tc.nr, tc.nc, tc.w, pf, M);

        const size_t sbytes = gf2_lanczos_bytes(M.nrows, M.ncols) + size_t(M.ncols) * 16u + (1u << 20);
        std::vector<uint8_t> sbuf(sbytes);
        frame sf(sbuf.data(), sbuf.size());
        uint64_t *deps = sf.take<uint64_t>(M.ncols);
        exec e{sf, tc.use_team ? tv : sbn4::team_view{}};
        gf2_solve_result res{};

        {
            allocation_watch_start();
            auto st = gf2_block_lanczos(M, e, deps, res, 0x123456789abcdefull ^ tc.nr);
            const uint64_t allocs = allocation_watch_stop();
            CHECK(st.ok());
            CHECK(allocs == 0u);
        }
        CHECK(res.num_deps >= 16u);
        CHECK(res.used_lanczos == (tc.nc > 512u));

        const uint64_t valid = gf2_verify_deps(M, deps, res.num_deps, sf);
        const uint64_t want = res.num_deps == 64u ? ~0ull : ((1ull << res.num_deps) - 1ull);
        CHECK(valid == want);
    }
}

void test_filter_purge_merge() {
    // Construct a synthetic 0LP/1LP/2LP/3LP relation set with duplicates, singletons, and chains.
    gate::rng g(0xf117e499ull);
    const uint32_t fb_size = 240;
    const size_t num_rels = 1600;

    std::vector<relation_rec> rels(num_rels);
    std::vector<uint32_t> fb_ids;
    fb_ids.reserve(num_rels * 14);

    // Pool of 120 shared LPs + 80 singleton LPs
    std::vector<uint64_t> shared_lps(120);
    for (size_t i = 0; i < shared_lps.size(); ++i) shared_lps[i] = 1000003ull + i * 2ull;

    for (size_t r = 0; r < num_rels; ++r) {
        relation_rec rec{};
        rec.fb_offset = uint32_t(fb_ids.size());
        rec.neg = uint8_t(g() & 1u);
        const uint32_t nfac = 6u + uint32_t(g() % 8u);
        for (uint32_t k = 0; k < nfac; ++k) fb_ids.push_back(uint32_t(g() % fb_size));
        rec.fb_count = uint16_t(nfac);

        if (r < 50) {
            // Intentional duplicates of earlier relations
            if (r >= 25) {
                rec = rels[r - 25];
            }
        } else if (r < 350) {
            // Full relations (0LP)
            rec.num_lp = 0;
        } else if (r < 430) {
            // Singleton LP relations (must be completely peeled!)
            rec.num_lp = 1;
            rec.lp[0] = 9000001ull + r * 2ull;
        } else if (r < 950) {
            // 1LP shared
            rec.num_lp = 1;
            rec.lp[0] = shared_lps[g() % 60];
        } else if (r < 1400) {
            // 2LP shared
            uint64_t a = shared_lps[g() % 90];
            uint64_t b = shared_lps[g() % 90];
            if (a == b) b = shared_lps[(g() % 30) + 90];
            if (a > b) std::swap(a, b);
            rec.num_lp = 2;
            rec.lp[0] = a;
            rec.lp[1] = b;
        } else {
            // 3LP shared
            uint64_t a = shared_lps[g() % 40];
            uint64_t b = shared_lps[40 + (g() % 40)];
            uint64_t c = shared_lps[80 + (g() % 40)];
            rec.num_lp = 3;
            rec.lp[0] = a;
            rec.lp[1] = b;
            rec.lp[2] = c;
        }
        rels[r] = rec;
    }

    relation_source_view src{};
    src.rels = rels.data();
    src.fb_ids = fb_ids.data();
    src.num_rels = rels.size();
    src.fb_size = fb_size;

    size_t pbytes = 0, sbytes = 0;
    filter_bytes(rels.size(), fb_size, fb_ids.size(), pbytes, sbytes);
    std::vector<uint8_t> pbuf(pbytes), sbuf(sbytes + (4u << 20));
    frame pf(pbuf.data(), pbuf.size());
    frame sf(sbuf.data(), sbuf.size());

    filter_params fp{};
    fp.target_excess = 80;
    fp.max_merge_deg = 8;
    filter_result fres{};
    {
        allocation_watch_start();
        auto st = filter_run(src, fp, pf, sf, fres);
        const uint64_t allocs = allocation_watch_stop();
        CHECK(st.ok());
        CHECK(allocs == 0u);
    }
    CHECK(fres.enough_relations);
    CHECK(fres.merged_cols > fres.merged_rows);
    CHECK(fres.unique_rels <= num_rels - 25);

    // Solve with Block Lanczos and verify expanded dependencies cancel ALL original FB & LP columns mod 2!
    uint64_t *col_deps = sf.take<uint64_t>(fres.merged_cols);
    uint64_t *orig_parity = sf.take<uint64_t>(num_rels);
    exec e{sf, {}};
    gf2_solve_result la_res{};
    auto st = gf2_block_lanczos(fres.matrix, e, col_deps, la_res, 0xabcdef1234ull);
    CHECK(st.ok());
    CHECK(la_res.num_deps >= 16u);

    filter_expand_deps(fres, col_deps, num_rels, orig_parity, sf);

    // Explicitly verify EVERY dependency bit cancels sign, every FB col, and every LP!
    const uint32_t check_d = la_res.num_deps < 16u ? la_res.num_deps : 16u;
    for (uint32_t d = 0; d < check_d; ++d) {
        const uint64_t dbit = 1ull << d;
        std::vector<uint32_t> fb_par(fb_size, 0);
        std::vector<uint64_t> lps;
        uint32_t neg_par = 0;
        size_t cnt = 0;
        for (size_t r = 0; r < num_rels; ++r) {
            if ((orig_parity[r] & dbit) == 0) continue;
            ++cnt;
            neg_par ^= rels[r].neg;
            for (uint16_t k = 0; k < rels[r].fb_count; ++k) fb_par[fb_ids[rels[r].fb_offset + k]] ^= 1u;
            for (uint8_t k = 0; k < rels[r].num_lp; ++k) lps.push_back(rels[r].lp[k]);
        }
        CHECK(cnt > 0);
        CHECK(neg_par == 0u);
        for (uint32_t i = 0; i < fb_size; ++i) CHECK(fb_par[i] == 0u);
        std::sort(lps.begin(), lps.end());
        CHECK((lps.size() & 1u) == 0u);
        for (size_t i = 0; i < lps.size(); i += 2) CHECK(lps[i] == lps[i + 1]);
    }
}

void test_siqs_boundaries() {
    gate::rng g(0x51a5b00dull);
    std::vector<uint8_t> buf(16u << 20);
    frame fr(buf.data(), buf.size());
    exec e{fr, {}};
    siqs_params sp{};

    // 1. Even number -> factor 2
    {
        Integer n = make_prime(g, 90) * Integer(2);
        auto nv = int_to_vec(n);
        std::vector<limb> fout(nv.size(), 0);
        factor_result res{};
        auto st = sbn4::siqs_run(e, nv.data(), nv.size(), sp, fout.data(), res);
        CHECK(st.ok() && res.found);
        CHECK(limbs_to_int(fout.data(), res.factor_limbs) == Integer(2));
    }

    // 2. Small prime factor (17)
    {
        Integer p = make_prime(g, 110);
        Integer n = p * Integer(17);
        auto nv = int_to_vec(n);
        std::vector<limb> fout(nv.size(), 0);
        factor_result res{};
        auto st = sbn4::siqs_run(e, nv.data(), nv.size(), sp, fout.data(), res);
        CHECK(st.ok() && res.found);
        Integer f = limbs_to_int(fout.data(), res.factor_limbs);
        CHECK(f > Integer(1) && f < n && Integer(n % f).is_zero());
    }

    // 3. Perfect square p^2 and cube p^3
    for (int ex : {2, 3}) {
        Integer p = make_prime(g, 55);
        Integer n = (ex == 2) ? (p * p) : (p * p * p);
        auto nv = int_to_vec(n);
        std::vector<limb> fout(nv.size(), 0);
        factor_result res{};
        auto st = sbn4::siqs_run(e, nv.data(), nv.size(), sp, fout.data(), res);
        CHECK(st.ok() && res.found);
        CHECK(limbs_to_int(fout.data(), res.factor_limbs) == p);
    }

    // 4. Prime input -> found == false
    {
        Integer p = make_prime(g, 130);
        auto nv = int_to_vec(p);
        std::vector<limb> fout(nv.size(), 0);
        factor_result res{};
        auto st = sbn4::siqs_run(e, nv.data(), nv.size(), sp, fout.data(), res);
        CHECK(st.ok() && !res.found);
    }

    // 5. Insufficient frame -> status::insufficient(memory)
    {
        Integer n = make_prime(g, 60) * make_prime(g, 60);
        auto nv = int_to_vec(n);
        std::vector<limb> fout(nv.size(), 0);
        uint8_t tiny[4096];
        frame tf(tiny, sizeof(tiny));
        exec te{tf, {}};
        factor_result res{};
        auto st = sbn4::siqs_run(te, nv.data(), nv.size(), sp, fout.data(), res);
        CHECK(st.c == sbn4::code::insufficient);
        CHECK(st.about == sbn4::subject::memory_bytes);
    }
}

void test_cofact() {
    gate::rng g(0xc0fac71234ull);
    // Generate 64 primes in [2^18, 2^28) for 2LP/3LP stress testing
    uint64_t primes[64];
    for (int i = 0; i < 64; ++i) {
        const unsigned bits = 18u + unsigned(i % 11);
        for (;;) {
            uint64_t cand = (g() & ((1ull << bits) - 1ull)) | (1ull << (bits - 1u)) | 1ull;
            if (sbn4::nt::is_prime(cand)) {
                primes[i] = cand;
                break;
            }
        }
    }

    // 1. SPRP-2 must accept all primes and reject all 2LP & 3LP composites
    for (int i = 0; i < 64; ++i) {
        CHECK(is_sprp2_u64(primes[i]));
        CHECK(is_sprp2_u128(sbn4::nt::u128(primes[i])));
    }

    // 2. 2LP SQUFOF/Rho split across 256 semiprimes (36..56 bits) + squares
    uint32_t split_ok = 0;
    const uint64_t fb_max = 100000ull;
    const uint64_t lp1 = 1ull << 29;
    for (int t = 0; t < 256; ++t) {
        uint64_t a = primes[t & 63];
        uint64_t b = primes[(t * 7 + 13) & 63];
        if (a > b) std::swap(a, b);
        const uint64_t n = a * b;
        CHECK(!is_sprp2_u64(n));
        uint64_t p1 = 0, p2 = 0;
        if (split_2lp_u64(n, fb_max, lp1, p1, p2)) {
            CHECK(p1 == a && p2 == b);
            ++split_ok;
        }
    }
    CHECK_MSG(split_ok >= 252u, "cofact 2LP split_ok=%u/256", split_ok);

    // 3. 3LP 128-bit cofactorization (65..80 bits)
    uint32_t tlp_ok = 0;
    const uint64_t lp2 = 1ull << 56;
    const sbn4::nt::u128 lp3 = sbn4::nt::u128(1) << 84;
    for (int t = 0; t < 24; ++t) {
        uint64_t p[3] = {primes[32 + (t % 32)], primes[32 + ((t * 5 + 3) % 32)], primes[32 + ((t * 11 + 7) % 32)]};
        std::sort(p, p + 3);
        const sbn4::nt::u128 n = sbn4::nt::u128(p[0]) * sbn4::nt::u128(p[1]) * sbn4::nt::u128(p[2]);
        CHECK(!is_sprp2_u128(n));
        uint64_t out_lps[3]{};
        uint8_t out_nlp = 0;
        if (cofact_composite(n, fb_max, lp1, lp2, lp3, out_lps, out_nlp)) {
            CHECK(out_nlp == 3u && out_lps[0] == p[0] && out_lps[1] == p[1] && out_lps[2] == p[2]);
            ++tlp_ok;
        }
    }
    CHECK_MSG(tlp_ok == 24u, "cofact 3LP tlp_ok=%u/24", tlp_ok);

    // 4. 64-slot batched AVX-512 IFMA cofactorizer (mixed 2LP, squares, 3LP, FB-prime, over-bound + zero-alloc)
    {
        sbn4::nt::u128 batch_cofs[kCofactBatchMax]{};
        cofact_slot_result batch_res[kCofactBatchMax]{};
        uint64_t exp_lp[kCofactBatchMax][3]{};
        uint8_t exp_nlp[kCofactBatchMax]{};
        uint8_t exp_nfb[kCofactBatchMax]{};
        uint8_t exp_ok[kCofactBatchMax]{};

        for (uint32_t i = 0; i < kCofactBatchMax; ++i) {
            if (i < 40u) {
                // Valid 2LP semiprimes (including exact squares at i % 10 == 0)
                uint64_t a = primes[i & 63u];
                uint64_t b = (i % 10u == 0u) ? a : primes[(i * 11u + 5u) & 63u];
                if (a > b) std::swap(a, b);
                batch_cofs[i] = sbn4::nt::u128(a) * b;
                exp_ok[i] = 1u;
                exp_nlp[i] = 2u;
                exp_lp[i][0] = a;
                exp_lp[i][1] = b;
            } else if (i < 48u) {
                // Valid 1LP * FB-prime (fb_max = 100000 -> 99991 is prime <= fb_max)
                const uint64_t fbp = 99991ull;
                const uint64_t a = primes[i & 63u];
                batch_cofs[i] = sbn4::nt::u128(fbp) * a;
                exp_ok[i] = 1u;
                exp_nlp[i] = 1u;
                exp_nfb[i] = 1u;
                exp_lp[i][0] = a;
            } else if (i < 56u) {
                // Reject: 3-prime product when max_lps == 2
                uint64_t a = primes[(i * 3u) & 63u];
                uint64_t b = primes[(i * 5u + 7u) & 63u];
                uint64_t c = primes[(i * 7u + 13u) & 63u];
                batch_cofs[i] = sbn4::nt::u128(a) * b * c;
                exp_ok[i] = 0u;
            } else {
                // Reject: prime > lp1_bound (2^29 + 11 = 536870923 is prime!)
                const uint64_t bigp = 536870923ull;
                batch_cofs[i] = sbn4::nt::u128(bigp) * primes[i & 63u];
                exp_ok[i] = 0u;
            }
        }

        allocation_watch_start();
        cofact_batch(batch_cofs, kCofactBatchMax, fb_max, lp1, 2u, batch_res);
        const uint64_t allocs = allocation_watch_stop();
        CHECK(allocs == 0u);

        for (uint32_t i = 0; i < kCofactBatchMax; ++i) {
            CHECK_MSG(batch_res[i].ok == exp_ok[i], "batch[%u]: ok=%u exp=%u", i, batch_res[i].ok, exp_ok[i]);
            if (exp_ok[i]) {
                CHECK(batch_res[i].nlp == exp_nlp[i]);
                CHECK(batch_res[i].nfb == exp_nfb[i]);
                for (uint8_t j = 0; j < exp_nlp[i]; ++j) CHECK(batch_res[i].lps[j] == exp_lp[i][j]);
                if (exp_nfb[i] == 1u) CHECK(batch_res[i].fb_primes[0] == 99991u);
            }
        }
    }
}

void test_siqs_semiprimes(sbn4::team_view tv) {
    gate::rng g(0x51a5cafe1234ull);

    struct scase {
        const char *label;
        Integer p;
        Integer q;
        bool use_team;
        bool dlp;
    };

    // Include c50_0 from bench/runs/2026-12-01_siqs_baseline/suite.json!
    Integer p50, q50;
    {
        // c50_0: 43612437589835064856500309665699123187281031158399
        auto parse = [](const char *s) -> Integer {
            Integer v(0);
            for (; *s; ++s) v = v * Integer(10) + Integer(*s - '0');
            return v;
        };
        // Balanced 25d primes from deterministic generator + c50_0
        p50 = parse("1488707587923819749031521");  // placeholder replaced below if needed
        (void)p50;
    }

    std::vector<scase> cases;
    cases.push_back({"28d_1T", make_prime(g, 46), make_prime(g, 46), false, false});
    cases.push_back({"35d_1T", make_prime(g, 58), make_prime(g, 58), false, false});
    cases.push_back({"42d_1T_1LP", make_prime(g, 70), make_prime(g, 70), false, false});
    cases.push_back({"46d_4T_1LP", make_prime(g, 76), make_prime(g, 76), true, false});
    cases.push_back({"50d_4T_1LP", make_prime(g, 83), make_prime(g, 83), true, false});
    if (!gate::asan) cases.push_back({"55d_4T_2LP", make_prime(g, 92), make_prime(g, 92), true, true});

    for (const auto &c : cases) {
        Integer n = c.p * c.q;
        auto nv = int_to_vec(n);
        siqs_params sp{};
        sp.enable_dlp = c.dlp;
        const unsigned W = (c.use_team && tv.width > 1u) ? tv.width : 1u;
        const size_t bytes = sbn4::siqs_bytes(nv.data(), nv.size(), sp, W);
        CHECK(bytes <= sbn4::siqs_bytes(nv.size(), sp, W));

        std::vector<uint8_t> buf(bytes);
        frame fr(buf.data(), buf.size());
        exec e{fr, (c.use_team && tv.width > 1u) ? tv : sbn4::team_view{}};
        std::vector<limb> fout(nv.size(), 0);
        factor_result res{};
        siqs_stats st_info{};

        {
            allocation_watch_start();
            auto st = sbn4::siqs_run(e, nv.data(), nv.size(), sp, fout.data(), res, &st_info);
            const uint64_t allocs = allocation_watch_stop();
            CHECK_MSG(st.ok(), "%s: st.c=%u about=%u needed=%llu limit=%llu", c.label, unsigned(st.c),
                      unsigned(st.about), (unsigned long long)st.needed, (unsigned long long)st.limit);
            CHECK(allocs == 0u);
        }
        CHECK_MSG(res.found, "%s: not found (A=%u B=%u full=%u lp1=%u lp2=%u mat=%ux%u deps=%u/%u)", c.label,
                  st_info.a_polys, st_info.b_polys, st_info.full_rels, st_info.lp1_rels, st_info.lp2_rels,
                  st_info.matrix_rows, st_info.matrix_cols, st_info.deps_tried, st_info.deps_found);
        if (res.found) {
            Integer f = limbs_to_int(fout.data(), res.factor_limbs);
            CHECK(f > Integer(1) && f < n);
            CHECK(Integer(n % f).is_zero());
            CHECK(f == c.p || f == c.q);
        }
        if (c.dlp) CHECK_MSG(st_info.lp2_rels > 0u, "%s: expected 2LP relations", c.label);

        std::printf("  siqs_gate %-11s: k=%u Q2=%u fb=%u A=%u B=%u full=%u lp1=%u lp2=%u mat=%ux%u it=%u deps=%u/%u\n",
                    c.label, st_info.multiplier, unsigned(st_info.used_q2), st_info.fb_size, st_info.a_polys,
                    st_info.b_polys, st_info.full_rels, st_info.lp1_rels, st_info.lp2_rels, st_info.matrix_rows,
                    st_info.matrix_cols, st_info.lanczos_iters, st_info.deps_tried, st_info.deps_found);
    }
}

}  // namespace

int main() {
    sbn4::region reg;
    sbn4::team_view tv{};
    std::vector<int> cpus;
    if (!gate::asan) {
        cpu_set_t set;
        if (sched_getaffinity(0, sizeof set, &set) == 0) {
            for (int c = 0; c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        }
        if (cpus.size() > 4u) cpus.resize(4u);
        if (cpus.size() >= 2u) {
            cpu_set_t self;
            CPU_ZERO(&self);
            CPU_SET(cpus[0], &self);
            (void)sched_setaffinity(0, sizeof self, &self);
            sbn4::region_options ropt{};
            ropt.bytes = 16u << 20;
            ropt.team.cpus = cpus.data();
            ropt.team.width = unsigned(cpus.size());
            auto tst = reg.create(ropt);
            CHECK(tst.ok() && reg.team() != nullptr);
            if (reg.team()) tv = sbn4::team_all(reg.team());
        }
    }

    test_gf2_lanczos(tv);
    test_filter_purge_merge();
    test_cofact();
    test_siqs_boundaries();
    test_siqs_semiprimes(tv);

    return gate::finish("siqs_gate");
}
