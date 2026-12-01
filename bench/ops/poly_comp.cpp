// SPDX-License-Identifier: LGPL-3.0-or-later
// FLINT 3.7.0-dev nmod_poly / fmpz_mod_poly wrappers for bench/ops/poly.cpp.
#include "poly_comp.hpp"
#include <cstring>
#include <gmp.h>
#include <flint/flint.h>
#include <flint/fmpz.h>
#include <flint/fmpz_mod.h>
#include <flint/fmpz_mod_poly.h>
#include <flint/fmpz_vec.h>
#include <flint/nmod.h>
#include <flint/nmod_poly.h>
#include <flint/nmod_vec.h>
#include <vector>

namespace perf {

namespace {

void set_fmpz_u64(fmpz_t dst, const uint64_t *w, size_t nm, mpz_t tmp) {
    while (nm && w[nm - 1] == 0) --nm;
    if (!nm) {
        fmpz_zero(dst);
        return;
    }
    mpz_import(tmp, nm, -1, sizeof(uint64_t), -1, 0, w);
    fmpz_set_mpz(dst, tmp);
}

void get_fmpz_u64(const fmpz_t src, uint64_t *dst, size_t nm, mpz_t tmp) {
    std::memset(dst, 0, nm * sizeof(uint64_t));
    if (fmpz_is_zero(src)) return;
    fmpz_get_mpz(tmp, src);
    size_t cnt = 0;
    mpz_export(dst, &cnt, -1, sizeof(uint64_t), -1, 0, tmp);
}

struct FlintPolyData {
    size_t nm = 0;
    size_t n = 0;
    PolyOpKind kind = PolyOpKind::mul;
    bool is_nmod = false;

    // 64-bit nmod_poly state
    nmod_t nmod_ctx{};
    nmod_poly_t na, nb, nr;
    std::vector<ulong> nroots, nvals;
    nn_ptr *ntree = nullptr;

    // Multi-limb fmpz_mod_poly state
    fmpz_t mod_z;
    fmpz_mod_ctx_t fctx;
    bool fctx_inited = false;
    fmpz_mod_poly_t fa, fb, fr;
    fmpz *froots = nullptr;
    fmpz *fvals = nullptr;
    fmpz_poly_struct **ftree = nullptr;

    FlintPolyData(size_t nm_, size_t n_, PolyOpKind k_) : nm(nm_), n(n_), kind(k_), is_nmod(nm_ == 1) {
        if (is_nmod) {
            nmod_init(&nmod_ctx, 3);
            nmod_poly_init(na, 3);
            nmod_poly_init(nb, 3);
            nmod_poly_init(nr, 3);
            if (kind == PolyOpKind::roots || kind == PolyOpKind::eval || kind == PolyOpKind::eval_precomp) {
                nroots.assign(n, 0);
                nvals.assign(n, 0);
            }
        } else {
            fmpz_init_set_ui(mod_z, 3);
            fmpz_mod_ctx_init(fctx, mod_z);
            fctx_inited = true;
            fmpz_mod_poly_init(fa, fctx);
            fmpz_mod_poly_init(fb, fctx);
            fmpz_mod_poly_init(fr, fctx);
            if (kind == PolyOpKind::roots || kind == PolyOpKind::eval || kind == PolyOpKind::eval_precomp) {
                froots = _fmpz_vec_init(slong(n));
                fvals = _fmpz_vec_init(slong(n));
            }
        }
    }

    ~FlintPolyData() {
        if (is_nmod) {
            if (ntree) _nmod_poly_tree_free(ntree, slong(n));
            nmod_poly_clear(na);
            nmod_poly_clear(nb);
            nmod_poly_clear(nr);
        } else {
            if (ftree) _fmpz_mod_poly_tree_free(ftree, slong(n));
            if (froots) _fmpz_vec_clear(froots, slong(n));
            if (fvals) _fmpz_vec_clear(fvals, slong(n));
            fmpz_mod_poly_clear(fa, fctx);
            fmpz_mod_poly_clear(fb, fctx);
            fmpz_mod_poly_clear(fr, fctx);
            if (fctx_inited) fmpz_mod_ctx_clear(fctx);
            fmpz_clear(mod_z);
        }
    }
};

FlintPolyData *fd(FlintPolySlot &s) { return static_cast<FlintPolyData *>(s.opaque); }
const FlintPolyData *fd(const FlintPolySlot &s) { return static_cast<const FlintPolyData *>(s.opaque); }

}  // namespace

FlintPolySlot::FlintPolySlot(size_t nm, size_t n, PolyOpKind kind) : opaque(new FlintPolyData(nm, n, kind)) {}
FlintPolySlot::~FlintPolySlot() { delete static_cast<FlintPolyData *>(opaque); }

void flint_poly_set(FlintPolySlot &s, const uint64_t *mod, size_t nm, const uint64_t *a, size_t na,
                    const uint64_t *b, size_t nb, const uint64_t *roots, size_t nroots) {
    auto *d = fd(s);
    if (d->is_nmod) {
        nmod_poly_clear(d->na);
        nmod_poly_clear(d->nb);
        nmod_poly_clear(d->nr);
        nmod_init(&d->nmod_ctx, mod[0]);
        nmod_poly_init2(d->na, mod[0], slong(na ? na : 1));
        nmod_poly_init2(d->nb, mod[0], slong(nb ? nb : 1));
        nmod_poly_init2(d->nr, mod[0], slong(2 * d->n + 2));
        if (a && na) {
            for (size_t i = 0; i < na; ++i) nmod_poly_set_coeff_ui(d->na, slong(i), a[i]);
        }
        if (b && nb) {
            for (size_t i = 0; i < nb; ++i) nmod_poly_set_coeff_ui(d->nb, slong(i), b[i]);
        }
        if (roots && nroots) {
            d->nroots.assign(roots, roots + nroots);
            if (d->kind == PolyOpKind::eval_precomp) {
                if (d->ntree) _nmod_poly_tree_free(d->ntree, slong(d->n));
                d->ntree = _nmod_poly_tree_alloc(slong(nroots));
                _nmod_poly_tree_build(d->ntree, d->nroots.data(), slong(nroots), d->nmod_ctx);
            }
        }
        return;
    }

    mpz_t tmp;
    mpz_init(tmp);
    set_fmpz_u64(d->mod_z, mod, nm, tmp);
    fmpz_mod_ctx_set_modulus(d->fctx, d->mod_z);

    if (a && na) {
        fmpz_mod_poly_fit_length(d->fa, slong(na), d->fctx);
        for (size_t i = 0; i < na; ++i) set_fmpz_u64(d->fa->coeffs + i, a + i * nm, nm, tmp);
        _fmpz_mod_poly_set_length(d->fa, slong(na));
        _fmpz_mod_poly_normalise(d->fa);
    }
    if (b && nb) {
        fmpz_mod_poly_fit_length(d->fb, slong(nb), d->fctx);
        for (size_t i = 0; i < nb; ++i) set_fmpz_u64(d->fb->coeffs + i, b + i * nm, nm, tmp);
        _fmpz_mod_poly_set_length(d->fb, slong(nb));
        _fmpz_mod_poly_normalise(d->fb);
    }
    fmpz_mod_poly_fit_length(d->fr, slong(2 * d->n + 2), d->fctx);
    if (roots && nroots) {
        for (size_t i = 0; i < nroots; ++i) set_fmpz_u64(d->froots + i, roots + i * nm, nm, tmp);
        if (d->kind == PolyOpKind::eval_precomp) {
            if (d->ftree) _fmpz_mod_poly_tree_free(d->ftree, slong(d->n));
            d->ftree = _fmpz_mod_poly_tree_alloc(slong(nroots));
            _fmpz_mod_poly_tree_build(d->ftree, d->froots, slong(nroots), d->fctx);
        }
    }
    mpz_clear(tmp);
}

void flint_poly_poison(FlintPolySlot &s) {
    auto *d = fd(s);
    if (d->is_nmod) {
        nmod_poly_zero(d->nr);
        std::fill(d->nvals.begin(), d->nvals.end(), 0);
    } else {
        fmpz_mod_poly_zero(d->fr, d->fctx);
        if (d->fvals) _fmpz_vec_zero(d->fvals, slong(d->n));
    }
}

void flint_poly_export_poly(const FlintPolySlot &s, uint64_t *out, size_t len, size_t nm) {
    const auto *d = fd(s);
    std::memset(out, 0, len * nm * sizeof(uint64_t));
    if (d->is_nmod) {
        const size_t copy_n = size_t(d->nr->length) < len ? size_t(d->nr->length) : len;
        for (size_t i = 0; i < copy_n; ++i) out[i] = d->nr->coeffs[i];
        return;
    }
    mpz_t tmp;
    mpz_init(tmp);
    const size_t copy_n = size_t(d->fr->length) < len ? size_t(d->fr->length) : len;
    for (size_t i = 0; i < copy_n; ++i) get_fmpz_u64(d->fr->coeffs + i, out + i * nm, nm, tmp);
    mpz_clear(tmp);
}

void flint_poly_export_vals(const FlintPolySlot &s, uint64_t *out, size_t len, size_t nm) {
    const auto *d = fd(s);
    std::memset(out, 0, len * nm * sizeof(uint64_t));
    if (d->is_nmod) {
        for (size_t i = 0; i < len; ++i) out[i] = d->nvals[i];
        return;
    }
    mpz_t tmp;
    mpz_init(tmp);
    for (size_t i = 0; i < len; ++i) get_fmpz_u64(d->fvals + i, out + i * nm, nm, tmp);
    mpz_clear(tmp);
}

void flint_poly_run_mul(FlintPolySlot &s) {
    auto *d = fd(s);
    if (d->is_nmod) nmod_poly_mul(d->nr, d->na, d->nb);
    else fmpz_mod_poly_mul(d->fr, d->fa, d->fb, d->fctx);
}

void flint_poly_run_inv(FlintPolySlot &s) {
    auto *d = fd(s);
    if (d->is_nmod) nmod_poly_inv_series(d->nr, d->na, slong(d->n));
    else fmpz_mod_poly_inv_series(d->fr, d->fa, slong(d->n), d->fctx);
}

void flint_poly_run_roots(FlintPolySlot &s) {
    auto *d = fd(s);
    if (d->is_nmod) nmod_poly_product_roots_nmod_vec(d->nr, d->nroots.data(), slong(d->n));
    else fmpz_mod_poly_product_roots_fmpz_vec(d->fr, d->froots, slong(d->n), d->fctx);
}

void flint_poly_run_eval(FlintPolySlot &s) {
    auto *d = fd(s);
    if (d->is_nmod) nmod_poly_evaluate_nmod_vec(d->nvals.data(), d->na, d->nroots.data(), slong(d->n));
    else fmpz_mod_poly_evaluate_fmpz_vec(d->fvals, d->fa, d->froots, slong(d->n), d->fctx);
}

void flint_poly_run_eval_precomp(FlintPolySlot &s) {
    auto *d = fd(s);
    if (d->is_nmod) {
        _nmod_poly_evaluate_nmod_vec_fast_precomp(d->nvals.data(), d->na->coeffs, d->na->length, d->ntree, slong(d->n),
                                                 d->nmod_ctx);
    } else {
        _fmpz_mod_poly_evaluate_fmpz_vec_fast_precomp(d->fvals, d->fa->coeffs, d->fa->length, d->ftree, slong(d->n),
                                                     d->fctx);
    }
}

const char *flint_poly_version_string() { return FLINT_VERSION; }

}  // namespace perf
