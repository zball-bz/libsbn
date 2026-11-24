// SPDX-License-Identifier: LGPL-3.0-or-later
// Zero-allocation algorithms for libsbn v4: replaces <algorithm> and <numeric>
// in non-cxx layers so no library TU can accidentally pull STL heap allocations
// (e.g. std::stable_sort's get_temporary_buffer) or opaque STL internals.
#pragma once
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <type_traits>
#include <utility>

namespace sbn4::algo {

template <class T> constexpr const T &min(const T &a, const T &b) noexcept { return b < a ? b : a; }

template <class T> constexpr const T &max(const T &a, const T &b) noexcept { return a < b ? b : a; }

template <class T> constexpr T min(std::initializer_list<T> il) noexcept {
    const T *p = il.begin();
    T best = *p++;
    for (; p != il.end(); ++p)
        if (*p < best) best = *p;
    return best;
}

template <class T> constexpr T max(std::initializer_list<T> il) noexcept {
    const T *p = il.begin();
    T best = *p++;
    for (; p != il.end(); ++p)
        if (best < *p) best = *p;
    return best;
}

template <class T> constexpr const T &clamp(const T &v, const T &lo, const T &hi) noexcept {
    return v < lo ? lo : (hi < v ? hi : v);
}

template <class T> constexpr void swap(T &a, T &b) noexcept {
    T tmp = std::move(a);
    a = std::move(b);
    b = std::move(tmp);
}

template <class In, class Out> constexpr Out copy(In first, In last, Out out) {
    for (; first != last; ++first, ++out) *out = *first;
    return out;
}

template <class It, class T> constexpr void fill(It first, It last, const T &val) {
    for (; first != last; ++first) *first = val;
}

template <class It, class Pred> constexpr bool all_of(It first, It last, Pred pred) {
    for (; first != last; ++first)
        if (!pred(*first)) return false;
    return true;
}

template <class It> constexpr It unique(It first, It last) {
    if (first == last) return last;
    It out = first;
    while (++first != last)
        if (!(*out == *first) && ++out != first) *out = std::move(*first);
    return ++out;
}

template <class It, class T, class Comp>
constexpr It lower_bound(It first, It last, const T &val, Comp comp) {
    ptrdiff_t n = last - first;
    while (n > 0) {
        const ptrdiff_t half = n >> 1;
        const It mid = first + half;
        if (comp(*mid, val)) {
            first = mid + 1;
            n -= half + 1;
        } else {
            n = half;
        }
    }
    return first;
}

template <class It, class T> constexpr It lower_bound(It first, It last, const T &val) {
    return lower_bound(first, last, val, [](const auto &a, const auto &b) { return a < b; });
}

template <class It, class T, class Comp>
constexpr It upper_bound(It first, It last, const T &val, Comp comp) {
    ptrdiff_t n = last - first;
    while (n > 0) {
        const ptrdiff_t half = n >> 1;
        const It mid = first + half;
        if (!comp(val, *mid)) {
            first = mid + 1;
            n -= half + 1;
        } else {
            n = half;
        }
    }
    return first;
}

template <class T>
    requires std::is_integral_v<T>
constexpr T gcd(T a, T b) noexcept {
    using U = std::make_unsigned_t<T>;
    auto abs_u = [](T x) constexpr noexcept -> U {
        if constexpr (std::is_signed_v<T>)
            return x < 0 ? U(0) - U(x) : U(x);
        else
            return U(x);
    };
    U x = abs_u(a), y = abs_u(b);
    while (y != 0) {
        const U r = x % y;
        x = y;
        y = r;
    }
    return T(x);
}

namespace detail {

template <class It> constexpr void reverse(It first, It last) noexcept {
    while (first < last && first < --last) {
        sbn4::algo::swap(*first, *last);
        ++first;
    }
}

template <class It> constexpr It rotate(It first, It mid, It last) noexcept {
    if (first == mid) return last;
    if (mid == last) return first;
    reverse(first, mid);
    reverse(mid, last);
    reverse(first, last);
    return first + (last - mid);
}

template <class It, class Comp> void insertion_sort(It first, It last, Comp &comp) {
    for (It i = first + 1; i < last; ++i) {
        auto key = std::move(*i);
        It j = i;
        while (j > first && comp(key, *(j - 1))) {
            *j = std::move(*(j - 1));
            --j;
        }
        *j = std::move(key);
    }
}

template <class It, class Comp>
void sift_down(It first, ptrdiff_t n, ptrdiff_t root, Comp &comp) {
    auto val = std::move(first[root]);
    while (true) {
        ptrdiff_t child = 2 * root + 1;
        if (child >= n) break;
        if (child + 1 < n && comp(first[child], first[child + 1])) ++child;
        if (!comp(val, first[child])) break;
        first[root] = std::move(first[child]);
        root = child;
    }
    first[root] = std::move(val);
}

template <class It, class Comp> void heap_sort(It first, It last, Comp &comp) {
    const ptrdiff_t n = last - first;
    for (ptrdiff_t i = n / 2 - 1; i >= 0; --i) sift_down(first, n, i, comp);
    for (ptrdiff_t i = n - 1; i > 0; --i) {
        sbn4::algo::swap(first[0], first[i]);
        sift_down(first, i, 0, comp);
    }
}

template <class It, class Comp> void intro_sort(It first, It last, int depth, Comp &comp) {
    while (last - first > 16) {
        if (depth == 0) {
            heap_sort(first, last, comp);
            return;
        }
        --depth;
        const It mid = first + (last - first) / 2;
        const It end = last - 1;
        // Median-of-three into *mid, then Hoare partition around pivot.
        if (comp(*mid, *first)) sbn4::algo::swap(*mid, *first);
        if (comp(*end, *first)) sbn4::algo::swap(*end, *first);
        if (comp(*end, *mid)) sbn4::algo::swap(*end, *mid);
        const auto pivot = *mid;
        It i = first, j = end;
        while (true) {
            while (comp(*i, pivot)) ++i;
            while (comp(pivot, *j)) --j;
            if (i >= j) break;
            sbn4::algo::swap(*i, *j);
            ++i;
            --j;
        }
        const It cut = j + 1;
        // Recurse on the smaller side, loop on the larger to bound stack depth to O(log n).
        if (cut - first < last - cut) {
            intro_sort(first, cut, depth, comp);
            first = cut;
        } else {
            intro_sort(cut, last, depth, comp);
            last = cut;
        }
    }
    if (last - first > 1) insertion_sort(first, last, comp);
}

template <class It, class Comp> void inplace_merge(It first, It mid, It last, Comp &comp) {
    if (first == mid || mid == last) return;
    if (last - first == 2) {
        if (comp(*(first + 1), *first)) sbn4::algo::swap(*first, *(first + 1));
        return;
    }
    if (mid - first >= last - mid) {
        const It m1 = first + (mid - first) / 2;
        const It m2 = sbn4::algo::lower_bound(mid, last, *m1, comp);
        const It m3 = rotate(m1, mid, m2);
        inplace_merge(first, m1, m3, comp);
        inplace_merge(m3 + 1, m2, last, comp);
    } else {
        const It m2 = mid + (last - mid) / 2;
        const It m1 = sbn4::algo::upper_bound(first, mid, *m2, comp);
        const It m3 = rotate(m1, mid, m2 + 1);
        inplace_merge(first, m1, m3 - 1, comp);
        inplace_merge(m3, m2 + 1, last, comp);
    }
}

template <class It, class Comp> void stable_sort_impl(It first, It last, Comp &comp) {
    const ptrdiff_t n = last - first;
    if (n <= 32) {
        if (n > 1) insertion_sort(first, last, comp);
        return;
    }
    const It mid = first + n / 2;
    stable_sort_impl(first, mid, comp);
    stable_sort_impl(mid, last, comp);
    if (comp(*mid, *(mid - 1))) inplace_merge(first, mid, last, comp);
}

}  // namespace detail

template <class It, class Comp> void sort(It first, It last, Comp comp) {
    const ptrdiff_t n = last - first;
    if (n <= 1) return;
    int depth = 0;
    for (ptrdiff_t k = n; k > 1; k >>= 1) depth += 2;
    detail::intro_sort(first, last, depth, comp);
}

template <class It> void sort(It first, It last) {
    sort(first, last, [](const auto &a, const auto &b) { return a < b; });
}

template <class It, class Comp> void stable_sort(It first, It last, Comp comp) {
    if (last - first <= 1) return;
    detail::stable_sort_impl(first, last, comp);
}

template <class It> void stable_sort(It first, It last) {
    stable_sort(first, last, [](const auto &a, const auto &b) { return a < b; });
}

}  // namespace sbn4::algo
