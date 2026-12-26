#pragma once
#include <cstring>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
namespace selector {
// Four successor rows share the same predecessor and hidden vector.
// Each SIMD lane follows one candidate's original 256 FP32 additions.
template <typename BF, typename Pair>
inline void scores(const BF *pred, const BF *succ, const float *hidden, const Pair *choices, float *out) {
    static_assert(sizeof(BF) == 2, "BF16 codebook required");
    alignas(16) float factor[256];
    const __m128i zero = _mm_setzero_si128();
    for (int r = 0; r < 256; r += 8) {
        __m128i p;
        std::memcpy(&p, pred + r, sizeof(p));
        auto first = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, p));
        auto last = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, p));
        _mm_store_ps(factor + r, _mm_mul_ps(first, _mm_loadu_ps(hidden + r)));
        _mm_store_ps(factor + r + 4, _mm_mul_ps(last, _mm_loadu_ps(hidden + r + 4)));
    }
    for (int j = 0; j < 16; j += 4) {
        auto p = choices + j;
        auto acc = _mm_setr_ps(p[0].value, p[1].value, p[2].value, p[3].value);
        for (int r = 0; r < 256; r += 8) {
            auto read = [&](int k) {
                __m128i codes;
                std::memcpy(&codes, succ + 256 * p[k].id + r, sizeof(codes));
                return codes;
            };
            auto a = read(0), b = read(1), c = read(2), d = read(3);
            auto lo = _mm_unpacklo_epi16(a, b), hi = _mm_unpackhi_epi16(a, b);
            auto low = _mm_unpacklo_epi16(c, d), high = _mm_unpackhi_epi16(c, d);
            auto addTwo = [&](__m128i packed, int i) {
                auto x = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, packed));
                auto y = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, packed));
                acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(factor[i]), x));
                acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(factor[i + 1]), y));
            };
            addTwo(_mm_unpacklo_epi32(lo, low), r);
            addTwo(_mm_unpackhi_epi32(lo, low), r + 2);
            addTwo(_mm_unpacklo_epi32(hi, high), r + 4);
            addTwo(_mm_unpackhi_epi32(hi, high), r + 6);
        }
        _mm_storeu_ps(out + j, acc);
    }
}
} // namespace selector
#endif
