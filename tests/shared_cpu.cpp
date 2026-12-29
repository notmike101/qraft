// Only this translation unit requires AVX2/FMA. Keep the CUDA lane's
// k % 32 order and round x*scale before the fused multiply-add.
#include "shared_cpu.h"
#include <immintrin.h>

namespace shared_cpu {
static inline float finish(__m256 a, __m256 b, __m256 c, __m256 d) {
    __m256 x = _mm256_add_ps(_mm256_add_ps(a,c),_mm256_add_ps(b,d));
    __m128 t = _mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    t = _mm_add_ps(t,_mm_movehl_ps(t,t));
    return _mm_cvtss_f32(_mm_add_ss(t,_mm_shuffle_ps(t,t,0x55)));
}

static inline __m256 unpack(const signed char *p) {
    __m128i word = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(word));
}

static __forceinline void step(__m256 &a, __m256 &b, __m256 &c, const signed char *p,
                               const float *x, __m256 scale) {
    auto code = unpack(p);
    a = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(x),scale),code,a);
    b = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(x+2048),scale),code,b);
    c = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(x+4096),scale),code,c);
}

// Three rows reuse each expanded vector of eight signed codes. Vector lanes
// span columns, so the only horizontal reductions are in finish().
void project(const Row *w, const float *x, float *y, int count, int first, int end) {
    for (int row=first; row<end; ++row) {
        const Row &r = w[row];
        float *dst = y + (row/512)*count*512 + row%512;
        for (int j=0; j<count; j+=3) {
            const float *input = x+j*2048;
            __m256 sums[3][4] = {};
            for (int k=0; k<2048; k+=32) {
                auto scale = _mm256_set1_ps(r.scale[k/32]);
                step(sums[0][0],sums[1][0],sums[2][0],r.code+k+0,input+k+0,scale);
                step(sums[0][1],sums[1][1],sums[2][1],r.code+k+8,input+k+8,scale);
                step(sums[0][2],sums[1][2],sums[2][2],r.code+k+16,input+k+16,scale);
                step(sums[0][3],sums[1][3],sums[2][3],r.code+k+24,input+k+24,scale);
            }
            for (int p=0; p<3; ++p) {
                auto s = sums[p];
                dst[(j+p)*512] = finish(s[0],s[1],s[2],s[3]);
            }
        }
    }
}
}
