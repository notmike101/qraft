#pragma once
#include "model.h"
#include <emmintrin.h>

// Convert the 32 lanes of a Q4_K or Q5_K superblock to the same words
// emitted by loadPackedBank<true,true>. The original file stays immutable.
template <bool Five> inline void packHostBlocks(Byte *dst, const Byte *src, size_t count) {
    constexpr int header = Five ? 48 : 16;
    const auto zero = _mm_setzero_si128();
    for (size_t k = 0; k < count; ++k, dst += header + 128, src += header + 128) {
        auto load = [&](int j) { return _mm_loadu_si128((const __m128i *)(src + j)); };
        auto store = [&](int j, __m128i v) { _mm_storeu_si128((__m128i *)(dst + j), v); };
        store(0, load(0));
        for (int j = 0; j < 32; j += 16) {
            auto x = load(header + j), y = load(header + j + 32), z = load(header + j + 64),
                 t = load(header + j + 96);
            if constexpr (!Five) {
                auto ab0 = _mm_unpacklo_epi8(x, y), ab1 = _mm_unpackhi_epi8(x, y);
                auto cd0 = _mm_unpacklo_epi8(z, t), cd1 = _mm_unpackhi_epi8(z, t);
                store(header + 4 * j, _mm_unpacklo_epi16(ab0, cd0));
                store(header + 4 * j + 16, _mm_unpackhi_epi16(ab0, cd0));
                store(header + 4 * j + 32, _mm_unpacklo_epi16(ab1, cd1));
                store(header + 4 * j + 48, _mm_unpackhi_epi16(ab1, cd1));
            } else {
                auto h = load(16 + j);
                auto pair = [](__m128i v, __m128i high) {
                    return _mm_or_si128(
                        _mm_or_si128(_mm_and_si128(v, _mm_set1_epi16(15)),
                                     _mm_slli_epi16(_mm_and_si128(v, _mm_set1_epi16(240)), 1)),
                        _mm_or_si128(_mm_slli_epi16(_mm_and_si128(high, _mm_set1_epi16(1)), 4),
                                     _mm_slli_epi16(_mm_and_si128(high, _mm_set1_epi16(2)), 8)));
                };
                auto eight = [&](int offset, __m128i a, __m128i b, __m128i c, __m128i d, __m128i bits) {
                    auto p = pair(a, bits), q = pair(b, _mm_srli_epi16(bits, 2));
                    auto r = pair(c, _mm_srli_epi16(bits, 4)), s = pair(d, _mm_srli_epi16(bits, 6));
                    auto lo = _mm_or_si128(p, _mm_slli_epi16(q, 10));
                    auto hi = _mm_or_si128(_mm_srli_epi16(q, 6),
                                           _mm_or_si128(_mm_slli_epi16(r, 4), _mm_slli_epi16(s, 14)));
                    store(header + 4 * offset, _mm_unpacklo_epi16(lo, hi));
                    store(header + 4 * offset + 16, _mm_unpackhi_epi16(lo, hi));
                    return _mm_srli_epi16(s, 2);
                };
                auto low =
                    eight(j, _mm_unpacklo_epi8(x, zero), _mm_unpacklo_epi8(y, zero), _mm_unpacklo_epi8(z, zero),
                          _mm_unpacklo_epi8(t, zero), _mm_unpacklo_epi8(h, zero));
                auto high =
                    eight(j + 8, _mm_unpackhi_epi8(x, zero), _mm_unpackhi_epi8(y, zero),
                          _mm_unpackhi_epi8(z, zero), _mm_unpackhi_epi8(t, zero), _mm_unpackhi_epi8(h, zero));
                store(16 + j, _mm_packus_epi16(low, high));
            }
        }
    }
}

// Match loadPackedBank's Q6_K layout exactly, including split signed scales.
// Work units are complete tiles of 32 superblocks, not individual rows.
inline void packHostSix(Byte *dst, const Byte *src, size_t tiles) {
    for (size_t t = 0; t < tiles; t++, dst += 6720, src += 6720)
        for (int b = 0; b < 32; b++) {
            const Byte *p = src + 210 * b;
            for (int lane = 0; lane < 32; lane += 16) {
                auto load = [&](int off) { return _mm_loadu_si128((const __m128i *)(p + off + lane)); };
                auto store = [&](int off, __m128i value) { _mm_storeu_si128((__m128i *)(dst + off), value); };
                auto a = load(0), c = load(32), d = load(64), e = load(96);
                auto ac = _mm_unpacklo_epi8(a, c), de = _mm_unpacklo_epi8(d, e);
                int base = 128 * b + lane * 4;
                store(base, _mm_unpacklo_epi16(ac, de));
                store(base + 16, _mm_unpackhi_epi16(ac, de));
                ac = _mm_unpackhi_epi8(a, c);
                de = _mm_unpackhi_epi8(d, e);
                store(base + 32, _mm_unpacklo_epi16(ac, de));
                store(base + 48, _mm_unpackhi_epi16(ac, de));
                auto f = load(128), g = load(160);
                base = 4096 + 64 * b + lane * 2;
                store(base, _mm_unpacklo_epi8(f, g));
                store(base + 16, _mm_unpackhi_epi8(f, g));
            }
            for (int i = 0; i < 16; i++)
                dst[6144 + 16 * b + 8 * (i & 1) + i / 2] = p[192 + i];
            memcpy(dst + 6656 + 2 * b, p + 208, 2);
        }
}


// Build both aligned planes directly from GGUF, keeping the original scales.
// Each SSE lane produces two groups of four signed six-bit fields.
inline void packSignedSix(Byte *dst,const Byte *src,size_t tiles) {
    for(size_t t=0;t<tiles;t++,dst+=6720,src+=6720)
        for(int b=0;b<32;b++) {
            const Byte *p=src+210*b;
            for(int lane=0;lane<32;lane+=16) {
                auto load=[&](int off){return _mm_loadu_si128((const __m128i *)(p+off+lane));};
                auto store=[&](int off,__m128i v){_mm_storeu_si128((__m128i *)(dst+off),v);};
                auto mask=[](__m128i v,int m){return _mm_and_si128(v,_mm_set1_epi8(char(m)));};
                auto join=[](__m128i a,__m128i c,__m128i h,int signs) {
                    return _mm_xor_si128(_mm_or_si128(a,_mm_or_si128(c,h)),_mm_set1_epi8(char(signs)));
                };
                __m128i v[6];
                for(int i=0;i<2;i++) {
                    auto a=load(i*64),c=load(i*64+32),h=load(i*32+128);
                    v[3*i]=join(mask(a,15),_mm_slli_epi16(mask(c,3),6),_mm_slli_epi16(mask(h,3),4),32);
                    v[3*i+1]=join(mask(a,240),_mm_srli_epi16(mask(c,12),2),mask(h,12),8);
                    v[3*i+2]=join(_mm_srli_epi16(mask(h,48),4),_mm_srli_epi16(mask(c,240),2),mask(h,192),130);
                }
                int off=128*b+4*lane;
                auto ab=_mm_unpacklo_epi8(v[0],v[1]),cd=_mm_unpacklo_epi8(v[2],v[3]);
                store(off,_mm_unpacklo_epi16(ab,cd));
                store(off+16,_mm_unpackhi_epi16(ab,cd));
                ab=_mm_unpackhi_epi8(v[0],v[1]);cd=_mm_unpackhi_epi8(v[2],v[3]);
                store(off+32,_mm_unpacklo_epi16(ab,cd));
                store(off+48,_mm_unpackhi_epi16(ab,cd));
                off=4096+64*b+2*lane;
                store(off,_mm_unpacklo_epi8(v[4],v[5]));
                store(off+16,_mm_unpackhi_epi8(v[4],v[5]));
            }
            for(int i=0;i<16;i++) dst[6144+16*b+8*(i&1)+i/2]=p[192+i];
            memcpy(dst+6656+2*b,p+208,2);
        }
}
