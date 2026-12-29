#pragma once

// Compare signed-byte expansion in registers on unchanged Q8_0 rows.
// All variants retain the FP32 activation * scale rounding point.
namespace byte_q8 {
template<int Pair>
__device__ __forceinline__ float2 exactPair(unsigned biased) {
    // 0x6400 is 1024. Both 1024 + [0,255] and the difference from
    // 1152 are exactly representable. Only integer codes pass through half.
    unsigned bits = __byte_perm(biased,0x64u,Pair ? 0x4342u : 0x4140u);
    __half2 pair = __halves2half2(__ushort_as_half(bits & 65535),__ushort_as_half(bits >> 16));
    return __half22float2(__hsub2(pair,__float2half2_rn(1152.f)));
}

template<int Mode>
__device__ __forceinline__ float4 expand(unsigned q) {
    if constexpr (Mode == 1) {
        return make_float4(expandQ8<0,true>(q),expandQ8<1,true>(q),expandQ8<2,true>(q),expandQ8<3,true>(q));
    } else if constexpr (Mode == 2) {
        return make_float4(signExtend<0>(q),signExtend<1>(q),signExtend<2>(q),signExtend<3>(q));
    } else if constexpr (Mode == 3) {
        unsigned biased = q ^ 0x80808080u;
        float2 a = exactPair<0>(biased), b = exactPair<1>(biased);
        return make_float4(a.x,a.y,b.x,b.y);
    } else {
        // The low byte already converts directly. The compiler emits
        // PRMT followed by SHF for the second byte in the original path.
        static_assert(Mode == 4 || Mode == 6);
        float a = float((signed char)q), b = signExtend<1>(q);
        if constexpr (Mode == 4)
            return make_float4(a,b,signExtend<2>(q),signExtend<3>(q));
        return make_float4(a,b,signExtend<2>(q),float(int(q) >> 24));
    }
}

#ifdef QRAFT_MIXED_BYTES
constexpr int firstMode = 4;
#else
constexpr int firstMode = 1;
#endif

__global__ void byteCheck(int *errors) {
    unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    // All 65,536 ordered pairs in each half, including adjacent sign changes.
    unsigned word = i | ((65535-i) << 16);
    float4 result[] = {expand<firstMode>(word),expand<firstMode+1>(word),expand<firstMode+2>(word)};
    for (float4 v : result) {
        float actual[] = {v.x,v.y,v.z,v.w};
        for (int j = 0; j < 4; ++j) {
            int byte = (word >> (8*j)) & 255;
            float ref = float(byte < 128 ? byte : byte-256);
            if (__float_as_uint(actual[j]) != __float_as_uint(ref))
                atomicAdd(errors,1);
        }
    }
}

inline void check(Arena &arena) {
    int *errors = arena.get<int>(1);
    CHECK(cudaMemset(errors,0,sizeof(int)));
    byteCheck<<<256,256>>>(errors);
    CHECK(cudaGetLastError());
    int count;
    CHECK(cudaMemcpy(&count,errors,sizeof(int),cudaMemcpyDeviceToHost));
    require(!count,"signed Q8 conversion mismatch");
}

// Independently undo the captured input packing. Check the production
// wrapper including its pack, with 16 rows of unused capacity at 240.
inline void checkPacked(replay::Product &p, F input, F panel) {
    vector<float> packed(256*p.n), plain(packed.size());
    CHECK(cudaMemcpy(packed.data(),p.x,packed.size()*4,cudaMemcpyDeviceToHost));
    for (int t=0; t<256; ++t)
        for (int k=0; k<p.n; ++k)
            plain[t*p.n+k] = packed[4*((t/4)*p.n+k)+t%4];
    CHECK(cudaMemcpy(input,plain.data(),plain.size()*4,cudaMemcpyHostToDevice));
    for (int b : {240,256}) {
        CHECK(cudaMemset(panel,255,(packed.size()+64)*4));
        CHECK(cudaMemset(p.y,255,(p.ref.size()+64)*4));
        if (p.n==2048) project<2048>(nullptr,p.w,input,p.y,panel,p.m,b);
        else project<4096>(nullptr,p.w,input,p.y,panel,p.m,b);
        CHECK(cudaGetLastError());
        auto verify = [&](C ptr, const vector<float> &ref, int cols) {
            size_t words = ref.size()+64;
            vector<unsigned> copy(words);
            CHECK(cudaMemcpy(copy.data(),ptr,words*4,cudaMemcpyDeviceToHost));
            require(!memcmp(ref.data(),copy.data(),b*cols*4),"signed prompt changed");
            for (size_t i=b*cols; i<words; ++i)
                if (copy[i]!=~0u) throw std::runtime_error("signed prompt fence");
        };
        verify(panel,packed,p.n);
        verify(p.y,p.ref,p.m);
        printf("%d,%d,%d,%d,%d,%d,%d\n",p.token,p.layer,p.n,p.m,b,b*p.n,b*p.m);
    }
}

template<int N>
void run(const replay::Product &p,int arm) {
    dim3 grid(4,16,p.m/64);
    switch (arm) {
        case 0: p.launch(); break;
        case 1: product<N,firstMode><<<grid,128>>>(p.w,p.x,p.y,p.m); break;
        case 2: product<N,firstMode+1><<<grid,128>>>(p.w,p.x,p.y,p.m); break;
        case 3: product<N,firstMode+2><<<grid,128>>>(p.w,p.x,p.y,p.m); break;
    }
}
}
