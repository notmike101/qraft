// Exercise unaligned BF16 codebooks and shuffled candidate IDs without CUDA or model files.
#include "../src/selector.h"
#include <cstdint>
#include <cstdio>
#include <random>

#if defined(__SSE2__) || defined(_M_X64)
struct Candidate {
    float value;
    int id;
};

static float widen(uint16_t bits) {
    uint32_t word = uint32_t(bits) << 16;
    float f;
    std::memcpy(&f, &word, sizeof(f));
    return f;
}

int main() {
    std::mt19937 rng(5413);
    uint16_t pred[257], succ[33 * 256 + 1];
    float hidden[257], output[17];
    Candidate choices[16];
    // Mixed exponents, signs and zeros without NaNs or overflow.
    auto sample = [&]() -> uint16_t {
        if (rng() % 13 == 0)
            return uint16_t(rng() & 0x8000);
        return uint16_t((rng() & 0x807f) | ((108 + rng() % 28) << 7));
    };
    for (auto &v : succ)
        v = sample();
    for (int trial = 0; trial < 4096; ++trial) {
        for (auto &v : pred)
            v = sample();
        for (auto &v : hidden)
            v = float(int(rng() % 100001) - 50000) / 65536.f;
        for (auto &v : choices)
            v = {widen(sample()), int(rng() % 33)};
        selector::scores(pred + 1, succ + 1, hidden + 1, choices, output + 1);
        for (int j = 0; j < 16; ++j) {
            auto c = choices[j];
            float sum = c.value;
            for (int i = 1; i <= 256; ++i)
                sum += widen(pred[i]) * hidden[i] * widen(succ[c.id * 256 + i]);
            if (std::memcmp(&sum, output + j + 1, sizeof(float))) {
                std::fprintf(stderr, "selector mismatch at trial %d, candidate %d\n", trial, j);
                return 1;
            }
        }
    }
    std::puts("65,536 independent candidate scores matched");
    return 0;
}
#else
int main() {
    std::puts("selector requires SSE2");
    return 77;
}
#endif
