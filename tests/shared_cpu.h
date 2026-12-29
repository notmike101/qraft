#pragma once

namespace shared_cpu {
struct Row {
    float scale[64];
    signed char code[2048];
};

// The caller provides a positive multiple of three consecutive positions.
// Gate and up occupy separate contiguous [count,512] matrices.
void project(const Row *w, const float *x, float *y, int count, int first, int end);
}
