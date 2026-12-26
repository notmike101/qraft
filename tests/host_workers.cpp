#include "../src/host_workers.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <iostream>
int main() {
    for (int n : {1, 2, 8, 10, 20}) {
        HostWorkers workers(n);
        for (int count : {0, 1, 7, 256, 6144, 150000}) {
            std::vector<int> out(count, -1);
            for (int iter = 0; iter < 16; ++iter)
                workers.run(count, [&](size_t a, size_t b) {
                    for (size_t j = a; j < b; ++j) {
                        assert(out.at(j) == iter - 1);
                        out[j] = iter;
                    }
                });
            for (auto x : out)
                assert(x == 15);
        }
        bool caught = false;
        try {
            workers.run(128, [](size_t a, size_t) {
                if (!a)
                    throw std::runtime_error("fail");
            });
        } catch (const std::runtime_error &) {
            caught = true;
        }
        assert(caught);
        int x = 0;
        workers.run(1, [&](size_t, size_t) { ++x; });
        assert(x == 1);
    }
    std::cout << "Host worker range, reuse and exception checks passed\n";
}