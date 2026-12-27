#include "../src/host_budget.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <iostream>

int main() {
    HostBudget b;
    assert(b.deviceBytes() == 640 * b.unit && b.hostBytes() == 16384 * b.unit);
    for (auto value : {"0", "639", "-65536", "+640", "640MiB", "2147483648", "", "640.0", "1048577"}) {
        bool failed = false;
        try {
            b.deviceFloor(value);
        } catch (const std::invalid_argument &) {
            failed = true;
        }
        assert(failed && b.deviceMiB == 640);
    }
    for (auto value : {"16383", "abc", "", "42949672960", "-16384", "16384.0"}) {
        bool failed = false;
        try {
            b.hostFloor(value);
        } catch (const std::invalid_argument &) {
            failed = true;
        }
        assert(failed && b.hostMiB == 16384);
    }
    b.deviceFloor("768");
    b.hostFloor("20480");
    assert(b.deviceBytes() == 768 * b.unit && b.hostBytes() == 20480 * b.unit);
    const size_t pinned = 22000 * b.unit;
    assert(!b.hostFits(pinned - 1, pinned));
    assert(!b.hostFits(pinned + b.hostBytes(), pinned));
    assert(b.hostFits(pinned + b.hostBytes() + 1, pinned));
    for (int host = 1; host <= 16; ++host) {
        for (bool overlap : {false, true}) {
            bool seen[40] = {};
            b.overlap = overlap;
            for (int step = 0; step < 40; ++step) {
                int i = b.loadLayer(step, host);
                assert(i >= 0 && i < 40 && !seen[i]);
                seen[i] = true;
                if (overlap)
                    assert((step < 40 - host) == (i >= host));
                else
                    assert(step == i);
            }
            for (bool v : seen)
                assert(v);
        }
    }
    std::cout << "Host and device floors and all expert load orders passed\n";
}
