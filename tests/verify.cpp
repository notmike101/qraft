#include "../src/speculation.h"
#include <stdexcept>
#include "../src/prefill_chunks.h"

static void checkPrefillPlan() {
    for (int remaining = 64; remaining <= 262144; ++remaining) {
        auto plan = prefillPlan(remaining, 256, true);
        int swept = (plan.sweepInput - 1) / 256 * 256;
        if (remaining - swept < 64 || plan.next < 64 || plan.next > 256 || plan.next > remaining ||
            (plan.next < remaining && remaining - plan.next < 64))
            throw std::runtime_error("short prefill tail");
    }
    constexpr auto tail = prefillPlan(318, 256, true);
    static_assert(tail.next == 128 && tail.sweepInput == 256);
    static_assert(prefillPlan(318, 256, false).next == 256);
}
int main() {
    checkPrefillPlan();
    auto test = [](std::vector<int> actual, int remaining, int accepted, bool eos, std::vector<int> expected) {
        int draws = 0;
        auto d = verify({5, 7}, remaining, [&](int i) {
            draws++;
            return actual.at(i);
        });
        if (d.eos != eos || d.accepted != accepted || d.emitted != expected ||
            draws != int(expected.size()) + eos)
            throw std::runtime_error("verification mismatch");
    };
    test({5, 7, 9}, 3, 2, false, {5, 7, 9});
    test({5, 8}, 3, 1, false, {5, 8});
    test({6}, 3, 0, false, {6});
    test({5, 248046}, 3, 1, true, {5});
    test({248044}, 3, 0, true, {});
    test({5}, 1, 1, false, {5});
}
