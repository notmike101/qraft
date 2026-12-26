#include "../src/speculation.h"
#include <stdexcept>
#include "../src/prefill_chunks.h"
#include "../src/code_rows.h"
#include <sstream>

static void checkCodeRows() {
    using proposal::codeRows;
    std::vector<std::string> pieces = {"a", "b", "c", "d", "e", ":", "_val", "x", ".x", "rare"};
    auto check = [&](const std::vector<int> &prompt, int rows, const std::vector<int> &expected) {
        if (codeRows(pieces, prompt, rows) != expected)
            throw std::runtime_error("code shortlist mismatch");
    };
    check({}, 4, {0, 1, 2, 5});
    check({8, 9, 9}, 4, {0, 1, 5, 9});
    check({9, 8}, 4, {0, 1, 5, 8});
    check({1}, 5, {0, 1, 2, 3, 5});
    check({}, 7, {0, 1, 2, 3, 4, 5, 6});
    check({7}, 10, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
    std::istringstream good("7 8\n6 5 3");
    auto ranked = proposal::readRanks(good, int(pieces.size()));
    if (codeRows(pieces, {8, 9, 9}, 4, ranked) != std::vector<int>{6, 7, 8, 9} ||
        codeRows(pieces, {7}, 4, ranked) != std::vector<int>{5, 6, 7, 8})
        throw std::runtime_error("source priority or duplicate error");
    for (auto text : {"", "3 10", "3 3", "3 -1", "3 z", "3 9999999999999999999"}) {
        std::istringstream bad(text);
        try {
            proposal::readRanks(bad, int(pieces.size()));
            throw std::runtime_error("invalid source ranking accepted");
        } catch (const std::invalid_argument &) {
        }
    }
    for (int id : {-1, 10}) {
        try {
            codeRows(pieces, {id}, 4);
            throw std::runtime_error("invalid prompt accepted");
        } catch (const std::invalid_argument &) {
        }
    }
    if (proposal::codeRank(7, "\xc3\xa9") != 28 || proposal::codeRank(7, "_.") != 7 ||
        proposal::codeRank(7, ".a") != 14)
        throw std::runtime_error("code rank mismatch");
}

static void checkCacheSweep() {
    // Cross-check the planner against actual consumption order in the
    // last stage. Only late layers and rows not yet produced can be lent.
    for (int stop : {9, 10, 11, 12, 15, 16})
        for (int base : {83, 93, 115, 136})
            for (int remaining = 0; remaining <= 1024; ++remaining) {
                int cap = 262144, pos = cap - remaining * 256;
                int limit = remaining < 269 ? remaining : 269;
                auto plan = cacheSweep(pos, cap, 256, stop, base, limit);
                if (plan.count > limit || plan.count < (limit < base ? limit : base))
                    throw std::runtime_error("sweep capacity");
                int next[10] = {};
                for (int j = 0; j < plan.borrowed(); ++j) {
                    int layer = plan.layer(j), row = plan.startRow(j, pos, 256);
                    if (layer < 0 || layer >= 10 || 4 * layer + 3 < stop || row < pos + (j + 1) * 256 ||
                        row < next[layer] || row + 4096 > cap)
                        throw std::runtime_error("live cache overlap");
                    next[layer] = row + 4096;
                }
            }
    int n = 0;
    for (int pos = 0; pos < 149760; ++n) {
        auto p = cacheSweep(pos, 150528, 256, 11, 93, std::min(269, (149999 - pos) / 256));
        if (p.count <= 0)
            throw std::runtime_error("stalled sweep");
        pos += 256 * p.count;
    }
    if (n != 3)
        throw std::runtime_error("expected three sweeps");
}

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
    checkCodeRows();
    checkPrefillPlan();
    checkCacheSweep();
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
