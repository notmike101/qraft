#include "../src/speculation.h"
#include "../src/verify_policy.h"
#include <stdexcept>
#include "../src/prefill_chunks.h"
#include "../src/code_rows.h"
#include <sstream>

static void checkVerifyPolicy() {
    VerifyPolicy linear;
    linear.costs("8,9.5,11,12.5,15.5,18.5");
    linear.marginal = .25;
    if (!linear.intermediate() || !linear.custom)
        throw std::runtime_error("missing intermediate widths");

    // Four exact squares yield dyadic probabilities with or without calibration.
    // Compare the generic utility against the sum of marginal contributions,
    // charging 1.5 ms * .25 tokens/ms per additional verified position.
    constexpr double raw[] = {0., .25, .5625, 1.};
    constexpr double calibrated[] = {0., .125, .421875, 1.};
    unsigned selected = 0;
    for (bool adjust : {false, true}) {
        for (int mask = 0; mask < (1 << 14); ++mask) {
            double confidence[7];
            double chance = 1, value = 0, best = 0;
            int wanted = 1;
            for (int i = 0; i < 7; ++i) {
                int choice = (mask >> (2 * i)) & 3;
                confidence[i] = raw[choice];
                chance *= adjust ? calibrated[choice] : raw[choice];
                value += chance - .375;
                int width = i + 2;
                if (width != 5 && width != 7 && value > best) {
                    best = value;
                    wanted = width;
                }
            }
            if (linear.choose(confidence, adjust) != wanted)
                throw std::runtime_error("linear verification costs");
            selected |= 1u << wanted;
        }
    }
    if (selected != 0b101011110u)
        throw std::runtime_error("verification width coverage");
    double tie[7] = {.375, 1, 1, 1, 1, 1, 1};
    if (linear.choose(tie, false) != 1)
        throw std::runtime_error("equal utilities should retain the shorter batch");

    VerifyPolicy previous;
    previous.costs("9.9,12.0,14.1,15.8,19.8,23.6");
    previous.marginal = .225;
    double pair[7] = {.5625, 0, 0, 0, 0, 0, 0};
    if (previous.choose(pair, true) != 1 || linear.choose(pair, true) != 2)
        throw std::runtime_error("verification price boundary");
    for (const char *bad : {"8,9.5,11,12.5,15.5", "0,1,2,3,4,5", "8,-1,11,12,15,18",
                            "8,9,11,12,15,18,21", "8,9,11,12,15,18ms"}) {
        try {
            VerifyPolicy invalid;
            invalid.costs(bad);
            throw std::runtime_error("invalid verification cost accepted");
        } catch (const std::invalid_argument &) {
        }
    }
}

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

static void checkExpertWindows() {
    for (int n = 1; n <= 312; ++n) {
        int tens = 0, singles = 0;
        for (int left = n; left;) {
            int parts = nextExpertWindow(left);
            if ((parts != 1 && parts != 8 && parts != 10) || parts > left)
                throw std::runtime_error("invalid expert window size");
            tens += parts == 10;
            singles += parts == 1;
            left -= parts;
        }
        for (int a = 0; a*10 <= n; ++a)
            for (int b = 0; a*10 + b*8 <= n; ++b) {
                int tail = n - a*10 - b*8;
                if (tail < singles || (tail == singles && a > tens))
                    throw std::runtime_error("nonminimal singleton schedule");
            }
    }
}

static void checkWindowSweep() {
    constexpr int bytes = 2308;
    for (int stop = 0; stop < 40; ++stop)
        for (int space = 1; space <= 1024; ++space)
            for (int reserve : {0, 32, 64}) {
                if (space <= reserve) continue;
                int cap = 262144, pos = cap - space * 256, available = space - reserve;
                auto normal = cacheSweep(pos, cap, 256, stop, 80, std::min(available, 312), true);
                auto allocation = windowSweep(pos, cap, 256, stop, 80, available, bytes);
                int planes = allocation.inputPlanes;
                auto plan = allocation.plan;
                if ((planes != 19 && planes != 22) || plan.permanent + planes != 102 ||
                    plan.count < normal.count || plan.count > available || plan.count*bytes > planes*32768 ||
                    (planes == 19 && (plan.count != available || plan.count <= normal.count)))
                    throw std::runtime_error("ten-chunk parked input budget");
                int next[10] = {};
                for (int j = 0; j < plan.borrowed(); ++j) {
                    int l = plan.layer(j), row = plan.startRow(j, pos, 256);
                    if (l < 0 || l >= 10 || 4*l+3 < stop || row < pos+(j+1)*256 ||
                        row < next[l] || row+4096 > cap)
                        throw std::runtime_error("ten-chunk sweep live row overlap");
                    next[l] = row + 4096;
                }
            }
    auto check = [bytes](int cap, int left, int stop, std::vector<int> counts, int finalPlanes) {
        int pos = 0;
        for (int n : counts) {
            auto w = windowSweep(pos, cap, 256, stop, 80, left, bytes);
            if (w.plan.count != n || w.inputPlanes != (left == n ? finalPlanes : 22))
                throw std::runtime_error("unexpected parked input range");
            pos += n*256;
            left -= n;
        }
        if (left) throw std::runtime_error("missing sweep chunks");
    };
    check(150512, 585, 11, {312, 208, 65}, 22);
    check(200960, 751, 14, {312, 283, 156}, 22);
    check(262144, 991, 17, {312, 312, 224, 143}, 19);
}

static void checkDrainSweep() {
    // Exercise each possible late KV split and every amount of space
    // through 262K. The final stage reads the window before writing KV.
    // Check row-level safety even for the stricter one-by-one ordering.
    for (int stop = 0; stop <= 39; ++stop)
        for (int base : {63, 80, 83, 85, 107})
            for (int remaining = 0; remaining <= 1024; ++remaining) {
                int cap = 262144, pos = cap - remaining * 256;
                int limit = std::min(312, remaining);
                auto plan = cacheSweep(pos, cap, 256, stop, base, limit, true);
                auto old = cacheSweep(pos, cap, 256, stop, base, limit);
                if (plan.count < old.count || plan.count > limit)
                    throw std::runtime_error("drain sweep capacity");
                int next[10] = {};
                for (int j = 0; j < plan.borrowed(); ++j) {
                    int l = plan.layer(j), row = plan.startRow(j, pos, 256);
                    if (l < 0 || l >= 10 || 4 * l + 3 < stop || row < pos + (j + 1) * 256 ||
                        row < next[l] || row + 4096 > cap)
                        throw std::runtime_error("drain sweep live row overlap");
                    next[l] = row + 4096;
                }
            }
    auto check = [](int cap, int chunks, int stop, int permanent, std::vector<int> expected) {
        int pos = 0;
        for (int n : expected) {
            auto plan = cacheSweep(pos, cap, 256, stop, permanent, std::min(312, chunks), true);
            if (plan.count != n)
                throw std::runtime_error("drain sweep length");
            pos += n * 256;
            chunks -= n;
        }
        if (chunks)
            throw std::runtime_error("drain sweep incomplete");
    };
    check(150512, 585, 11, 85, {312, 213, 60});
    check(200960, 751, 14, 85, {312, 288, 151});
    // Allow 64 MiB instead of 44 MiB for eight-chunk windows. The
    // parked verifier inputs and journal leave 83 permanent planes.
    check(150512, 585, 11, 83, {312, 211, 62});
    check(200960, 751, 14, 83, {312, 286, 153});
    // The ten-chunk proposal reserves 90 MiB, leaving 80 planes.
    check(150512, 585, 11, 80, {312, 208, 65});
    check(200960, 751, 14, 80, {312, 283, 156});
    // Historical transfer-task capacities and a completely full arena
    // with an 8192-position continuation reserve. These are host planner
    // cases at 16 offloaded layers, not inference on the held-out tasks.
    for (int prefix : {251669, 248830, 251633, 253952}) {
        int cap = (prefix + 8192 + 255) / 256 * 256;
        int chunks = (prefillPlan(prefix, 256, true).sweepInput - 1) / 256;
        if (prefix == 248830)
            check(cap, chunks, 17, 80, {312, 312, 218, 129});
        else if (prefix == 253952)
            check(cap, chunks, 17, 80, {312, 312, 224, 140, 3});
        else
            check(cap, chunks, 17, 80, {312, 312, 224, 134});
        if (prefix == 248830)
            check(cap, chunks, 17, 83, {312, 312, 221, 126});
        else if (prefix == 253952)
            check(cap, chunks, 17, 83, {312, 312, 227, 140});
        else
            check(cap, chunks, 17, 83, {312, 312, 227, 131});
    }
}

static void checkPrefillPlan() {
    for (int remaining = 64; remaining <= 262144; ++remaining) {
        auto plan = prefillPlan(remaining, 256, true);
        int swept = (plan.sweepInput - 1) / 256 * 256;
        const int count = swept / 256;
        auto folded = sweepTailPlan(remaining, 256, count);
        if (count >= 2) {
            if (swept + folded.rows() != remaining || folded.first != prefillPlan(remaining - swept, 256, true).next ||
                folded.first < 64 || folded.first > 256 || folded.last() < 64 || folded.last() > 256 ||
                sweepTailPlan(remaining, 256, count - 1).slots())
                throw std::runtime_error("wrong last sweep");
        } else if (folded.slots())
            throw std::runtime_error("swept a short prompt");
        if (remaining - swept < 64 || plan.next < 64 || plan.next > 256 || plan.next > remaining ||
            (plan.next < remaining && remaining - plan.next < 64))
            throw std::runtime_error("short prefill tail");
    }
    static_assert(sweepTailPlan(192574, 256, 751).second == 190);
    static_assert(sweepTailPlan(150000, 256, 585).first == 240);
    static_assert(sweepTailPlan(1024, 256, 3).last() == 256);
    constexpr auto tail = prefillPlan(318, 256, true);
    static_assert(tail.next == 128 && tail.sweepInput == 256);
    static_assert(prefillPlan(318, 256, false).next == 256);
}
int main() {
    checkVerifyPolicy();
    checkCodeRows();
    checkPrefillPlan();
    checkCacheSweep();
    checkExpertWindows();
    checkWindowSweep();
    checkDrainSweep();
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
