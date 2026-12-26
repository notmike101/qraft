// Host-only checks and optional all-anchor width replay. No target IDs are read.
#include "../src/verify_policy.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <vector>

namespace {
void check(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
VerifyPolicy preset() {
    VerifyPolicy policy;
    policy.costs("8,9.25,11.25,13,15.5,17.75");
    policy.marginal = .25;
    return policy;
}

void test() {
    auto policy = preset();
    for (unsigned seed = 0; seed < 32; ++seed) {
        std::mt19937 target(seed), shadow(seed);
        for (int n = 0; n < 256; ++n) {
            double p[7] = {.6,.7,.4,.1,.2,.6,.3};
            policy.drawWeight = 0;
            check(policy.plan(p, true, target) == policy.choose(p, true), "disabled policy drift");
            policy.drawWeight = .5;
            int width = policy.plan(p, true, target);
            check(policy.schedule(p,true,target,15,15)==policy.choose(p,true), "insufficient history");
            check(policy.schedule(p,true,target,16,39)==width, "low-yield boundary");
            check(policy.schedule(p,true,target,16,40)==policy.choose(p,true), "high-yield boundary");
            check(width >= 1 && width <= 8 && policy.ms[width] > 0, "invalid width");
            double high[7] = {1,1,1,1,1,1,1}, low[7] = {};
            check(policy.plan(high, true, target) == 8 && policy.plan(low, true, target) == 1,
                  "probability endpoints");
            check(target == shadow, "planner consumed a draw");
            std::vector<double> weights(1 + n % 20, 1.);
            int selected = std::discrete_distribution<int>(weights.begin(), weights.end())(target);
            double u = VerifyPolicy::quantile(shadow);
            check(selected == int(u * weights.size()) && target == shadow, "incompatible discrete sampler");
        }
    }
}

// Output decisions before inspecting any observed accepted lengths. Separate
// Python analysis advances the cursor with the recorded agreement afterwards.
void replay(const char *path) {
    std::ifstream input(path);
    check(input.good(), "cannot open draw audit");
    std::string line;
    int turn = -1, pos = 0;
    std::mt19937 target;
    auto policy = preset();
    std::cout << "turn,pos,weight,rate,width\n";
    while (std::getline(input,line)) {
        std::replace(line.begin(),line.end(),',',' ');
        std::istringstream row(line);
        int t, i;
        std::string ignored;
        row >> t >> i >> ignored >> ignored >> ignored;
        if (t != turn) {
            check(t == turn + 1, "turn sequence");
            turn = t;
            pos = 0;
            target.seed(16 + turn);
        }
        check(i == pos++, "anchor sequence");
        double p[7];
        for (double &v : p)
            check(bool(row >> v) && v >= 0 && v <= 1, "invalid confidence");
        VerifyPolicy::quantile(target); // anchor has already been emitted
        for (int weight : {0,25,50,75,100}) {
            for (int rate : {200,250}) {
                policy.marginal = double(rate) / 1000;
                policy.drawWeight = double(weight) / 100;
                int w = policy.plan(p,true,target);
                std::cout << turn << ',' << i << ',' << weight << ',' << rate << ',' << w << '\n';
            }
        }
    }
    check(turn >= 0 && input.eof(), "incomplete audit");
}
}

int main(int argc, char **argv) try {
    check(argc == 1 || argc == 2, "usage: draw_policy [audit.csv]");
    test();
    if (argc == 2)
        replay(argv[1]);
    else
        std::cout << "8192 sampler transitions and width checks passed\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
