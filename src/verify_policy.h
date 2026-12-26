#pragma once
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>

// Effective costs include the proposer and round overhead. Zero disables a
// width. The first target row is always needed, even if every proposal fails.
struct VerifyPolicy {
    double ms[9] = {0, 11, 15, 0, 20, 0, 0, 0, 31};
    double marginal = 0;
    bool custom = false;
    bool intermediate() const { return ms[3] > 0 || ms[6] > 0; }
    void costs(const std::string &arg) {
        std::istringstream input(arg);
        for (int w : {1, 2, 3, 4, 6, 8}) {
            char separator;
            if ((w != 1 && (!(input >> separator) || separator != ',')) ||
                !(input >> ms[w]) || !std::isfinite(ms[w]) || ms[w] < 0 ||
                (ms[w] && ms[w] < 0.001) || (w == 1 && !ms[w]))
                throw std::invalid_argument("expected millisecond costs for widths 1,2,3,4,6,8");
        }
        if (!(input >> std::ws).eof())
            throw std::invalid_argument("unexpected width cost suffix");
        custom = true;
    }
    int choose(const double (&confidence)[7], bool calibrated) const {
        auto utility = [&](double expected, int w) {
            return marginal ? expected - marginal * ms[w] : expected / ms[w];
        };
        double survival = 1, expected = 1, best = utility(1, 1);
        int width = 1;
        for (int i = 0; i < 7; ++i) {
            double p = confidence[i];
            survival *= calibrated ? p * std::sqrt(p) : p;
            expected += survival;
            if (ms[i + 2] > 0 && utility(expected, i + 2) > best) {
                width = i + 2;
                best = utility(expected, width);
            }
        }
        return width;
    }
};
