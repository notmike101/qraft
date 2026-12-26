// Check draw boundaries against this platform's target discrete_distribution.
// Dump uniforms for scheduling research only. Serving never reads this file.
#include <array>
#include <cstdio>
#include <limits>
#include <random>
int main() {
    for (int seed = 16; seed < 22; ++seed) {
        std::mt19937 rng(seed);
        for (int i = 0; i < 520; ++i) {
            auto prev = rng;
            const double u = std::generate_canonical<double, std::numeric_limits<double>::digits>(rng);
            for (int k = 1; k <= 20; k++) {
                auto copy = prev;
                std::array<double, 20> w{};
                for (int j = 0; j < k; j++)
                    w[j] = k - j;
                auto test = std::discrete_distribution<int>(w.begin(), w.begin() + k);
                const int got = test(copy);
                double sum = 0;
                int want = 0;
                while (want + 1 < k && (sum += w[want] / (k * (k + 1) / 2.)) < u)
                    ++want;
                if (got != want || copy != rng)
                    return 1;
            }
            printf("%d,%d,%.17g\n", seed, i, u);
        }
    }
}
