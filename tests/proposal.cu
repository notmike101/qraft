// Offline acceptance probe. No proposed tokens are counted as generation.
#include "../src/dflash.cuh"
// A diagnostic only. No target token is available to the drafter beyond the anchor.
// Replay each draw on this STL and check its RNG cost is independent of shortlist length.
static void coupled(proposal::Probe &probe, int seed, const vector<int> &ids) {
    std::mt19937 rng(seed);
    vector<std::mt19937> states;
    for (int id : ids) {
        (void)id;
        auto copy = rng;
        double probs[20] = {1, 1};
        (void)std::discrete_distribution<int>(probs, probs + 1)(copy);
        (void)std::discrete_distribution<int>(probs, probs + 20)(rng);
        require(copy == rng, "variable-cost sampler");
        states.push_back(rng);
    }
    for (double temp : {0., .65, 1.}) {
        int n = int(ids.size()) - 1;
        vector<int> matches(n);
        for (int i = 0; i < n; i++) {
            auto copy = states[i];
            auto draft = probe.next(ids[i], i, temp > 0 ? &copy : nullptr, temp);
            while (matches[i] < 7 && i + matches[i] < n && draft[matches[i]] == ids[i + matches[i] + 1])
                ++matches[i];
        }
        printf("seed=%d temp=%.2f mean_by_width", seed, temp);
        for (int b = 2; b <= 8; b++) {
            int rounds = 0;
            for (int i = 0; i < n; i += std::min(b, 1 + matches[i]))
                ++rounds;
            printf(" %.4f", double(n) / rounds);
        }
        printf(" prefix");
        for (int m : matches)
            printf(" %d", m);
        printf("\n");
        fflush(stdout);
    }
}
int main(int argc, char **argv) try {
    bool split = false, accepted = false, remap = false, stats = false;
    bool mixed = false, compare = false, profile = false, couple = false;
    int mode = 0, vocab = proposal::N;
    for (int i = 1; i < argc; i++) {
        string s = argv[i];
        if (s == "--prompt-vocab")
            remap = true;
        else if (s == "--stats")
            stats = true;
        else if (s == "--accepted")
            accepted = true;
        else if (s == "--split-attn")
            split = true;
        else if (s == "--coupled")
            couple = true;
        else if (s == "--mixed")
            mixed = true;
        else if (s == "--compare")
            compare = true;
        else if (s == "--graph")
            mode = 2;
        else if (s == "--gpu")
            mode = 1;
        else if (s == "--profile")
            profile = true;
        else if (s == "--vocab" && i + 1 < argc)
            vocab = std::stoi(argv[++i]);
        else
            throw std::runtime_error("unexpected proposal option " + s);
    }
    require(!couple || (!compare && !profile && !mode), "coupling only uses the reference walk");
    string root = mixed ? "results/v4-mixed-taps" : "results/v2-taps";
    std::ifstream f(root + "/log.txt");
    string line;
    Weights model("C:/models/Qwen4-35B-A3B");
    vector<int> prompt;
    if (remap) {
        while (std::getline(f, line)) {
            if (line.rfind("prompt_ids ", 0) != 0)
                continue;
            std::istringstream is(line.substr(11));
            for (int id; is >> id;)
                prompt.push_back(id);
            break;
        }
        require(prompt.size() == 150000, "prompt token count");
    }
    proposal::Probe probe(model, root, vocab, remap ? &prompt : nullptr);
    probe.splitAttention = split;
    int r = 0;
    while (std::getline(f, line)) {
        if (line.rfind("generated_ids ", 0) != 0)
            continue;
        std::istringstream is(line);
        string tag;
        is >> tag;
        int id;
        vector<int> ids;
        while (is >> id)
            ids.push_back(id);
        int n = int(ids.size());
        require(n > 1 && n <= 512, "sample length");
        probe.history(r, n);
        if (stats) {
            for (int i = 0; i < n - 1; i++) {
                auto proposed = probe.next(ids[i], i, nullptr, 1, mode);
                int length = 0;
                while (length < 7 && i + 1 + length < n && proposed[length] == ids[i + 1 + length])
                    length++;
                printf("%d,%d,%d", 16 + r, i, length);
                for (auto p : probe.confidence)
                    printf(",%.9g", p);
                printf("\n");
            }
            r++;
            continue;
        }
        if (accepted) {
            // Replay each committed count at different offsets. Poisoning the
            // destination and comparing the entire allocation catches stale
            // writes and damage to earlier rows, including the prompt tail.
            using namespace proposal;
            const int count = L * 5 * 256;
            vector<float> gold(2 * count), test(2 * count);
            auto read = [&](vector<float> &dst) {
                CHECK(cudaMemcpy(dst.data(), probe.pastK, count * 4, cudaMemcpyDeviceToHost));
                CHECK(cudaMemcpy(dst.data() + count, probe.pastV, count * 4, cudaMemcpyDeviceToHost));
            };
            for (int b = 1; b <= 8; b++) {
                for (int pos : {0, 7 + b, n - b}) {
                    int start = 2048 + pos;
                    probe.next(ids[pos], pos, nullptr, 1, 2);
                    probe.materialize(start, b);
                    read(gold);
                    for (int l = 0; l < 5; l++)
                        for (auto ptr : {probe.pastK, probe.pastV})
                            CHECK(cudaMemsetAsync(ptr + (l * L + start) * 256, 255, b * 256 * 4, probe.stream));
                    CHECK(cudaStreamSynchronize(probe.stream));
                    probe.accepted(start, b);
                    read(test);
                    require(!memcmp(gold.data(), test.data(), gold.size() * 4), "draft cache replay mismatch");
                }
            }
            printf("seed=%d exact_graph_updates=24\n", 16 + r);
            fflush(stdout);
            r++;
            continue;
        }
        if (profile) {
            for (int i = 0; i < 8; i++)
                probe.next(ids[i], i, nullptr, 1, mode);
            CHECK(cudaProfilerStart());
            for (int i = 8; i < 16; i++)
                probe.next(ids[i], i, nullptr, 1, mode);
            CHECK(cudaProfilerStop());
            return 0;
        }
        if (compare) {
            for (int i = 0; i < n - 1; i++) {
                probe.splitAttention = false;
                auto base = probe.next(ids[i], i);
                probe.splitAttention = split;
                proposal::Result expected = *probe.answer;
                for (int arm : {1, 2}) {
                    auto alt = probe.next(ids[i], i, nullptr, 1, arm);
                    require(alt == base, "different proposed IDs");
                    require(!memcmp(&expected, probe.answer, sizeof(expected)),
                            "candidate IDs, scores or hidden vectors differ");
                }
            }
            printf("seed=%d exact_anchors=%d proposals=%d candidates=%d\n", 16 + r, n - 1, (n - 1) * 7,
                   (n - 1) * 7 * 16);
            fflush(stdout);
            r++;
            continue;
        }
        if (couple) {
            coupled(probe, 16 + r, ids);
            r++;
            continue;
        }
        int depth[7] = {}, rounds = 0;
        for (int i = 0; i < 4; ++i)
            probe.next(ids[i], i, nullptr, 1, mode);
        double start = now();
        for (int i = 0; i < n - 1;) {
            auto prediction = probe.next(ids[i], i, nullptr, 1, mode);
            int accepted = 0;
            while (accepted < 7 && i + 1 + accepted < n && prediction[accepted] == ids[i + 1 + accepted]) {
                depth[accepted++]++;
            }
            i += accepted + 1;
            rounds++;
        }
        printf("seed=%d rounds=%d visible_after_anchor=%d mean=%.4f offline_ms_per_round=%.4f matches_by_depth",
               16 + r, rounds, n - 1, double(n - 1) / rounds, (now() - start) * 1000 / rounds);
        for (int count : depth)
            printf(" %d", count);
        printf("\n");
        fflush(stdout);
        r++;
    }
    require(r == 6, "expected six answers");
} catch (std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}