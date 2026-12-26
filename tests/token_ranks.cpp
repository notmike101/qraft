// Count vocabulary IDs in separate input files. Emit only the ranking.
#include "../src/tokenizer.h"
#include <numeric>

int main(int argc, char **argv) try {
    require(argc == 2, "pass the first GGUF shard and feed one source file path per line");
    GGUF model(argv[1]);
    Tokenizer tokenizer(model);
    vector<unsigned long long> counts(tokenizer.piece.size());
    string path;
    int files = 0;
    while (std::getline(std::cin, path)) {
        std::ifstream in(path, std::ios::binary);
        require(bool(in), "cannot open vocabulary input");
        string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
        require(!text.empty() && text.size() <= 16 * 1024 * 1024, "expected nonempty source up to 16 MiB");
        vector<int> ids;
        tokenizer.encode(text, ids);
        for (int id : ids)
            ++counts.at(id);
        ++files;
    }
    require(files > 0, "provide at least one input");
    vector<int> order(counts.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int x, int y) { return counts[x] != counts[y] ? counts[x] > counts[y] : x < y; });
    int unique = 0;
    for (int id : order) {
        if (!counts[id])
            break;
        std::cout << id << '\n';
        ++unique;
    }
    std::cerr << "files=" << files << " tokens=" << std::accumulate(counts.begin(), counts.end(), 0ull)
              << " distinct=" << unique << '\n';
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
