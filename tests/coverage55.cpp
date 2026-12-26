// Count historical targets absent from a draft table. Construct the table
// before reading any answer and never write rows back to the serving process.
#include "../src/tokenizer.h"
#include "../src/code_rows.h"
#include <sstream>

int main(int argc, char **argv) try {
    require(argc == 4, "pass GGUF, initial prompt log, and source ranking");
    GGUF model(argv[1]);
    Tokenizer tok(model);
    std::ifstream log(argv[2]), ranks(argv[3]);
    auto source = proposal::readRanks(ranks, int(tok.piece.size()));
    string line;
    while (std::getline(log, line) && line.rfind("prompt_ids ", 0) != 0) {}
    require(line.rfind("prompt_ids ", 0) == 0, "missing prompt");
    auto parse = [](const string &s) {
        std::istringstream in(s);
        string label;
        in >> label;
        vector<int> values;
        for (int id; in >> id;) values.push_back(id);
        return values;
    };
    auto prompt = parse(line);
    require(prompt.size() == 150000, "expected fixed 150K input");
    for (int n : {8192,12288,16384,20480,23040,23552,24064,24576,26624,28672,32768}) {
        auto ids = proposal::codeRows(tok.piece, prompt, n, source);
        require(int(ids.size()) == n && std::is_sorted(ids.begin(), ids.end()), "bad draft table");
        int extra = int(std::count_if(ids.begin(), ids.end(), [n](int i){ return i >= n; }));
        std::ifstream outputs(argv[2]);
        int count = 0;
        std::cout << n << "," << source.size() << "," << extra;
        while (std::getline(outputs, line)) {
            if (line.rfind("generated_ids ", 0)) continue;
            auto generated = parse(line);
            require(generated.size() >= 2, "missing reply");
            int absent = 0;
            // The first token always comes directly from the target.
            for (size_t i = 1; i < generated.size(); ++i)
                absent += !std::binary_search(ids.begin(), ids.end(), generated[i]);
            std::cout << ',' << absent;
            ++count;
        }
        require(count == 6, "expected six replies");
        std::cout << '\n';
    }
} catch (std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
