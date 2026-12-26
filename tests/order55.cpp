// Independent DFlash2 rank candidates. Use only tokenizer pieces and a
// separately counted source ranking. Never open an evaluation prompt or reply.
#include "../src/tokenizer.h"
#include "../src/code_rows.h"

int main(int argc, char **argv) try {
    require(argc == 4, "pass GGUF, ranking and either symbols or spacing");
    GGUF model(argv[1]);
    Tokenizer tok(model);
    std::ifstream input(argv[2]);
    auto src = proposal::readRanks(input, int(tok.piece.size()));
    string mode = argv[3];
    vector<bool> present(tok.piece.size());
    vector<int> ids;
    auto push = [&](int i) {
        if (i < 248044 && !present[i]) {
            present[i] = true;
            ids.push_back(i);
        }
    };
    if (mode == "symbols") {
        for (int i = 0; i < 248044; ++i) {
            const string &s = tok.piece[i];
            if (s.size() > 4) continue;
            // Retain short ASCII runs of digits, delimiters and whitespace.
            if (std::all_of(s.begin(), s.end(), [](unsigned char c) {
                    return c < 128 && !(c >= 'a' && c <= 'z') && !(c >= 'A' && c <= 'Z');
                })) push(i);
        }
        for (int id : src) push(id);
    } else if (mode == "spacing") {
        for (int id : src) {
            push(id);
            const string &s = tok.piece[id];
            if (s.empty()) continue;
            auto it = tok.vocab.find(s.front() == ' ' ? s.substr(1) : " " + s);
            if (it != tok.vocab.end()) push(it->second);
        }
    } else throw std::invalid_argument("unknown ordering");
    for (int id : ids) std::cout << id << '\n';
    std::cerr << mode << " " << ids.size() << '\n';
} catch (std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
