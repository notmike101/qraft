// Build private lookup inputs using the same tokenizer and chat boundaries
// as spec150. Only the offline cost study reads the resulting token lists.
#include "../src/tokenizer.h"

int main(int argc, char **argv) try {
    require(argc == 2, "pass an existing agent input directory");
    Weights w("C:/models/Qwen4-35B-A3B");
    Tokenizer tok(w.a);
    auto message = [&](string name, int i) {
        std::ifstream in(string(argv[1]) + "/" + name + "-" + std::to_string(i) + ".txt", std::ios::binary);
        require(in.good(), "missing input");
        return string(std::istreambuf_iterator<char>(in), {});
    };
    for (int turn = 0; turn < 4; ++turn) {
        auto tokens = tok.chat(message("turn",turn), turn != 0);
        if (!turn) {
            for (int group = 0; group < 7; ++group) {
                tok.encode(message("action",group),tokens);
                auto response = tok.chat(message("result",group),true);
                tokens.insert(tokens.end(),response.begin(),response.end());
            }
        }
        for (int id : tokens)
            std::cout << id << ' ';
        std::cout << '\n';
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
