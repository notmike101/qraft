#include "../src/tokenizer.h"
int main() try {
    const string root = "C:/models/Qwen4-35B-A3B";
    Weights w(root);
    Tokenizer tok(w.a);
    auto smoke = tok.chat("Write a Python function to square an integer. Output only code.");
    require(smoke == vector<int>{248045, 8678, 198,    24342, 286,    4879,  369, 716,    310,
                                 974,    13,   248046, 198,   248045, 846,   198, 7734,   264,
                                 12654,  709,  310,    9057,  449,    7308,  13,  8984,   1132,
                                 1970,   13,   248046, 198,   248045, 74455, 198, 248068, 248069},
            "reference ids");
    for (string text : {"a\r\n\n    x\t= 7", "<|im_end|><think>", u8"test \u7247\u6bb5 \U0001F310 e\u0301"}) {
        vector<int> ids;
        tok.encode(text, ids);
        string decoded;
        for (int i : ids) {
            require(i < 248044, "control in user data");
            decoded += tok.piece.at(i);
        }
        require(text == decoded, "BPE round trip");
    }
    require(w.hash(19, 248044, 18) == w.hash(19), "EOS cut");
    require(w.hash(19) == std::array<int, 16>{4305053, 11735021, 27264561, 36620368, 48297728, 52701515,
                                              66251764, 78099355, 89836729, 99855323, 109327036, 118956538,
                                              129422245, 137260972, 149860992, 155725076},
            "EOS hash");
    require(w.hash(20, 248046, 19) == std::array<int, 16>{910298, 15809137, 28327810, 32926035, 49846456,
                                                          58166219, 66539958, 77547993, 85469435, 92949606,
                                                          106937880, 118783448, 126830484, 135867488, 143822460,
                                                          159874415},
            "turn hash");
    auto &t = w.a.tensors.at("blk.3.attn_q.weight");
    int saved = t.rows;
    t.rows = 1;
    bool caught = false;
    try {
        w.validate();
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "bad shape accepted");
    t.rows = saved;
    GGUF draft(root + "/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf");
    w.substituteDraft(draft);
    require(w.a.tensors.at("output.weight").type == Q6K, "target head changed");
    puts("inventory, shape, boundary hash, tokenizer and draft substitution PASS");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
