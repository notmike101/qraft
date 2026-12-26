#pragma once
#include <array>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <cmath>

namespace audit {
constexpr int vocab = 248320;
inline void check(bool ok, const char *msg) {
    if (!ok)
        throw std::runtime_error(msg);
}

struct Pick {
    float value;
    int id;
};
struct Frame {
    int turn, pos, anchor, rank;
    Pick top[7][16];
    float hidden[7][256];
    uint16_t activation[7][2048];
};
static_assert(sizeof(Frame) == 36752);

struct Recording {
    std::vector<int> table;
    std::vector<Frame> frames;
    int runs, reserve;

    explicit Recording(const std::string &file) {
        std::ifstream data(file, std::ios::binary);
        int header[5];
        data.read(reinterpret_cast<char *>(header),sizeof(header));
        check(data.good() && header[0]==0x51434831 && header[1]==1,"bad audit header");
        runs = header[2];
        reserve = header[3];
        check(runs>=1 && runs<=6 && reserve>=8 && reserve<=2048 && header[4]>0 && header[4]<=vocab,"audit shape");
        table.resize(header[4]);
        data.read(reinterpret_cast<char *>(table.data()),table.size()*sizeof(int));
        check(data.good() && std::is_sorted(table.begin(),table.end()) && table.front()>=0 &&
              table.back()<vocab && std::adjacent_find(table.begin(),table.end())==table.end(),"draft IDs");
        frames.reserve(runs*reserve);
        int turn=-1, pos=0;
        while (data.peek()!=EOF) {
            Frame f;
            data.read(reinterpret_cast<char *>(&f),sizeof(f));
            check(data.good(),"incomplete frame");
            if (turn!=f.turn) {
                check(f.turn==turn+1 && f.turn<runs,"turn out of sequence");
                turn = f.turn;
                pos = 0;
            }
            check(f.pos==pos++ && f.pos<reserve && f.anchor>=0 && f.anchor<vocab &&
                  f.rank>=-1 && f.rank<20, "anchor metadata");
            for (auto &row : f.top)
                for (auto &p : row)
                    check(std::isfinite(p.value) && std::binary_search(table.begin(),table.end(),p.id),
                          "invalid candidate");
            frames.push_back(f);
        }
        check(data.eof() && turn+1==runs,"missing audit data");
    }
};
} // namespace audit
