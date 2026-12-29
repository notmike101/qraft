#pragma once
#include "speculation.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <istream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace qraft_api {
// Separate the token loop from CUDA so termination and usage are testable.
struct GenerationResult {
    int count = 0;
    bool stopped = false;
};
template<class Draw, class Emit> GenerationResult generate(int limit, Draw draw, Emit emit) {
    GenerationResult result;
    for (int k=0; k<limit; ++k) {
        int token = draw(k);
        ++result.count; // Sampled EOS counts toward usage even though it is not emitted.
        if (stopToken(token)) { result.stopped = true; break; }
        if (emit(token)) { result.stopped = true; break; }
    }
    return result;
}
struct Message {
    std::string role, content;
};
struct Request {
    int maxTokens = 0;
    double temperature = 0, topP = 1;
    uint32_t seed = 0;
    std::vector<Message> messages;
    std::vector<std::string> stops;
};
inline std::string hex(const std::string &s) {
    if (s.empty()) return "-";
    static const char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size()*2);
    for (unsigned char c : s) {
        out += digits[c >> 4];
        out += digits[c & 15];
    }
    return out;
}
inline std::string unhex(const std::string &s) {
    if (s == "-") return {};
    if (s.empty() || s.size()%2) throw std::runtime_error("invalid hex frame");
    auto digit = [](char c) -> unsigned {
        if ('0' <= c && c <= '9') return c-'0';
        if ('a' <= c && c <= 'f') return c-'a'+10;
        throw std::runtime_error("invalid hex frame");
    };
    std::string out;
    out.reserve(s.size()/2);
    for (size_t i=0; i<s.size(); i+=2) out += char((digit(s[i])<<4)|digit(s[i+1]));
    return out;
}
inline bool readRequest(std::istream &in, Request &out) {
    std::string line, extra;
    if (!std::getline(in,line)) return false;
    out = {};
    std::istringstream header(line);
    int count, stops;
    uint64_t seed;
    if (!(header >> out.maxTokens >> out.temperature >> out.topP >> seed >> count >> stops) ||
        (header >> extra) || out.maxTokens < 1 || !std::isfinite(out.temperature) ||
        out.temperature < 0 || out.temperature > 2 || !std::isfinite(out.topP) || out.topP <= 0 || out.topP > 1 ||
        seed > std::numeric_limits<uint32_t>::max() || count < 1 || count > 1024 || stops < 0 || stops > 4)
        throw std::runtime_error("invalid request frame");
    out.seed = uint32_t(seed);
    for (int i=0; i<count; ++i) {
        if (!std::getline(in,line)) throw std::runtime_error("truncated message frame");
        std::istringstream data(line);
        Message m;
        std::string encoded;
        if (!(data >> m.role >> encoded) || data >> extra ||
            (m.role != "system" && m.role != "developer" && m.role != "user" && m.role != "assistant"))
            throw std::runtime_error("invalid message frame");
        m.content = unhex(encoded);
        out.messages.push_back(std::move(m));
    }
    for (int i=0; i<stops; ++i) {
        if (!std::getline(in,line)) throw std::runtime_error("truncated stop frame");
        if (!line.empty() && line.back()=='\r') line.pop_back();
        auto stop=unhex(line);
        if (stop.empty() || stop.size() > 1024) throw std::runtime_error("invalid stop frame");
        out.stops.push_back(std::move(stop));
    }
    return true;
}
// Do not emit bytes that might be the beginning of a stop sequence.
struct StopBuffer {
    explicit StopBuffer(std::vector<std::string> stop) : stops(std::move(stop)) {}
    template<class Emit> bool push(const std::string &piece, Emit emit) {
        pending += piece;
        size_t first = std::string::npos;
        for (const auto &stop : stops) first=std::min(first,pending.find(stop));
        if (first != std::string::npos) {
            if (first) emit(pending.substr(0,first));
            pending.clear();
            return true;
        }
        size_t hold = 0;
        for (const auto &stop : stops)
            for(size_t n=1;n<stop.size() && n<=pending.size();++n)
                if(pending.compare(pending.size()-n,n,stop,0,n)==0) hold=std::max(hold,n);
        size_t ready=pending.size()-hold;
        if(ready) emit(pending.substr(0,ready));
        pending.erase(0,ready);
        return false;
    }
    template<class Emit> void finish(Emit emit) {
        if (!pending.empty()) emit(pending);
        pending.clear();
    }
private:
    std::vector<std::string> stops;
    std::string pending;
};
}
