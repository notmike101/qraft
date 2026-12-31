#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace qraft_generation {
struct Sampling {
    double temperature=1.0, topP=.95;
    int topK=20;
    double minP=0.0, presence=0.0, repetition=1.0;
};
inline bool validEffort(const std::string &s) {
    return s=="xhigh" || s=="high" || s=="low" || s=="off";
}
inline Sampling preset(const std::string &effort) {
    if (!validEffort(effort)) throw std::runtime_error("invalid reasoning effort");
    if (effort=="off") return {.7,.8,20,0.0,1.5,1.0};
    return {};
}
inline bool validSampling(const Sampling &s) {
    auto between=[](double n,double lo,double hi){return std::isfinite(n) && n>=lo && n<=hi;};
    return between(s.temperature,0,2) && between(s.topP,0,1) && s.topP>0 &&
           s.topK>=0 && s.topK<=248320 && between(s.minP,0,1) && between(s.presence,-2,2) &&
           between(s.repetition,0,10) && s.repetition>0;
}
inline void report(const std::string &effort,const Sampling &s) {
    std::fprintf(stderr,"reasoning_effort=%s temperature=%.8g top_p=%.8g top_k=%d min_p=%.8g presence_penalty=%.8g repetition_penalty=%.8g\n",
                 effort.c_str(),s.temperature,s.topP,s.topK,s.minP,s.presence,s.repetition);
}
inline double parseDouble(const std::string &value) {
    size_t end=0;
    double x=std::stod(value,&end);
    if (end!=value.size() || !std::isfinite(x)) throw std::runtime_error("invalid sampling number");
    return x;
}
inline int parseTopK(const std::string &value) {
    size_t end=0;
    int k=std::stoi(value,&end);
    if (end!=value.size() || k < -1 || k > 248320) throw std::runtime_error("invalid top-k");
    return std::max(0,k);
}
struct TokenHistory {
    explicit TokenHistory(size_t n) : flags(n,0) {}
    void addPrompt(int token) { flags.at(token)|=1; }
    void addGenerated(int token) { flags.at(token)|=2; }
    unsigned operator[](size_t token) const { return flags.at(token); }
    size_t size() const { return flags.size(); }
private:
    std::vector<unsigned char> flags;
};
// Presence applies to the generated completion; repetition also sees the input.
// Top-k, min-p relative to the maximum, and nucleus filtering operate on the
// adjusted, temperature-scaled distribution. Zero temperature is greedy.
inline int draw(const std::vector<float> &logits,const Sampling &s,const TokenHistory &history,std::mt19937 &rng) {
    if (!validSampling(s) || logits.empty() || history.size()!=logits.size())
        throw std::runtime_error("invalid sampler settings");
    std::vector<double> scores(logits.size());
    std::vector<int> order;
    order.reserve(logits.size());
    for (size_t i=0;i<logits.size();++i) {
        if (!std::isfinite(logits[i])) continue;
        double x=logits[i];
        if (s.repetition!=1.0 && history[i]) x=x<0 ? x*s.repetition : x/s.repetition;
        if (s.presence!=0.0 && (history[i]&2)) x-=s.presence;
        scores[i]=x;
        order.push_back(int(i));
    }
    if (order.empty()) throw std::runtime_error("no finite logit");
    auto better=[&](int a,int b){return scores[a]==scores[b] ? a<b : scores[a]>scores[b];};
    if (s.temperature==0) return *std::min_element(order.begin(),order.end(),better);
    size_t k=s.topK ? std::min<size_t>(s.topK,order.size()) : order.size();
    std::partial_sort(order.begin(),order.begin()+k,order.end(),better);
    order.resize(k);
    double maximum=scores[order[0]];
    std::vector<double> weights;
    weights.reserve(k);
    for (int id:order) {
        double weight=std::exp((scores[id]-maximum)/s.temperature);
        if (weight<s.minP) break;
        weights.push_back(weight);
    }
    double remaining=s.topP*std::accumulate(weights.begin(),weights.end(),0.0);
    size_t count=0;
    do { remaining-=weights[count++]; } while (remaining>0 && count<weights.size());
    return order[std::discrete_distribution<size_t>(weights.begin(),weights.begin()+count)(rng)];
}
struct Message {
    std::string role,content,reasoning;
};
// Mirror the official text-only Qwen4 chat template. Control markers are
// delivered through a separate callback, never through ordinary message BPE.
template<class Text,class Special> void renderChat(const std::vector<Message> &messages,const std::string &effort,
                                                  bool preserve,Text text,Special special) {
    if (!validEffort(effort)) throw std::runtime_error("invalid reasoning effort");
    auto start=[&](const std::string &role){special("<|im_start|>");text(role+"\n");};
    auto end=[&](){special("<|im_end|>");text("\n");};
    start("system");text("Reasoning effort is set to "+effort+".");end();
    size_t lastUser=0;
    for (size_t i=0;i<messages.size();++i) if (messages[i].role=="user") lastUser=i;
    for (size_t i=0;i<messages.size();++i) {
        const auto &m=messages[i];
        // Only the validated adapter can request the tool control tokens.
        if (m.role=="assistant_call") {
            start("assistant");
            special("<think>");
            special("</think>");
            special("<tool_call>");
            text(m.content);
            special("</tool_call>");
            end();
            continue;
        }
        start(m.role=="developer" ? "system" : m.role);
        if (m.role=="assistant") {
            special("<think>");
            if (preserve || i>=lastUser) text(m.reasoning);
            special("</think>");
        }
        text(m.role=="tool" ? m.content+"\n" : m.content);end();
    }
    start("assistant");special("<think>");
    if (effort=="off") special("</think>");
}
}
