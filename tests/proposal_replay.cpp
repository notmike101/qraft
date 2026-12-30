// Offline analysis only. Each decision uses one current anchor, the
// seven masked draft rows and a private copy of the host RNG state.
// Scoring against the realized target tokens happens later in Python.
#include "proposal_file.h"
#include "../src/selector.h"
#include "../src/verify_policy.h"
#include <cstdio>
#include <numeric>
#include <iostream>

using namespace audit;
using std::vector;

struct Codes {
    vector<uint16_t> pred, succ;
    Codes() {
        std::ifstream map("results/v2-taps/manifest.txt");
        std::ifstream data("C:/models/Qwen4-35B-A3B/DFlash2/model.safetensors", std::ios::binary);
        size_t off, size;
        std::string name;
        while (map >> name >> off >> size) {
            if (name != "candidate_selector.predecessor_codebook" && name != "candidate_selector.successor_codebook")
                continue;
            auto &dst = name == "candidate_selector.predecessor_codebook" ? pred : succ;
            check(dst.empty() && size == vocab*256, "codebook shape");
            dst.resize(size);
            data.seekg(off);
            data.read(reinterpret_cast<char *>(dst.data()), 2*size);
            check(data.good(), "codebook read");
        }
        check(!pred.empty() && !succ.empty(), "missing codebooks");
    }
};

struct Ranking {
    Pick sorted[16];
    double lead;
    int greedy;
    Ranking(const Codes &codes, const Frame &f, int t, int prev, double scale) {
        float scores[16];
        selector::scores(codes.pred.data()+prev*256, codes.succ.data(), f.hidden[t], f.top[t], scores);
        float best = -INFINITY;
        greedy = -1;
        for (int j=0; j<16; ++j) {
            auto p = f.top[t][j];
            float s = scale==1. ? scores[j] : float(p.value + scale*(scores[j]-p.value));
            check(std::isfinite(s), "invalid score");
            sorted[j] = {s,p.id};
            if (s>best) {
                best = s;
                greedy = p.id;
            }
        }
        double mass = 0;
        for (auto p : sorted)
            mass += std::exp(double(p.value-best));
        lead = 1./mass;
        std::stable_sort(sorted,sorted+16,[](Pick a,Pick b){ return a.value>b.value; });
        check(sorted[0].id==greedy,"sort mismatch");
    }

    int draw(double u, double temperature) const {
        if (temperature==0.)
            return greedy;
        double weights[16];
        for (int j=0; j<16; ++j)
            weights[j] = std::exp(double(sorted[j].value-sorted[0].value)/temperature);
        double threshold = .95*std::accumulate(weights,weights+16,0.), total = 0;
        int k=0;
        while (k<16 && total<threshold)
            total += weights[k++];
        double sample = u*total;
        for (int j=0; j<k-1; ++j)
            if ((sample -= weights[j])<=0)
                return sorted[j].id;
        return sorted[k-1].id;
    }
};

static void emit(const Codes &codes, const Frame &f, const double (&u)[7], int mode) {
    const double temperatures[] = {0,.5,.75,1,1.25};
    double scale = mode<5 ? 1. : (mode-5)*.5;
    double temperature = mode<5 ? temperatures[mode] : 0.;
    int prev = f.anchor;
    std::printf("%d,%d,%d",f.turn,f.pos,mode);
    for (int i=0; i<7; ++i) {
        Ranking r(codes,f,i,prev,scale);
        prev = r.draw(u[i],temperature);
        std::printf(",%d,%.17g",prev,r.lead);
    }
    std::printf("\n");
}

// The only newer input is the current, already committed anchor. Later
// masked positions are conditioned on our own choices for their predecessor.
static void reuse(const Codes &codes,const Frame &f,int start,int anchor) {
    std::printf("%d,%d,%d",f.turn,f.pos,start);
    int prev = anchor;
    for(int i=start; i<7; ++i) {
        Ranking r(codes,f,i,prev,1.);
        prev = r.greedy;
        std::printf(",%d,%.17g",prev,r.lead);
    }
    for(int i=0; i<start; ++i)
        std::printf(",-1,0");
    std::printf("\n");
}

// Offline only. Use a fixed antithetic sample of logit errors shared by
// every frame. It never reads target answers or consumes the sampler RNG.
struct Votes {
    static constexpr int trials = 32;
    double noise[trials][16];
    Votes() {
        std::mt19937 source(781);
        std::normal_distribution<double> normal;
        for (int s = 0; s < trials; s += 2)
            for (int i = 0; i < 16; ++i) {
                noise[s][i] = normal(source);
                noise[s + 1][i] = -noise[s][i];
            }
    }

    int predict(const Ranking &r, double u, double sigma) const {
        int votes[16] = {};
        for (const auto &sample : noise) {
            double weight[16];
            int order[16];
            double total = 0;
            for (int i = 0; i < 16; ++i) {
                weight[i] = std::exp(double(r.sorted[i].value - r.sorted[0].value) + sigma * sample[i]);
                total += weight[i];
                order[i] = i;
            }
            std::sort(order, order + 16, [&](int a, int b) {
                return weight[a] != weight[b] ? weight[a] > weight[b] : a < b;
            });
            double mass = 0;
            int end = 0;
            while (end < 16 && mass < .95 * total)
                mass += weight[order[end++]];
            int k = 0;
            double threshold = u * mass;
            while (k + 1 < end && (threshold -= weight[order[k]]) > 0)
                ++k;
            ++votes[order[k]];
        }
        return r.sorted[std::max_element(votes, votes + 16) - votes].id;
    }
};

static void voteReplay(const Codes &codes, const Recording &frames) {
    Votes votes;
    for (int mode = 0; mode <= 6; ++mode) {
        const double scale[] = {0., 0., .25, .5, 1., 1.5, 2.};
        std::mt19937 target;
        for (const auto &f : frames.frames) {
            if (!f.pos)
                target.seed(16 + f.turn);
            VerifyPolicy::quantile(target);
            auto shadow = target;
            int prev = f.anchor;
            std::printf("%d,%d,%d", f.turn, f.pos, mode);
            for (int t = 0; t < 7; ++t) {
                Ranking r(codes, f, t, prev, 1.);
                double u = VerifyPolicy::quantile(shadow);
                prev = mode == 0 ? r.greedy : mode == 1 ? r.draw(u, 1.) : votes.predict(r, u, scale[mode]);
                std::printf(",%d,%.17g", prev, r.lead);
            }
            std::printf("\n");
        }
    }
    check(!std::ferror(stdout), "vote output");
}

int main(int argc, char **argv) try {
    check(argc==3,"usage: proposal_replay proposals.bin first-ranks.csv|reuse|siblings|votes");
    Recording frames(argv[1]);
    Codes codes;
    if (std::string(argv[2])=="votes") {
        voteReplay(codes, frames);
        return 0;
    }
    if (std::string(argv[2])=="siblings") {
        // Each alternate is a leaf off the greedy path. Rank it against
        // the same predecessor, without consulting later target frames.
        for (const Frame &f : frames.frames) {
            std::printf("%d,%d",f.turn,f.pos);
            int prev = f.anchor;
            for (int t=0; t<7; ++t) {
                Ranking r(codes,f,t,prev,1.);
                auto second = r.sorted[1];
                double p = r.lead * std::exp(double(second.value-r.sorted[0].value));
                std::printf(",%d,%.17g,%d,%.17g",r.greedy,r.lead,second.id,p);
                prev = r.greedy;
            }
            std::printf("\n");
        }
        check(!std::ferror(stdout),"sibling output");
        return 0;
    }
    if (std::string(argv[2])=="reuse") {
        for (size_t i=0; i<frames.frames.size(); ++i)
            for (int k=1; k<7 && i+k<frames.frames.size(); ++k) {
                const auto &f = frames.frames[i];
                const auto &current = frames.frames[i+k];
                if (current.turn!=f.turn)
                    break;
                reuse(codes,f,k,current.anchor);
            }
        return 0;
    }
    std::ofstream ranks(argv[2]);
    ranks.precision(17);
    check(ranks.good(),"rank output");
    std::mt19937 target;
    for (const Frame &f : frames.frames) {
        if (!f.pos)
            target.seed(16+f.turn);
        VerifyPolicy::quantile(target);
        std::mt19937 shadow = target;
        double u[7];
        for (auto &v : u)
            v = VerifyPolicy::quantile(shadow);
        Ranking first(codes,f,0,f.anchor,1.);
        ranks << f.turn << ',' << f.pos;
        for (auto v : u)
            ranks << ',' << v;
        for (auto p : first.sorted)
            ranks << ',' << p.id << ',' << p.value;
        ranks << '\n';
        for (int mode : {0,1,2,3,4,5,6,8,9})
            emit(codes,f,u,mode);
    }
    ranks.flush();
    check(ranks.good(),"rank write");
    return 0;
} catch (const std::exception &err) {
    std::fprintf(stderr,"%s\n",err.what());
    return 1;
}
