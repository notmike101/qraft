// Single-user speculative integration. --fresh computes all prompt features.
// A saved prefix hit is diagnostic only. Neither path reads a continuation.
#include "../src/fixture.h"
#include "../src/dflash.cuh"
#include "../src/verify_policy.h"
#include "../src/sampling.h"
#include "../src/benchmark_prompt.h"
#include <iomanip>
#include "host_stage.h"
#include "../src/prefill_chunks.h"

constexpr int Vocab = 248320, Part = 485 * 4;
#ifdef QRAFT_REFERENCE_AUDIT
#include "full_draw_audit.h"
#endif
#ifdef QRAFT_TOOL_PROBE
#include "../src/tool_grammar.h"
#include <optional>
#endif
struct TargetSampler {
    Engine &e;
    std::mt19937 rng;
    vector<float> logits = vector<float>(Vocab);
    vector<MaxPair> shortList = vector<MaxPair>(Part * 8);
    MaxPair *current = nullptr;
    bool compareList = false;
    size_t checked = 0;
    F rows = nullptr;
    int fallbacks = 0;
    bool greedy = false;
    bool measureDraws = false;
    vector<double> drawMass;
    vector<int> drawRank;
#ifdef QRAFT_REFERENCE_AUDIT
    FullDrawAudit audit;
    TargetSampler(Engine &engine, int seed) : e(engine), rng(seed), audit(seed) {}
#else
    TargetSampler(Engine &engine, int seed) : e(engine), rng(seed) {}
#endif
    void prepare(F input, int b) {
        rows = input;
        if (greedy)
            return;
        bool captured = e.verifyList && input == e.verifyOutput;
        current = captured ? e.verifyList : shortList.data();
        if (captured && !compareList)
            return;
        static_assert(sizeof(Groups) >= 8 * Part * sizeof(MaxPair));
        auto dst = reinterpret_cast<MaxPair *>(e.groups);
        for (int i = 0; i < b; ++i)
            candidates<512><<<485, 512, 0, e.s>>>(input + i * Vocab, dst + i * Part);
        CHECK(cudaMemcpyAsync(shortList.data(), dst, b * Part * sizeof(MaxPair), cudaMemcpyDeviceToHost, e.s));
        e.sync();
        if (captured) {
            require(!memcmp(shortList.data(), current, b * Part * sizeof(MaxPair)),
                    "batched candidate mismatch");
            checked += b * Part;
        }
    }
#ifdef QRAFT_TOOL_PROBE
    std::optional<qraft_tool::Grammar> grammar;
    const vector<string> *pieces = nullptr;
    double maskMs = 0;
    std::optional<qraft_tool::Grammar::Index> index;
    bool indexed = false, compareMask = false;
    int constrainedDraw(int i) {
        CHECK(cudaMemcpy(logits.data(), rows + i * Vocab, Vocab * sizeof(float), cudaMemcpyDeviceToHost));
        auto begin = now();
        if (indexed && !index)
            index.emplace(*pieces);
        vector<float> reference;
        if (compareMask)
            reference = logits;
        size_t valid = indexed ? index->mask(*grammar, logits) : grammar->mask(logits, *pieces);
        require(valid > 0, "invalid_tool_call");
        if (compareMask)
            require(valid == grammar->mask(reference, *pieces) &&
                        !memcmp(reference.data(), logits.data(), Vocab * sizeof(float)),
                    "tool mask mismatch");
        maskMs += 1000 * (now() - begin);
        int t = choose(logits, true, rng);
        require(std::isfinite(logits[t]) && grammar->push(pieces->at(t)), "invalid_tool_call");
        if (measureDraws)
            drawMass.push_back(-1); // No unmasked mass estimate for a constrained token.
        return t;
    }
#endif
    int sample(int i) {
#ifdef QRAFT_TOOL_PROBE
        if (grammar)
            return constrainedDraw(i);
#endif
        if (greedy)
            return e.greedy(rows + i * Vocab);
        auto start = current + i * Part;
        float bound = -INFINITY;
        for (int k = 3; k < Part; k += 4)
            bound = std::max(bound, start[k].value);
        std::partial_sort(start, start + 21, start + Part,
                          [](MaxPair a, MaxPair b) { return a.value > b.value; });
        bool valid = start[19].value > bound;
        for (int k = 0; k < 20; k++)
            valid = valid && std::isfinite(start[k].value) && start[k].value > start[k + 1].value;
        vector<int> top;
        if (valid) {
            for (int k = 0; k < 20; k++) {
                auto p = start[k];
                top.push_back(p.id);
                logits[p.id] = p.value;
            }
        } else {
            ++fallbacks;
            CHECK(cudaMemcpy(logits.data(), rows + i * Vocab, Vocab * sizeof(float), cudaMemcpyDeviceToHost));
        }
#ifdef QRAFT_REFERENCE_AUDIT
        auto preview = rng;
#endif
        int token = choose(logits, true, rng, std::move(top));
#ifdef QRAFT_REFERENCE_AUDIT
        audit.check(e,rows+i*Vocab,preview,token);
#endif
        require(std::isfinite(logits[token]), "nonfinite target");
        if (measureDraws && !stopToken(token)) {
            // The top-20 relative mass excludes the top-p truncation.
            double mass=0;
            if (valid)
                for (int j=0;j<20;++j)
                    mass+=std::exp(double(start[j].value-start[0].value));
            int rank = -1;
            for (int j = 0; valid && j < 20; ++j)
                if (start[j].id == token)
                    rank = j;
            drawRank.push_back(rank);
            drawMass.push_back(valid ? std::exp(double(logits[token]-start[0].value))/mass : -1.);
        }
        return token;
    }
};
// Estimate whether the unused part of an earlier draft would justify even
// one extra target row. The selector sees just the current anchor, followed
// by its own guesses. No stale token can enter the verification batch.
static bool skipFromTail(const proposal::Probe &draft, const proposal::Result &earlier,
                         int offset, int anchor, double mass, const VerifyPolicy &policy,
                         bool calibrated, const std::mt19937 &rng, int rounds, int committed) {
    if (offset < 1 || offset >= 7 || !VerifyPolicy::lowYield(rounds, committed) ||
        !(mass >= 0 && mass < .75))
        return false;
    auto preview = rng;
    if (VerifyPolicy::quantile(preview) <= .5)
        return false;
#if defined(__SSE2__) || defined(_M_X64)
    double confidence[7] = {};
    for (int t = offset; t < 7; ++t) {
        const auto *p = earlier.top + 16 * t;
        float scores[16];
        selector::scores(draft.pred.data() + anchor * 256, draft.succ.data(),
                         earlier.hidden + t * 256, p, scores);
        int best = int(std::max_element(scores, scores + 16) - scores);
        anchor = p[best].id;
        require(anchor >= 0 && anchor < Vocab && std::isfinite(scores[best]), "draft tail");
        double sum = 0;
        for (float score : scores)
            sum += std::exp(double(score - scores[best]));
        confidence[t - offset] = 1. / sum;
    }
    return policy.plan(confidence, calibrated, rng) == 1;
#else
    return false;
#endif
}

#ifdef QRAFT_DYNAMIC5M
// Only eviction scores change. Retain the mapped slots and all active experts.
__global__ void ageExpertHistory(Directory *directory) {
    directory[blockIdx.x].heat[threadIdx.x] *= .125f;
}

// Only enter after the prior turn has finished. The snapshot covers the
// previous appended input, before its scores were aged for generation.
__global__ void recallInputHeat(Directory *directory, float *saved, bool entering) {
    auto &heat = directory[blockIdx.x].heat[threadIdx.x];
    auto &previous = saved[blockIdx.x * 256 + threadIdx.x];
    if (entering) {
        heat = heat * .0625f + previous * .25f;
    } else {
        previous = heat;
        heat *= .125f;
    }
}
#endif

int main(int argc, char **argv) try {
    VerifyPolicy policy;
    int vocab = 65536;
    bool launchClock = false, tileNorm = false, groupThree = false, shiftGate = false;
    bool profile = false, adaptive = false, split = false, vectorHead = false, phase = false, rank = false;
    string promptText, promptTrace, auditPath, drawPath, choicePath, pagePath, session;
    int Prefix = 150000, Reserve = 512, suffix = 512;
    bool leanReserve = false, q6Blocks = false, packNorm = false, quadIndex = false, prefillSelect = false;
#ifdef QRAFT_PAIRED_EXPERTS
    auto pairedExperts = Engine::PairedExperts::off;
#endif
    bool eightChunks = false, tenChunks = false, streamNarrow = false;
    bool retirePrefill = false, sixChunks = false, drainSweep = false, compactDown = false, quadGate = false;
    bool tripleGate = false;
    bool promptTaps = false, laneDelta = false, laneDelta64 = false, foldQ6 = false, foldMixer = false, injectMixer = false;
    bool pairRoutes = false, routeWindow = false, fourChunks = false, groupDelta = false, eightHeads = false;
    bool reusePrefill = false;
    bool signedPrompt = false, parityPrompt = false;
    bool promptFilter = false, boundedValues = false;
    bool pairValues = false, quadValues = false;
    bool residualQ8 = false, narrowQ8 = false, foldQ8 = false;
    bool tailSkip = false, wideQ4 = false, zipQ8 = false, zipDown = false, q8Pairs = false, fusedPanel = false;
    bool shapeQ8 = false, packMix = false, packOutput = false, warpCombine = false;
    bool windowKV = false, splitPages = false, skipUncertain = false;
    bool six = false, splitFill = false, workLoan = false, byteGate = false, joint = false;
    bool signedDown = false, signedHeadFlag = false, tileOutput = false, rowQ8 = false, scorePanel = false;
    bool routePanels = false, downPanels = false;
    bool rotateState = false, futureKV = false, pleBatch = false, mixBatch = false;
    bool codeVocab = false;
    bool primeGraphs = false, lateWarmup = false, shortGate = false, vectorGate = false;
    bool directJournal = false, laneSelector = false, checkSelector = false, queueReplay = false;
    string rankPath;
    int coldGates = 0;
    bool finishDown = false, tensorWindow = false;
    bool phaseAging = false;
    bool finishGate = false, finishPanel = false, rowAging = false;
    bool sweepTail = false, joinDraft = false;
    bool stageDraft = false, draftTiles = false, multiRow = false, shareHead = false, laneMixer = false, biasGate = false;
    bool promptExperts = false, interleave = false, single = false, singleOverlap = false, pageFilter = false;
    bool laneUp = false, laneDown = false;
    bool countOnly = false, groupDraft = false, knownInput = false, warpScales = false;
    int keep = 0, defer = 0;
    bool masks = false, sharedGroup = false, dual = false;
    bool graphList = false, compareList = false, queueCommit = false, batchQ8 = false, staticQ8 = false;
    double prefixWeight = 0;
    bool greedy = false;
    bool graphCommit = false, remap = false, quad = false, calibrated = false;
    bool fuseHc = false, overlapQsa = false, overlapReplay = false;
    bool vectorExperts = false, padBanks = false;
    int runs = 6, workers = 0, profileReply = -1;
    HostBudget budget;
    bool panels = false, fastAttention = false, hostPack = false, hcVec = false, floatMatrices = false;
    bool router = false, routeCodes = false, scalarFast = false;
    bool hostLoad = false, hostCheck = false, wideSweep = false, loan = false;
    for (int i = 1; i < argc; i++) {
        string s = argv[i];
        // Keep the main option chain below MSVC's nested block limit.
        if (s == "--join-draft") {
            joinDraft = true;
            continue;
        }
        if (s == "--sweep-tail") {
            sweepTail = true;
            continue;
        }
        if (s == "--stage-draft") {
            stageDraft = true;
            continue;
        }
        if (s == "--profile-reply" && i + 1 < argc) {
            require(profileReply < 0, "duplicate profile reply");
            string index = argv[++i];
            require(index.size() == 1 && index[0] >= '0' && index[0] <= '5', "profile reply must be 0..5");
            profileReply = index[0] - '0';
            continue;
        }
        if (s == "--lane-selector" || s == "--check-selector") {
            laneSelector = true;
            checkSelector |= s == "--check-selector";
            continue;
        }
        if (s == "--host-overlap") {
            budget.overlap = true;
            continue;
        }
        if (s == "--host-workers" && i + 1 < argc) {
            workers = HostBudget::number(argv[++i], 0, 20, "host-workers must be 0 to 20");
            continue;
        }
        if (s == "--min-free-vram-mib" && i + 1 < argc) {
            budget.deviceFloor(argv[++i]);
            continue;
        }
        if (s == "--min-free-ram-mib" && i + 1 < argc) {
            budget.hostFloor(argv[++i]);
            continue;
        }
        if (s == "--reuse-prefill") {
            reusePrefill = true;
            continue;
        }
        if (s == "--parity-prompt") {
            parityPrompt = true;
            continue;
        }
        if (s == "--signed-prompt") {
            signedPrompt = true;
            continue;
        }
        if (s == "--bounded-values") {
            boundedValues = true;
            continue;
        }
        if (s == "--prompt-filter") {
            promptFilter = true;
            continue;
        }
        if (s == "--quad-values") {
            quadValues = true;
            continue;
        }
        if (s == "--pair-values") {
            pairValues = true;
            continue;
        }
        if (s == "--eight-heads") {
            eightHeads = true;
            continue;
        }
        if (s == "--group-delta") {
            groupDelta = true;
            continue;
        }
        if (s == "--q8-pairs") {
            q8Pairs = true;
            continue;
        }
        if (s == "--pack-norm") {
            packNorm = true;
            continue;
        }
        if (s == "--triple-gate") {
            tripleGate = true;
            continue;
        }
        if (s == "--inject-mixer") {
            injectMixer = true;
            continue;
        }
        if (s == "--fold-mixer") {
            foldMixer = true;
            continue;
        }
        if (s == "--fold-q6") {
            foldQ6 = true;
            continue;
        }
        if (s == "--q6-blocks") {
            q6Blocks = true;
            continue;
        }
        if (s == "--lean-reserve") {
            leanReserve = true;
            continue;
        }
        if (s == "--quad-gate") {
            quadGate = true;
            continue;
        }
        if (s == "--compact-down") {
            compactDown = true;
            continue;
        }
        if (s == "--fold-q8") {
            foldQ8 = true;
            continue;
        }
        if (s == "--drain-sweep") {
            drainSweep = true;
            continue;
        }
        if (s == "--stream-narrow") {
            streamNarrow = true;
            continue;
        }
        if (s == "--ten-chunks") {
            tenChunks = true;
            continue;
        }
#ifdef QRAFT_PAIRED_EXPERTS
        if (s == "--paired-experts") {
            require(pairedExperts==Engine::PairedExperts::off && i+1<argc, "expected --paired-experts down|both once");
            string mode = argv[++i];
            require(mode=="down" || mode=="both", "expected --paired-experts down|both");
            pairedExperts = mode=="down" ? Engine::PairedExperts::down : Engine::PairedExperts::both;
            continue;
        }
#endif
        if (s == "--eight-chunks") {
            eightChunks = true;
            continue;
        }
        if (s == "--six-chunks") {
            sixChunks = true;
            continue;
        }
        if (s == "--retire-prefill") {
            retirePrefill = true;
            continue;
        }
        if (s == "--fused-panel") {
            fusedPanel = true;
            continue;
        }
        if (s == "--four-chunks") {
            fourChunks = true;
            continue;
        }
        if (s == "--route-window") {
            routeWindow = true;
            continue;
        }
        if (s == "--pair-routes") {
            pairRoutes = true;
            continue;
        }
        if (s == "--residual-q8" || s == "--narrow-q8") {
            residualQ8 |= s == "--residual-q8";
            narrowQ8 |= s == "--narrow-q8";
            continue;
        }
        if (s == "--tail-skip") {
            tailSkip = true;
            continue;
        }
        if (s == "--audit-prefill" && i + 1 < argc) {
            promptTrace = argv[++i];
            continue;
        }
        if (s == "--audit-choices" && i + 1 < argc) {
            choicePath = argv[++i];
            continue;
        }
        if (s == "--queue-replay") {
            queueReplay = true;
            continue;
        }
        if (s == "--late-warmup") {
            lateWarmup = true;
            continue;
        }
        if (s == "--prime-graphs") {
            primeGraphs = true;
            continue;
        }
        if (s == "--direct-journal") {
            directJournal = true;
            continue;
        }
        if (s == "--mix-rows") {
            mixBatch = true;
            continue;
        }
        if (s == "--ple-rows") {
            pleBatch = true;
            continue;
        }
        if (s == "--draw-weight" && i + 1 < argc) {
            policy.drawWeight = std::stod(argv[++i]);
            require(policy.drawWeight > 0 && policy.drawWeight <= 1, "draw weight must be in (0,1]");
            continue;
        }
        if (s == "--wide-q4") {
            wideQ4 = true;
            continue;
        }
        if (s == "--zip-down") {
            zipDown = true;
            continue;
        }
        if (s == "--zip-q8") {
            zipQ8 = true;
            continue;
        }
        if (s == "--shape-q8") {
            shapeQ8 = true;
            continue;
        }
        if (s == "--pack-mix") {
            packMix = true;
            continue;
        }
        if (s == "--pack-output") {
            packOutput = true;
            continue;
        }
        if (s == "--warp-combine") {
            warpCombine = true;
            continue;
        }
        if (s == "--split-pages") {
            splitPages = true;
            continue;
        }
        if (s == "--future-kv") {
            futureKV = true;
            continue;
        }
        if (s == "--rotate-state") {
            rotateState = true;
            continue;
        }
        if (s == "--source-ranks") {
            require(rankPath.empty() && i + 1 < argc && *argv[i + 1], "expected one source rank file");
            rankPath = argv[++i];
            continue;
        }
        if (s == "--code-vocab") {
            codeVocab = true;
            continue;
        }
        if (s == "--cold-gate" || s == "--cold-separate") {
            require(!coldGates, "choose one cold gate mode");
            coldGates = s == "--cold-gate" ? 1 : 2;
            continue;
        }
        if (s == "--route-panel") {
            routePanels = true;
            continue;
        }
        if (s == "--panel-down") {
            downPanels = true;
            continue;
        }
        if (s == "--lane-delta-64") {
            laneDelta64 = true;
            continue;
        }
        if (s == "--lane-delta") {
            laneDelta = true;
            continue;
        }
        if (s == "--prompt-taps") {
            promptTaps = true;
            continue;
        }
        if (s == "--prefill-select") {
            prefillSelect = true;
            continue;
        }
        if (s == "--quad-index") {
            quadIndex = true;
            continue;
        }
        if (s == "--score-panel") {
            scorePanel = true;
            continue;
        }
        if (s == "--row-q8") {
            rowQ8 = true;
            continue;
        }
        if (s == "--tile-head") {
            tileOutput = true;
            continue;
        }
        if (s == "--vector-gate") {
            vectorGate = true;
            continue;
        }
        if (s == "--short-gate") {
            shortGate = true;
            continue;
        }
        if (s == "--shift-gate") {
            shiftGate = true;
            continue;
        }
        if (s == "--group-three") {
            groupThree = true;
            continue;
        }
        if (s == "--tile-norm") {
            tileNorm = true;
            continue;
        }
        if (s == "--vocab" && i + 1 < argc)
            vocab = std::stoi(argv[++i]);
        else if (s == "--width-ms" && i + 1 < argc)
            policy.costs(argv[++i]);
        else if (s == "--marginal-rate" && i + 1 < argc) {
            policy.marginal = std::stod(argv[++i]) / 1000.;
            require(std::isfinite(policy.marginal) && policy.marginal > 0., "invalid marginal rate");
        } else if (s == "--window-kv")
            windowKV = true;
        else if (s == "--agent-session" && i + 1 < argc)
            session = argv[++i];
        else if (s == "--max-new" && i + 1 < argc)
            Reserve = std::stoi(argv[++i]);
        else if (s == "--count-session")
            countOnly = true;
        else if (s == "--fresh" && i + 1 < argc)
            promptText = argv[++i];
        else if (s == "--host-six")
            six = true;
        else if (s == "--prompt-experts")
            promptExperts = true;
        else if (s == "--share-head")
            shareHead = true;
        else if (s == "--signed-down")
            signedDown = true;
        else if (s == "--finish-gate")
            finishGate = true;
        else if (s == "--phase-aging")
            phaseAging = true;
        else if (s == "--row-aging")
            rowAging = true;
        else if (s == "--finish-panel")
            finishPanel = true;
        else if (s == "--finish-down")
            finishDown = true;
        else if (s == "--tensor-window")
            tensorWindow = true;
        else if (s == "--signed-head")
            signedHeadFlag = true;
        else if (s == "--draft-tiles")
            draftTiles = true;
        else if (s == "--bias-gate")
            biasGate = true;
        else if (s == "--lane-mixer")
            laneMixer = true;
        else if (s == "--multi-row")
            multiRow = true;
        else if (s == "--interleave-gate")
            interleave = true;
        else if (s == "--page-filter")
            pageFilter = true;
        else if (s == "--single-gate")
            single = true;
        else if (s == "--single-overlap")
            singleOverlap = true;
        else if (s == "--joint-panels")
            joint = true;
        else if (s == "--byte-gate")
            byteGate = true;
        else if (s == "--draft-workspace")
            workLoan = true;
        else if (s == "--split-fill")
            splitFill = true;
        else if (s == "--lane-up")
            laneUp = true;
        else if (s == "--lane-down")
            laneDown = true;
        else if (s == "--warp-scales")
            warpScales = true;
        else if (s == "--group-draft")
            groupDraft = true;
        else if (s == "--known-input")
            knownInput = true;
        else if (s == "--graph-list")
            graphList = true;
        else if (s == "--check-list")
            compareList = graphList = true;
        else if (s == "--queue-commit")
            queueCommit = true;
        else if (s == "--dual-gate")
            dual = true;
        else if (s == "--mask-routes")
            masks = true;
        else if (s == "--shared-group")
            sharedGroup = true;
        else if (s == "--expert-keep" && i + 1 < argc)
            keep = std::stoi(argv[++i]);
        else if (s == "--expert-defer" && i + 1 < argc)
            defer = std::stoi(argv[++i]);
        else if (s == "--expert-prefix" && i + 1 < argc)
            prefixWeight = std::stod(argv[++i]);
        else if (s == "--skip-uncertain")
            skipUncertain = true;
        else if (s == "--audit-draws" && i + 1 < argc)
            drawPath = argv[++i];
        else if (s == "--audit-pages" && i + 1 < argc)
            pagePath = argv[++i];
        else if (s == "--audit-experts" && i + 1 < argc)
            auditPath = argv[++i];
        else if (s == "--static-q8")
            staticQ8 = true;
        else if (s == "--batch-q8")
            batchQ8 = true;
        else if (s == "--float-matrices")
            floatMatrices = true;
        else if (s == "--host-pack")
            hostPack = true;
        else if (s == "--hc-vec")
            hcVec = true;
        else if (s == "--loan")
            loan = true;
        else if (s == "--fast-attn")
            fastAttention = true;
        else if (s == "--panels")
            panels = true;
        else if (s == "--route-codes")
            routeCodes = true;
        else if (s == "--scalar-fast")
            scalarFast = true;
        else if (s == "--router")
            router = true;
        else if (s == "--quad")
            quad = true;
        else if (s == "--calibrated")
            calibrated = true;
        else if (s == "--prompt-vocab")
            remap = true;
        else if (s == "--graph-commit")
            graphCommit = true;
        else if (s == "--fuse-hc")
            fuseHc = true;
        else if (s == "--overlap-qsa")
            overlapQsa = true;
        else if (s == "--overlap-replay")
            overlapReplay = true;
        else if (s == "--pad-banks")
            padBanks = true;
        else if (s == "--vector-experts")
            vectorExperts = true;
        else if (s == "--phase")
            phase = true;
        else if (s == "--rank")
            rank = true;
        else if (s == "--vector-head")
            vectorHead = true;
        else if (s == "--greedy")
            greedy = true;
        else if (s == "--adaptive")
            adaptive = true;
        else if (s == "--split-attn")
            split = true;
        else if (s == "--launch-clock")
            launchClock = true;
        else if (s == "--profile")
            profile = true;
        else if (s == "--wide-sweep")
            wideSweep = true;
        else if (s == "--host-check")
            hostCheck = true;
        else if (s == "--host-load")
            hostLoad = true;
        else if (s == "--runs" && i + 1 < argc)
            runs = std::stoi(argv[++i]);
        else
            throw std::runtime_error("unknown integration option " + s);
    }
    require(runs >= 1 && runs <= 6, "runs");
    require(profileReply < 0 || (profile && profileReply < runs),
            "--profile-reply requires --profile and a reply within --runs");
    size_t free, total;
    CHECK(cudaMemGetInfo(&free, &total));
    require(free >= 22000 * MiB, "busy GPU");
    double start = now();
#ifdef QRAFT_DYNAMIC35
    const char *modelRoot = std::getenv("QRAFT_DYNAMIC35_ROOT");
    require(modelRoot && *modelRoot && !shareHead, "set QRAFT_DYNAMIC35_ROOT and use dedicated draft projection");
    fprintf(stderr, "dynamic35=1 embed_bytes=%d output_bytes=%d input_bytes=%zu\n", embedBytes, headBytes, sizeof(Input));
    Weights w(modelRoot);
#else
    Weights w("C:/models/Qwen4-35B-A3B");
#endif
    Tokenizer tok(w.a);
    double mapped = now();
    vector<proposal::bf> prefix;
    bool agent = !session.empty(), fresh = agent || !promptText.empty();
#ifdef QRAFT_DYNAMIC35
    require(fresh, "Dynamic 3.5 cannot use legacy v223 prefix features");
#endif
    require(agent || (!countOnly && Reserve == 512), "agent options require --agent-session");
    require(!(policy.custom || policy.marginal) || adaptive, "width policy requires adaptive drafting");
    require(!policy.intermediate() || (dual && router && quad && fuseHc && vectorHead &&
                                      !laneUp && !laneDown && !sharedGroup),
            "intermediate widths need the dual verifier and standard layouts");
    int cap = Prefix + Reserve;
    auto message = [&](string name) {
        std::ifstream file(session + "/" + name + ".txt", std::ios::binary);
        require(file.good(), "missing session input " + name);
        return string(std::istreambuf_iterator<char>(file), {});
    };
    int chunk = fresh ? 256 : 128;
    vector<int> prompt(Prefix);
    if (agent) {
        require(promptText.empty() && Reserve >= 8 && Reserve <= 2048, "agent settings");
        suffix = 8192;
        double tokenize = now();
        prompt = tok.chat(message("turn-0"));
        for (int k = 0;; k++) {
            string index = std::to_string(k);
            if (!std::filesystem::exists(session + "/action-" + index + ".txt"))
                break;
            tok.encode(message("action-" + index), prompt);
            auto response = tok.chat(message("result-" + index), true);
            prompt.insert(prompt.end(), response.begin(), response.end());
            fprintf(stderr, "history_group=%d end_pos=%zu\n", k, prompt.size());
        }
        Prefix = int(prompt.size());
        cap = (Prefix + suffix + 255) / 256 * 256;
        fprintf(stderr, "agent_tokens=%d cap=%d reserve=%d tokenize_ms=%.3f\n", Prefix, cap, suffix,
                1000 * (now() - tokenize));
        if (countOnly)
            return 0;
        require(Prefix >= 2048 && cap <= 262144, "session capacity");
    } else if (fresh) {
        double tokenize = now();
        prompt = benchmarkPrompt(tok, Prefix, cap, promptText);
        fprintf(stderr, "fixed_tokens=%d cap=%d tokenize_ms=%.3f\n", Prefix, cap, 1000 * (now() - tokenize));
        std::cerr << "prompt_ids";
        for (int x : prompt)
            std::cerr << " " << x;
        std::cerr << "\n";
    } else {
        std::ifstream in("results/v6-input.bin", std::ios::binary);
        in.read((char *)prompt.data(), Prefix * 4);
        prefix.resize(2048 * 5 * 2048);
        in.read((char *)prefix.data(), prefix.size() * 2);
        require(in.good() && in.peek() == EOF, "prompt-only input");
    }
    require(!shareHead || (padBanks && phase && vectorHead), "shared draft head requires phased padded banks");
    require(!codeVocab || remap, "--code-vocab requires --prompt-vocab");
    vector<int> source;
    if (!rankPath.empty()) {
        require(codeVocab, "--source-ranks requires --code-vocab");
        std::ifstream file(rankPath);
        source = proposal::readRanks(file, Vocab);
        fprintf(stderr, "source_ranks=%zu\n", source.size());
    }
    require(!leanReserve || fresh, "lean reserve requires fresh prefill");
    proposal::Probe draft(w, "", vocab, remap ? &prompt : nullptr, Prefix, suffix, workLoan, shareHead,
                          codeVocab ? &tok.piece : nullptr, source, leanReserve);
    require(!groupDraft || split, "grouped draft needs split attention");
    require(!knownInput || (agent && phase), "known input needs phased session");
    draft.laneSelector = laneSelector;
    draft.checkSelector = checkSelector;
    if (laneSelector)
        fprintf(stderr, "lane_selector=1 check=%d\n", int(checkSelector));
    if (draftTiles) draft.packTiles();
    require(!tensorWindow || (draftTiles && groupDraft && split), "tensor window needs grouped draft tiles");
    require(!finishDown || signedDown, "warp reductions require signed down projections");
    require(!stageDraft || tensorWindow, "staged draft needs tensor window");
    require(!joinDraft || stageDraft, "joined draft needs staged draft");
    draft.joinDraft = joinDraft;
    if (joinDraft)
        fprintf(stderr, "join_draft=1\n");
    draft.stageDraft = stageDraft;
    if (stageDraft)
        fprintf(stderr, "stage_draft=1\n");
    draft.tensorWindow = tensorWindow;
    draft.groupedScores = groupDraft;
    draft.splitAttention = split;
    if (!fresh) {
        draft.upload(draft.feature, prefix.data(), prefix.size() * 2);
        vector<proposal::bf>().swap(prefix);
    }
    require(workers >= 0 && workers <= 20 && (!hostLoad || workers > 0), "invalid host workers");
    require(!budget.overlap || (fresh && hostLoad && hostPack && futureKV && wideSweep && loan),
            "host overlap requires fresh packed parallel input and future KV sweeps");
    if (budget.overlap)
        fprintf(stderr, "host_overlap=1\n");
    fprintf(stderr, "min_free_vram_mib=%d min_free_ram_mib=%d\n", budget.deviceMiB, budget.hostMiB);
    auto checkDevice = [&](const char *phaseName) {
        if (free < budget.deviceBytes())
            fprintf(stderr, "headroom_free_bytes=%zu required_bytes=%zu\n", free, budget.deviceBytes());
        require(free >= budget.deviceBytes(), phaseName);
    };
    auto checkRam = [&]() {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        require(GlobalMemoryStatusEx(&ms) && budget.hostFits(ms.ullAvailPhys, 0), "host RAM floor");
    };
    std::unique_ptr<HostWorkers> team;
    if (workers)
        team = std::make_unique<HostWorkers>(workers);
    require(!hostPack || (routeCodes && hostLoad && phase && quad),
            "packed loader requires quad codes and relocation");
    require(!windowKV || (agent && Prefix >= kvfifo::firstSuffix && phase && overlapQsa),
            "long KV window requires 150K+ agent with phase and overlap");
    require(!signedDown || (six && biasGate && splitFill && hostPack && !laneDown && !sharedGroup), "signed down requires standard packed experts");
    require(!signedHeadFlag || (biasGate && vectorHead && !shareHead), "signed head requires a dedicated draft head");
#ifdef QRAFT_DYNAMIC35
#ifdef QRAFT_DYNAMIC5
    // Folded panels stage their own inputs. Raw Q6 needs the regular panel.
    require(!tenChunks && !phaseAging && pairedExperts == Engine::PairedExperts::off,
            "Q5 uses standard eight-chunk panels and the complete Q6 peer table");
    require(signedDown && hostLoad && hostPack && futureKV && eightChunks && fusedPanel && single &&
            byteGate && !shareHead && (!agent || windowKV), "Q5 needs the packed v223 benchmark configuration");
#endif
    auto mode = std::getenv("QRAFT_PLE_MODE");
    PleStore lookupStore(w, modelRoot, mode && *mode ? mode : "mapped");
#endif
    auto loadBegin = now();
    DeviceModel model(w,
                      (phase ? Engine::stripBytes(cap, 8) : 0) + Engine::bytes(cap, chunk) +
                          draft.released + Checkpoint::budget + 210 * MiB + sizeof(VerifyJournal) + (agent ? 160 : 32) * MiB,
                      -1, false, true, 210 * MiB + (phase ? Engine::stripBytes(cap, chunk) : 0),
                      !agent || windowKV, padBanks, hostLoad ? team.get() : nullptr, hostPack,
#ifdef QRAFT_DYNAMIC5
                      16,
#else
                      agent ? (windowKV ? 16 : 15) : 12,
#endif
                      cap, six, shareHead ? 256 * MiB : 0, signedDown, budget);
    if (workers)
        fprintf(stderr, "host_workers=%d host_load=%d model_ms=%.3f\n", workers, int(hostLoad),
                1000 * (now() - loadBegin));
    prefill.staging = model.poolBase + model.poolSize;
    model.pack(prefill.staging);
    model.packOutput(prefill.staging);
    if (shareHead) {
        draft.packedProjection = w.a.tensors.at("output.weight").gpu;
        require(draft.packedProjection && !draft.projection, "shared head binding");
        fprintf(stderr, "shared_proposal_rows=%d avoided_bf16_bytes=%zu\n", vocab, size_t(vocab)*4096);
    }
    prefill.packed = prefill.expertMatrix = true;
    Arena temp;
    temp.alloc(12 * MiB + sizeof(VerifyJournal));
    static_assert(size_t(proposal::L) * proposal::Probe::rowBytes <= sizeof(VerifyJournal));
    if (workLoan)
        draft.bulkWorkspace = temp.data;
    if (!fresh)
        draft.materialize(0, 2048);
    Arena routeLog;
    Engine e(model, cap, chunk, true, false, phase ? 8 : 2);
#ifdef QRAFT_DYNAMIC35
#ifdef QRAFT_DYNAMIC5M
    bool ageOnAppend = false;
    if (auto value = std::getenv("QRAFT_AGE_ON_APPEND")) {
        require(string(value) == "0" || string(value) == "1", "QRAFT_AGE_ON_APPEND expects 0 or 1");
        ageOnAppend = *value == '1';
    }
    require(!ageOnAppend || (rank && !keep && !rowAging && !phaseAging && (!agent || knownInput)),
            "append aging requires ranked, unlocked banks and ordinary known-input routing");
    fprintf(stderr, "age_on_append=%d\n", int(ageOnAppend));
    bool recall = false;
    if (auto value = std::getenv("QRAFT_RECALL_INPUT_HEAT")) {
        require(string(value) == "0" || string(value) == "1", "QRAFT_RECALL_INPUT_HEAT expects 0 or 1");
        recall = *value == '1';
    }
    require(!recall || ageOnAppend, "input recall requires append aging");
    Arena inputHistory;
    float *savedHeat = nullptr;
    if (agent && recall) {
        inputHistory.alloc(phaseEntries * sizeof(float));
        savedHeat = inputHistory.get<float>(phaseEntries);
        CHECK(cudaMemsetAsync(savedHeat, 0, inputHistory.size, e.s));
    }
    fprintf(stderr, "recall_input_heat=%d bytes=%zu\n", int(recall), inputHistory.size);
    auto ageHistory = [&](bool entering) {
        if (!ageOnAppend)
            return;
        require(e.decoding && !e.journalWidth, "cannot age experts with a pending journal");
        if (savedHeat)
            recallInputHeat<<<40, 256, 0, e.s>>>(model.directory, savedHeat, entering);
        else
            ageExpertHistory<<<40, 256, 0, e.s>>>(model.directory);
        CHECK(cudaGetLastError());
    };
    if (auto value = std::getenv("QRAFT_Q6_PROMPT")) {
        require(string(value)=="0" || string(value)=="1", "QRAFT_Q6_PROMPT expects 0 or 1");
        e.promptGdnQ6 = *value == '1';
    }
    fprintf(stderr, "prompt_gdn_q6=%d\n", int(e.promptGdnQ6));
    if (auto value = std::getenv("QRAFT_Q6_PANEL")) {
        require(string(value)=="0" || string(value)=="1", "QRAFT_Q6_PANEL expects 0 or 1");
        e.panelGdnQ6 = *value == '1';
    }
    fprintf(stderr, "panel_gdn_q6=%d\n", int(e.panelGdnQ6));
#endif
    e.pleStore = &lookupStore;
    if (auto value = std::getenv("QRAFT_Q8_PANEL_HEAD")) {
        require(string(value)=="0" || string(value)=="1", "QRAFT_Q8_PANEL_HEAD expects 0 or 1");
        e.panelHeadQ8 = *value == '1';
    }
    fprintf(stderr, "panel_head_q8=%d\n", int(e.panelHeadQ8));
#endif
#ifdef QRAFT_CAPTURE_GATE
    e.gateProbe.init();
#endif
#ifdef QRAFT_CAPTURE_NARROW
    e.narrowProbe.init();
#endif
    if (!promptTrace.empty()) {
        require(fresh && !std::filesystem::exists(promptTrace), "prefill audit needs fresh input and a new path");
        routeLog.alloc(size_t(Prefix) * 40 * 8, true);
        memset(routeLog.data, 0, routeLog.size);
        e.promptRoutes = routeLog.data;
        e.promptLength = Prefix;
    }
    require(!wideSweep || (fresh && padBanks), "wide sweep needs fresh padded banks");
    e.wideSweep = wideSweep;
    require(!futureKV || (fresh && loan && phase && hostPack && chunk == 256), "future KV requires fresh sweeps");
    require(!loan || (wideSweep && workers > 0), "loan needs wide sweep and host workers");
    if (hostCheck) {
        require(fresh, "host-check needs --fresh");
        checkHostStage(e, prompt);
        return 0;
    }
    e.rankBanks = rank;
    e.keepExperts = keep;
    e.maskRoutes = masks;
    require(!rowAging || (masks && router && quad && rank && phase), "row aging needs ranked, masked quad routing");
    require(!phaseAging || (agent && rowAging && knownInput && coldGates && !keep),
            "phase aging requires an agent session with row aging, known inputs, cold gates and no locked slots");
    if (phaseAging) {
        e.phaseStorage.alloc(2 * phaseEntries * sizeof(float));
        e.phaseHeat = e.phaseStorage.get<float>(2 * phaseEntries);
        fprintf(stderr, "phase_aging=1 bytes=%zu\n", e.phaseStorage.size);
    }
    e.rowAging = rowAging;
    if (rowAging)
        fprintf(stderr, "row_aging=1 credit=once retention=.999\n");
    require(!splitFill || (six && dual && router && overlapQsa), "split fill needs host six and overlap");
    require(!byteGate || (dual && routeCodes && router && quad && !warpScales && !laneUp && !laneDown && !sharedGroup),
            "byte gate requires packed dual route verification");
    require(!joint || (panels && phase && adaptive), "joint projections need phased panel verification");
    e.jointPanels = joint;
    require(!interleave || byteGate, "interleaved shared expert requires packed gates");
    require(!multiRow || (interleave && routeCodes && quad && !laneDown && !sharedGroup), "multi-row down requires standard grouped routes and packed gates");
    e.multiRow = multiRow;
    require(!laneMixer || (multiRow && scalarFast && hcVec && fuseHc), "lane mixer requires multi-row scalar and vector paths");
    require(!biasGate || (laneMixer && byteGate && single && interleave), "bias gate requires lane mixer and packed scalar and interleaved gates");
    e.biasGate = biasGate;
    require(!finishGate || biasGate,"gate reduction needs bias gate");
    require(!finishPanel || joint,"panel reduction needs joint panels");
    e.finishGate = finishGate;
    e.finishPanel = finishPanel;
    require(!tileNorm || laneMixer, "tiled normalization requires lane mixer");
    e.tileNorm = tileNorm;
    require(!groupThree || (masks && finishGate && finishDown && phase),
            "three-position groups require masked routing, gate and down reductions, and relocation");
    require(!vectorGate || (shiftGate && panels && groupThree), "vector gate requires packed verifier scratch");
    require(!shortGate || (shiftGate && groupThree), "short gates need grouped and shifted verification");
    require(!shiftGate || finishGate, "shifted gate needs the packed gate reduction");
    require(!tileOutput || signedHeadFlag, "tiled output needs the signed vocabulary layout");
    require(!rowQ8 || (panels && joint && finishPanel), "row Q8 requires packed joint panels");
    require(!downPanels || (multiRow && groupThree && finishDown), "down panels require grouped multi-row experts");
    require(!routePanels || router, "route panels require the batched router");
    require(!coldGates || (splitFill && byteGate && groupThree), "cold gate options");
    e.coldGates = coldGates;
    if (coldGates)
        fprintf(stderr, "cold_gate=%d\n", coldGates);
    e.routePanelEnabled = routePanels;
    e.panelDownEnabled = downPanels;
#ifdef QRAFT_DYNAMIC5M
    if (auto value = std::getenv("QRAFT_OVERLAP_COLD_DOWN")) {
        require(string(value) == "0" || string(value) == "1", "QRAFT_OVERLAP_COLD_DOWN expects 0 or 1");
        e.overlapColdDown = string(value) == "1";
        require(!e.overlapColdDown || (coldGates == 2 && downPanels && router), "cold down configuration");
    }
    fprintf(stderr, "overlap_cold_down=%d\n", int(e.overlapColdDown));
#endif
    if (routePanels)
        fprintf(stderr, "route_panel=1\n");
    if (downPanels)
        fprintf(stderr, "panel_down=1\n");
    require(!quadIndex || (fresh && scorePanel), "quad index requires fresh prefill and score panel");
    require(!prefillSelect || (fresh && scorePanel), "parallel selection requires fresh prefill and score panel");
    e.quadIndex = quadIndex;
    if (quadIndex)
        fprintf(stderr, "quad_index=1\n");
    e.scorePanel = scorePanel;
    if (scorePanel)
        fprintf(stderr, "score_panel=1\n");
    require(!packMix || (mixBatch && fuseHc && joint && !laneUp), "packed mix requires joint panels and mixed rows");
    require(!packOutput || rowQ8, "packed output requires row Q8");
    e.packMix = packMix;
    e.packOutput = packOutput;
    e.warpCombine = warpCombine;
    if (packMix || packOutput || warpCombine)
        fprintf(stderr, "pack_mix=%d pack_output=%d warp_combine=%d\n", packMix, packOutput, warpCombine);
    e.rowQ8 = rowQ8;
    if (rowQ8)
        fprintf(stderr, "row_q8=1\n");
    e.tileOutput = tileOutput;
    if (tileOutput)
        fprintf(stderr, "tile_head=1\n");
    e.vectorGate = vectorGate;
    if (vectorGate)
        fprintf(stderr, "vector_gate=1\n");
    e.shortGate = shortGate;
    if (shortGate)
        fprintf(stderr, "short_gate=1\n");
    e.shiftGate = shiftGate;
    if (shiftGate)
        fprintf(stderr, "shift_gate=1\n");
    e.groupThree = groupThree;
    if (groupThree)
        fprintf(stderr, "group_three=1\n");
    if (tileNorm)
        fprintf(stderr, "tile_norm=1\n");
    if(finishGate || finishPanel)
        fprintf(stderr,"finish_gate=%d finish_panel=%d\n",int(finishGate),int(finishPanel));
    e.finishDown = finishDown;
    if (finishDown || tensorWindow)
        fprintf(stderr,"finish_down=%d tensor_window=%d\n",int(finishDown),int(tensorWindow));
    e.interleaveGate = interleave;
    e.byteGate = byteGate;
    require(!single || (byteGate && scalarFast), "single gate requires packed scalar verifier");
    require(!singleOverlap || (scalarFast && splitFill), "single overlap requires split fill");
    require(!pageFilter || (overlapQsa && phase), "page filter needs overlapped verification");
    e.pageFilter = pageFilter;
    e.singleGateEnabled = single;
    e.singleOverlap = singleOverlap;
    e.overlapDown = splitFill;
    e.dualGate = dual;
    require(!(laneUp || laneDown) || (dual && quad && routeCodes && !warpScales && fuseHc),
            "lane layout requires fused HC and dual quad codes");
    e.laneUp = laneUp;
    e.laneDown = laneDown;
    require(!warpScales || (dual && routeCodes), "warp scales require dual gate and codes");
    e.warpScales = warpScales;
    e.sharedGroup = sharedGroup;
    e.deferExperts = defer;
    e.prefixWeight = prefixWeight;
    require(!quad || !vectorExperts, "incompatible expert layouts");
    require(!routeCodes || (phase && quad), "route codes require --phase and --quad");
    require(!scalarFast || (overlapQsa && fuseHc), "scalar fast requires overlap and fused HC");
    e.codes = routeCodes;
    prefill.panels = panels;
    prefill.floatMatrices = floatMatrices;
    require(!staticQ8 || batchQ8, "static projections need batch Q8");
    require(!shapeQ8 || staticQ8, "shape projections need static Q8");
    prefill.staticQ8 = staticQ8;
    require(!zipQ8 || (fresh && shapeQ8), "zipped inputs need fresh shape Q8");
    require(!residualQ8 || zipQ8, "residual Q8 needs --zip-q8");
    require(!narrowQ8 || (fuseHc && joint), "narrow Q8 needs fused HC and joint panels");
    require(!foldQ8 || (residualQ8 && fresh), "folded Q8 requires fresh residual Q8 prefill");
    require(!packNorm || (fresh && residualQ8 && !foldQ8), "packed norm requires fresh residual Q8 without folding");
    require(!foldMixer || packNorm, "folded mixer requires packed normalization");
    require(!injectMixer || foldMixer, "injected mixer requires folded mixer");
    require(!tripleGate || (quadGate && !foldQ6), "triple gate requires quad gate without Q6 folding");
    e.tripleGate = tripleGate;
    if (tripleGate)
        fprintf(stderr, "triple_gate=1\n");
    e.injectMixer = injectMixer;
    if (injectMixer)
        fprintf(stderr, "inject_mixer=1\n");
    e.foldMixer = foldMixer;
    if (foldMixer)
        fprintf(stderr, "fold_mixer=1\n");
    e.packNorm = packNorm;
    if (packNorm)
        fprintf(stderr, "pack_norm=1\n");
    e.foldQ8 = foldQ8;
    if (foldQ8)
        fprintf(stderr, "fold_q8=1\n");
    e.residualQ8 = residualQ8;
    require(!streamNarrow || (narrowQ8 && finishPanel && packMix),
            "streaming narrow loads require narrow Q8, finished panels and packed mix");
    e.streamNarrow = streamNarrow;
    if (streamNarrow)
        fprintf(stderr, "stream_narrow=1\n");
    e.narrowQ8 = narrowQ8;
    if (residualQ8)
        fprintf(stderr, "residual_q8=1\n");
    if (narrowQ8)
        fprintf(stderr, "narrow_q8=1\n");
    require(!parityPrompt || (zipQ8 && !q8Pairs && !signedPrompt),
            "parity prompt needs --zip-q8 without --q8-pairs or --signed-prompt");
#ifdef QRAFT_CAPTURE_Q8
    require(!parityPrompt, "Q8 capture expects ordinary packed activations");
#endif
    e.parityPrompt = parityPrompt;
    if (parityPrompt)
        fprintf(stderr, "parity_prompt=1\n");
    e.signedPrompt = signedPrompt;
    require(!signedPrompt || (zipQ8 && !q8Pairs), "signed prompt needs --zip-q8 without --q8-pairs");
    if (signedPrompt)
        fprintf(stderr, "signed_prompt=1\n");
    require(!q8Pairs || zipQ8, "paired Q8 reads need --zip-q8");
    e.q8Pairs = q8Pairs;
    if (q8Pairs)
        fprintf(stderr, "q8_pairs=1\n");
    e.zipQ8 = zipQ8;
    if (zipQ8)
        fprintf(stderr, "zip_q8=1\n");
    prefill.shapeQ8 = shapeQ8;
    if (shapeQ8)
        fprintf(stderr, "shape_q8=1\n");
    require(!promptExperts || (fresh && hostPack), "prompt experts need fresh packed input");
    require(!wideQ4 || promptExperts, "wide Q4 needs packed prompt experts");
    require(!zipDown || (promptExperts && signedDown), "zipped down needs packed prompt experts and signed Q6");
    require(!pairRoutes || (wideQ4 && zipDown), "paired routes need --wide-q4 and --zip-down");
    require(!routeWindow || (pairRoutes && residualQ8 && futureKV && phase && hostPack && chunk == 256),
            "route window needs --pair-routes --residual-q8 --future-kv and packed phase scratch");
    require(!groupDelta || (fresh && chunk == 256), "grouped delta needs 256-position prompt chunks");
    e.groupDelta = groupDelta;
    require(!promptTaps || groupDelta, "parallel prompt taps require grouped delta");
    e.promptTaps = promptTaps;
    require(!laneDelta || promptTaps, "packed delta requires parallel prompt taps");
    require(!laneDelta64 || laneDelta, "--lane-delta-64 requires --lane-delta");
    e.laneDelta = laneDelta;
    e.laneDelta64 = laneDelta64;
    if (laneDelta64)
        fprintf(stderr, "lane_delta_64=1\n");
    if (laneDelta)
        fprintf(stderr, "lane_delta=1\n");
    if (promptTaps)
        fprintf(stderr, "prompt_taps=1\n");
    if (groupDelta)
        fprintf(stderr, "group_delta=1\n");
    require(!fourChunks || routeWindow, "four chunks require --route-window");
    require(!retirePrefill || (fresh && e.graph), "retire prefill needs fresh CUDA graphs");
    if (retirePrefill)
        fprintf(stderr, "retire_prefill=1\n");
    require(!fusedPanel || fourChunks, "fused panel requires --four-chunks");
    e.fusedPanel = fusedPanel;
    if (fusedPanel)
        fprintf(stderr, "fused_panel=1\n");
    require(!sixChunks || fusedPanel, "six chunks require --fused-panel");
    require(!drainSweep || (sixChunks && futureKV && fresh), "draining needs pipelined six-chunk sweeps");
    e.drainSweep = drainSweep;
    if (drainSweep)
        fprintf(stderr, "drain_sweep=1\n");
    require(!compactDown || (sixChunks && fresh), "compact down requires fresh six-chunk prefill");
    require(!quadGate || compactDown, "quad gate requires compact down");
    require(!q6Blocks || quadGate, "Q6 blocks require the quad gate");
    require(!foldQ6 || (quadGate && !q6Blocks), "folded Q6 requires quad gate with ordinary Q6 bounds");
    e.foldQ6 = foldQ6;
    if (foldQ6)
        fprintf(stderr, "fold_q6=1\n");
    e.q6Blocks = q6Blocks;
    if (q6Blocks)
        fprintf(stderr, "q6_blocks=1\n");
    e.quadGate = quadGate;
    if (quadGate)
        fprintf(stderr, "quad_gate=1\n");
    e.compactDown = compactDown;
    if (compactDown)
        fprintf(stderr, "compact_down=1\n");
    require(!eightChunks || (sixChunks && drainSweep && quadGate && !tripleGate && !q6Blocks && !foldQ6),
            "eight chunks require drained six-chunk prefill and the ordinary quad gate and compact down");
    require(!tenChunks || eightChunks, "ten chunks require eight-chunk prefill");
    require(!sweepTail || (fresh && eightChunks && !tenChunks && hostPack && budget.overlap && chunk == 256),
            "tail sweep requires fresh, overlapped packed eight-chunk prefill");
    e.tenChunks = tenChunks;
    if (tenChunks)
        fprintf(stderr, "ten_chunks=1\n");
    require(!reusePrefill || (eightChunks && !tenChunks && injectMixer && zipQ8 &&
                              !parityPrompt && !signedPrompt && !q8Pairs),
            "reuse prefill expects eight chunks, injected mixer and ordinary zipped Q8");
#ifdef QRAFT_REUSE_PREFILL
    e.reusePrefill = reusePrefill;
#else
    require(!reusePrefill, "reuse prefill requires the spec150 benchmark build");
#endif
    if (reusePrefill)
        fprintf(stderr, "reuse_prefill=1\n");
#ifdef QRAFT_PAIRED_EXPERTS
    if (pairedExperts!=Engine::PairedExperts::off) {
        require(eightChunks && !tenChunks && !reusePrefill, "paired experts require ordinary eight-chunk prefill");
        e.pairedExperts = pairedExperts;
        fprintf(stderr, "paired_experts=%s\n", pairedExperts==Engine::PairedExperts::both ? "both" : "down");
    }
#endif
    e.eightChunks = eightChunks;
    if (eightChunks)
        fprintf(stderr, "eight_chunks=1\n");
    e.sixChunks = sixChunks;
    if (sixChunks)
        fprintf(stderr, "six_chunks=1\n");
    e.fourChunks = fourChunks;
    if (fourChunks)
        fprintf(stderr, "four_chunks=1\n");
    e.routeWindow = routeWindow;
    if (routeWindow)
        fprintf(stderr, "route_window=1\n");
    e.pairRoutes = pairRoutes;
    if (pairRoutes)
        fprintf(stderr, "pair_routes=1\n");
    e.zipDown = zipDown;
    if (zipDown)
        fprintf(stderr, "zip_down=1\n");
    prefill.promptExperts = promptExperts;
    prefill.wideQ4 = wideQ4;
    if (wideQ4)
        fprintf(stderr, "wide_q4=1\n");
    prefill.batchQ8 = batchQ8;
    e.midWidths = policy.intermediate();
    e.blockRouter = router;
    e.quadRoutes = quad;
    e.vectorExperts = vectorExperts;
    e.relocate = phase;
    require(!eightHeads || fastAttention, "eight query heads need --fast-attn");
    require(!pairValues || (fresh && fastAttention && !eightHeads && e.chunks==33),
            "paired values need fresh long-context fast attention without eight heads");
    require(!quadValues || pairValues, "four-component values require --pair-values");
    require(!boundedValues || (pairValues && !quadValues), "bounded values require paired values alone");
    require(!promptFilter || (fresh && scorePanel && !prefillSelect && e.stride <= 65536),
            "prompt filter requires fresh in-stream score panels and at most 65536 keys");
    e.boundedValues = boundedValues;
    e.promptFilter = promptFilter;
    if (boundedValues)
        fprintf(stderr, "bounded_values=1\n");
    if (promptFilter)
        fprintf(stderr, "prompt_filter=1\n");
    e.quadValues = quadValues;
    if (quadValues)
        fprintf(stderr, "quad_values=1\n");
    e.pairValues = pairValues;
    if (pairValues)
        fprintf(stderr, "pair_values=1\n");
    e.eightHeads = eightHeads;
    if (eightHeads)
        fprintf(stderr, "eight_heads=1\n");
    e.fastAttention = fastAttention;
    e.hcVectors = hcVec;
    e.blockSelect = e.bankMode = e.fusedHc = e.fusedExperts = e.wide = e.directKernels = e.tileKV = true;
    e.headLayout = e.bankLayout = e.combined = e.jointExpert = e.oneStep = e.narrow = true;
    e.verifyPairs = e.verifyDown = e.groupScores = e.mixedTaps = true;
    e.features = draft.feature;
    e.featureOrigin = Prefix - 2048;
    e.featureRows = draft.historyRows;
    if (agent)
        e.minimumSlots = 160;
    e.decay = .999f;
    e.loadPrior("results/v4-answers/routing.bin");
    if (windowKV)
        e.kvOccupied = Prefix;
#ifdef QRAFT_DYNAMIC5M
    // Only whole pages from the immutable opening. Keep partial pages,
    // every appended position and the entire speculative suffix on device.
    if (auto value = std::getenv("QRAFT_KV_WINDOW_TOKENS")) {
        string setting(value);
        require(setting == "150000" || setting == "160000" || setting == "176000" || setting == "192000",
                "unsupported KV window");
        if (windowKV)
            e.kvWindow = std::min(Prefix, std::stoi(setting)) / 4;
    }
    if (auto value = std::getenv("QRAFT_KV_PROTECT_HITS")) {
        require(string(value) == "0" || string(value) == "1", "QRAFT_KV_PROTECT_HITS expects 0 or 1");
        e.protectHits = *value == '1';
    }
    fprintf(stderr, "kv_protect_hits=%d\n", int(e.protectHits));
    fprintf(stderr, "paged_prompt_tokens=%d\n", 4 * e.kvWindow);
#endif
    if (!agent || windowKV)
        e.loadKV("results/v4-qprobe/prior.bin");
    e.vectorHead = vectorHead;
    e.blockHc = fuseHc ? 2 : 0;
    require(!splitPages || (model.kvBytes && overlapQsa),
            "split pages requires compact KV and overlap");
    e.splitPages = splitPages;
    if (splitPages)
        fprintf(stderr, "split_pages=1 slots=%d bytes=%zu\n", kvfifo::count * kvfifo::capacity,
                kvfifo::count * kvfifo::capacity * kvfifo::page);
    e.blockOverlap = overlapQsa;
    require(!policy.drawWeight || (adaptive && !greedy && !skipUncertain),
            "draw policy requires adaptive sampling without draft skips");
    if (policy.drawWeight)
        fprintf(stderr, "draw_weight=%.9g\n", policy.drawWeight);
    require(!skipUncertain || (adaptive && !greedy), "skip requires adaptive sampling");
    require(!tailSkip || (laneSelector && queueReplay && policy.drawWeight > 0),
            "tail skip requires lane selector, queued replay and draw-aware planning");
    if (tailSkip)
        fprintf(stderr, "tail_skip=1\n");
    require(!queueCommit || graphCommit, "queued commits require graph commit");
    require(!compareList || !greedy, "check list requires sampling");
    require(!queueReplay || (overlapReplay && queueCommit && graphList && !greedy && !skipUncertain),
            "queued replay requires staged graph verification, queued commits and overlapping replay");
    if (queueReplay)
        fprintf(stderr, "queue_replay=1\n");
    e.replayGraph = graphCommit;
    require(!lateWarmup || primeGraphs, "late warmup needs early graph setup");
    require(!primeGraphs || (phase && six && scalarFast && laneMixer && signedHeadFlag && queueReplay &&
                             e.midWidths && adaptive && rotateState && directJournal),
            "early graph setup requires the six-width rotating verifier with packed head and mixer");
    e.directJournal = directJournal;
    if (directJournal)
        fprintf(stderr, "direct_journal=1\n");
    e.mixBatch = mixBatch;
    if (mixBatch)
        fprintf(stderr, "mix_rows=1\n");
    e.pleBatch = pleBatch;
    if (pleBatch)
        fprintf(stderr, "ple_rows=1\n");
    e.rotateState = rotateState;
    if (rotateState)
        fprintf(stderr, "rotate_state=1 delta_bank_bytes=%zu\n", sizeof(Recurrent::state));
    if (overlapQsa && !fresh) {
        e.enableOverlap();
        e.regSelect = e.prepIndex = true;
    }
    // Only independent replies branch from the prompt. The agent keeps
    // advancing its live state and never saves or restores this anchor.
    // Keep the planner reservation unchanged so bank capacity stays fixed.
    std::unique_ptr<Checkpoint> cp;
    if (!leanReserve || !agent)
        cp = std::make_unique<Checkpoint>(e, nullptr, leanReserve);
    if (leanReserve) {
        fprintf(stderr, "lean_reserve=1\n");
        fprintf(stderr, "anchor=%s budget=%zu draft_capacity=%zu draft_used=%zu\n",
                agent ? "unused" : "host", Checkpoint::budget, draft.a.size, draft.a.used);
    }
    if (fresh) {
        e.hostWorkers = team.get();
        if (prefillSelect) {
            e.enablePrefillSelector();
            fprintf(stderr, "prefill_select=1\n");
        }
        e.hostOverlap = budget.overlap;
        e.warpSelect = e.sweepMode = e.groupedMode = e.pipeline = true;
        e.enableOverlap();
        e.regSelect = e.prepIndex = true;
        prefill.reuse = prefill.gather = prefill.tiles = prefill.scatter = prefill.splitTiles = true;
        prefill.square = prefill.denseScatter = prefill.stripes = true;
    } else
        fixture(*cp, prompt, "results/prefix-150000.bin", true);
    CHECK(cudaMemGetInfo(&free, &total));
    fprintf(stderr, "map_tokenizer_ms=%.3f\n", 1000 * (mapped - start));
    fprintf(stderr, "diagnostic=%s load_ms=%.3f free=%zu draft_bytes=%zu vocab=%d target_vocab=%d\n",
            fresh ? "fresh" : "prefix-hit", 1000 * (now() - start), free, draft.a.used, vocab, Vocab);
    checkDevice("insufficient spare VRAM");
    checkRam();
#ifdef QRAFT_DYNAMIC35
    lookupStore.report("load");
#endif
    std::ofstream draws;
    if (!drawPath.empty()) {
        require(!profile && !greedy && adaptive && !std::filesystem::exists(drawPath),
                "draw diagnostic needs new path and adaptive sampling");
        draws.open(drawPath);
        require(draws.good(),"draw diagnostic open");
        draws << std::setprecision(17);
    }
    // Private offline diagnostic. The proposer never reads this file.
    std::ofstream choices;
    if (!choicePath.empty()) {
        require(draws.is_open() && codeVocab && draft.vocabIds && laneSelector && !shareHead &&
                    !skipUncertain && !std::filesystem::exists(choicePath),
                "choice audit needs a new path, draw audit, lane selector and dedicated code table");
        choices.open(choicePath, std::ios::binary);
        int header[] = {0x51434831, 1, runs, Reserve, vocab};
        vector<int> table(vocab);
        CHECK(cudaMemcpy(table.data(), draft.vocabIds, vocab * sizeof(int), cudaMemcpyDeviceToHost));
        choices.write(reinterpret_cast<const char *>(header), sizeof(header));
        choices.write(reinterpret_cast<const char *>(table.data()), vocab * sizeof(int));
        require(choices.good(), "choice audit header");
    }
    std::ofstream auditFile;
    if (!auditPath.empty()) {
        require(!std::filesystem::exists(auditPath) && quad && router && rank && routeCodes,
                "expert audit needs new path and ranked quad router");
        auditFile.open(auditPath, std::ios::binary);
        require(auditFile.good(), "expert audit open");
    }
    std::ofstream pageFile;
    Arena pageStorage;
    int lastMisses[10] = {};
    if (!pagePath.empty()) {
        require(!profile && drawPath.empty() && overlapQsa && !greedy && auditFile.is_open() &&
                    model.kvBytes && (agent ? windowKV : cap == kvfifo::defaultTokens) &&
                    cap <= 262144 && !std::filesystem::exists(pagePath),
                "page audit needs expert audit, compact KV and a new destination");
        pageFile.open(pagePath, std::ios::binary);
        // Preserve the original uniform fixed format. The extended stream
        // specifies the actual window, physical capacities and batch boundaries.
        int header[] = {0x504B5634, (agent || splitPages) ? 2 : 1, runs, kvfifo::capacity,
                        e.kvWindow, kvfifo::first};
        pageFile.write(reinterpret_cast<const char *>(header), sizeof(header));
        if (header[1] == 2) {
            pageFile.write(reinterpret_cast<const char *>(&cap), sizeof(cap));
            for (int i = kvfifo::first; i < 10; ++i) {
                int n = kvfifo::pages(i, splitPages);
                pageFile.write(reinterpret_cast<const char *>(&n), sizeof(n));
            }
        }
        require(pageFile.good(), "page audit open");
        pageStorage.alloc(size_t(kvfifo::count) * 4096 * 512 * sizeof(unsigned short));
        CHECK(cudaMemset(pageStorage.data, 255, pageStorage.size));
        e.pageOrder.resize(kvfifo::count * e.kvWindow);
        e.pageAudit = reinterpret_cast<unsigned short *>(pageStorage.data);
    }
    vector<int> history;
    int frontier = Prefix, pendingDraft = Prefix;
    for (int r = 0; r < runs; r++) {
        vector<Byte> batchLog;
        auto ids = agent && r ? std::move(history) : prompt;
        vector<double> times;
        TargetSampler sampler(e, 16 + r);
#ifdef QRAFT_TOOL_PROBE
        if (auto program = std::getenv("QRAFT_TOOL_SHAPE")) {
            require(agent && runs == 1 && !greedy && !draws.is_open() && !skipUncertain && !compareList,
                    "tool probe needs one sampled chat request without draw replay");
#ifdef QRAFT_REFERENCE_AUDIT
            require(false, "cannot compare constrained draws to unrestricted draws");
#endif
            sampler.grammar.emplace(program);
            sampler.pieces = &tok.piece;
            if (auto mode = std::getenv("QRAFT_TOOL_INDEX")) {
                string value(mode);
                require(value == "0" || value == "1" || value == "compare", "invalid tool index mode");
                sampler.indexed = value != "0";
                sampler.compareMask = value == "compare";
            }
            fprintf(stderr, "tool_index=%d compare_mask=%d\n", sampler.indexed, sampler.compareMask);
        }
        string pendingTool;
#endif
        sampler.greedy = greedy;
        sampler.measureDraws = draws.is_open() || skipUncertain || tailSkip;
        sampler.compareList = compareList;
        double request = now();
        bool cold = fresh && !r;
        int cached = cold ? 0 : (agent ? frontier : Prefix), lastBatch = 1;
        // Known inputs use the same bank directories as live proposals.
        // Count their exact launch widths in the optional routing diagnostic.
        if (agent && r) {
            string signal;
            require(bool(std::getline(std::cin, signal)) && signal == "next", "missing next turn");
            request = now();
            auto next = tok.chat(message("turn-" + std::to_string(r)), true);
            ids.insert(ids.end(), next.begin(), next.end());
            require(ids.size() + Reserve <= size_t(Prefix + suffix), "session reserve exhausted");
#ifdef QRAFT_DYNAMIC5M
            ageHistory(true);
#endif
            e.setInputHeat(true);
            // Keep every previous token, including any last unverified bonus token.
            if (knownInput) {
                // Leave the final verification block unchanged for its logits.
                int bulk = (int(ids.size()) - frontier - 1) / 8 * 8;
                if (bulk > 0) {
                    if (e.expertAudit) batchLog.insert(batchLog.end(), bulk / 8, Byte(8));
                    e.consumeKnown(ids, frontier, bulk);
                    frontier += bulk;
                    fprintf(stderr, "known_rows=%d known_ms=%.6f\n", bulk, 1000 * (now() - request));
                }
            }
            while (frontier < int(ids.size())) {
                int n = int(ids.size()) - frontier;
                lastBatch = n >= 8 ? 8 : n >= 4 ? 4 : n >= 2 ? 2 : 1;
                if (e.expertAudit) batchLog.push_back(Byte(lastBatch));
                e.run(ids, frontier, lastBatch, true);
                if (lastBatch > 1)
                    e.commitPrefix(lastBatch);
                frontier += lastBatch;
            }
#ifdef QRAFT_DYNAMIC5M
            ageHistory(false);
#endif
            e.setInputHeat(false);
            if (e.expertAudit) {
                e.sync();
                vector<Directory> dirs(40);
                CHECK(cudaMemcpy(dirs.data(), model.directory, 40 * sizeof(Directory), cudaMemcpyDeviceToHost));
                fprintf(stderr, "input_faults turn=%d", r);
                for (const auto &dir : dirs)
                    fprintf(stderr, " %d", dir.faults);
                fprintf(stderr, "\n");
            }
            if (workLoan) {
                // Bulk draft projection may borrow the entire inactive journal.
                e.publishState();
                require(!e.journalWidth, "active journal during prompt projection");
                e.sync();
            }
            while (pendingDraft < frontier) {
                int n = std::min(proposal::L, frontier - pendingDraft);
                draft.materialize(2048 + pendingDraft - Prefix, n);
                pendingDraft += n;
            }
        } else if (cold) {
            Arena shadow;
            if (loan) {
                Range range("draft park");
                // Protect live mixed taps even during the last sweep. The
                // remaining scratch is the unused verification journal arena.
                size_t limit = size_t(reinterpret_cast<Byte *>(draft.feature) - draft.a.data);
                shadow.alloc(std::min(size_t(720 * MiB), limit), true);
                CHECK(cudaMemcpy(shadow.data, draft.a.data, shadow.size, cudaMemcpyDeviceToHost));
                e.futureKV = futureKV;
                e.sweepInputs = &temp;
                e.sweepExtra = draft.a.data;
                e.sweepExtraBytes = shadow.size;
                fprintf(stderr, "draft_shadow=%zu journal_scratch=%zu sweep_chunks=%d feature_offset=%zu\n",
                        shadow.size, temp.size, e.sweepCapacity(), limit);
            }
            for (int pos = 0; pos < Prefix;) {
                auto plan = prefillPlan(Prefix - pos, chunk, hostPack);
                int n = e.sweep(ids, pos, plan.sweepInput, sweepTail ? Prefix - pos : 0);
                if (!n) {
                    n = plan.next;
                    e.run(ids, pos, n, pos + n == Prefix);
                }
                pos += n;
                fprintf(stderr, "prefill pos=%d time=%.3f\n", pos, now() - request);
            }
            fprintf(stderr, "sweep_space=%zu sweep_copies=%d sweep_bytes=%zu\n", e.sweepSpace(), e.sweepCopies,
                    e.sweepPayload);
            if (e.fourChunks)
                fprintf(stderr, "four_windows=%zu\n", e.fourWindows);
            if (e.tenChunks)
                fprintf(stderr, "ten_windows=%zu\n", e.tenWindows);
            if (e.eightChunks)
                fprintf(stderr, "eight_windows=%zu\n", e.eightWindows);
            if (e.sixChunks)
                fprintf(stderr, "six_windows=%zu\n", e.sixWindows);
            if (loan) {
                Range range("draft restore");
                e.sync();
                CHECK(cudaMemcpy(draft.a.data, shadow.data, shadow.size, cudaMemcpyHostToDevice));
                e.futureKV = false;
                e.sweepInputs = nullptr;
                e.sweepExtra = nullptr;
                e.sweepExtraBytes = 0;
            }
            if (!agent)
                cp->save(ids, Prefix);
            e.sync();
            if (retirePrefill) {
                // Empty only the target's graph table after all prompt work
                // and checkpoint copies finish. The first verifier graph has
                // not been created yet. Draft and model state are separate.
                require(!r && !e.decoding && !e.journal && !e.graphs.empty(),
                        "unexpected prefill graph lifetime");
                double begin = now();
                size_t before,after;
                CHECK(cudaMemGetInfo(&before,&total));
                size_t count = e.graphs.size();
                for (auto &kv : e.graphs) {
                    CHECK(cudaGraphExecDestroy(kv.second));
                    kv.second = nullptr;
                }
                e.graphs.clear();
                CHECK(cudaMemGetInfo(&after,&total));
                fprintf(stderr, "retire_prefill count=%zu before=%zu after=%zu ms=%.6f\n",
                        count,before,after,1000*(now()-begin));
            }
#ifdef QRAFT_DYNAMIC35
            lookupStore.report("prefix");
#endif
            fprintf(stderr, "prefill_ms=%.6f\n", 1000 * (now() - request));
            if (e.promptRoutes) {
                e.promptRoutes = nullptr;
                std::ofstream stream(promptTrace, std::ios::binary);
                stream.write(reinterpret_cast<const char *>(routeLog.data), routeLog.size);
                stream.close();
                require(stream.good(), "prefill route audit write");
                fprintf(stderr, "audit_prefill tokens=%d bytes=%zu\n", Prefix, routeLog.size);
            }
            draft.materialize(0, 2048);
        } else
            require(cp->restore(ids) == Prefix, "missing prefix");
        if (!r) {
            e.journal = temp.get<VerifyJournal>(1);
            e.verifyOutput = temp.get<float>(8 * Vocab);
            if (graphList && !greedy)
                e.enableVerifyList();
            prefill.verifyScratch = temp.get<float4>(8 * 4096 / 4);
            if (auditFile.is_open())
                e.expertAudit = temp.get<Byte>(40 * 8 * 4096);
            auto finalizeLayout = [&] {
                if (signedHeadFlag && outputType == Q6K)
                    e.packSignedOutput();
                if (scalarFast) {
                    e.special = e.shareSM = e.filter = e.bins = e.slim = true;
                    e.vecMixer = e.pairedMix = true;
                    if (laneMixer)
                        e.packLaneMixer();
                    e.enableMixer();
                }
            };
            if (primeGraphs) {
                // No materialization scratch is used by the eight-row draft.
                // Let its first uncaptured launch run beside KV compaction.
                // Keep its host staging untouched until captureDraft joins it.
                if (!lateWarmup)
                    draft.warmDraft(prompt.back());
                e.enterDecode(finalizeLayout, [&] {
                    Range setup("verification graph setup");
                    require(e.graph && e.verifyList && e.journal && (e.signedOutput || outputType == Q8) && e.laneMixer &&
                                !e.journalWidth && !e.capturedList && e.decoding,
                            "graph setup before final layout");
                    double begin = now();
                    if (lateWarmup)
                        draft.warmDraft(prompt.back());
                    draft.captureDraft();
                    CHECK(cudaGraphUpload(draft.graph, draft.stream));
                    double target = now();
                    for (int width : {1, 2, 3, 4, 6, 8}) {
                        auto graph = e.captured(width, true, false);
                        CHECK(cudaGraphUpload(graph, e.s));
                    }
                    CHECK(cudaStreamSynchronize(draft.stream));
                    fprintf(stderr, "late_warmup=%d\n", int(lateWarmup));
                    fprintf(stderr, "prime_graphs=6 draft_ms=%.4f target_ms=%.4f\n",
                            (target - begin) * 1000, (now() - target) * 1000);
                });
            } else {
                e.enterDecode();
                finalizeLayout();
            }
            if (signedHeadFlag || signedDown)
                fprintf(stderr,"signed_six down=%d head=%d\n",int(model.signedSix),int(e.signedOutput));
            if (agent && e.expertAudit) {
                // Versioned diagnostic stream. Prefix frequency is the only
                // session statistic available before the first live reply.
                e.sync();
                vector<Directory> table(40);
                CHECK(cudaMemcpy(table.data(),model.directory,40*sizeof(Directory),cudaMemcpyDeviceToHost));
                int header[] = {0x41515434,1,Prefix,runs,keep};
                auditFile.write((const char *)header,sizeof(header));
                for (const auto &layer : table)
                    auditFile.write((const char *)layer.histogram,sizeof(layer.histogram));
            }
        }
        int turnStart = int(ids.size()), limit = turnStart - Prefix + Reserve;
        fprintf(stderr, "cached=%d evaluated=%d\n", cached, turnStart - cached);
        sampler.prepare(agent && r ? e.verifyOutput : e.logits, lastBatch);
        auto emit = [&](int id) {
            ids.push_back(id);
#ifdef QRAFT_TOOL_PROBE
            if (sampler.grammar)
                pendingTool += tok.piece.at(id);
            else
#endif
                std::cout << tok.piece.at(id) << std::flush;
            times.push_back(1000 * (now() - request));
        };
        int first = sampler.sample(lastBatch - 1);
        require(!stopToken(first), "unexpected immediate EOS");
        emit(first);
        int rounds = 0, proposed = 0, accepted = 0, rollbacks = 0;
        double phase[5] = {};
        int widths[9] = {}, acceptedAt[9] = {};
        double verifyAt[9] = {}, elapsedAt[9] = {};
        int skips = 0, budget = 0, deferred = 0, observed = 0, delivered = 0;
        int tracedSkips = 0, lastDraft = -8;
        double scalarMs = 0;
        vector<int> liveWidth, liveKeep;
        if (draws.is_open()) {
            liveWidth.resize(Reserve);
            liveKeep.resize(Reserve);
        }
        vector<submission::Round> launches(launchClock ? Reserve : 0);
        bool eos = false;
        auto complete = [&]() {
#ifdef QRAFT_TOOL_PROBE
            return sampler.grammar && sampler.grammar->done();
#else
            return false;
#endif
        };
        // Bound a node capture to all verification rounds of one chosen reply.
        // Retain the original four-round diagnostic when no reply is selected.
        if (r == profileReply)
            CHECK(cudaProfilerStart());
        while (!eos && !complete() && int(times.size()) < Reserve) {
            if (launchClock)
                submission::current = &launches.at(rounds);
            int anchor = int(ids.size()) - 1, at = anchor - Prefix;
            if (profile && profileReply < 0 && !r && rounds == (skipUncertain ? 16 : 12))
                CHECK(cudaProfilerStart());
            auto t = now();
            vector<int> preds;
            // A skip consumes no RNG. Use only completed proposal rounds for
            // the rate guard, so scalar skips cannot reinforce themselves.
            bool bypass = skipUncertain && observed >= 16 && delivered * 5 < observed * 12 &&
                          at + 8 <= limit && budget && sampler.drawMass.back() >= 0 &&
                          sampler.drawMass.back() < .75;
            if (bypass) {
                ++skips;
                tracedSkips += r == profileReply ||
                               (profile && profileReply < 0 && !r && rounds >= 16 && rounds < 32);
                --budget;
            } else if (deferred) {
                draft.materialize(2048 + at - deferred, deferred);
                deferred = 0;
            }
            bool scalar = tailSkip && at + 8 <= limit &&
                          skipFromTail(draft, *draft.answer, at - lastDraft, ids.back(),
                                       sampler.drawMass.back(), policy, calibrated, sampler.rng,
                                       rounds, anchor - turnStart);
            if (scalar)
                ++skips;
            if (!bypass && !scalar && at + 8 <= limit) {
                lastDraft = at;
                Range range("draft");
                preds = draft.next(ids.back(), at, nullptr, 1, 2);
                if (adaptive)
                    preds.resize(policy.schedule(draft.confidence, calibrated, sampler.rng,
                                                 rounds, anchor - turnStart) - 1);
            }
            int b = 1 + int(preds.size());
            if (e.expertAudit)
                batchLog.push_back(Byte(b));
            widths[b]++;
            proposed += b - 1;
            ids.insert(ids.end(), preds.begin(), preds.end());
            auto t1 = now();
            {
                Range range("target verify");
                e.run(ids, anchor, b, true);
            }
            auto t2 = now();
#ifdef QRAFT_CAPTURE_GATE
            e.gateProbe.sample(e.s,r,rounds,b);
#endif
#ifdef QRAFT_CAPTURE_NARROW
            e.narrowProbe.sample(e.s,r,rounds,b);
#endif
            sampler.prepare(e.verifyOutput, b);
            auto d = verifyUntil(preds, Reserve - int(times.size()), [&](int i) { return sampler.sample(i); },
                                 complete);
            eos = d.eos;
            ids.resize(anchor + 1);
            for (int id : d.emitted)
                emit(id);
            accepted += d.accepted;
            int keep = 1 + d.accepted;
            if (draws.is_open()) {
                liveWidth[anchor-turnStart] = bypass ? -1 : scalar ? -2 : b;
                liveKeep[anchor-turnStart] = keep;
            }
            frontier = anchor + keep;
            if (bypass)
                ++deferred;
            else if (skipUncertain && at + 8 <= limit) {
                ++observed;
                delivered += keep;
                budget = keep < 7 && draft.confidence[keep] < .75 ? 4 : 0;
            }
            // Persist the earliest unpublished feature across EOS and capped turns.
            pendingDraft = bypass ? frontier - deferred : anchor;
            auto t3 = now();
            if (b > 1) {
                if (keep < b)
                    rollbacks++;
                // Replay uses only target state, journal, scratch and device
                // input on e.s. The draft reads accepted features on its own
                // stream. Replay finishes before the next target step.
                // The next draft waits for publication via stream order.
                e.commitPrefix(keep);
                if (!overlapReplay)
                    e.sync();
            }
            auto t4 = now();
            if (!bypass && !eos && !complete() && int(times.size()) < Reserve) {
                require(ids.size() == size_t(anchor + keep + 1), "committed frontier");
                Range materialize("accepted features");
                if (scalar)
                    draft.advance(at);
                if (graphCommit && at + 8 <= limit)
                    draft.accepted(2048 + at, keep, !queueCommit || at + keep + 8 > limit);
                else
                    draft.materialize(2048 + at, keep);
            }
            // Replay uses device tokens and target scratch only. The next
            // target run stages its input and changes the bank selector on
            // that same stream. A separate proposal stream can proceed now.
            // Drain explicitly at boundaries, including EOS and short tails.
            bool nextDraft = !eos && !complete() && int(times.size()) < Reserve && at + keep + 8 <= limit;
            if (overlapReplay && b > 1 && keep < b && !(queueReplay && nextDraft))
                e.sync();
            auto t5 = now();
            if (scalar)
                scalarMs += 1000 * (t5 - t);
            phase[0] += t1 - t;
            phase[1] += t2 - t1;
            phase[2] += t3 - t2;
            phase[3] += t4 - t3;
            phase[4] += t5 - t4;
            acceptedAt[b] += d.accepted;
            verifyAt[b] += 1000 * (t2 - t1);
            elapsedAt[b] += 1000 * (t5 - t);
            if (profile && profileReply < 0 && !r && rounds == (skipUncertain ? 31 : 15))
                CHECK(cudaProfilerStop());
            if (launchClock) {
                submission::current = nullptr;
                launches[rounds].width = b;
            }
            ++rounds;
            if (rounds == 1) {
                CHECK(cudaMemGetInfo(&free, &total));
                checkDevice("verification graph headroom");
            }
        }
        if (r == profileReply) {
            CHECK(cudaDeviceSynchronize());
            fprintf(stderr, "profile_reply=%d rounds=%d\n", r, rounds);
            CHECK(cudaProfilerStop());
        }
        CHECK(cudaMemGetInfo(&free, &total));
        checkDevice("end headroom");
        checkRam();
        require(times.size() > 1, "empty continuation");
        if (tailSkip)
            fprintf(stderr, "tail_skips run=%d count=%d elapsed_ms=%.6f\n", r, skips, scalarMs);
        if (skipUncertain)
            fprintf(stderr, "skip_draft=%d observed=%d delivered=%d traced_skips=%d\n", skips, observed, delivered, tracedSkips);
        if (launchClock)
            for (int j = 0; j < rounds; ++j) {
                auto &row = launches[j];
                fprintf(stderr, "launch_us %d %d %d", r, j, row.width);
                for (int k = 0; k < submission::Count; ++k)
                    fprintf(stderr, " %d %.3f", row.calls[k], row.us[k]);
                fprintf(stderr, "\n");
            }
        if (compareList)
            fprintf(stderr, "verified_candidates=%zu\n", sampler.checked);
        if (checkSelector)
            fprintf(stderr, "compared_selector_scores=%zu\n", draft.compared);
#ifdef QRAFT_TOOL_PROBE
        if (sampler.grammar) {
            require(complete(), "truncated_tool_call");
            std::cout << pendingTool << std::flush;
            fprintf(stderr, "tool_complete=1 mask_ms=%.6f ready_ms=%.6f\n", sampler.maskMs, 1000 * (now()-request));
        }
#endif
        double ms = times.back() - times.front();
        fprintf(stderr,
                "run=%d seed=%d visible=%zu eos=%d gen_tps=%.6f ttft_ms=%.5f rounds=%d proposals=%d "
                "accepted=%d rollbacks=%d fallbacks=%d free=%zu\n",
                r, 16 + r, times.size(), eos, 1000 * (times.size() - 1) / ms, times.front(), rounds, proposed,
                accepted, rollbacks, sampler.fallbacks, free);
        if (policy.intermediate())
            fprintf(stderr, "widths_123468 %d %d %d %d %d %d\n", widths[1], widths[2], widths[3],
                    widths[4], widths[6], widths[8]);
        else
            fprintf(stderr, "widths %d %d %d %d\n", widths[1], widths[2], widths[4], widths[8]);
        for (int w : {1, 2, 3, 4, 6, 8})
            if (widths[w])
                fprintf(stderr, "width_cost run=%d width=%d rounds=%d accepted=%d verify_ms=%.6f total_ms=%.6f\n",
                        r, w, widths[w], acceptedAt[w], verifyAt[w], elapsedAt[w]);
        fprintf(stderr, "per_round_ms");
        for (double v : phase)
            fprintf(stderr, " %.6f", 1000 * v / rounds);
        fprintf(stderr, "\ngenerated_ids");
        for (size_t i = turnStart; i < ids.size(); i++)
            fprintf(stderr, " %d", ids[i]);
        fprintf(stderr, "\nvisible_ms");
        for (double x : times)
            fprintf(stderr, " %.7f", x);
        fprintf(stderr, "\n");
#ifdef QRAFT_DYNAMIC35
        lookupStore.report("turn");
#endif
        if (e.expertAudit) {
            int count = int(batchLog.size());
            int positions = std::accumulate(batchLog.begin(), batchLog.end(), 0);
            require(positions <= 4096 && (agent ? count >= rounds : count == rounds), "audit overflow");
            if (pageFile.is_open()) {
                if (!r)
                    pageFile.write(reinterpret_cast<const char *>(e.pageOrder.data()),
                                   e.pageOrder.size() * sizeof(int));
                pageFile.write(reinterpret_cast<const char *>(&positions), sizeof(positions));
                if (agent || splitPages) {
                    int batches[] = {count - rounds, rounds};
                    pageFile.write(reinterpret_cast<const char *>(batches), sizeof(batches));
                    pageFile.write(reinterpret_cast<const char *>(batchLog.data()), count);
                }
                vector<unsigned short> pages(positions * 512);
                for (int i = kvfifo::first; i < 10; ++i) {
                    int total;
                    CHECK(cudaMemcpy(&total, &e.kvTable(i)->total, sizeof(int), cudaMemcpyDeviceToHost));
                    int misses = total - lastMisses[i];
                    lastMisses[i] = total;
                    pageFile.write(reinterpret_cast<const char *>(&misses), sizeof(misses));
                    CHECK(cudaMemcpy(pages.data(), e.pageAudit + (i - kvfifo::first) * 4096 * 512,
                                     pages.size() * sizeof(unsigned short), cudaMemcpyDeviceToHost));
                    require(*std::max_element(pages.begin(), pages.end()) < cap / 4,
                            "invalid logical page");
                    pageFile.write(reinterpret_cast<const char *>(pages.data()),
                                   pages.size() * sizeof(unsigned short));
                }
                pageFile.flush();
                require(pageFile.good(), "page audit write");
                CHECK(cudaMemset(pageStorage.data, 255, pageStorage.size));
            }
            if (agent) {
                int header[] = {r,count-rounds,rounds};
                auditFile.write((const char *)header,sizeof(header));
            }
            auditFile.write((const char *)&count, 4);
            auditFile.write((const char *)batchLog.data(), count);
            vector<Byte> codes(positions * 8);
            vector<Directory> table(40);
            CHECK(cudaMemcpy(table.data(), model.directory, 40 * sizeof(Directory), cudaMemcpyDeviceToHost));
            for (int l = 0; l < 40; l++) {
                require(table[l].calls == positions, "audit calls");
                int record[] = {e.live[l].slots, e.live[l].bytes(), table[l].faults};
                auditFile.write((const char *)record, sizeof(record));
                CHECK(cudaMemcpy(codes.data(), e.expertAudit + l * 4096 * 8, codes.size(),
                                 cudaMemcpyDeviceToHost));
                auditFile.write((const char *)codes.data(), codes.size());
            }
            auditFile.flush();
            require(auditFile.good(), "expert audit write");
        }
        if (draws.is_open()) {
            // Replay the proposer after completion. Its mask reads only the
            // committed history strictly before each anchor. Never pass these
            // diagnostic records or future target IDs back into generation.
            e.sync();
            require(sampler.drawMass.size()==times.size(),"sample count");
            if (frontier>pendingDraft)
                draft.materialize(2048+pendingDraft-Prefix,frontier-pendingDraft);
            vector<proposal::bf> features(size_t(frontier-turnStart)*5*proposal::D);
            CHECK(cudaMemcpy(features.data(),draft.feature+size_t(2048+turnStart-Prefix)*5*proposal::D,
                             features.size()*2,cudaMemcpyDeviceToHost));
            std::mt19937 replay(16 + r);
            int replayRounds = 0, previous = -8;
            proposal::Result saved{};
            for(int i=turnStart; i<int(ids.size()); ++i) {
                VerifyPolicy::quantile(replay);
                bool allowed=i+8<=turnStart+Reserve;
                auto p=draft.next(ids[i],i-Prefix,nullptr,1,2);
                if (choices.is_open()) {
                    // Record only after finishing the turn. Keep the selector inputs,
                    // including the seven rows used by the BF16 vocabulary projection.
                    int row[] = {r, i-turnStart, ids[i], sampler.drawRank.at(i-turnStart)};
                    choices.write(reinterpret_cast<const char *>(row), sizeof(row));
                    choices.write(reinterpret_cast<const char *>(draft.answer->top), sizeof(draft.answer->top));
                    choices.write(reinterpret_cast<const char *>(draft.answer->hidden), sizeof(draft.answer->hidden));
                    vector<proposal::bf> head(7 * proposal::D);
                    CHECK(cudaMemcpy(head.data(), draft.scratch, head.size()*2, cudaMemcpyDeviceToHost));
                    choices.write(reinterpret_cast<const char *>(head.data()), head.size()*2);
                    require(choices.good(), "choice audit row");
                }
                int match=0;
                while(match<7 && i+1+match<int(ids.size()) && p[match]==ids[i+1+match]) ++match;
                int planned = allowed ? policy.schedule(draft.confidence, calibrated, replay,
                                                        replayRounds, i - turnStart) : 1;
                draws << r << ',' << i-turnStart << ',' << sampler.drawMass[i-turnStart] << ',' << match
                      << ',' << planned;
                for(double c:draft.confidence) draws << ',' << c;
                int j=i-turnStart, w=liveWidth[j];
                if (tailSkip && w) {
                    bool skip = allowed && skipFromTail(draft, saved, j - previous, ids[i],
                                                        sampler.drawMass[j], policy, calibrated,
                                                        replay, replayRounds, j);
                    require(skip == (w == -2), "replayed tail skip");
                    if (skip) {
                        require(liveKeep[j] == 1, "scalar acceptance");
                        ++replayRounds;
                    } else if (allowed) {
                        previous = j;
                        saved = *draft.answer;
                    }
                }
                if(w>0) {
                    ++replayRounds;
                    require(w==planned,"replayed live width");
                    require(liveKeep[j]==std::min(w,match+1),"replayed live acceptance");
                }
                uint64_t hash=14695981039346656037ull;
                if(i<frontier) {
                    auto bytes=reinterpret_cast<const unsigned char*>(features.data()+size_t(j)*5*proposal::D);
                    for(int k=0;k<10*proposal::D;++k) hash=(hash^bytes[k])*1099511628211ull;
                }
                draws << ',' << w << ',' << liveKeep[j] << ',' << hash;
                draws << '\n';
            }
            draws.flush();
            require(draws.good(),"draw diagnostic write");
            if (choices.is_open()) {
                choices.flush();
                require(choices.good(), "choice audit write");
            }
        }
        e.bankReport();
        std::cout << "\n";
        if (agent) {
            require(frontier == int(ids.size()) || frontier + 1 == int(ids.size()), "session frontier");
            std::cout.flush();
            fprintf(stderr, "agent_done=%d occupied=%zu frontier=%d\n", r, ids.size(), frontier);
            fflush(stderr);
            history = std::move(ids);
        }
    }
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "error %s\n", e.what());
    return 1;
}
