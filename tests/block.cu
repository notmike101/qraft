#include "../src/fixture.h"
#include <sstream>
// Optimistic cost of block verification. Teacher-forced continuations are
// test inputs only. No candidates are generated, sampled or counted as output.
#include <cuda_profiler_api.h>
static void rollbackTest(Engine &e, Checkpoint &cp, const vector<int> &seq, bool queued) {
    // Compare divergent suffixes, all rollback lengths and partial QSA
    // blocks with a clean sequence of single-position evaluations.
    Arena storage;
    storage.alloc(sizeof(VerifyJournal) + 256);
    e.journal = storage.get<VerifyJournal>(1);
    if (queued) {
        require(e.replayGraph && e.rotateState, "expected graph replay with rotating state");
        e.enableVerifyList();
    }
    const int vocab = 248320;
    auto state = std::make_unique<Recurrent>(), check = std::make_unique<Recurrent>();
    vector<float> target(vocab), after(vocab);
    int cases = 0;
    size_t low = ~size_t(0), total;
    vector<double> replay;
    long long forced = 0;
    for (int width : {1, 2, 3, 4, 6, 8}) {
        if (width == 1 ? !e.singleGateEnabled : !e.blockWidth(width))
            continue;
        auto checkPrefix = [&](int keep, bool alternate) {
            int offset = (keep + 1) % 4;
            auto branch = seq;
            int begin = 150000 + offset;
            branch[begin + keep] = (branch[begin + keep] + 13) % 248000;
            require(cp.restore(branch) == 150000, "reference restore");
            for (int p = 150000; p < begin + keep; p++)
                e.run(branch, p, 1, true);
            if (!queued)
                CHECK(cudaMemcpy(state.get(), e.state, sizeof(Recurrent), cudaMemcpyDeviceToHost));
            e.run(branch, begin + keep, 1, true);
            if (queued)
                CHECK(cudaMemcpy(state.get(), e.state, sizeof(Recurrent), cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(target.data(), e.verifyOutput, vocab * 4, cudaMemcpyDeviceToHost));
            require(cp.restore(seq) == 150000, "candidate restore");
            for (int p = 150000; p < begin; p++)
                e.run(seq, p, 1, true);
            if (e.overlapDown) {
                // Empty all test directories and restrict the visible slots to
                // the maximum simultaneous union. Leave actual plane strides
                // intact. Every expert in this block must come from backing.
                vector<Directory> empty(40);
                for (auto &d : empty) {
                    d.limit = 64;
                    std::fill_n(d.slot, 256, -1);
                }
                CHECK(cudaMemcpy(e.model.directory, empty.data(), sizeof(Directory) * 40,
                                 cudaMemcpyHostToDevice));
            }
            if (alternate) {
                // Start in the second bank, including single-position and
                // zero-commitment cases. Poison the first to detect stale reads.
                CHECK(cudaMemcpyAsync(e.journal->before.state, e.state->state, sizeof(Recurrent::state),
                                      cudaMemcpyDeviceToDevice, e.s));
                CHECK(cudaMemsetAsync(e.state->state, 255, sizeof(Recurrent::state), e.s));
                e.alternateState = true;
            }
            e.run(seq, begin, width, true);
            if (e.overlapDown) {
                vector<Directory> filled(40);
                CHECK(cudaMemcpy(filled.data(), e.model.directory, sizeof(Directory) * 40,
                                 cudaMemcpyDeviceToHost));
                for (int layer = 0; layer < 40; layer++) {
                    const auto &d = filled[layer];
                    require(d.count >= 8 && d.count <= width * 8 && d.count == d.loaded &&
                                d.faults == d.count && d.calls == width, "forced bank coverage");
                    auto &bank = e.live[layer];
                    // Compare every loaded slot, including the down projection.
                    vector<Byte> plane(std::max(bank.gate, bank.down));
                    for (int k = 0; k < d.count; k++) {
                        int id = d.missing[k];
                        require(id >= 0 && id < 256 && d.slot[id] == k, "forced slot mapping");
                        for (int p = 0; p < 3; p++) {
                            size_t len = p == 2 ? bank.down : bank.gate;
                            CHECK(cudaMemcpy(plane.data(), bank.base + bank.offset(p, bank.slots) + k * len,
                                             len, cudaMemcpyDeviceToHost));
                            require(!memcmp(plane.data(), bank.backing + bank.offset(p, 256) + id * len, len),
                                    "split plane mismatch");
                        }
                    }
                    forced += d.count;
                }
            }
            double start = now();
            if (width > 1) e.commitPrefix(keep);
            // Immediately reuse host staging, even before a draft could finish.
            // The next target graph is the first host wait in queued mode.
            if (queued)
                e.run(branch, begin + keep, 1, true);
            else
                e.sync();
            if (!queued && keep > 0 && keep < width)
                replay.push_back(1000 * (now() - start));
            if (e.rotateState)
                require(e.alternateState == (alternate != (width > 1 && keep > 0)), "state parity");
            CHECK(cudaMemcpy(check.get(), e.state, sizeof(Recurrent), cudaMemcpyDeviceToHost));
            if (e.alternateState)
                CHECK(cudaMemcpy(check->state, e.journal->before.state, sizeof(Recurrent::state),
                                 cudaMemcpyDeviceToHost));
            require(!memcmp(state.get(), check.get(), sizeof(Recurrent)), "replayed recurrent state mismatch");
            if (!queued)
                e.run(branch, begin + keep, 1, true);
            CHECK(cudaMemcpy(after.data(), e.verifyOutput, vocab * 4, cudaMemcpyDeviceToHost));
            require(!memcmp(target.data(), after.data(), vocab * 4), "divergent suffix logits");
            size_t free;
            CHECK(cudaMemGetInfo(&free, &total));
            low = std::min(free, low);
            require(free >= 640 * MiB, "rollback headroom");
            ++cases;
        };
        for (int trial = 0; trial < (e.rotateState ? 2 : 1); ++trial)
            for (int keep = width == 1 ? 1 : 0; keep <= width; ++keep)
                checkPrefix(keep, trial != 0);
    }
    std::sort(replay.begin(), replay.end());
    if (queued)
        printf("queued cases=%d post_branch_bytes=%zu divergent_logits=%d free=%zu\n",
               cases, sizeof(Recurrent), cases * vocab, low);
    else
        printf("exact cases=%d state_bytes=%zu divergent_logits=%d partial_median_ms=%.5f journal_bytes=%zu "
               "free=%zu\n",
               cases, sizeof(Recurrent), cases * vocab, replay[replay.size() / 2], sizeof(VerifyJournal), low);
    if (e.overlapDown)
        printf("verified forced loads=%lld plane comparisons=%lld\n", forced, 3 * forced);
    e.publishState();
    e.sync();
    e.journal = nullptr;
}
#ifdef Q4_STRIPED_GATE
static int stripeBlock(int argc, char **argv);
int main(int argc, char **argv) {
    int result = stripeBlock(argc, argv);
    if (!result) profileStripes();
    return result;
}
static int stripeBlock(int argc, char **argv) try {
#else
int main(int argc, char **argv) try {
#endif
    require(argc <= 2, "expected one block test mode");
    string option = argc == 2 ? argv[1] : "";
    auto suffix = [&](const string &end) {
        if (option.size() < end.size() || option.substr(option.size() - end.size()) != end)
            return false;
        option.resize(option.size() - end.size());
        return true;
    };
    bool profile = suffix("-profile") || option == "--profile4";
    bool rollback = suffix("-rollback");
    if (rollback && option == "-")
        option = "--pairs";
    bool masks = option == "--mask-routes", group = option == "--shared-group",
         both = option == "--both-experts";
    bool scales = option == "--warp-scales";
    bool laneUp = option == "--lane-up" || option == "--lane-both";
    bool laneDown = option == "--lane-down" || option == "--lane-both";
    bool singleOverlap = option == "--single-overlap";
    const bool vectorGate = option == "--vector-gate";
    const bool shortGate = vectorGate || option == "--short-gate";
    const bool directJournal = shortGate || option == "--direct-journal" || option == "--queued-journal";
    const bool queueReplay = (shortGate || option == "--queue-replay" || option == "--queued-journal") && rollback;
    const bool mixBatch = directJournal || queueReplay || option == "--mix-rows";
    const bool pleBatch = mixBatch || option == "--ple-rows";
    const bool rotateState = pleBatch || option == "--rotate-state";
    int coldGates = option == "--cold-gate" ? 1 : (option == "--cold-separate" || rotateState) ? 2 : 0;
    bool expertPanels = coldGates || option == "--expert-panels";
    bool scorePanel = expertPanels || option == "--score-panel";
    bool rowQ8 = scorePanel || option == "--row-q8";
    bool tileOutput = rowQ8 || option == "--tile-head";
    bool shiftGate = tileOutput || option == "--shift-gate";
    bool groupThree = shiftGate || option == "--group-three";
    bool tileNorm = groupThree || option == "--tile-norm";
    bool reductions = tileNorm || option == "--reductions";
    bool finishDown = reductions || option == "--finish-down";
    bool signedSix = finishDown || option == "--signed-six" || option == "--signed-down";
    bool biasGate = signedSix || option == "--bias-gate";
    bool laneMixer = biasGate || option == "--lane-mixer";
    bool multiRow = laneMixer || option == "--multi-row";
    bool interleave = multiRow || option == "--interleave-gate";
    bool pageFilter = interleave || option == "--page-filter";
    bool single = pageFilter || singleOverlap || option == "--single-gate";
    bool joint = single || option == "--single-ref" || option == "--joint-panels";
    bool byteGate = joint || option == "--byte-gate";
    bool mid = byteGate || option == "--mid-widths";
    bool splitFill = mid || option == "--split-fill";
    require(!splitFill || mid || rollback, "use --split-fill-rollback");
    bool dual = splitFill || laneUp || laneDown || scales || option == "--dual-gate";
    bool hcVec = dual || masks || group || both || option == "--hc-vec";
    bool speed = hcVec || option == "--fast-attn";
    bool panels = speed || option == "--panels";
    bool codes = panels || option == "--route-codes";
    bool router = codes || option == "--router";
    bool quad = router || option == "--quad";
    bool full = quad || option == "--full";
    int hc = option == "--hc" ? 1 : option == "--hc-up" || full ? 2 : 0;
    bool attention = full || option == "--qsa";
    bool vectors = option == "--vectors" || option == "--vector";
    bool down = attention || hc || vectors || option == "--down";
    bool pairs = down || option == "--pairs";
    bool heads = pairs || option == "--heads";
    bool compact = heads || option == "--compact";
    bool packed = compact || option == "--bank";
    bool paired = packed || option == "--paired";
    require(
        (option.empty() || paired || option == "--profile4") && (!rollback || pairs),
        "expected --paired, --bank, --compact, --heads, --pairs, --down, --vectors, --hc, "
        "--hc-up, --qsa, --mid-widths, --split-fill-rollback, --rotate-state, --ple-rows, --mix-rows, --direct-journal, --queued-journal-rollback, --lane-up, --lane-down, --lane-both, --warp-scales, --dual-gate, --mask-routes, --shared-group, --both-experts, --hc-vec, "
        "--fast-attn, --panels, "
        "--router, --route-codes, --quad or --full, "
        "optionally "
        "suffixed by "
        "-profile or "
        "-rollback");
    std::ifstream f("results/v2-control/log.txt");
    string line;
    vector<int> prompt, continuation;
    vector<vector<int>> samples;
    while (std::getline(f, line)) {
        std::istringstream input(line);
        string tag;
        input >> tag;
        int id;
        if (tag == "prompt_ids")
            while (input >> id)
                prompt.push_back(id);
        if (tag == "generated_ids") {
            samples.emplace_back();
            while (input >> id)
                samples.back().push_back(id);
            if (samples.size() == 1)
                continuation = samples[0];
        }
    }
    require(prompt.size() == 150000 && continuation.size() >= 256, "need the 150K target control");
    Weights w("C:/models/Qwen4-35B-A3B");
    constexpr int cap = 150512;
    // The diagnostic never prefills. Keep room for all 128 placement probes
    // plus graph instances for each width and both timing arms.
    const int chunk = 128;
    size_t extra = compact ? 24 * MiB : 0;
#ifdef Q4_STRIPED_GATE
    extra += 512 * MiB;
#endif
    // Allow for the two-bank journal and Nsight counters on both sides
    // of the width-six comparison. Keep the 640 MiB free-memory check.
    if (profile && coldGates == 2)
        extra += 256 * MiB;
    std::unique_ptr<HostWorkers> team;
    if (splitFill)
        team = std::make_unique<HostWorkers>(8);
    DeviceModel model(w, Engine::bytes(cap, chunk) + Checkpoint::budget + 210 * MiB + extra, -1, false, true,
                      compact ? 210 * MiB : 0, compact, false, team.get(), splitFill, 12, cap, splitFill);
    Arena temp;
    temp.alloc(compact ? 20 * MiB : 210 * MiB);
    prefill.staging = compact ? model.poolBase + model.poolSize : temp.data;
    model.pack(prefill.staging);
    if (heads)
        model.packOutput(prefill.staging);
    prefill.packed = true;
    prefill.expertMatrix = true;
    Engine e(model, cap, chunk, true);
    e.blockSelect = e.bankMode = e.fusedHc = e.fusedExperts = e.wide = e.directKernels = e.tileKV = true;
    if (attention) {
        e.enableOverlap();
        e.regSelect = e.prepIndex = true;
    }
    e.decay = .999f;
    e.headLayout = heads;
    if (packed) {
        e.bankLayout = e.combined = e.jointExpert = e.oneStep = e.narrow = true;
        e.loadPrior("results/v4-answers/routing.bin");
    }
    if (compact)
        e.loadKV("results/v4-qprobe/prior.bin");
    Checkpoint cp(e, nullptr, false);
    fixture(cp, prompt, "results/prefix-150000.bin", true);
    e.midWidths = mid;
    e.byteGate = byteGate;
    e.jointPanels = joint;
    e.singleGateEnabled = single;
    e.singleOverlap = singleOverlap;
    e.multiRow = multiRow;
    e.interleaveGate = interleave;
    e.pageFilter = pageFilter;
    e.codes = e.relocate = codes;
    e.enterDecode();
    if (single || option == "--single-ref") {
        e.special = e.shareSM = e.filter = e.bins = e.slim = true;
        e.vecMixer = e.pairedMix = true;
        e.enableMixer();
    }
    e.verifyOutput = (F)temp.data;
    auto seq = prompt;
    seq.insert(seq.end(), continuation.begin(), continuation.begin() + 256);
    constexpr int size = 248320;
    vector<float> expected(size * 16), check(size * 16);
    auto select = [&](bool fast) {
        fast = fast || mid;
        e.variant = fast;
        e.verifyPairs = pairs && (down || fast);
        e.verifyDown = down && (fast || vectors || hc || attention);
        e.blockOverlap = attention && (fast || quad);
        e.quadRoutes = quad && (router || fast);
        e.blockRouter = router && (panels || fast);
        prefill.panels = panels && (speed || fast);
        e.fastAttention = speed && (hcVec || fast);
        e.overlapDown = splitFill && fast;
        e.laneUp = laneUp && fast;
        e.laneDown = laneDown && fast;
        e.dualGate = laneUp || laneDown || scales || (dual && fast);
        e.warpScales = scales && fast;
        e.hcVectors = hcVec && (dual || masks || group || both || fast);
        e.maskRoutes = dual || ((masks || both) && fast);
        e.sharedGroup = (group || both) && fast;
        e.replayGraph = full;
        e.rotateState = rotateState;
        e.pleBatch = pleBatch;
        e.mixBatch = mixBatch;
        e.directJournal = directJournal && fast;
        e.blockHc = (fast || quad) ? hc : 0;
        e.vectorHead = vectors || hc || attention;
        e.vectorExperts = vectors && fast;
        e.groupScores = heads && (fast || pairs);
        prefill.verifyScratch = (fast || pairs) ? reinterpret_cast<float4 *>(temp.data + 16 * MiB) : nullptr;
    };
    vector<float> beforeLanes;
    if (laneMixer) {
        select(true);
        require(mid && e.vecMixer && e.fuseMixer, "lane mixer verification options");
        // Use a distinct graph key before changing the Q8 layout in place.
        if (!rollback) {
            e.variant = false;
            beforeLanes.resize(size * 24);
            require(cp.restore(seq) == 150000, "original scalar restore");
            for (int i = 0; i < 24; ++i) {
                e.run(seq, 150000 + i, 1, true);
                CHECK(cudaMemcpy(beforeLanes.data() + i * size, e.verifyOutput, size * sizeof(float),
                                 cudaMemcpyDeviceToHost));
            }
        }
        e.fuseMixer = false;
        e.packLaneMixer();
        e.biasGate = biasGate;
        if(signedSix) {
            // Keep the original scalar reference above. Recode its resident
            // slots on the GPU, then rebuild immutable miss backing on the CPU.
            CHECK(cudaDeviceSynchronize());
            int planes=0;
            for(int l=0;l<40;l++) {
                auto bank=e.live[l];
                if(bank.down!=860160) continue;
                auto src=w.a.tensors.at("blk."+std::to_string(l)+".ffn_down_exps.weight").host;
                auto dest=const_cast<Byte *>(bank.backing)+bank.offset(2,256);
                team->run(size_t(256)*128,[&](size_t lo,size_t hi){
                    packSignedSix(dest+lo*6720,src+lo*6720,hi-lo);
                });
                recodeSix<32><<<bank.slots*512,256,0,e.s>>>(bank.base+bank.offset(2,bank.slots));
                planes++;
            }
            e.sync();
            require(planes==24,"Q6 planes");
            model.signedSix=true;
            e.finishGate=e.finishPanel=reductions;
            e.tileNorm=tileNorm;
            e.groupThree=groupThree;
            e.shiftGate=shiftGate;
            e.shortGate=shortGate;
            e.vectorGate=vectorGate;
            e.tileOutput=tileOutput;
            e.rowQ8=rowQ8;
            e.scorePanel=scorePanel;
            e.panelDownEnabled=e.routePanelEnabled=expertPanels;
            e.coldGates=coldGates;
            e.finishDown=finishDown;
            if(finishDown || option=="--signed-six") e.packSignedOutput();
            printf("signed_six planes=%d head=%d\n",planes,int(e.signedOutput));
        }
        e.enableMixer();
    }
    if (mid && !rollback) {
        select(true);
#ifdef Q4_TILE_BENCH
        Arena records;
        records.alloc(sizeof(GateRows)*40);
        recorded = reinterpret_cast<GateRows *>(records.data);
#ifdef Q4_STRIPED_GATE
        require(expertPanels && !coldGates, "striped replay requires --expert-panels");
        for (int offset : {24, 96}) for (int b : {2,4,6,8}) {
            if (profile && b != 2 && b != 8) continue;
#elif defined(Q4_SHORT_GATE)
        require(expertPanels && !coldGates, "short replay requires --expert-panels");
        for (int offset : {24, 96}) for (int b : {1,2,3}) {
            if (profile && b != 3) continue;
#elif defined(Q4_SINGLE_TILES)
        for (int offset : {24, 96, 168}) for (int b : {1}) {
#else
        for (int offset : {24, 96}) for (int b : {2,3,4,6,8}) {
#ifdef Q4_WIDE_GATE
            require(groupThree, "wide gate screen requires --group-three");
            if (b < 4 || (profile && b != 8)) continue;
#else
            if (profile && b!=6) continue;
#endif
#endif
            require(cp.restore(seq)==150000,"gate replay restore");
            for (int pos=0;pos<offset;pos+=8) e.run(seq,150000+pos,8,true);
            e.run(seq,150000+offset,b,true);
            e.sync();
            measureGates(b,offset,profile ? 0 : -1);
#ifdef Q4_STRIPED_GATE
            if (profile && b==2) continue;
#endif
            if(profile) return 0;
        }
        return 0;
#endif
        // 24 is divisible by every width. Compare each target row before
        // measuring any batch cost. Restore the original state for each pass.
        Arena bankStorage;
        if (rotateState) {
            bankStorage.alloc(sizeof(VerifyJournal) + 256);
            e.journal = bankStorage.get<VerifyJournal>(1);
        }
        vector<float> gold(size * 24), values(size * 24);
        for (int width : {1, 2, 3, 4, 6, 8}) {
            require(cp.restore(seq) == 150000, "mid restore");
            for (int i = 0; i < 24; i += width) {
                e.run(seq, 150000 + i, width, true);
                if (rotateState && width > 1) e.commitPrefix(width);
                CHECK(cudaMemcpy(values.data() + i * size, e.verifyOutput, width * size * sizeof(float),
                                 cudaMemcpyDeviceToHost));
            }
            if (laneMixer)
                require(!memcmp(beforeLanes.data(), values.data(), values.size()*sizeof(float)),
                        "lane layout altered target logits");
            if (width == 1)
                gold = values;
            require(!memcmp(values.data(), gold.data(), values.size() * sizeof(float)), "intermediate width logits");
            printf("exact width=%d logits=%zu\n", width, values.size());
        }
        size_t free, total;
        CHECK(cudaMemGetInfo(&free, &total));
        require(free >= 640 * MiB, "intermediate graph headroom");
        printf("free=%zu\n", free);
        // Reverse direction on alternate passes. Skip the first traversal.
        constexpr int widths[] = {1, 2, 3, 4, 6, 8};
        for (int pass = -1; pass < 6; pass++)
            for (int index = 0; index < 6; index++) {
                int width = widths[(pass & 1) ? 5 - index : index];
                if (profile && width != 6)
                    continue;
                require(cp.restore(seq) == 150000, "mid restore");
                double start = now();
                for (int i = 0; i < 96; i += width) {
                    if (profile && i == 72)
                        CHECK(cudaProfilerStart());
                    e.run(seq, 150000 + i, width, true);
                    if (rotateState && width > 1) e.commitPrefix(width);
                    if (profile && i == 72) {
                        e.sync();
                        CHECK(cudaProfilerStop());
                        return 0;
                    }
                }
                e.sync();
                printf("pass=%d width=%d ms=%.6f\n", pass, width, (now()-start)*1000*width/96);
                fflush(stdout);
            }
        return 0;
    }
    if (rollback) {
        select(true);
        rollbackTest(e, cp, seq, queueReplay);
        return 0;
    }
    for (int b : {1, 2, 4, 8}) {
        for (int arm = 0; arm < (paired && b > 1 ? 2 : 1); ++arm) {
            select(arm != 0);
            require(cp.restore(seq) == 150000, "no prefix");
            for (int i = 0; i < 16; i += b) {
                e.run(seq, 150000 + i, b, true);
                CHECK(
                    cudaMemcpy(check.data() + size * i, e.verifyOutput, b * size * 4, cudaMemcpyDeviceToHost));
            }
            if (b == 1)
                expected = check;
            require(!memcmp(expected.data(), check.data(), size * 16 * 4),
                    "block verification changed target logits");
            printf("exact b=%d logits=%d arm=%d\n", b, size * 16, arm);
        }
    }
    if (paired || profile) {
        size_t freeBytes, totalBytes;
        CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));
        fprintf(stderr, "verify_free=%zu\n", freeBytes);
        require(freeBytes >= 640 * MiB, "verifier headroom");
        require(cp.restore(seq) == 150000, "warm restore");
        select(true);
        for (int i = 0; i < 256; i += 4)
            e.run(seq, 150000 + i, 4, true);
        e.sync();
        e.bankReport();
        for (int b : {4, 8, 2}) {
            for (int arm : {0, 1, 1, 0, 0, 1, 1, 0}) {
                select(profile || arm);
                require(cp.restore(seq) == 150000, "restore");
                double start = now();
                for (int i = 0; i < 256; i += b) {
                    if (profile && i == 128)
                        CHECK(cudaProfilerStart());
                    e.run(seq, 150000 + i, b, true);
                    if (profile && i == 128) {
                        e.sync();
                        CHECK(cudaProfilerStop());
                        return 0;
                    }
                }
                e.sync();
                printf("width=%d arm=%d ms=%.5f\n", b, arm, (now() - start) * 1000 * b / 256);
                fflush(stdout);
                e.bankReport();
            }
        }
        return 0;
    }
    // Warm weights with the whole continuation, then alternate measurement order.
    for (int b : {1, 1, 2, 4, 8, 8, 4, 2, 1}) {
        require(cp.restore(seq) == 150000, "no prefix");
        double start = now();
        for (int i = 0; i < 256; i += b)
            e.run(seq, 150000 + i, b, true);
        double elapsed = now() - start;
        printf("verify_only b=%d ms_per_block=%.4f required_committed_for_150=%.3f\n", b,
               elapsed * 1000 * b / 256, elapsed * 150 * b / 256);
        fflush(stdout);
        e.bankReport();
    }
    // Diagnostic only. How long would a hypothetical drafter that
    // always predicts the exact target argmax follow the sampled paths?
    // Evaluate the actual sequence and compare next-token logits.
    for (const auto &sample : samples) {
        require(cp.restore(prompt) == 150000, "no checkpoint");
        seq = prompt;
        seq.insert(seq.end(), sample.begin(), sample.end());
        vector<int> top(sample.size());
        for (int i = 0; i < int(sample.size()); i += 8) {
            int b = std::min(8, int(sample.size()) - i);
            e.run(seq, 150000 + i, b, true);
            for (int j = 0; j < b; j++)
                top[i + j] = e.greedy(e.verifyOutput + j * size);
        }
        printf("argmax_agreement ");
        for (int i = 0; i < int(sample.size()) - 1; i++)
            printf("%d", top[i] == sample[i + 1]);
        printf("\n");
        for (int width : {2, 4, 8}) {
            int rounds = 0, accepted = 0;
            for (int i = 0; i < int(sample.size()) - 1;) {
                int j = 1;
                while (j < width && i + j < int(sample.size()) && top[i + j - 1] == sample[i + j])
                    j++;
                accepted += j - 1;
                rounds++;
                i += j;
            }
            printf("target_greedy width=%d matched=%d rounds=%d mean=%.4f\n", width, accepted, rounds,
                   double(sample.size() - 1) / rounds);
        }
    }
    return 0;
} catch (const std::exception &err) {
    fprintf(stderr, "error %s\n", err.what());
    return 1;
}
