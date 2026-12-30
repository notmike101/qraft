#include "fixture.h"
#include "benchmark_prompt.h"
#include "streams.h"
#include <numeric>
#include <random>
#include <iomanip>
#include <optional>
#include <cuda_profiler_api.h>
struct Options {
    vector<string> peers;
    int profileStart = 3;
    float decay = .985f;
    bool wide = false, special = false, combined = false, headLayout = false;
    bool directKernels = false;
    bool mixedTaps = false;
    bool splitTiles = false;
    bool slim = false, earlyGraph = false, bins = false, narrowList = false, stripes = false, shareSM = false,
         probeIndex = false, poolRank = false, answerCounts = false, pairedMix = false, shortKeys = false,
         denseScatter = false, scatter = false, vecMixer = false, codes = false, gatherKV = false,
         prepIndex = false, groupScores = false, relocate = false, scoreTiles = false, narrow = false,
         square = false, directIO = false, timedGraph = false, warpMix = false, jointExpert = false,
         oneStep = false, compactRouter = false, phase = false, tiles = false, pooled = false, filter = false,
         fuseMixer = false, bankLayout = false, warmMixer = false, queryReuse = false;
    bool overlap = false, regSelect = false, pipeline = false, graphIO = false, overlay = false;
    bool tileKV = false;
    bool fusedHc = false, fusedExperts = false;
    string root = "C:/models/Qwen4-35B-A3B",
           prompt = "Write a Python function to square an integer. Output only code.", dump, trace, pair,
           corpus, taps, locality, readFixture, writeFixture, saveRouting, prior, kvPrior;
    int extend = 0, streams = 1, anchor = 0, depth = 0, occupied = 0, cap = 1024, batch = 1, n = 32, runs = 1,
        offload = -1, seed = 17;
    bool gather = false, warpSelect = false, mapped = false, argmax = false, q8draft = false, grouped = false,
         cpuCache = false, branch = false, reuse = false, stage = false, graph = false, sample = false,
         profile = false, tokenize = false, compact = false, expertMatrix = false, packed = false,
         blockSelect = false, matrix = false, sweep = false, resident = false;
    bool legacySampling=false, modelSampling=false, explicitSampling=false;
    string effort="high";
    qraft_generation::Sampling settings;
    std::optional<double> temperature, topP, minP, presence, repetition;
    std::optional<int> topK;
    Options(int argc, char **argv) {
        const std::map<string, bool *> tuning = {{"--pack-head", &headLayout},
                                                 {"--specialize", &special},
                                                 {"--combine-up", &combined},
                                                 {"--wide", &wide},
                                                 {"--direct-k", &directKernels},
                                                 {"--graph-io", &graphIO},
                                                 {"--pack-bank", &bankLayout},
                                                 {"--direct-io", &directIO},
                                                 {"--timed-graph", &timedGraph},
                                                 {"--warp-mix", &warpMix},
                                                 {"--joint", &jointExpert},
                                                 {"--one-step", &oneStep},
                                                 {"--compact-router", &compactRouter},
                                                 {"--phase", &phase},
                                                 {"--vec-mixer", &vecMixer},
                                                 {"--codes", &codes},
                                                 {"--gather-kv", &gatherKV},
                                                 {"--prep-index", &prepIndex},
                                                 {"--group-scores", &groupScores},
                                                 {"--relocate", &relocate},
                                                 {"--score-tiles", &scoreTiles},
                                                 {"--narrow", &narrow},
                                                 {"--square", &square},
                                                 {"--share-sm", &shareSM},
                                                 {"--probe-index", &probeIndex},
                                                 {"--pool-rank", &poolRank},
                                                 {"--answer-counts", &answerCounts},
                                                 {"--paired-mix", &pairedMix},
                                                 {"--short-keys", &shortKeys},
                                                 {"--slim", &slim},
                                                 {"--early-graph", &earlyGraph},
                                                 {"--bins", &bins},
                                                 {"--narrow-list", &narrowList},
                                                 {"--mixed-taps", &mixedTaps},
                                                 {"--split-tiles", &splitTiles},
                                                 {"--stripes", &stripes},
                                                 {"--dense-scatter", &denseScatter},
                                                 {"--scatter", &scatter},
                                                 {"--tiles", &tiles},
                                                 {"--pool", &pooled},
                                                 {"--filter", &filter},
                                                 {"--mixer", &fuseMixer}};
        for (int i = 1; i < argc; i++) {
            string key = argv[i];
            if (auto flag = tuning.find(key); flag != tuning.end()) {
                *flag->second = true;
                continue;
            }
            auto arg = [&]() {
                require(i + 1 < argc, "missing " + key);
                return string(argv[++i]);
            };
            if (key == "--root")
                root = arg();
            else if (key == "--prompt")
                prompt = arg();
            else if (key == "--file") {
                std::ifstream f(arg(), std::ios::binary);
                require(f.good(), "prompt file");
                prompt.assign(std::istreambuf_iterator<char>(f), {});
            } else if (key == "--corpus")
                corpus = arg();
            else if (key == "--bench-taps")
                taps = arg();
            else if (key == "--locality")
                locality = arg();
            else if (key == "--save-routing")
                saveRouting = arg();
            else if (key == "--kv-prior")
                kvPrior = arg();
            else if (key == "--routing-prior")
                prior = arg();
            else if (key == "--bench-save")
                writeFixture = arg();
            else if (key == "--bench-load")
                readFixture = arg();
            else if (key == "--extend")
                extend = std::stoi(arg());
            else if (key == "--pair")
                pair = arg();
            else if (key == "--occupied")
                occupied = std::stoi(arg());
            else if (key == "--cache-decay")
                decay = std::stof(arg());
            else if (key == "--warm-mixer")
                warmMixer = true;
            else if (key == "--query-reuse")
                queryReuse = true;
            else if (key == "--overlay")
                overlay = true;
            else if (key == "--pipeline")
                pipeline = true;
            else if (key == "--reg-select")
                regSelect = true;
            else if (key == "--overlap")
                overlap = true;
            else if (key == "--tile-kv")
                tileKV = true;
            else if (key == "--fuse-hc")
                fusedHc = true;
            else if (key == "--fuse-experts")
                fusedExperts = true;
            else if (key == "--pack")
                packed = true;
            else if (key == "--block-select")
                blockSelect = true;
            else if (key == "--expert-matrix")
                expertMatrix = true;
            else if (key == "--matrix")
                matrix = true;
            else if (key == "--sweep")
                sweep = true;
            else if (key == "--resident")
                resident = true;
            else if (key == "--gather")
                gather = true;
            else if (key == "--warp-select")
                warpSelect = true;
            else if (key == "--mapped")
                mapped = true;
            else if (key == "--argmax")
                argmax = true;
            else if (key == "--q8-draft")
                q8draft = true;
            else if (key == "--grouped")
                grouped = true;
            else if (key == "--peer")
                peers.push_back(arg());
            else if (key == "--streams")
                streams = std::stoi(arg());
            else if (key == "--anchor")
                anchor = std::stoi(arg());
            else if (key == "--cpu-cache")
                cpuCache = true;
            else if (key == "--branch-test")
                branch = true;
            else if (key == "--mtp")
                depth = std::stoi(arg());
            else if (key == "--ctx")
                cap = std::stoi(arg());
            else if (key == "--chunk")
                batch = std::stoi(arg());
            else if (key == "--tokens")
                n = std::stoi(arg());
            else if (key == "--runs")
                runs = std::stoi(arg());
            else if (key == "--host")
                offload = std::stoi(arg());
            else if (key == "--seed")
                seed = std::stoi(arg());
            else if (key == "--trace")
                trace = arg();
            else if (key == "--dump")
                dump = arg();
            else if (key == "--reuse")
                reuse = true;
            else if (key == "--stage")
                stage = true;
            else if (key == "--graph")
                graph = true;
            else if (key == "--legacy-sampling")
                legacySampling=true;
            else if (key == "--reasoning-effort") { effort=arg(); explicitSampling=true; }
            else if (key == "--temperature") { temperature=qraft_generation::parseDouble(arg()); explicitSampling=true; }
            else if (key == "--top-p") { topP=qraft_generation::parseDouble(arg()); explicitSampling=true; }
            else if (key == "--top-k") { topK=qraft_generation::parseTopK(arg()); explicitSampling=true; }
            else if (key == "--min-p") { minP=qraft_generation::parseDouble(arg()); explicitSampling=true; }
            else if (key == "--presence-penalty") { presence=qraft_generation::parseDouble(arg()); explicitSampling=true; }
            else if (key == "--repetition-penalty") { repetition=qraft_generation::parseDouble(arg()); explicitSampling=true; }
            else if (key == "--compact-sample")
                compact = true;
            else if (key == "--sample")
                sample = true;
            else if (key == "--profile-start")
                profileStart = std::stoi(arg());
            else if (key == "--profile")
                profile = true;
            else if (key == "--tokenize")
                tokenize = true;
            else
                throw std::runtime_error("unknown " + key);
        }
        // Diagnostic / frozen benchmark modes retain their historical sampler and chat tokens.
        bool benchmark=occupied || streams>1 || anchor || depth || runs>1 || !pair.empty() || compact ||
                       profile || tokenize || !dump.empty() || !trace.empty() || argmax ||
                       !writeFixture.empty() || !readFixture.empty() || !saveRouting.empty() || graphIO;
        require(!explicitSampling || (!legacySampling && !occupied && streams==1 && !anchor && !depth &&
                                       runs==1 && pair.empty() && !compact && !graphIO && !argmax),
                "model sampling is supported for fresh scalar chat; use legacy sampling for benchmark modes");
        modelSampling=!legacySampling && (explicitSampling || !benchmark);
        if (modelSampling) {
            settings=qraft_generation::preset(effort);
            if (temperature) settings.temperature=*temperature;
            if (topP) settings.topP=*topP;
            if (topK) settings.topK=*topK;
            if (minP) settings.minP=*minP;
            if (presence) settings.presence=*presence;
            if (repetition) settings.repetition=*repetition;
            require(qraft_generation::validSampling(settings),"invalid sampling settings");
            sample=settings.temperature!=0;
        }
        require(locality.empty() || (occupied == 150000 && n <= 512 && !readFixture.empty()),
                "routing trace requires the 150K benchmark fixture");
        if (!readFixture.empty() || !writeFixture.empty())
            require((readFixture.empty() != writeFixture.empty()) && (writeFixture.empty() || resident) &&
                        anchor == -1 && occupied && !depth && streams == 1 && !extend && !branch && !cpuCache &&
                        pair.empty() && root == "C:/models/Qwen4-35B-A3B" && trace.empty(),
                    "benchmark fixture settings");
        require(!answerCounts || (!saveRouting.empty() && decay == 1.f && anchor == -1 && streams == 1 &&
                                  !occupied && !depth && writeFixture.empty()),
                "answer-counts requires fresh input, save-routing, anchor -1 and cache-decay 1");
        require(saveRouting.empty() ||
                    (pooled && prior.empty() && (runs == 1 || answerCounts) && readFixture.empty() && !branch &&
                     !extend && !std::filesystem::exists(saveRouting)),
                "save-routing needs a fresh request and a new file");
        require(prior.empty() || pooled, "routing-prior needs pool");
        require(!graphIO || (graph && compact && sample && dump.empty() && resident),
                "graph-io requires graph, resident and compact sampling");
        require(decay > 0 && decay <= 1, "invalid expert cache decay");
        require(!wide || (fusedHc && resident), "wide requires fuse-hc and resident");
        require(!overlap || (blockSelect && streams == 1), "overlap needs block-select and a single stream");
        require(!directKernels || fusedExperts, "direct-k requires fuse-experts");
        require((!fusedHc || packed) && (!fusedExperts || (resident && packed)),
                "fusion requires packed Q8 and resident experts");
        require(!expertMatrix || grouped, "expert-matrix requires grouped");
        require(!packed || (stage && streams == 1 && !depth && pair.empty() && !matrix),
                "pack needs stage and single target");
        require(!(sweep || resident) || (stage && streams == 1 && !depth && !mapped && pair.empty() &&
                                         trace.empty() && batch >= 64),
                "sweep/resident need single target, stage and chunk >=64");
        require(!extend || (occupied > 0 && extend > occupied && extend <= cap - n && anchor > 0 && runs >= 2 &&
                            !branch),
                "invalid extension");
        require((!gather && pair != "gather") || (stage && streams == 1 && pair != "stage"),
                "gather requires single-stream staging");
        require(pair.empty() ||
                    ((pair == "gather" || pair == "select" || pair == "graph" || pair == "reuse" ||
                      pair == "grouped" || pair == "stage" || pair == "mapped" || pair == "argmax") &&
                     streams == 1 && runs >= 6 && (!anchor || pair == "select" || pair == "gather") && !depth &&
                     (extend ? (runs >= 12 && runs % 4 == 0) : runs % 2 == 0)),
                "invalid paired run");
        require(peers.empty() || (int(peers.size()) + 1 == streams && !occupied),
                "one --peer per additional stream");
        require(streams == 1 || ((streams == 2 || streams == 4) && !sample && !depth && !anchor &&
                                 trace.empty() && !profile && !grouped),
                "batch supports fresh greedy target");
        require((!q8draft || depth > 0) && depth >= 0 && depth <= 4 && (!depth || batch > depth) && cap > 0 &&
                    cap <= 1048576 && batch >= 1 && batch <= 512 && n >= 1 && n <= cap && runs >= 1 &&
                    offload >= -1 && offload <= 12,
                "invalid settings");
    }
};
#include "sampling.h"
int main(int argc, char **argv) try {
    const double start = now();
    Options o(argc, argv);
    if (o.modelSampling) qraft_generation::report(o.effort,o.settings);
    nvtxRangePushA("load");
    Weights w(o.root);
    std::unique_ptr<GGUF> external;
    if (o.q8draft) {
        external = std::make_unique<GGUF>(o.root + "/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf");
        w.substituteDraft(*external);
    }
    Tokenizer tok(w.a);
    nvtxRangePop();
    nvtxRangePushA("tokenization");
    auto encode = [&]() {
        if (o.modelSampling) return tok.modelChat({{"user",o.prompt,{}}},o.effort);
        return benchmarkPrompt(tok,o.occupied,o.cap,o.prompt,o.corpus);
    };
    vector<int> prompt = encode();
    nvtxRangePop();
    std::cerr << "prompt_ids";
    for (int x : prompt)
        std::cerr << " " << x;
    std::cerr << "\n";
    if (o.tokenize)
        return 0;
    int len = int(prompt.size());
    require(len + o.n <= o.cap, "prompt plus generation exceeds capacity");
    if (o.anchor == -1)
        o.anchor = len;
    require(o.anchor >= 0 && o.anchor <= len &&
                (!o.branch || (o.anchor > 0 && o.anchor < len - 10 && o.runs >= 4)),
            "checkpoint position");
    nvtxRangePushA("load weights");
    require(!o.mixedTaps || !o.taps.empty(), "mixed-taps requires bench-taps");
    require(o.taps.empty() || (o.occupied == 150000 && o.n <= 512 && o.readFixture.empty() && !o.depth &&
                               !o.branch && o.streams == 1 && o.anchor == len),
            "feature diagnostic requires fresh 150K");
    require(!o.probeIndex || (o.taps.empty() && o.occupied == 0 && len >= 2052 && o.n <= 512 &&
                              o.anchor == len && o.streams == 1 && !o.depth && !o.branch && o.pooled &&
                              !o.dump.empty() && !std::filesystem::exists(o.dump + ".index0")),
            "probe-index requires one fresh calibration prompt, anchor -1, dump and at most 512 output tokens");
    bool kv = !o.kvPrior.empty();
    require(!kv || (o.anchor == len && len == 150000 && o.cap == 150512 && o.batch == 256 && o.n <= 512 &&
                    o.phase && o.overlap && o.streams == 1 && !o.depth && !o.extend && o.locality.empty() &&
                    o.writeFixture.empty() && !o.branch && o.pair.empty() && !o.probeIndex && o.trace.empty()),
            "kv-prior requires a fixed 150000 + 512 prefix, phase, overlap, chunk 256, anchor -1 and "
            "single-stream decode");
    size_t probeBytes = o.probeIndex ? 1024 * 10 * 512 * 4 : 0;
    size_t tapBytes = o.taps.empty() ? 0 : 2560 * 10240 * 2;
    size_t history = o.locality.empty() ? 0 : 512 * historyWidth * sizeof(int);
    size_t temp = (o.stage || o.pair == "stage") ? 210 * MiB : 0;
    size_t extra = o.depth ? Draft::bytes(o.batch, o.depth) : 0;
    if (o.anchor && !o.cpuCache)
        extra += Checkpoint::budget;
    require(!o.overlay || (o.stage && o.resident), "overlay requires staging and residency");
    require(!o.phase || (o.overlay && o.pooled), "phase requires overlay and pool");
    require(!o.tiles || o.expertMatrix, "tiles requires expert-matrix");
    // Router tensors in this GGUF were widened exactly from BF16. Validate
    // every discarded bit before changing the in-memory representation.
    vector<vector<unsigned short>> routerStorage;
    if (o.compactRouter) {
        require(o.fusedExperts && o.resident, "compact-router requires fused resident experts");
        for (int l = 0; l < 40; l++) {
            auto &t = w.a.tensors.at("blk." + std::to_string(l) + ".ffn_gate_inp.weight");
            require(t.type == F32 && t.cols == 2048 && t.rows == 256 && t.bytes == 2048 * 256 * 4,
                    "router format");
            const unsigned *raw = (const unsigned *)t.host;
            auto &dst = routerStorage.emplace_back(2048 * 256);
            for (size_t i = 0; i < dst.size(); i++) {
                if (raw[i] & 65535)
                    throw std::runtime_error("router has nonzero low bits, omit --compact-router");
                dst[i] = (unsigned short)(raw[i] >> 16);
            }
            t.host = (const Byte *)dst.data();
            t.type = BF;
            t.bytes /= 2;
        }
    }
    size_t strip = o.phase ? Engine::stripBytes(o.cap, o.batch) : 0;
    DeviceModel model(w,
                      (o.phase ? Engine::stripBytes(o.cap, 2) : 0) +
                          o.streams * Engine::bytes(o.cap, o.batch, o.depth > 0) + temp + extra + history +
                          tapBytes + probeBytes + (kv ? sizeof(kvfifo::Directory) * kvfifo::count : 0),
                      o.offload, o.depth > 0, o.sweep || o.resident, o.overlay ? temp + strip : 0, kv);
    Arena tmp;
    tmp.alloc(o.overlay ? 0 : temp);
    auto staging = o.overlay ? model.poolBase + model.poolSize : tmp.data;
    if (o.packed)
        model.pack(staging);
    require(!o.headLayout || (o.packed && o.resident), "head layout requires packed and resident");
    if (o.headLayout)
        model.packOutput(staging);
    require(!o.square || o.packed, "square needs pack");
    prefill.square = o.square;
    require(!o.denseScatter || o.square, "dense-scatter requires square");
    require(!o.stripes || o.denseScatter, "stripes requires dense-scatter");
    require(!o.splitTiles || o.scatter, "split-tiles requires scatter");
    prefill.splitTiles = o.splitTiles;
    prefill.stripes = o.stripes;
    prefill.denseScatter = o.denseScatter;
    require(!o.scatter || o.tiles, "scatter requires tiles");
    prefill.scatter = o.scatter;
    prefill.tiles = o.tiles;
    prefill.packed = o.packed;
    prefill.expertMatrix = o.expertMatrix;
    prefill.matrix = o.matrix;
    prefill.reuse = o.reuse;
    prefill.staging = staging;
    prefill.gather = o.gather;
    if (o.streams > 1) {
        nvtxRangePop();
        fprintf(stderr, "weight_load_ms=%.3f batch_preencoded=1\n", (now() - start) * 1000);
        vector<vector<int>> prompts(o.streams, prompt);
        for (size_t i = 0; i < o.peers.size(); i++) {
            auto &ids = prompts[i + 1];
            ids = tok.chat(o.peers[i]);
            std::cerr << "peer_ids " << i + 1;
            for (int id : ids)
                std::cerr << " " << id;
            std::cerr << "\n";
        }
        lowBatch(model, tok, prompts, o.cap, o.batch, o.graph, o.n, o.runs);
        return 0;
    }
    Arena shortlistBuffer;
    Engine engine(model, o.cap, o.batch, o.graph, o.depth > 0);
    Arena probeBuffer;
    if (probeBytes) {
        probeBuffer.alloc(probeBytes);
        engine.indexProbes = probeBuffer.get<float>(1024 * 10 * 512);
        engine.probePrompt = len;
    }
    Arena tapBuffer;
    if (tapBytes) {
        tapBuffer.alloc(tapBytes);
        engine.mixedTaps = o.mixedTaps;
        engine.features = tapBuffer.get<__nv_bfloat16>(2560 * 10240);
    }
    Arena historyBuffer;
    if (history) {
        historyBuffer.alloc(history);
        engine.locality = historyBuffer.get<int>(512 * historyWidth);
    }
    engine.decay = o.decay;
    require(!(o.special || o.combined) || (o.directKernels && o.wide),
            "decode specialization needs wide and direct-k");
    engine.headLayout = o.headLayout;
    require(!o.warmMixer || o.wide, "warm-mixer requires wide");
    require(!o.bankLayout || o.combined, "packed bank requires combine-up");
    engine.bankLayout = o.bankLayout;
    engine.warmMixer = o.warmMixer;
    engine.queryReuse = o.queryReuse;
    engine.special = o.special;
    engine.combined = o.combined;
    engine.wide = o.wide;
    engine.directKernels = o.directKernels;
    require(!o.regSelect || (o.overlap && engine.stride <= 37888),
            "reg-select requires overlap and up to 151552 positions");
    require(!o.pipeline || (o.overlap && o.sweep), "pipeline requires overlap and sweep");
    engine.pipeline = o.pipeline;
    require(!o.filter || (o.regSelect && o.resident), "filter requires reg-select and resident");
    engine.filter = o.filter;
    require(!o.pooled || (o.bankLayout && o.fusedExperts && o.resident && !history),
            "pool needs single packed expert decode without locality trace");
    engine.pooled = o.pooled;
    if (kv)
        engine.loadKV(o.kvPrior);
    if (!o.prior.empty())
        engine.loadPrior(o.prior);
    require(!o.jointExpert || o.bankLayout, "joint needs pack-bank");
    require(!o.warpMix || o.fuseMixer, "warp-mix needs mixer");
    engine.warpMix = o.warpMix;
    require(!o.narrow || o.jointExpert, "narrow requires joint");
    engine.narrow = o.narrow;
    require(!o.relocate || (o.phase && o.bankLayout), "relocate needs phase and packed bank");
    engine.relocate = o.relocate;
    engine.groupScores = o.groupScores;
    require(!o.shareSM || (o.special && o.overlap), "share-sm needs specialized overlapping QSA");
    require(!o.bins || (o.filter && o.overlap && o.groupScores),
            "bins requires filter, overlap and group-scores");
    require(!o.narrowList || o.compact, "narrow-list requires compact-sample");
    require(!o.earlyGraph ||
                (o.graph && o.resident && !o.depth && o.pair.empty() && o.streams == 1 && o.trace.empty()),
            "early-graph requires resident batch-one graph decode");
    require(!o.slim || (o.bins && o.shareSM), "slim requires bins and share-sm");
    engine.slim = o.slim;
    engine.earlyGraph = o.earlyGraph;
    engine.bins = o.bins;
    engine.narrowList = o.narrowList;
    engine.shareSM = o.shareSM;
    engine.prepIndex = o.prepIndex;
    require(!o.codes || (o.relocate && o.oneStep && o.jointExpert && o.pooled && o.combined),
            "codes requires relocate, one-step, joint, pool and combine-up");
    require(!o.vecMixer || o.fuseMixer, "vec-mixer needs mixer");
    require(!o.shortKeys || o.pooled, "short-keys requires pool");
    require(!o.pairedMix || (o.fuseMixer && !o.warpMix), "paired-mix requires mixer without warp-mix");
    engine.pairedMix = o.pairedMix;
    require(!o.poolRank || (o.pooled && !o.prior.empty()), "pool-rank requires pool and routing-prior");
    engine.poolRank = o.poolRank;
    engine.shortKeys = o.shortKeys;
    engine.vecMixer = o.vecMixer;
    engine.codes = o.codes;
    engine.gatherKV = o.gatherKV;
    engine.scoreTiles = o.scoreTiles;
    engine.jointExpert = o.jointExpert;
    engine.oneStep = o.oneStep;
    require(!o.timedGraph || o.graphIO, "timed-graph needs graph-io");
    if (o.timedGraph)
        engine.timedGraph();
    require(!o.directIO || o.graphIO, "direct-io needs graph-io");
    engine.directIO = o.directIO;
    engine.regSelect = o.regSelect;
    if (o.overlap)
        engine.enableOverlap();
    engine.tileKV = o.tileKV;
    engine.fusedHc = o.fusedHc;
    engine.fusedExperts = o.fusedExperts;
    engine.blockSelect = o.blockSelect;
    engine.sweepMode = o.sweep;
    engine.bankMode = o.resident;
    if (o.fuseMixer)
        engine.enableMixer();
    engine.groupedMode = o.grouped;
    engine.warpSelect = o.warpSelect;
    engine.mappedInput = o.mapped;
    std::unique_ptr<Draft> draft;
    if (o.depth)
        draft = std::make_unique<Draft>(engine, o.depth);
    std::unique_ptr<Checkpoint> checkpoint;
    if (o.anchor)
        checkpoint = std::make_unique<Checkpoint>(engine, draft.get(), o.cpuCache);
    nvtxRangePop();
    size_t avail, total;
    CHECK(cudaMemGetInfo(&avail, &total));
    fprintf(stderr, "load_ms=%.3f arena=%zu free=%zu prompt=%d chunk=%d cap=%d graph=%d sample=%d\n",
            (now() - start) * 1000, engine.mem.used, avail, len, o.batch, o.cap, o.graph, o.sample);
    if (!o.trace.empty()) {
        require(!o.graph && o.batch >= 4, "trace needs eager chunk >=4");
        engine.traceDir = o.trace;
        std::ofstream rows(o.trace + "/rows", std::ios::binary);
        for (int i = 0; i < 4; i++) {
            auto ids = w.hash(prompt[i], i ? prompt[i - 1] : 248044, i > 1 ? prompt[i - 2] : 248044);
            rows.write((char *)ids.data(), 64);
        }
        engine.run(prompt, 0, 4, true);
        return 0;
    }
    if (!o.readFixture.empty())
        fixture(*checkpoint, prompt, o.readFixture, true);
    vector<MaxPair> shortList((o.narrowList ? 485 : 1940) * 4);
    if (o.graphIO) {
        shortlistBuffer.alloc(shortList.size() * sizeof(MaxPair) + 256, true);
        engine.capturedList = shortlistBuffer.get<MaxPair>(shortList.size());
    }
    vector<float> logits(248320);
    vector<Directory> baseline;
    long long countedSteps = 0;
    for (int r = 0; r < o.runs; r++) {
        if (o.extend && r == o.runs / 2) {
            o.occupied = o.extend;
            auto second = encode();
            require(checkpoint->hit(second) == size_t(o.anchor), "extension prefix mismatch");
            len = int(second.size());
            o.anchor = len; // Rebase the one-slot checkpoint after the extension.
            std::cerr << "extended_ids";
            for (int x : second)
                std::cerr << " " << x;
            std::cerr << "\n";
        }
        // Two labeled warmups then alternating AB, BA pairs within one residency.
        bool variant = (r % 4 == 1 || r % 4 == 2);
        if (!o.pair.empty()) {
            int trial = o.extend ? r % (o.runs / 2) : r;
            int i = std::max(0, trial - 2);
            variant = trial < 2 ? trial == 1 : (i % 4 == 1 || i % 4 == 2);
            if (o.pair == "graph")
                engine.graph = variant;
            if (o.pair == "reuse")
                prefill.reuse = variant;
            if (o.pair == "stage")
                prefill.staging = variant ? tmp.data : nullptr;
            if (o.pair == "gather")
                prefill.gather = variant;
            if (o.pair == "select")
                engine.warpSelect = variant;
            if (o.pair == "grouped")
                engine.groupedMode = variant;
            if (o.pair == "mapped")
                engine.mappedInput = variant;
            if (o.pair == "argmax")
                o.argmax = variant;
            engine.variant = variant;
            fprintf(stderr, "pair=%s arm=%c warmup=%d\n", o.pair.c_str(), variant ? 'B' : 'A', trial < 2);
        }
        int seed = o.seed + (o.pair.empty() ? r : r / 2);
        std::mt19937 rng(seed);
        if (o.branch && r >= o.runs - 2)
            checkpoint->evict();
        double request = now();
        nvtxRangePushA("tokenization");
        vector<int> ids = encode();
        nvtxRangePop();
        if (o.branch && r % 2) {
            ids[o.anchor] = ids[o.anchor] == 198 ? 13 : 198;
            std::cerr << "branch_change " << o.anchor << " " << ids[o.anchor] << "\n";
        }
        int cached = checkpoint ? checkpoint->restore(ids) : 0;
        if (!checkpoint)
            engine.reset();
        double begin = now();
        if (cached < len)
            engine.enterPrefill();
        for (int i = cached; i < len;) {
            Range scope("prefill chunk");
            int end = i < o.anchor ? o.anchor : len;
            int strip = engine.sweep(ids, i, end - i);
            if (strip) {
                i += strip;
                fprintf(stderr, "sweep pos=%d time=%.3f\n", i, now() - begin);
                continue;
            }
            int b = std::min(o.batch, end - i);
            if (draft)
                draft->prefill(ids, i, b, i + b == end);
            else
                engine.run(ids, i, b, i + b == end);
            if (len > 2048 && i % 2048 == 0)
                fprintf(stderr, "prefill pos=%d time=%.3f\n", i, now() - begin);
            i += b;
            if (i == o.anchor && (!o.branch || r < o.runs - 2))
                checkpoint->save(ids, i);
        }
        double prefilled = now();
        if (!o.saveRouting.empty() && !o.answerCounts) {
            engine.sync();
            vector<Directory> table(40);
            CHECK(cudaMemcpy(table.data(), model.directory, sizeof(Directory) * 40, cudaMemcpyDeviceToHost));
            std::ofstream out(o.saveRouting, std::ios::binary);
            int header[3] = {0x52545134, 1, len};
            out.write((const char *)header, sizeof(header));
            for (auto &row : table)
                out.write((const char *)row.histogram, sizeof(row.histogram));
            out.flush();
            require(out.good(), "cannot save routing counts");
        }
        engine.enterDecode();
        if (o.answerCounts && !r) {
            baseline.resize(40);
            CHECK(cudaMemcpy(baseline.data(), model.directory, sizeof(Directory) * 40, cudaMemcpyDeviceToHost));
        }
        fprintf(stderr, "cached=%d evaluated=%d\n", cached, len - cached);
        vector<double> times;
        bool eos = false;
        int fallbacks = 0;
        qraft_generation::TokenHistory sampleHistory(o.modelSampling?logits.size():0);
        if (o.modelSampling) for (int id:ids) sampleHistory.addPrompt(id);
        auto sample = [&](F device, bool target) {
            Range scope("sampling");
            if (o.modelSampling) {
                if (o.settings.temperature==0 && o.settings.presence==0 && o.settings.repetition==1 && o.dump.empty())
                    return engine.greedy(device);
                CHECK(cudaMemcpy(logits.data(),device,logits.size()*sizeof(float),cudaMemcpyDeviceToHost));
                return qraft_generation::draw(logits,o.settings,sampleHistory,rng);
            }
            if (o.argmax && (!target || !o.sample) && o.dump.empty())
                return engine.greedy(device);
            if (o.compact && target && o.sample && o.dump.empty()) {
                static_assert(sizeof(Groups) >= 1940 * 4 * sizeof(MaxPair));
                auto scratch = (MaxPair *)engine.groups;
                // The first sample comes from prefill or a checkpoint. Every
                // following step completed the transfer inside the decode graph.
                if (engine.capturedList && !times.empty())
                    std::copy_n(engine.capturedList, shortList.size(), shortList.data());
                else {
                    if (o.narrowList)
                        candidates<512><<<485, 512, 0, engine.s>>>(device, scratch);
                    else
                        candidates<128><<<1940, 128, 0, engine.s>>>(device, scratch);
                    CHECK(cudaMemcpyAsync(shortList.data(), scratch, shortList.size() * sizeof(MaxPair),
                                          cudaMemcpyDeviceToHost, engine.s));
                    engine.sync();
                }
                float bound = -INFINITY;
                for (size_t i = 3; i < shortList.size(); i += 4)
                    bound = std::max(bound, shortList[i].value);
                std::partial_sort(shortList.begin(), shortList.begin() + 21, shortList.end(),
                                  [](MaxPair a, MaxPair b) { return a.value > b.value; });
                bool valid = shortList[19].value > bound;
                for (int i = 0; i < 20; i++)
                    valid = valid && std::isfinite(shortList[i].value) &&
                            shortList[i].value > shortList[i + 1].value;
                if (valid) {
                    vector<int> top;
                    for (int i = 0; i < 20; i++) {
                        auto p = shortList[i];
                        top.push_back(p.id);
                        logits[p.id] = p.value;
                    }
                    return choose(logits, true, rng, std::move(top));
                }
                // A tie or crowded partition must use the original partial_sort.
                // The random generator is untouched until the list is proven exact.
                fallbacks++;
            }
            CHECK(cudaMemcpy(logits.data(), device, logits.size() * 4, cudaMemcpyDeviceToHost));
            int token = choose(logits, target && o.sample, rng);
            require(std::isfinite(logits[token]), "nonfinite logit");
            return token;
        };
        auto emit = [&](int token) {
            ids.push_back(token);
            if (o.modelSampling) sampleHistory.addGenerated(token);
            std::cout << tok.piece.at(token) << std::flush;
            times.push_back(now());
        };
        if (o.modelSampling && o.effort!="off") std::cout << "<think>" << std::flush;
        for (int k = 0; k < o.n; k++) {
            if (k && draft) {
                auto d = draft->step(ids, o.n - k, sample);
                for (int id : d.emitted)
                    emit(id);
                if (d.eos) {
                    eos = true;
                    break;
                }
                k += int(d.emitted.size()) - 1;
                continue;
            }
            if (o.profile && k == o.profileStart)
                CHECK(cudaProfilerStart());
            if (k) {
                Range scope("decode step");
                engine.run(ids, int(ids.size()) - 1, 1, true);
            }
            int token = sample(engine.logits, true);
            if (k == 0 && !o.dump.empty())
                std::ofstream(o.branch ? o.dump + std::to_string(r) : o.dump, std::ios::binary)
                    .write((char *)logits.data(), logits.size() * 4);
            if (stopToken(token)) {
                eos = true;
                break;
            }
            emit(token);
            if (o.profile && k == o.profileStart + 3)
                CHECK(cudaProfilerStop());
        }
        double elapsed = now() - request;
        if (o.compact)
            fprintf(stderr, "compact_fallbacks=%d\n", fallbacks);
        if (o.answerCounts) {
            Directory d;
            CHECK(cudaMemcpy(&d, model.directory, sizeof(Directory), cudaMemcpyDeviceToHost));
            countedSteps += d.calls;
        }
        engine.bankReport();
        engine.reportTimes();
        if (tapBytes) {
            size_t bytes =
                (ids.size() - len - int(!eos && ids.size() > size_t(len)) + (r ? 0 : 2048)) * 10240 * 2;
            vector<char> host(bytes);
            if (bytes)
                CHECK(cudaMemcpy(host.data(), engine.features + (r ? 2048 * 10240 : 0), bytes,
                                 cudaMemcpyDeviceToHost));
            std::ofstream out(o.taps + std::to_string(r), std::ios::binary);
            out.write(host.data(), bytes);
            require(out.good(), "feature diagnostic output");
        }
        if (probeBytes) {
            size_t values = (512 + ids.size() - len - int(!eos && ids.size() > size_t(len))) * 10 * 512;
            require(values * 4 <= probeBytes, "index record bounds");
            vector<float> h(values);
            CHECK(cudaMemcpy(h.data(), engine.indexProbes, values * 4, cudaMemcpyDeviceToHost));
            string file = o.dump + ".index" + std::to_string(r);
            require(!std::filesystem::exists(file), "existing probe");
            std::ofstream out(file, std::ios::binary);
            out.write((const char *)h.data(), h.size() * 4);
            out.flush();
            require(out.good(), "index probe write");
        }
        if (history) {
            vector<int> h((ids.size() - len - int(!eos && ids.size() > size_t(len))) * historyWidth);
            if (!h.empty())
                CHECK(cudaMemcpy(h.data(), engine.locality, h.size() * 4, cudaMemcpyDeviceToHost));
            std::ofstream record(o.locality + std::to_string(r), std::ios::binary);
            record.write((const char *)h.data(), h.size() * 4);
            require(record.good(), "routing trace output");
        }
        if (draft)
            draft->report();
        std::cout << "\n";
        int count = int(times.size());
        std::cerr << "generated_ids";
        for (int i = len; i < int(ids.size()); i++)
            std::cerr << " " << ids[i];
        std::cerr << "\n";
        std::cerr << std::fixed << std::setprecision(5) << "visible_ms";
        for (double t : times)
            std::cerr << " " << (t - request) * 1e3;
        std::cerr << "\n";
        fprintf(stderr,
                "run=%d seed=%d prompt=%d prefill_ms=%.3f prompt_tps=%.3f ttft_ms=%.3f visible=%d eos=%d "
                "gen_tps=%.3f wall_ms=%.3f e2e_tps=%.3f\n",
                r, seed, len, (prefilled - begin) * 1000, (len - cached) / std::max(1e-9, prefilled - begin),
                count ? (times[0] - request) * 1000 : -1, count, eos,
                count > 1 ? (count - 1) / (times.back() - times.front()) : 0, elapsed * 1000, count / elapsed);
    }
    if (o.answerCounts) {
        // With unit decay the difference in replacement heat equals the
        // number of selections. Leave the serving kernels unchanged.
        require(countedSteps > 0 && countedSteps <= 1000000 && baseline.size() == 40, "calibration length");
        vector<Directory> finalTable(40);
        CHECK(cudaMemcpy(finalTable.data(), model.directory, sizeof(Directory) * 40, cudaMemcpyDeviceToHost));
        vector<int> data = {0x52545134, 1, int(countedSteps)};
        for (int i = 0; i < 40; ++i) {
            int sum = 0;
            for (int j = 0; j < 256; ++j) {
                double delta = double(finalTable[i].heat[j]) - baseline[i].heat[j];
                int hits = int(std::round(delta));
                require(hits >= 0 && hits <= countedSteps && std::abs(delta - hits) < .125,
                        "nonintegral expert count");
                data.push_back(hits);
                sum += hits;
            }
            require(sum == 8 * countedSteps, "calibration totals");
        }
        std::ofstream out(o.saveRouting, std::ios::binary);
        out.write((const char *)data.data(), data.size() * sizeof(int));
        out.flush();
        require(out.good(), "cannot save answer counts");
    }
    if (!o.writeFixture.empty())
        fixture(*checkpoint, prompt, o.writeFixture, false);
    return 0;
} catch (const std::exception &e) {
    std::cerr << "error " << e.what() << "\n";
    return 1;
}