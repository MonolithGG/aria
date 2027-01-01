#pragma once
#include "../../engine/common.hpp"

namespace aria {

class Qwen35Engine final : public ModelEngine {
    static constexpr u32 prefix = 16, step = 89152, logits = 8 * step, vocab = 248320;
    static constexpr u32 cacheBase = 970752;
    static constexpr u32 linearCacheWords = 18432 + 16 * 128 * 128; // conv_state + S[16,128,128] = 280576
    static constexpr u32 linearTotalWords = 18 * linearCacheWords;  // 5,050,368 floats (~19.27 MiB)
    static constexpr u32 eosImEnd = 248044, eosEndOfText = 248046;

    Device gpu;
    Buffer embedBuf, layerBuf[2], state, ckptBuf, control;
    const u32 capacity;
    const u32 fullCacheWords; // 2 KV heads * 256 * 2 * capacity
    std::vector<float> io;
    std::vector<u32> ckptTokens;
    std::unordered_map<std::string, std::vector<u32>> shaders;
    u32 bits = 0, tableBits = 0, groups = 0, batch = 0;
    std::array<u32, 5> width{};
    Plan prefill, decode, preBatch, decBatch, saveState, loadState;
    bool rerank = false;
    SamplingConfig sampling{};

    static bool is_eos(u32 id) { return id == eosImEnd || id == eosEndOfText; }

    Plan kernel(Buffer& bank, const std::string& name, u32 count, u32 layer = 0, u32 cache = 0, u32 param = 0, u32 y = 1) {
        auto& spv = shaders[name];
        if (spv.empty()) spv = load_file<u32>("bin/qwen3_5/" + name + ".spv", 1 << 20);
        return gpu.spirv(spv, bank, state, control, count, y, std::array<u32, 4>{layer, cache, param, 0});
    }

    Plan projection(Buffer& bank, u32 kind, u32 rows, u32 layer = 0, bool many = false) {
        auto lanes = width.at(kind);
        check(lanes == 8 || lanes == 16 || lanes == 32 || lanes == 64 || (kind == 4 && lanes == 4), "Invalid Qwen3.5 lanes");
        auto name = (many ? "prefill" : "mv") + std::to_string(kind) + "_" + std::to_string(kind == 4 ? tableBits : bits) + "_" + std::to_string(lanes);
        u32 total = rows * lanes / 64;
        if (kind == 4 && total > 65535) {
            return kernel(bank, name, 3880, layer, 0, 0, total / 3880);
        }
        return kernel(bank, name, total, layer);
    }

    std::vector<Plan> makeBody(u32 y) {
        std::vector<Plan> body;
        body.push_back(kernel(embedBuf, "embed16", 1, 0, 0, 0, y));
        u32 linCache = cacheBase;
        u32 fullCache = cacheBase + linearTotalWords;
        for (u32 layer = 0; layer < 24; layer++) {
            Buffer& bank = (layer < 12) ? layerBuf[0] : layerBuf[1];
            u32 local = layer % 12;
            bool isFull = (layer % 4 == 3);
            if (!isFull) {
                body.push_back(projection(bank, 0, 8256, local, y > 1));
                body.push_back(kernel(bank, "deltanet", 16, local, linCache, y, 1));
                body.push_back(projection(bank, 1, 2048, local, y > 1));
                body.push_back(kernel(bank, "norm", 1, local, 0, 1, y));
                body.push_back(projection(bank, 2, 6144, local, y > 1));
                body.push_back(projection(bank, 3, 2048, local, y > 1));
                body.push_back(kernel(bank, "norm", 1, local, 0, 2, y));
                linCache += linearCacheWords;
            } else {
                body.push_back(projection(bank, 0, 5120, local, y > 1));
                body.push_back(kernel(bank, "rope", 10, local, fullCache, 0, y));
                body.push_back(kernel(bank, "attention", 8 * groups, local, fullCache, groups, y));
                body.push_back(kernel(bank, "merge", 8, local, fullCache, groups, y));
                body.push_back(projection(bank, 1, 2048, local, y > 1));
                body.push_back(kernel(bank, "norm", 1, local, 0, 1, y));
                body.push_back(projection(bank, 2, 6144, local, y > 1));
                body.push_back(projection(bank, 3, 2048, local, y > 1));
                body.push_back(kernel(bank, "norm", 1, local, 0, 2, y));
                fullCache += fullCacheWords;
            }
        }
        check(linCache == cacheBase + linearTotalWords && fullCache == state.size(), "Qwen3.5 KV/state mismatch");
        body.push_back(kernel(embedBuf, "advance", 1, 0, 0, y, 1));
        return body;
    }

    void build() {
        auto body = makeBody(1);
        prefill = gpu.sequence(body);
        preBatch = gpu.sequence(makeBody(8));
        body.back() = projection(embedBuf, 4, vocab);
        body.push_back(rerank ? kernel(embedBuf, "rerank", 3880) : kernel(embedBuf, "max", 970));
        body.push_back(kernel(embedBuf, "final", 1, 0, 0, rerank ? 3880 : 970));
        decode = gpu.sequence(body);
        if (batch > 1) {
            decBatch = gpu.sequence(std::vector<Plan>(batch, decode));
        }
        u32 baseVec4 = cacheBase / 4;
        u32 countVec4 = linearTotalWords / 4;
        u32 gx = (countVec4 + 63) / 64;
        saveState = kernel(ckptBuf, "copy_state", gx, baseVec4, countVec4, 0, 1);
        loadState = kernel(ckptBuf, "copy_state", gx, baseVec4, countVec4, 1, 1);
    }

public:
    Qwen35Engine(const std::string& path, std::array<u32, 5> lanes, u32 splits, u32 chunk, bool refine, u32 cap)
        : capacity(cap), fullCacheWords(cap * 1024), io(capacity + prefix + 1), groups(splits), batch(chunk), width(lanes) {
        check(gpu.info().wave == 64, "This build requires wave64.");
        check(capacity >= 1 && capacity <= 16384, "Invalid context");
        check(batch >= 1 && batch <= 32 && groups >= 1 && groups <= 32, "Invalid batch/split");
        {
            std::ifstream in(path, std::ios::binary);
            check(bool(in), "Cannot open " + path);
            std::array<u32, 512> top{};
            in.read(reinterpret_cast<char*>(top.data()), sizeof(top));
            check(bool(in) && top[6] == 0x41495241 && top[10] == 1 && top[11] == 3, "Invalid Aria Qwen3.5 weight file");
            bits = tableBits = top[0];
            if (bits == 12) { bits = 8; tableBits = 4; }
            if (bits != 16) rerank = refine;
            check(bits == 4 || bits == 8 || bits == 16, "Invalid precision");

            Buffer* dsts[3] = {&embedBuf, &layerBuf[0], &layerBuf[1]};
            for (u32 b = 0; b < 3; b++) {
                uint64_t off_b = uint64_t(top[16 + b * 4 + 0]) | (uint64_t(top[16 + b * 4 + 1]) << 32);
                u32 words = top[16 + b * 4 + 2];
                check(words >= 512, "Invalid bank size");
                auto data = load_slice(in, off_b, words);
                check(std::bit_cast<u32>(data[6]) == 0x41495241 && std::bit_cast<u32>(data[7]) == words, "Invalid bank header");
                *dsts[b] = gpu.allocate(words);
                dsts[b]->write(data);
            }
        }
        u32 totalState = cacheBase + linearTotalWords + 6 * fullCacheWords;
        state = gpu.allocate(totalState);
        ckptBuf = gpu.allocate(linearTotalWords);
        control = gpu.allocate(u32(io.size()));
        build();
    }

    std::string device_name() const override { return gpu.info().device; }
    void set_sampling(const SamplingConfig& cfg) override { sampling = cfg; }

    void generate(std::span<const u32> prompt, u32 count, bool stop, const std::string& dump) override {
        u32 len = u32(prompt.size());
        check(len > 0 && len <= capacity && count && count <= capacity - len + 1, "Prompt + generated tokens exceed context");

        // Reuse VRAM KV cache + DeltaNet recurrent state when new prompt extends the saved prefix.
        u32 startPos = 0;
        if (!ckptTokens.empty() && len > ckptTokens.size() &&
            std::equal(ckptTokens.begin(), ckptTokens.end(), prompt.begin())) {
            startPos = u32(ckptTokens.size());
        }

        io[0] = std::bit_cast<float>(startPos);
        io[1] = sampling.repPenalty;
        io[2] = std::bit_cast<float>(sampling.repWindow);
        io[3] = sampling.temperature;
        io[4] = sampling.minP;
        io[5] = std::bit_cast<float>(sampling.rngSeed);
        for (u32 i = 0; i < len; i++) {
            check(prompt[i] < vocab, "Token outside vocabulary");
            io[prefix + i] = std::bit_cast<float>(prompt[i]);
        }
        auto start = Clock::now();
        if (startPos > 0) loadState.run();
        control.write(io);
        u32 left = (len - 1) - startPos;
        while (left) {
            if (left >= 8) { preBatch.run(); left -= 8; }
            else { prefill.run(); --left; }
        }
        decode.run();
        control.read(io);
        double first = seconds(start);
        check(std::bit_cast<u32>(io[0]) == len, "Prefill cursor mismatch");
        if (dump != "-") {
            std::vector<float> all(state.size());
            state.read(all);
            std::ofstream out(dump, std::ios::binary);
            out.write(reinterpret_cast<const char*>(all.data() + logits), vocab * 4);
            check(bool(out), "Cannot save logits");
        }
        auto token = [&](u32 i) { return std::bit_cast<u32>(io[prefix + len + i]); };
        u32 made = 1;
        auto output = [&](u32 begin, u32 end) {
            std::cout << "TOK";
            for (u32 j = begin; j < end; j++) {
                auto id = token(j);
                check(id < vocab, "Invalid GPU token");
                std::cout << " " << id;
            }
            std::cout << std::endl;
        };
        auto saveCheckpoint = [&](u32 totalToks) {
            saveState.run();
            ckptTokens.resize(totalToks);
            for (u32 i = 0; i < totalToks; i++) ckptTokens[i] = std::bit_cast<u32>(io[prefix + i]);
        };
        output(0, 1);
        auto begin = Clock::now();
        bool overshot = false;
        while (made < count && !(stop && is_eos(token(made - 1)))) {
            u32 n = (batch > 1 && count - made >= batch) ? batch : 1;
            if (n > 1) {
                saveCheckpoint(len + made - 1);
                decBatch.run();
            } else {
                decode.run();
            }
            control.read(io);
            check(std::bit_cast<u32>(io[0]) == len + made + n - 1, "Decode cursor mismatch");
            u32 until = made + n;
            if (stop) {
                for (u32 j = made; j < until; j++) {
                    if (is_eos(token(j))) {
                        if (j + 1 < until) overshot = true;
                        until = j + 1;
                        break;
                    }
                }
            }
            output(made, until);
            made = until;
        }
        double duration = seconds(begin);
        if (!overshot) saveCheckpoint(len + made - 1);
        std::cout << "DONE " << len << " " << made << " " << first << " " << duration << std::endl;
    }
};

} // namespace aria
