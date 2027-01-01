#pragma once
#include "../../engine/common.hpp"

namespace aria {

class Gemma3Engine final : public ModelEngine {
    static constexpr u32 prefix = 16, logits = 8 * 43264, vocab = 262144;
    Device gpu;
    Buffer weights, state, control;
    const u32 capacity;
    std::vector<float> io;
    std::unordered_map<std::string, std::vector<u32>> shaders;
    u32 bits = 0, tableBits = 0, groups = 0, batch = 0;
    std::array<u32, 5> width{};
    Plan prefill, decode, preBatch, decBatch;
    bool rerank = false;
    SamplingConfig sampling{};

    Plan kernel(std::string name, u32 count, u32 layer = 0, u32 cache = 0, u32 param = 0, u32 y = 1) {
        auto& spv = shaders[name];
        if (spv.empty()) spv = load_file<u32>("bin/gemma3/" + name + ".spv", 1 << 20);
        return gpu.spirv(spv, weights, state, control, count, y, std::array<u32, 4>{layer, cache, param, 0});
    }

    Plan projection(u32 kind, u32 rows, u32 layer = 0, bool many = false) {
        auto lanes = width.at(kind);
        check(lanes == 8 || lanes == 16 || lanes == 32 || lanes == 64 || (kind == 4 && lanes == 4), "Invalid lanes");
        auto name = (many ? "prefill" : "mv") + std::to_string(kind) + "_" + std::to_string(kind == 4 ? tableBits : bits) + "_" + std::to_string(lanes);
        return kernel(name, rows * lanes / 64, layer);
    }

    std::vector<Plan> makeBody(u32 y) {
        std::vector<Plan> body;
        body.push_back(kernel("embed16", 1, 0, 0, 0, y));
        u32 cache = 622592;
        for (u32 layer = 0; layer < 18; layer++) {
            body.push_back(projection(0, 1536, layer, y > 1));
            body.push_back(kernel("rope", 5, layer, cache, 0, y));
            body.push_back(kernel("attention", 4 * groups, layer, cache, groups, y));
            body.push_back(kernel("merge", 4, layer, cache, groups, y));
            body.push_back(projection(1, 640, layer, y > 1));
            body.push_back(kernel("norm", 1, layer, 0, 1, y));
            body.push_back(projection(2, 2048, layer, y > 1));
            body.push_back(projection(3, 640, layer, y > 1));
            body.push_back(kernel("norm", 1, layer, 0, 3, y));
            cache += 512 * ((layer % 6 == 5) ? capacity : 520);
        }
        check(cache == state.size(), "KV mismatch");
        body.push_back(kernel("advance", 1, 0, 0, y));
        return body;
    }

    void build() {
        auto body = makeBody(1);
        prefill = gpu.sequence(body);
        preBatch = gpu.sequence(makeBody(8));
        body.back() = projection(4, vocab);
        body.push_back(rerank ? kernel("rerank", 4096) : kernel("max", 1024));
        body.push_back(kernel("final", 1, 0, 0, rerank ? 4096 : 1024));
        decode = gpu.sequence(body);
        if (batch > 1) {
            decBatch = gpu.sequence(std::vector<Plan>(batch, decode));
        }
    }

public:
    Gemma3Engine(const std::string& path, std::array<u32, 5> lanes, u32 splits, u32 chunk, bool refine, u32 cap)
        : capacity(cap), io(capacity + prefix + 1), groups(splits), batch(chunk), width(lanes) {
        check(gpu.info().wave == 64, "This build requires wave64.");
        check(capacity >= 1 && capacity <= 32768, "Invalid context");
        check(batch >= 1 && batch <= 32 && groups >= 1 && groups <= 32, "Invalid batch/split");
        {
            std::ifstream in(path, std::ios::binary | std::ios::ate);
            auto size = in.tellg();
            std::array<u32, 16> h{};
            in.seekg(0);
            in.read(reinterpret_cast<char*>(h.data()), sizeof(h));
            check(in && h[7] >= 512 && h[7] <= (650u << 18) &&
                  uint64_t(h[7])*4 + h[14] == uint64_t(size), "Invalid Gemma bank length");
            auto data = load_slice(in, 0, h[7]);
            auto word = [&](size_t index) { return std::bit_cast<u32>(data.at(index)); };
            check(word(6) == 0x41495241 && word(7) == data.size(), "Invalid Aria Gemma3 weight file");
            bits = tableBits = word(0);
            if (bits == 12) { bits = 8; tableBits = 4; }
            if (bits != 16) rerank = refine;
            check(bits == 4 || bits == 8 || bits == 16, "Invalid precision");
            auto valid = [&](u32 i, u32 count) {
                check(word(i) >= 512 && uint64_t(word(i)) + count <= data.size(), "Invalid weight offset");
            };
            if (rerank) valid(9, 640);
            valid(8, vocab * 640 / 2);
            valid(1, vocab * 640 / 32 * tableBits);
            if (tableBits < 16) valid(2, vocab);
            valid(3, 640);
            valid(4, capacity * 256);
            valid(5, capacity * 256);
            for (u32 l = 0; l < 18; l++) {
                u32 base = 32 + l * 16;
                for (u32 j = 0; j < 6; j++) valid(base + j, j < 4 ? 640 : 256);
                for (u32 j = 0; j < 4; j++) {
                    u32 rows[] = {1536, 640, 4096, 640}, cols[] = {640, 1024, 640, 2048};
                    valid(base + 6 + 2 * j, rows[j] * cols[j] / 32 * bits);
                    if (bits < 16) valid(base + 7 + 2 * j, rows[j] * (bits == 4 ? cols[j] / 64 : 1));
                }
            }
            weights = gpu.allocate(u32(data.size()));
            weights.write(data);
        }
        state = gpu.allocate(622592 + (15 * 520 + 3 * capacity) * 512);
        control = gpu.allocate(u32(io.size()));
        build();
    }

    std::string device_name() const override { return gpu.info().device; }
    void set_sampling(const SamplingConfig& cfg) override { sampling = cfg; }

    void generate(std::span<const u32> prompt, u32 count, bool stop, const std::string& dump) override {
        u32 len = u32(prompt.size());
        check(len > 0 && len <= capacity && count && count <= capacity - len + 1, "Prompt + generated tokens exceed context");
        io[0] = 0;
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
        control.write(io);
        u32 left = len - 1;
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
        output(0, 1);
        auto begin = Clock::now();
        while (made < count && !(stop && token(made - 1) == 1)) {
            u32 n = (batch > 1 && count - made >= batch) ? batch : 1;
            if (n > 1) decBatch.run();
            else decode.run();
            control.read(io);
            check(std::bit_cast<u32>(io[0]) == len + made + n - 1, "Decode cursor mismatch");
            u32 until = made + n;
            if (stop) for (u32 j = made; j < until; j++) if (token(j) == 1) { until = j + 1; break; }
            output(made, until);
            made = until;
        }
        double duration = seconds(begin);
        std::cout << "DONE " << len << " " << made << " " << first << " " << duration << std::endl;
    }
};

} // namespace aria
