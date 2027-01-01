#pragma once
#include "common.hpp"

namespace aria {
// v2 weights and fixed dispatch records are produced by models_spec/shared/graph.py.
// The input must be a trusted local pack, just like the v1 GPU weight banks.
class BankedEngine final : public ModelEngine {
    static constexpr u32 prefix=16, logits=524288;
    Device gpu;
    std::vector<Buffer> banks;
    Buffer state, control;
    Plan prefill, preBatch, decode, decBatch;
    u32 capacity, vocab, batch;
    bool qwen;
    SamplingConfig sampling{};
    std::vector<float> io;
    bool eos(u32 token) const {
        return qwen ? token==248044 || token==248046 : token==1 || token==106;
    }
public:
    BankedEngine(const std::string& path, u32 chunk, bool refine, u32 cap)
      :capacity(cap),batch(chunk),io(cap+prefix+1) {
        static constexpr const char* shaders[] = {
            "embed","norm","add","mv16","mv8","mv4","activate","rope","attention","merge",
            "conv","delta","route","mix","advance","maxima","final","rerank"};
        check(gpu.info().wave==64 && chunk>0 && chunk<=32 && cap>0,"Expected wave64 and valid batch/context");
        std::ifstream f(path,std::ios::binary|std::ios::ate);
        const uint64_t size=f.tellg();
        std::array<u32,512> h{};
        f.seekg(0);
        f.read(reinterpret_cast<char*>(h.data()),sizeof(h));
        check(f && h[12]==2 && h[10]<=1 && h[13]>=cap,"Invalid graph header");
        qwen=h[10]==1;
        vocab=h[17];
        u32 words=h[19],nb=h[20],nc=h[21],body=h[22];
        uint64_t index=h[23]+(uint64_t(h[24])<<32);
        uint64_t end=h[25]+(uint64_t(h[26])<<32);
        check(nb && nb<=8192 && nc<=100000 && body && body+2<nc && words>=800000 &&
              words<=0x1fffffff && vocab>0 && vocab<=262208 && index>=2048 && index<=size &&
              end==index+4ull*(nb+19ull*nc) && end+h[14]==size,"Invalid graph layout");
        uint64_t required=index-2048+4ull*(words+io.size());
        check(required<=gpu.info().vram,"GPU memory insufficient. Need at least "+
              std::to_string((required+1048575)>>20)+" MiB, available physical "+
              std::to_string(gpu.info().vram>>20)+" MiB. No CPU offload.");
        std::vector<u32> sizes(nb);
        std::vector<std::array<u32,19>> records(nc);
        f.seekg(index);
        f.read(reinterpret_cast<char*>(sizes.data()),4ull*nb);
        f.read(reinterpret_cast<char*>(records.data()),76ull*nc);
        check(bool(f) && records.back()[0]==14,"Invalid graph records");
        uint64_t cursor=2048;
        for(auto bytes:sizes){
            check(bytes && bytes%4==0 && bytes<=512u*1024*1024 && cursor+bytes<=index,"Invalid bank");
            auto data=load_slice(f,cursor,bytes/4);
            banks.push_back(gpu.allocate(bytes/4));
            banks.back().write(data);
            cursor+=bytes;
        }
        check(cursor==index,"Weight bank length mismatch");
        state=gpu.allocate(words);
        control=gpu.allocate(u32(io.size()));
        std::unordered_map<u32,std::vector<u32>> code;
        std::vector<Plan> steps;
        for(u32 i=0;i<nc;i++){
            auto& r=records[i];
            u32 op=r[0],x=r[2],y=1;
            check(op<std::size(shaders) && r[1]<nb && x && x<=262208,"Invalid dispatch record");
            if(op==17 && !refine) continue;
            while(x>65535 && x%2==0){x/=2;y*=2;}
            auto& spv=code[op];
            if(spv.empty())spv=load_file<u32>(std::string("bin/shared/")+shaders[op]+".spv",1<<20);
            steps.push_back(gpu.spirv(spv,banks[r[1]],state,control,x,y,std::span<const u32>(r).subspan(3)));
        }
        auto advance=steps.back();
        steps.pop_back();
        decode=gpu.sequence(steps);
        steps.resize(body);
        steps.push_back(advance);
        prefill=gpu.sequence(steps);
        preBatch=gpu.sequence(std::vector<Plan>(8,prefill));
        if(batch>1) decBatch=gpu.sequence(std::vector<Plan>(batch,decode));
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
        while (made < count && !(stop && eos(token(made - 1)))) {
            u32 n = (batch > 1 && count - made >= batch) ? batch : 1;
            if (n > 1) decBatch.run();
            else decode.run();
            control.read(io);
            check(std::bit_cast<u32>(io[0]) == len + made + n - 1, "Decode cursor mismatch");
            u32 until = made + n;
            if (stop) for (u32 j = made; j < until; j++) if (eos(token(j))) { until = j + 1; break; }
            output(made, until);
            made = until;
        }
        double duration = seconds(begin);
        std::cout << "DONE " << len << " " << made << " " << first << " " << duration << std::endl;
    }
};

} // namespace aria
