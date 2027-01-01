#pragma once
#include "common.hpp"

namespace aria {
// v2 weights and fixed dispatch records are produced by models_spec/shared/graph.py.
// The input must be a trusted local pack, just like the v1 GPU weight banks.
class BankedEngine final : public ModelEngine {
    static constexpr u32 prefix=16, logits=524288;
    static constexpr u32 scratchWords=262144u*8u+8u*81920u; // batched position scratch
    Device gpu;
    std::vector<Buffer> banks;
    Buffer state, control, ckpt;
    Plan prefill, preBatch, decode, decBatch;
    Plan prefillB, saveState, loadState;
    bool useBatch=false, hasCkpt=false, refineOn=true;
    u32 stateWords=0;
    u32 capacity, vocab, batch;
    bool qwen, pascal;
    SamplingConfig sampling{};
    std::vector<float> io;
    std::vector<u32> ckptTokens;
    bool eos(u32 token) const {
        return pascal ? token==0 : (qwen ? token==248044 || token==248046 : token==1 || token==106);
    }
    static bool laned(u32 op){ return (op>=3&&op<=5)||(op>=18&&op<=23); }
    static bool stateBase(u32 off){
        return off==0||off==8192||off==16384||off==32768||off==65536||off==73728||off==81920||
               off==98304||off==131072||off==163840||off==172032||off==173056||off==174080||
               off==175104||off==180224;
    }
    static std::string shaderName(const char* base,u32 lanes){
        std::string s=base;
        if(lanes!=0&&lanes!=64) s+="_"+std::to_string(lanes);
        return s;
    }
public:
    BankedEngine(const std::string& path, u32 chunk, bool refine, u32 cap)
      :capacity(cap),batch(chunk),io(cap+prefix+1) {
        static constexpr const char* shaders[] = {
            "embed","norm","add","mv16","mv8","mv4","activate","rope","attention","merge",
            "conv","delta","route","mix","advance","maxima","final","rerank",
            "up16","up8","up4","split16","split8","split4","embednorm",
            "reinject","moeup16","moeup8","moeup4","moedown16","moedown8","moedown4"};
        static constexpr const char* bshaders[] = {
            "embedb","normb","addb","mvb16","mvb8","mvb4","activateb","ropeb","attentionb","mergeb",
            "convb","deltab","routeb","","advanceb","","","","upb16","upb8","upb4","splitb16","splitb8","splitb4","embednormb",
            "reinjectb","moeupb16","moeupb8","moeupb4","moedownb16","moedownb8","moedownb4"};
        refineOn=refine;
        check(gpu.info().wave==64 && chunk>0 && chunk<=32 && cap>0,"Expected wave64 and valid batch/context");
        std::ifstream f(path,std::ios::binary|std::ios::ate);
        const uint64_t size=f.tellg();
        std::array<u32,512> h{};
        f.seekg(0);
        f.read(reinterpret_cast<char*>(h.data()),sizeof(h));
        check(f && h[12]==2 && h[10]<=2 && h[13]>=cap,"Invalid graph header");
        qwen=h[10]==1; pascal=h[10]==2;
        vocab=h[17];
        u32 words=h[19],nb=h[20],nc=h[21],body=h[22];
        uint64_t index=h[23]+(uint64_t(h[24])<<32);
        uint64_t end=h[25]+(uint64_t(h[26])<<32);
        check(nb && nb<=8192 && nc<=100000 && body && body+2<nc && words>=800000 &&
              words<=0x1fffffff && vocab>0 && vocab<=262208 && index>=2048 && index<=size &&
              end==index+4ull*(nb+19ull*nc) && end+h[14]==size,"Invalid graph layout");
        std::vector<u32> sizes(nb);
        std::vector<std::array<u32,19>> records(nc);
        f.seekg(index);
        f.read(reinterpret_cast<char*>(sizes.data()),4ull*nb);
        f.read(reinterpret_cast<char*>(records.data()),76ull*nc);
        check(bool(f) && records.back()[0]==14,"Invalid graph records");
        bool batchOk=true;
        std::vector<std::pair<u32,u32>> regions;
        for(u32 i=0;i<body;i++){
            auto& r=records[i];
            u32 op=r[0];
            if(op==13) batchOk=false;
            if(op>=3&&op<=5&&r[8]!=0) batchOk=false;
            if(op==11 && r[4]!=16) batchOk=false;
            if(op==15||op==16||op==17) batchOk=false;
            if(laned(op)&&!(op>=21&&op<=23)&&!stateBase(r[7])) batchOk=false;
            if(op>=21&&op<=23){
                for(u32 k=0;k<4;k++){ u32 d=r[12+k]; if(d&&!stateBase(d)) batchOk=false; }
            }
            if(r[2]>65535) batchOk=false;
            if(op==10){ u32 channels=r[2]*64u; regions.push_back({r[4],3u*channels}); }
            if(op==11){
                u32 heads=r[4];
                if(r[8]!=0){
                    u32 channels=r[7];
                    regions.push_back({r[6],3u*channels});
                    regions.push_back({r[5],heads*16384u});
                }else regions.push_back({r[5],heads*16384u});
            }
        }
        useBatch=batchOk;
        stateWords=words;
        std::sort(regions.begin(),regions.end());
        std::vector<std::pair<u32,u32>> merged;
        for(auto [base,len]:regions){
            if(!len) continue;
            if(!merged.empty() && base<=merged.back().first+merged.back().second)
                merged.back().second=std::max(merged.back().second,base+len-merged.back().first);
            else merged.push_back({base,len});
        }
        regions.swap(merged);
        u32 ckptWords=0;
        for(auto [base,len]:regions) ckptWords+=len;
        uint64_t required=index-2048+4ull*(words+io.size()+scratchWords+ckptWords);
        check(required<=gpu.info().vram,"GPU memory insufficient. Need at least "+
              std::to_string((required+1048575)>>20)+" MiB, available physical "+
              std::to_string(gpu.info().vram>>20)+" MiB. No CPU offload.");
        uint64_t cursor=2048;
        for(auto bytes:sizes){
            check(bytes && bytes%4==0 && bytes<=512u*1024*1024 && cursor+bytes<=index,"Invalid bank");
            auto data=load_slice(f,cursor,bytes/4);
            banks.push_back(gpu.allocate(bytes/4));
            banks.back().write(data);
            cursor+=bytes;
        }
        check(cursor==index,"Weight bank length mismatch");
        state=gpu.allocate(words+scratchWords);
        control=gpu.allocate(u32(io.size()));
        if(ckptWords) ckpt=gpu.allocate(ckptWords);
        std::unordered_map<std::string,std::vector<u32>> code;
        auto loadSpv=[&](std::unordered_map<std::string,std::vector<u32>>& cache,const std::string& name)->std::vector<u32>&{
            auto it=cache.find(name);
            if(it==cache.end()) it=cache.emplace(name,load_file<u32>("bin/shared/"+name+".spv",1<<20)).first;
            return it->second;
        };
        auto ropeName=[&](const char* base,const std::array<u32,19>& r){
            if(r[12]==0) return std::string(base);
            std::string n=std::string(base)+"_d"+std::to_string(r[6])+"_r"+std::to_string(r[7])+"_a"+std::to_string(r[8]);
            if(std::ifstream("bin/shared/"+n+".spv")) return n;
            return std::string(base);
        };
        auto resolve=[&](const char* base,u32 lanes,u32 width,bool allowE4,u32 rows_group=0){
            std::string name=shaderName(base,lanes);
            if(rows_group>1 && width==1536 || rows_group>1 && width==4096 || rows_group>1 && width==768){
                std::string multi=name+"_w"+std::to_string(width)+"_r"+std::to_string(rows_group);
                if(std::ifstream("bin/shared/"+multi+".spv")) return multi;
            }
            if(allowE4 && (width==640||width==6144) && lanes!=0){
                std::string e4=name+"_w"+std::to_string(width)+"_e4";
                if(std::ifstream("bin/shared/"+e4+".spv")) return e4;
            }
            if(width==640||width==1024||width==2048||width==6144||width==1536||width==4096||width==768||width==1408){
                std::string specialized=name+"_w"+std::to_string(width);
                if(std::ifstream("bin/shared/"+specialized+".spv")) name=specialized;
            }
            return name;
        };
        std::vector<Plan> steps;
        for(u32 i=0;i<nc;i++){
            auto& r=records[i];
            u32 op=r[0],x=r[2],y=1;
            check(op<std::size(shaders) && r[1]<nb && x && x<=262208,"Invalid dispatch record");
            if(op==17 && !refine && r[7]==0) continue;
            while(x>65535 && x%2==0){x/=2;y*=2;}
            std::string name;
            u32 rg=(op>=3&&op<=5&&r[8]==0)?r[10]:0;
            if(laned(op)) name=resolve(shaders[op],r[18],r[5],true,rg);
            else if(op==1) name=resolve(shaders[op],0,r[4],false);
            else if(op==24) name=resolve(shaders[op],0,r[5],false);
            else if(op==7) name=ropeName(shaders[op],r);
            else if(op==8){ std::string s=std::string("attention_d")+std::to_string(r[5]); name=std::ifstream("bin/shared/"+s+".spv")?s:std::string(shaders[op]); }
            else if(op==9){ std::string s=std::string("merge_a")+std::to_string(r[4]); name=std::ifstream("bin/shared/"+s+".spv")?s:std::string(shaders[op]); }
            else name=shaders[op];
            auto& spv=loadSpv(code,name);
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
        if(useBatch){
            std::unordered_map<std::string,std::vector<u32>> codeB;
            std::vector<Plan> stepsB;
            for(u32 i=0;i<body;i++){
                auto& r=records[i];
                u32 op=r[0];
                std::string name;
                if(laned(op)) name=resolve(bshaders[op],r[18],r[5],true);
                else if(op==1) name=resolve(bshaders[op],0,r[4],false);
                else if(op==24) name=resolve(bshaders[op],0,r[5],false);
                else if(op==7) name=ropeName(bshaders[op],r);
                else if(op==8){ std::string s=std::string("attentionb_d")+std::to_string(r[5]); name=std::ifstream("bin/shared/"+s+".spv")?s:std::string(bshaders[op]); }
                else if(op==9){ std::string s=std::string("mergeb_a")+std::to_string(r[4]); name=std::ifstream("bin/shared/"+s+".spv")?s:std::string(bshaders[op]); }
                else name=bshaders[op];
                auto& spv=loadSpv(codeB,name);
                u32 y=(op>=3&&op<=5)||(op>=18&&op<=23)||op==10||op==11?1:8;
                stepsB.push_back(gpu.spirv(spv,banks[r[1]],state,control,r[2],y,std::span<const u32>(r).subspan(3)));
            }
            auto& r=records.back();
            auto& spv=loadSpv(codeB,"advanceb");
            stepsB.push_back(gpu.spirv(spv,banks[r[1]],state,control,1,1,std::span<const u32>(r).subspan(3)));
            prefillB=gpu.sequence(stepsB);
        }
        if(ckptWords){
            auto copySpv=load_file<u32>("bin/shared/copystate.spv",1<<20);
            std::vector<Plan> saves,loads;
            u32 ckOff=0;
            for(auto [base,len]:regions){
                u32 gx=(len+63)/64;
                std::array<u32,4> ps{base,len,0u,ckOff};
                std::array<u32,4> pl{base,len,1u,ckOff};
                saves.push_back(gpu.spirv(copySpv,ckpt,state,control,gx,1,ps));
                loads.push_back(gpu.spirv(copySpv,ckpt,state,control,gx,1,pl));
                ckOff+=len;
            }
            saveState=gpu.sequence(saves);
            loadState=gpu.sequence(loads);
            hasCkpt=true;
        }
    }
    std::string device_name() const override { return gpu.info().device; }
    void set_sampling(const SamplingConfig& cfg) override { sampling = cfg; }

    void generate(std::span<const u32> prompt, u32 count, bool stop, const std::string& dump) override {
        u32 len = u32(prompt.size());
        check(len > 0 && len <= capacity && count && count <= capacity - len + 1, "Prompt + generated tokens exceed context");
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
        io[6] = 0;
        io[7] = std::bit_cast<float>(8u);
        io[8] = std::bit_cast<float>(stateWords);
        io[9] = std::bit_cast<float>(refineOn ? 1u : 0u);
        for (u32 i = 0; i < len; i++) {
            check(prompt[i] < vocab, "Token outside vocabulary");
            io[prefix + i] = std::bit_cast<float>(prompt[i]);
        }
        auto start = Clock::now();
        if (startPos > 0 && hasCkpt) loadState.run();
        control.write(io);
        u32 left = (len - 1) - startPos;
        if (useBatch) {
            while (left >= 8) {
                io[0] = std::bit_cast<float>(len - 1 - left);
                io[6] = io[0];
                control.write(io);
                prefillB.run();
                left -= 8;
            }
            io[0] = std::bit_cast<float>(len - 1 - left);
            io[6] = io[0];
            control.write(io);
        }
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
            if (hasCkpt) saveState.run();
            ckptTokens.resize(totalToks);
            for (u32 i = 0; i < totalToks; i++) ckptTokens[i] = std::bit_cast<u32>(io[prefix + i]);
        };
        output(0, 1);
        auto begin = Clock::now();
        bool overshot = false;
        while (made < count && !(stop && eos(token(made - 1)))) {
            u32 n = (batch > 1 && count - made >= batch) ? batch : 1;
            if (n > 1) {
                saveCheckpoint(len + made - 1);
                decBatch.run();
            } else decode.run();
            control.read(io);
            check(std::bit_cast<u32>(io[0]) == len + made + n - 1, "Decode cursor mismatch");
            u32 until = made + n;
            if (stop) for (u32 j = made; j < until; j++) {
                if (eos(token(j))) {
                    if (j + 1 < until) overshot = true;
                    until = j + 1;
                    break;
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
