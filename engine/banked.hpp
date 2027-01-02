#pragma once
#include "common.hpp"
#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <thread>
#include <unordered_set>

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
    Plan prefillB, prefillB4, saveState, loadState;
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
        {
            constexpr u32 chunkWords=4u<<20; // 16 MiB ping-pong -> 32 MiB host RAM, zero-init free, overlaps disk+DMA
            struct Chunk { u32 bank, wordOff, words; };
            std::vector<Chunk> chunks;
            banks.reserve(nb);
            uint64_t cursor=2048;
            for(u32 bi=0;bi<nb;bi++){
                u32 bytes=sizes[bi];
                check(bytes && bytes%4==0 && bytes<=512u*1024*1024 && cursor+bytes<=index,"Invalid bank");
                u32 totalWords=bytes/4;
                banks.push_back(gpu.allocate(totalWords));
                for(u32 off=0;off<totalWords;off+=chunkWords)
                    chunks.push_back({bi,off,std::min(chunkWords,totalWords-off)});
                cursor+=bytes;
            }
            check(cursor==index,"Weight bank length mismatch");
            u32 bufWords=0;
            for(auto& c:chunks) bufWords=std::max(bufWords,c.words);
            std::unique_ptr<float[]> bufs[2]={
                std::make_unique_for_overwrite<float[]>(bufWords),
                std::make_unique_for_overwrite<float[]>(bufWords)
            };
            std::mutex mtx;
            std::condition_variable cv;
            bool slotReady[2]={false,false}, slotBusy[2]={false,false};
            bool readFailed=false, abortRead=false;
            std::thread reader([&](){
                try {
                    f.seekg(static_cast<std::streamoff>(2048),std::ios::beg);
                    for(size_t k=0;k<chunks.size();k++){
                        int s=int(k&1);
                        {
                            std::unique_lock<std::mutex> lk(mtx);
                            cv.wait(lk,[&]{ return !slotBusy[s] || abortRead; });
                            if(abortRead) return;
                        }
                        if(!f.read(reinterpret_cast<char*>(bufs[s].get()),static_cast<std::streamsize>(size_t(chunks[k].words)*4))){
                            std::lock_guard<std::mutex> lk(mtx);
                            readFailed=true; slotReady[s]=true;
                            cv.notify_all();
                            return;
                        }
                        {
                            std::lock_guard<std::mutex> lk(mtx);
                            slotReady[s]=true; slotBusy[s]=true;
                        }
                        cv.notify_all();
                    }
                } catch(...) {
                    std::lock_guard<std::mutex> lk(mtx);
                    readFailed=true; slotReady[0]=slotReady[1]=true;
                    cv.notify_all();
                }
            });
            try {
                for(size_t k=0;k<chunks.size();k++){
                    int s=int(k&1);
                    bool fail=false;
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv.wait(lk,[&]{ return slotReady[s] || readFailed; });
                        fail=readFailed; slotReady[s]=false;
                    }
                    check(!fail,"Short bank read");
                    banks[chunks[k].bank].write(std::span<const float>(bufs[s].get(),chunks[k].words),chunks[k].wordOff);
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        slotBusy[s]=false;
                    }
                    cv.notify_all();
                }
            } catch(...) {
                { std::lock_guard<std::mutex> lk(mtx); abortRead=true; }
                cv.notify_all();
                if(reader.joinable()) reader.join();
                throw;
            }
            reader.join();
        }
        state=gpu.allocate(words+scratchWords);
        control=gpu.allocate(u32(io.size()));
        if(ckptWords) ckpt=gpu.allocate(ckptWords);
        std::unordered_set<std::string> availSpv;
        for(const auto& entry:std::filesystem::directory_iterator("bin/shared")){
            if(entry.is_regular_file() && entry.path().extension()==".spv")
                availSpv.insert(entry.path().stem().string());
        }
        auto hasSpv=[&](const std::string& n){ return availSpv.find(n)!=availSpv.end(); };
        std::unordered_map<std::string,std::vector<u32>> code;
        auto loadSpv=[&](std::unordered_map<std::string,std::vector<u32>>& cache,const std::string& name)->std::vector<u32>&{
            auto it=cache.find(name);
            if(it==cache.end()) it=cache.emplace(name,load_file<u32>("bin/shared/"+name+".spv",1<<20)).first;
            return it->second;
        };
        auto ropeName=[&](const char* base,const std::array<u32,19>& r){
            if(r[12]==0) return std::string(base);
            std::string n=std::string(base)+"_d"+std::to_string(r[6])+"_r"+std::to_string(r[7])+"_a"+std::to_string(r[8]);
            if(hasSpv(n)) return n;
            return std::string(base);
        };
        auto resolve=[&](const char* base,u32 lanes,u32 width,bool allowE4,u32 rows_group=0){
            std::string name=shaderName(base,lanes);
            if(rows_group>1 && (width==1536 || width==4096 || width==768)){
                std::string multi=name+"_w"+std::to_string(width)+"_r"+std::to_string(rows_group);
                if(hasSpv(multi)) return multi;
            }
            if(allowE4 && (width==640||width==6144) && lanes!=0){
                std::string e4=name+"_w"+std::to_string(width)+"_e4";
                if(hasSpv(e4)) return e4;
            }
            if(width==640||width==1024||width==2048||width==6144||width==1536||width==4096||width==768||width==1408){
                std::string specialized=name+"_w"+std::to_string(width);
                if(hasSpv(specialized)) name=specialized;
            }
            return name;
        };
        std::vector<Plan> steps;
        u32 bodySteps=0;
        for(u32 i=0;i<nc;i++){
            auto& r=records[i];
            u32 op=r[0],x=r[2],y=1;
            check(op<std::size(shaders) && r[1]<nb && x && x<=262208,"Invalid dispatch record");
            if(op==17 && !refine && r[7]==0){
                if(i+1==body) bodySteps=u32(steps.size());
                continue;
            }
            if(op==11 && r[4]==16 && r[8]!=0 && r[9]!=0 && r[7]%64u==0){
                auto pc=std::span<const u32>(r).subspan(3);
                steps.push_back(gpu.spirv(loadSpv(code,"deltaconv"),banks[r[1]],state,control,r[7]/64u,1,pc));
                steps.push_back(gpu.spirv(loadSpv(code,"deltarec"),banks[r[1]],state,control,128u,1,pc));
                steps.push_back(gpu.spirv(loadSpv(code,"deltanorm"),banks[r[1]],state,control,16u,1,pc));
                if(i+1==body) bodySteps=u32(steps.size());
                continue;
            }
            std::string name;
            if(op==5 && r[8]==0 && r[9]>0 && r[5]%128u==0){
                u32 width=r[5], rows=r[9];
                bool rs=(r[16]!=0u);
                if(width==640u && rs){
                    x=(rows+3u)/4u; y=1; name="mvd4s_w640";
                }else if(width==640u){
                    x=(rows+3u)/4u; y=1; name="mvd1_4_16_e8";
                }else if(width%1024u==0 && rows<2048u){
                    x=rows; y=1; name=rs?"mvd1_4s_64_e16":"mvd1_4_64_e16";
                }else{
                    u32 lanes=(width%512u==0)?(rows>=32768u?32u:64u):((width%256u==0)?32u:16u);
                    u32 rpt=(lanes==64u)?(rows>=2048u?4u:2u):(rows>=4096u?4u:2u);
                    u32 per=(64u/lanes)*rpt;
                    x=(rows+per-1u)/per; y=1;
                    name="mvd4"+std::string(rs?"s_":"_")+std::to_string(lanes)+"_r"+std::to_string(rpt);
                }
            }else if((op==3||op==4) && r[8]==0 && r[9]>0 && (r[5]==640u || r[5]==6144u)){
                // BF16/Q8: use mvd1 where it strictly beats legacy (w640 lm_head/dense and w6144 replacing _e4).
                u32 bits=(op==3?16u:8u), width=r[5], rows=r[9];
                u32 lanes=(width==6144u)?64u:32u, elems=(width==6144u)?16u:4u;
                u32 per=64u/lanes;
                x=(rows+per-1u)/per; y=1;
                name="mvd1_"+std::to_string(bits)+"_"+std::to_string(lanes)+"_e"+std::to_string(elems);
                std::string fw=name+"_w"+std::to_string(width);
                if(hasSpv(fw)) name=fw;
            }else if(op==20 && r[8]>0 && r[5]%128u==0){
                u32 width=r[5], rows=r[8];
                if(width==640u){
                    x=(rows+3u)/4u; y=1; name="upd1_4_16_e8";
                }else{
                    u32 lanes=(width%512u==0)?(rows>=4096u?32u:64u):((width%256u==0)?32u:16u);
                    u32 per=(64u/lanes)*2u;
                    x=(rows+per-1u)/per; y=1;
                    name="upd4_"+std::to_string(lanes);
                }
            }else if(op==23 && r[16]>0 && r[5]%128u==0){
                u32 width=r[5], rows=r[16];
                if(width==640u){
                    x=(rows+3u)/4u; y=1; name="splitd1_4_16_e8";
                }else{
                    u32 lanes=(width%512u==0)?64u:((width%256u==0)?32u:16u);
                    u32 rpt=(lanes==16u)?2u:(rows>=2048u?4u:2u);
                    u32 per=(64u/lanes)*rpt;
                    x=(rows+per-1u)/per; y=1;
                    name="splitd4_"+std::to_string(lanes)+"_r"+std::to_string(rpt);
                }
            }else if(op==28 && r[5]%256u==0 && r[8]>0 && r[13]>0){
                x=(r[8]+3u)/4u; y=r[13]; name="moeupd4";
            }else if(op==31 && r[5]%128u==0 && r[8]>0){
                x=(r[8]+7u)/8u; y=1; name="moedownd4";
            }else{
                u32 rg=(op>=3&&op<=5&&r[8]==0)?r[10]:0;
                if(laned(op)) name=resolve(shaders[op],r[18],r[5],true,rg);
                else if(op==1) name=resolve(shaders[op],0,r[4],false);
                else if(op==24) name=resolve(shaders[op],0,r[5],false);
                else if(op==7) name=ropeName(shaders[op],r);
                else if(op==8){ std::string s=std::string("attention_d")+std::to_string(r[5]); name=hasSpv(s)?s:std::string(shaders[op]); }
                else if(op==9){ std::string s=std::string("merge_a")+std::to_string(r[4]); name=hasSpv(s)?s:std::string(shaders[op]); }
                else name=shaders[op];
            }
            while(x>65535 && x%2==0){x/=2;y*=2;}
            auto& spv=loadSpv(code,name);
            steps.push_back(gpu.spirv(spv,banks[r[1]],state,control,x,y,std::span<const u32>(r).subspan(3)));
            if(i+1==body) bodySteps=u32(steps.size());
        }
        auto advance=steps.back();
        steps.pop_back();
        decode=gpu.sequence(steps);
        steps.resize(bodySteps);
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
                if(op==11 && r[4]==16 && r[8]!=0 && r[9]!=0 && r[7]%64u==0){
                    auto pc=std::span<const u32>(r).subspan(3);
                    stepsB.push_back(gpu.spirv(loadSpv(codeB,"deltaconvb"),banks[r[1]],state,control,r[7]/64u,1,pc));
                    stepsB.push_back(gpu.spirv(loadSpv(codeB,"deltarecb"),banks[r[1]],state,control,128u,1,pc));
                    stepsB.push_back(gpu.spirv(loadSpv(codeB,"deltanormb"),banks[r[1]],state,control,16u,8,pc));
                    continue;
                }
                std::string name;
                u32 gx=r[2], gy=8;
                if(op>=3&&op<=5 && r[8]==0 && r[16]==0 && r[9]>0){
                    static constexpr const char* tmv[3]={"mvbt16","mvbt8","mvbt4"};
                    name=tmv[op-3];
                    gx=(op==3)?((r[9]+15u)/16u):((r[9]+31u)/32u); gy=1;
                }else if(op>=18&&op<=20 && r[8]>0){
                    static constexpr const char* tup[3]={"upbt16","upbt8","upbt4"};
                    name=tup[op-18];
                    gx=(r[8]+15u)/16u; gy=1;
                }else if(op>=21&&op<=23 && r[16]>0){
                    static constexpr const char* tsp[3]={"splitbt16","splitbt8","splitbt4"};
                    name=tsp[op-21];
                    gx=(op==21)?((r[16]+15u)/16u):((r[16]+31u)/32u); gy=1;
                }else if(op==28 && r[5]%256u==0 && r[8]>0 && r[13]>0){
                    name="moeupbt4"; gx=(r[8]+3u)/4u; gy=8u*r[13];
                }else if(op==31 && r[5]%128u==0 && r[8]>0){
                    name="moedownbt4"; gx=(r[8]+7u)/8u; gy=8;
                }else{
                    if(laned(op)) name=resolve(bshaders[op],r[18],r[5],true);
                    else if(op==1) name=resolve(bshaders[op],0,r[4],false);
                    else if(op==24) name=resolve(bshaders[op],0,r[5],false);
                    else if(op==7) name=ropeName(bshaders[op],r);
                    else if(op==8){ std::string s=std::string("attentionb_d")+std::to_string(r[5]); name=hasSpv(s)?s:std::string(bshaders[op]); }
                    else if(op==9){ std::string s=std::string("mergeb_a")+std::to_string(r[4]); name=hasSpv(s)?s:std::string(bshaders[op]); }
                    else name=bshaders[op];
                    gy=(op>=3&&op<=5)||(op>=18&&op<=23)||op==10||op==11?1:8;
                }
                auto& spv=loadSpv(codeB,name);
                stepsB.push_back(gpu.spirv(spv,banks[r[1]],state,control,gx,gy,std::span<const u32>(r).subspan(3)));
            }
            auto& r=records.back();
            auto& spv=loadSpv(codeB,"advanceb");
            stepsB.push_back(gpu.spirv(spv,banks[r[1]],state,control,1,1,std::span<const u32>(r).subspan(3)));
            prefillB=gpu.sequence(stepsB);
            prefillB4=gpu.sequence(std::vector<Plan>(4,prefillB));
        }
        if(ckptWords){
            auto copySpv=load_file<u32>("bin/shared/copystate.spv",1<<20);
            std::vector<Plan> saves,loads;
            u32 ckOff=0;
            for(auto [base,len]:regions){
                u32 gx=(len+1023u)/1024u;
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
        io[6] = io[0];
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
            while (left >= 32) { prefillB4.run(); left -= 32; }
            while (left >= 8) { prefillB.run(); left -= 8; }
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
            std::vector<float> outLogits(vocab);
            state.read(outLogits, logits);
            std::ofstream out(dump, std::ios::binary);
            out.write(reinterpret_cast<const char*>(outLogits.data()), size_t(vocab) * 4);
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
                if (stop) saveCheckpoint(len + made - 1);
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
