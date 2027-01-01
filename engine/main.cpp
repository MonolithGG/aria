#include "banked.hpp"
#include "common.hpp"
#include "../models_spec/gemma3/optimized.hpp"
#include "../models_spec/qwen3_5/optimized.hpp"
#include <sstream>

using namespace aria;

static std::unique_ptr<ModelEngine> create_engine(
    const std::string& path, std::array<u32, 5> lanes, u32 splits, u32 chunk, bool refine, u32 capacity) {
    std::ifstream in(path, std::ios::binary);
    check(bool(in), "Cannot open " + path);
    std::array<u32, 16> hdr{};
    in.read(reinterpret_cast<char*>(hdr.data()), sizeof(hdr));
    check(bool(in) && hdr[6] == 0x41495241, "Invalid Aria weight file");
    if (hdr[12] == 2 && capacity <= 32768) return std::make_unique<BankedEngine>(path,chunk,refine,capacity);
    check(hdr[12] == 0 || (hdr[12] == 1 && capacity <= hdr[13]), "Unsupported format or context");
    u32 arch = hdr[10];
    if (arch == 0) return std::make_unique<Gemma3Engine>(path, lanes, splits, chunk, refine, capacity);
    if (arch == 1) return std::make_unique<Qwen35Engine>(path, lanes, splits, chunk, refine, capacity);
    throw std::runtime_error("Unsupported Aria architecture ID: " + std::to_string(arch));
}

int main(int argc, char** argv) try {
    check(argc == 11, "aria.exe FILE P0 P1 P2 P3 VOCAB SPLITS BATCH REFINE CONTEXT");
    auto arg = [&](int i) { return u32(std::stoul(argv[i])); };
    auto t = Clock::now();
    auto engine = create_engine(argv[1], {arg(2), arg(3), arg(4), arg(5), arg(6)}, arg(7), arg(8), arg(9) != 0, arg(10));
    std::cout << "READY " << seconds(t) << " " << engine->device_name() << std::endl;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "EXIT") break;
        if (line.rfind("CFG ", 0) == 0) {
            SamplingConfig cfg{};
            std::istringstream s(line.substr(4));
            check(bool(s >> cfg.repPenalty >> cfg.repWindow >> cfg.temperature >> cfg.minP >> cfg.rngSeed),
                  "Expected CFG rep win temp minp seed");
            engine->set_sampling(cfg);
            continue;
        }
        std::istringstream row(line);
        u32 count, stop, id;
        std::string dump;
        check(bool(row >> count >> stop >> dump), "Expected count stop dump ids");
        std::vector<u32> prompt;
        while (row >> id) prompt.push_back(id);
        engine->generate(prompt, count, stop != 0, dump);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Aria: " << e.what() << "\n";
    return 1;
}
