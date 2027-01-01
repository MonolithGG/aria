#include "banked.hpp"
#include "common.hpp"
#include <sstream>

using namespace aria;

static std::unique_ptr<ModelEngine> create_engine(
    const std::string& path, u32 chunk, bool refine, u32 capacity) {
    std::ifstream in(path, std::ios::binary);
    check(bool(in), "Cannot open " + path);
    std::array<u32, 16> hdr{};
    in.read(reinterpret_cast<char*>(hdr.data()), sizeof(hdr));
    check(bool(in) && hdr[6] == 0x41495241, "Invalid Aria weight file");
    check(hdr[12] == 2, "Unsupported pack format (v1 packs were removed; repack from local weights)");
    return std::make_unique<BankedEngine>(path, chunk, refine, capacity);
}

int main(int argc, char** argv) try {
    check(argc == 5, "aria.exe FILE BATCH REFINE CONTEXT");
    auto arg = [&](int i) { return u32(std::stoul(argv[i])); };
    auto t = Clock::now();
    auto engine = create_engine(argv[1], arg(2), arg(3) != 0, arg(4));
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
