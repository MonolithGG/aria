#pragma once
#include "duna.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace aria {
using namespace duna;
using Clock = std::chrono::steady_clock;

inline void check(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}

inline double seconds(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

template <class T>
std::vector<T> load_file(const std::string& path, size_t limit) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    check(bool(in), "Cannot open " + path);
    auto bytes = size_t(in.tellg());
    check(bytes && bytes % 4 == 0 && bytes <= limit, "Invalid file size: " + path);
    std::vector<T> data(bytes / 4);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(data.data()), bytes);
    check(bool(in), "Short read: " + path);
    return data;
}

inline std::vector<float> load_slice(std::ifstream& in, uint64_t byte_offset, u32 words) {
    std::vector<float> data(words);
    in.seekg(static_cast<std::streamoff>(byte_offset), std::ios::beg);
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size_t(words) * 4));
    check(bool(in), "Short bank read");
    return data;
}

struct SamplingConfig {
    float repPenalty = 1.0f;
    u32 repWindow = 0;
    float temperature = 0.0f;
    float minP = 0.0f;
    u32 rngSeed = 1;
};

struct ModelEngine {
    virtual ~ModelEngine() = default;
    virtual std::string device_name() const = 0;
    virtual void set_sampling(const SamplingConfig& cfg) = 0;
    virtual void generate(std::span<const u32> prompt, u32 count, bool stop, const std::string& dump) = 0;
};

} // namespace aria
