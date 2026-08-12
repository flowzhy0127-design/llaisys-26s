#pragma once

#include "../tensor/tensor.hpp"
#include "../utils.hpp"

#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>

namespace llaisys::ops::cpu {

template <typename T>
struct TypeTag {
    using type = T;
};

template <typename T>
inline float toFloat(T value) {
    if constexpr (std::is_same_v<T, bf16_t>) {
        const uint32_t bits = static_cast<uint32_t>(value._v) << 16;
        float result;
        std::memcpy(&result, &bits, sizeof(result));
        return result;
    } else {
        return utils::cast<float>(value);
    }
}

template <typename T>
inline T fromFloat(float value) {
    if constexpr (std::is_same_v<T, bf16_t>) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        const uint32_t rounding_bias = 0x7fffU + ((bits >> 16) & 1U);
        return bf16_t{static_cast<uint16_t>((bits + rounding_bias) >> 16)};
    } else {
        return utils::cast<T>(value);
    }
}

template <typename Function>
inline void parallelFor(size_t count, size_t work_per_item, Function function) {
    constexpr size_t min_work_per_thread = 1U << 20;
    const size_t hardware_threads = std::max(1U, std::thread::hardware_concurrency());
    const size_t useful_threads = std::max(size_t(1), count * work_per_item / min_work_per_thread);
    const size_t thread_count = std::min({count, hardware_threads, useful_threads});
    if (thread_count <= 1) {
        function(0, count);
        return;
    }

    std::vector<std::thread> workers;
    workers.reserve(thread_count - 1);
    for (size_t thread = 1; thread < thread_count; ++thread) {
        const size_t begin = count * thread / thread_count;
        const size_t end = count * (thread + 1) / thread_count;
        workers.emplace_back(function, begin, end);
    }
    function(0, count / thread_count);
    for (auto &worker : workers) {
        worker.join();
    }
}

template <typename Function>
inline void dispatchFloatType(llaisysDataType_t dtype, Function &&function) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return function(TypeTag<float>{});
    case LLAISYS_DTYPE_F16:
        return function(TypeTag<fp16_t>{});
    case LLAISYS_DTYPE_BF16:
        return function(TypeTag<bf16_t>{});
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu
