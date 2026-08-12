#include "rope_cpu.hpp"

#include "../../cpu_common.hpp"

#include <cmath>

namespace llaisys::ops::cpu {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    dispatchFloatType(out->dtype(), [&](auto type_tag) {
        using T = typename decltype(type_tag)::type;
        auto *y = reinterpret_cast<T *>(out->data());
        const auto *x = reinterpret_cast<const T *>(in->data());
        const auto *positions = reinterpret_cast<const int64_t *>(pos_ids->data());
        const size_t sequence = in->shape()[0];
        const size_t heads = in->shape()[1];
        const size_t dimension = in->shape()[2];
        const size_t half = dimension / 2;
        for (size_t token = 0; token < sequence; ++token) {
            for (size_t feature = 0; feature < half; ++feature) {
                const float angle = static_cast<float>(positions[token])
                                    / std::pow(theta, 2.0f * static_cast<float>(feature) / static_cast<float>(dimension));
                const float sine = std::sin(angle);
                const float cosine = std::cos(angle);
                for (size_t head = 0; head < heads; ++head) {
                    const size_t base = (token * heads + head) * dimension;
                    const float a = toFloat(x[base + feature]);
                    const float b = toFloat(x[base + half + feature]);
                    y[base + feature] = fromFloat<T>(a * cosine - b * sine);
                    y[base + half + feature] = fromFloat<T>(b * cosine + a * sine);
                }
            }
        }
    });
}
} // namespace llaisys::ops::cpu
