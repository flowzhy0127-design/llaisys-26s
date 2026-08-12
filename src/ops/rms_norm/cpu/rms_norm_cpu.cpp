#include "rms_norm_cpu.hpp"

#include "../../cpu_common.hpp"

#include <cmath>

namespace llaisys::ops::cpu {
void rmsNorm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    dispatchFloatType(out->dtype(), [&](auto type_tag) {
        using T = typename decltype(type_tag)::type;
        auto *y = reinterpret_cast<T *>(out->data());
        const auto *x = reinterpret_cast<const T *>(in->data());
        const auto *w = reinterpret_cast<const T *>(weight->data());
        const size_t width = in->shape().back();
        const size_t rows = in->numel() / width;
        for (size_t row = 0; row < rows; ++row) {
            float sum = 0.0f;
            for (size_t column = 0; column < width; ++column) {
                const float value = toFloat(x[row * width + column]);
                sum += value * value;
            }
            const float scale = 1.0f / std::sqrt(sum / static_cast<float>(width) + eps);
            for (size_t column = 0; column < width; ++column) {
                y[row * width + column] = fromFloat<T>(toFloat(x[row * width + column]) * scale * toFloat(w[column]));
            }
        }
    });
}
} // namespace llaisys::ops::cpu
