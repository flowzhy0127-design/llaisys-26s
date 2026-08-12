#include "linear_cpu.hpp"

#include "../../cpu_common.hpp"

namespace llaisys::ops::cpu {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    dispatchFloatType(out->dtype(), [&](auto type_tag) {
        using T = typename decltype(type_tag)::type;
        auto *y = reinterpret_cast<T *>(out->data());
        const auto *x = reinterpret_cast<const T *>(in->data());
        const auto *w = reinterpret_cast<const T *>(weight->data());
        const auto *b = bias == nullptr ? nullptr : reinterpret_cast<const T *>(bias->data());
        const size_t rows = in->shape()[0];
        const size_t input_size = in->shape()[1];
        const size_t output_size = weight->shape()[0];
        parallelFor(rows * output_size, input_size, [&](size_t begin, size_t end) {
            for (size_t output_index = begin; output_index < end; ++output_index) {
                const size_t row = output_index / output_size;
                const size_t column = output_index % output_size;
                float sum = b == nullptr ? 0.0f : toFloat(b[column]);
                for (size_t k = 0; k < input_size; ++k) {
                    sum += toFloat(x[row * input_size + k]) * toFloat(w[column * input_size + k]);
                }
                y[output_index] = fromFloat<T>(sum);
            }
        });
    });
}
} // namespace llaisys::ops::cpu
