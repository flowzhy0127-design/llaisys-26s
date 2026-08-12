#include "argmax_cpu.hpp"

#include "../../cpu_common.hpp"

namespace llaisys::ops::cpu {
void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    dispatchFloatType(vals->dtype(), [&](auto type_tag) {
        using T = typename decltype(type_tag)::type;
        const auto *input = reinterpret_cast<const T *>(vals->data());
        auto *output = reinterpret_cast<T *>(max_val->data());
        auto *index = reinterpret_cast<int64_t *>(max_idx->data());
        size_t best = 0;
        float best_value = toFloat(input[0]);
        for (size_t i = 1; i < vals->numel(); ++i) {
            const float value = toFloat(input[i]);
            if (value > best_value) {
                best = i;
                best_value = value;
            }
        }
        index[0] = static_cast<int64_t>(best);
        output[0] = input[best];
    });
}
} // namespace llaisys::ops::cpu
