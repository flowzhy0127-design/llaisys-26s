#include "swiglu_cpu.hpp"

#include "../../cpu_common.hpp"

#include <cmath>

namespace llaisys::ops::cpu {
void swiglu(tensor_t out, tensor_t gate, tensor_t up) {
    dispatchFloatType(out->dtype(), [&](auto type_tag) {
        using T = typename decltype(type_tag)::type;
        auto *output = reinterpret_cast<T *>(out->data());
        const auto *gate_data = reinterpret_cast<const T *>(gate->data());
        const auto *up_data = reinterpret_cast<const T *>(up->data());
        for (size_t i = 0; i < out->numel(); ++i) {
            const float gate_value = toFloat(gate_data[i]);
            output[i] = fromFloat<T>(toFloat(up_data[i]) * gate_value / (1.0f + std::exp(-gate_value)));
        }
    });
}
} // namespace llaisys::ops::cpu
