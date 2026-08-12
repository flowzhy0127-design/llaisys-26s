#include "op.hpp"

#include "../../utils.hpp"
#include "cpu/linear_cpu.hpp"

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    CHECK_ARGUMENT(out->ndim() == 2 && in->ndim() == 2 && weight->ndim() == 2, "Linear tensors must be 2D.");
    const std::vector<size_t> expected_shape{in->shape()[0], weight->shape()[0]};
    CHECK_ARGUMENT(in->shape()[1] == weight->shape()[1]
                       && out->shape() == expected_shape,
                   "Linear shapes are invalid.");
    CHECK_ARGUMENT(out->isContiguous() && in->isContiguous() && weight->isContiguous(), "Linear tensors must be contiguous.");
    if (bias != nullptr) {
        CHECK_SAME_DEVICE(out, bias);
        CHECK_SAME_DTYPE(out->dtype(), bias->dtype());
        CHECK_ARGUMENT(bias->shape() == std::vector<size_t>{weight->shape()[0]} && bias->isContiguous(), "Linear bias is invalid.");
    }
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::linear(out, in, weight, bias);
    }
    EXCEPTION_UNSUPPORTED_DEVICE;
}
} // namespace llaisys::ops
