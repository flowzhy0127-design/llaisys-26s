#include "op.hpp"

#include "../../utils.hpp"
#include "cpu/rms_norm_cpu.hpp"

#include <cmath>

namespace llaisys::ops {
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    CHECK_ARGUMENT(out->shape() == in->shape() && in->ndim() >= 1, "RMS norm input and output shapes must match.");
    CHECK_ARGUMENT(weight->shape() == std::vector<size_t>{in->shape().back()}, "RMS norm weight shape is invalid.");
    CHECK_ARGUMENT(std::isfinite(eps) && eps >= 0.0f, "RMS norm epsilon must be finite and non-negative.");
    CHECK_ARGUMENT(out->isContiguous() && in->isContiguous() && weight->isContiguous(), "RMS norm tensors must be contiguous.");
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rmsNorm(out, in, weight, eps);
    }
    EXCEPTION_UNSUPPORTED_DEVICE;
}
} // namespace llaisys::ops
