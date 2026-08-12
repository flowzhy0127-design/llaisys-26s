#include "op.hpp"

#include "../../utils.hpp"
#include "cpu/rope_cpu.hpp"

#include <cmath>

namespace llaisys::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    CHECK_ARGUMENT(in->ndim() == 3 && out->shape() == in->shape(), "RoPE input and output must have the same 3D shape.");
    CHECK_ARGUMENT(in->shape()[2] % 2 == 0, "RoPE head dimension must be even.");
    CHECK_ARGUMENT(pos_ids->dtype() == LLAISYS_DTYPE_I64 && pos_ids->shape() == std::vector<size_t>{in->shape()[0]}, "RoPE position IDs are invalid.");
    CHECK_ARGUMENT(std::isfinite(theta) && theta > 0.0f, "RoPE theta must be finite and positive.");
    CHECK_ARGUMENT(out->isContiguous() && in->isContiguous() && pos_ids->isContiguous(), "RoPE tensors must be contiguous.");
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rope(out, in, pos_ids, theta);
    }
    EXCEPTION_UNSUPPORTED_DEVICE;
}
} // namespace llaisys::ops
