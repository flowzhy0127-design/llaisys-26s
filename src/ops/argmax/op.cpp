#include "op.hpp"

#include "../../utils.hpp"
#include "cpu/argmax_cpu.hpp"

namespace llaisys::ops {
void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    CHECK_SAME_DEVICE(max_idx, max_val, vals);
    CHECK_ARGUMENT(vals->ndim() == 1 && vals->numel() > 0, "Argmax expects a non-empty 1D input.");
    CHECK_ARGUMENT(max_idx->shape() == std::vector<size_t>{1} && max_val->shape() == std::vector<size_t>{1}, "Argmax outputs must contain one element.");
    CHECK_ARGUMENT(max_idx->dtype() == LLAISYS_DTYPE_I64 && max_val->dtype() == vals->dtype(), "Argmax output dtypes are invalid.");
    CHECK_ARGUMENT(max_idx->isContiguous() && max_val->isContiguous() && vals->isContiguous(), "Argmax tensors must be contiguous.");
    if (vals->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::argmax(max_idx, max_val, vals);
    }
    EXCEPTION_UNSUPPORTED_DEVICE;
}
} // namespace llaisys::ops
