#include "op.hpp"

#include "../../utils.hpp"
#include "cpu/self_attention_cpu.hpp"

#include <cmath>

namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());
    CHECK_ARGUMENT(attn_val->ndim() == 3 && q->ndim() == 3 && k->ndim() == 3 && v->ndim() == 3, "Self-attention tensors must be 3D.");
    CHECK_ARGUMENT(q->shape()[0] <= k->shape()[0] && k->shape()[0] == v->shape()[0], "Self-attention sequence lengths are invalid.");
    CHECK_ARGUMENT(q->shape()[1] % k->shape()[1] == 0 && k->shape()[1] == v->shape()[1], "Self-attention head counts are invalid.");
    CHECK_ARGUMENT(q->shape()[2] == k->shape()[2], "Self-attention query and key dimensions must match.");
    const std::vector<size_t> expected_shape{q->shape()[0], q->shape()[1], v->shape()[2]};
    CHECK_ARGUMENT(attn_val->shape() == expected_shape, "Self-attention output shape is invalid.");
    CHECK_ARGUMENT(std::isfinite(scale), "Self-attention scale must be finite.");
    CHECK_ARGUMENT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(), "Self-attention tensors must be contiguous.");
    if (attn_val->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::selfAttention(attn_val, q, k, v, scale);
    }
    EXCEPTION_UNSUPPORTED_DEVICE;
}
} // namespace llaisys::ops
