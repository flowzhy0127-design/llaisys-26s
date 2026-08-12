#include "rearrange_cpu.hpp"

#include <cstring>

namespace llaisys::ops::cpu {
namespace {
void copyDimension(std::byte *out,
                   const std::byte *in,
                   const std::vector<size_t> &shape,
                   const std::vector<ptrdiff_t> &strides,
                   size_t element_size,
                   size_t dimension,
                   size_t &linear_index) {
    if (dimension == shape.size()) {
        std::memcpy(out + linear_index * element_size, in, element_size);
        ++linear_index;
        return;
    }
    for (size_t i = 0; i < shape[dimension]; ++i) {
        copyDimension(out, in + i * static_cast<size_t>(strides[dimension]) * element_size,
                      shape, strides, element_size, dimension + 1, linear_index);
    }
}
} // namespace

void rearrange(tensor_t out, tensor_t in) {
    size_t linear_index = 0;
    copyDimension(out->data(), in->data(), in->shape(), in->strides(), in->elementSize(), 0, linear_index);
}
} // namespace llaisys::ops::cpu
