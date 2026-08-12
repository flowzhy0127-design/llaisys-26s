#pragma once

#include "llaisys/models/qwen2.h"

#include "../../tensor/tensor.hpp"

#include <vector>

namespace llaisys::models::qwen2 {

struct LayerWeights {
    tensor_t attn_norm_w;
    tensor_t attn_q_w;
    tensor_t attn_q_b;
    tensor_t attn_k_w;
    tensor_t attn_k_b;
    tensor_t attn_v_w;
    tensor_t attn_v_b;
    tensor_t attn_o_w;
    tensor_t mlp_norm_w;
    tensor_t mlp_gate_w;
    tensor_t mlp_up_w;
    tensor_t mlp_down_w;
};

struct Weights {
    tensor_t in_embed;
    tensor_t out_embed;
    tensor_t out_norm_w;
    std::vector<LayerWeights> layers;
};

class Model {
private:
    LlaisysQwen2Meta _meta;
    llaisysDeviceType_t _device_type;
    int _device_id;
    Weights _weights;
    std::vector<tensor_t> _key_cache;
    std::vector<tensor_t> _value_cache;
    size_t _cache_length = 0;
    size_t _cache_capacity = 0;

    tensor_t createTensor(const std::vector<size_t> &shape, llaisysDataType_t dtype) const;
    void createWeights();
    void ensureCacheCapacity(size_t required);
    void copyContiguous(const tensor_t &destination, const tensor_t &source) const;

public:
    Model(const LlaisysQwen2Meta &meta,
          llaisysDeviceType_t device_type,
          const std::vector<int> &device_ids);

    Weights &weights();
    void reset();
    int64_t infer(const int64_t *token_ids, size_t ntoken);
};

} // namespace llaisys::models::qwen2
