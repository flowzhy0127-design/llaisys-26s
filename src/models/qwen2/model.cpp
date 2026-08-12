#include "model.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../ops/add/op.hpp"
#include "../../ops/argmax/op.hpp"
#include "../../ops/embedding/op.hpp"
#include "../../ops/linear/op.hpp"
#include "../../ops/rms_norm/op.hpp"
#include "../../ops/rope/op.hpp"
#include "../../ops/self_attention/op.hpp"
#include "../../ops/swiglu/op.hpp"
#include "../../utils.hpp"

#include <algorithm>
#include <cmath>

namespace llaisys::models::qwen2 {

Model::Model(const LlaisysQwen2Meta &meta,
             llaisysDeviceType_t device_type,
             const std::vector<int> &device_ids)
    : _meta(meta), _device_type(device_type), _device_id(device_ids.empty() ? -1 : device_ids.front()) {
    CHECK_ARGUMENT(!device_ids.empty(), "Qwen2 requires at least one device.");
    CHECK_ARGUMENT(device_type == LLAISYS_DEVICE_CPU, "Qwen2 assignment backend currently supports CPU inference.");
    CHECK_ARGUMENT(_meta.nlayer > 0 && _meta.hs > 0 && _meta.nh > 0 && _meta.nkvh > 0,
                   "Qwen2 model dimensions must be positive.");
    CHECK_ARGUMENT(_meta.dh > 0 && _meta.di > 0 && _meta.maxseq > 0 && _meta.voc > 0,
                   "Qwen2 model dimensions must be positive.");
    CHECK_ARGUMENT(_meta.hs == _meta.nh * _meta.dh, "Qwen2 hidden size must equal attention heads times head dimension.");
    CHECK_ARGUMENT(_meta.nh % _meta.nkvh == 0, "Qwen2 attention heads must be divisible by KV heads.");
    CHECK_ARGUMENT(_meta.dh % 2 == 0, "Qwen2 head dimension must be even.");
    CHECK_ARGUMENT(std::isfinite(_meta.epsilon) && _meta.epsilon > 0.0f, "Qwen2 RMS epsilon is invalid.");
    CHECK_ARGUMENT(std::isfinite(_meta.theta) && _meta.theta > 0.0f, "Qwen2 RoPE theta is invalid.");
    createWeights();
}

tensor_t Model::createTensor(const std::vector<size_t> &shape, llaisysDataType_t dtype) const {
    return Tensor::create(shape, dtype, _device_type, _device_id);
}

void Model::createWeights() {
    const size_t query_size = _meta.nh * _meta.dh;
    const size_t kv_size = _meta.nkvh * _meta.dh;
    _weights.in_embed = createTensor({_meta.voc, _meta.hs}, _meta.dtype);
    _weights.out_embed = createTensor({_meta.voc, _meta.hs}, _meta.dtype);
    _weights.out_norm_w = createTensor({_meta.hs}, _meta.dtype);
    _weights.layers.reserve(_meta.nlayer);

    for (size_t layer = 0; layer < _meta.nlayer; ++layer) {
        _weights.layers.push_back(LayerWeights{
            createTensor({_meta.hs}, _meta.dtype),
            createTensor({query_size, _meta.hs}, _meta.dtype),
            createTensor({query_size}, _meta.dtype),
            createTensor({kv_size, _meta.hs}, _meta.dtype),
            createTensor({kv_size}, _meta.dtype),
            createTensor({kv_size, _meta.hs}, _meta.dtype),
            createTensor({kv_size}, _meta.dtype),
            createTensor({_meta.hs, query_size}, _meta.dtype),
            createTensor({_meta.hs}, _meta.dtype),
            createTensor({_meta.di, _meta.hs}, _meta.dtype),
            createTensor({_meta.di, _meta.hs}, _meta.dtype),
            createTensor({_meta.hs, _meta.di}, _meta.dtype),
        });
    }
    _key_cache.resize(_meta.nlayer);
    _value_cache.resize(_meta.nlayer);
}

Weights &Model::weights() {
    return _weights;
}

void Model::copyContiguous(const tensor_t &destination, const tensor_t &source) const {
    CHECK_SAME_DEVICE(destination, source);
    CHECK_SAME_SHAPE(destination->shape(), source->shape());
    CHECK_SAME_DTYPE(destination->dtype(), source->dtype());
    CHECK_ARGUMENT(destination->isContiguous() && source->isContiguous(), "Qwen2 cache copies must be contiguous.");
    core::context().setDevice(_device_type, _device_id);
    core::context().runtime().api()->memcpy_sync(
        destination->data(), source->data(), destination->numel() * destination->elementSize(), LLAISYS_MEMCPY_D2D);
}

void Model::ensureCacheCapacity(size_t required) {
    CHECK_ARGUMENT(required <= _meta.maxseq, "Qwen2 input exceeds maximum sequence length.");
    if (required <= _cache_capacity) {
        return;
    }
    size_t new_capacity = _cache_capacity == 0 ? std::min(size_t(16), _meta.maxseq) : _cache_capacity;
    while (new_capacity < required) {
        new_capacity = std::min(new_capacity * 2, _meta.maxseq);
    }

    for (size_t layer = 0; layer < _meta.nlayer; ++layer) {
        auto new_key = createTensor({new_capacity, _meta.nkvh, _meta.dh}, _meta.dtype);
        auto new_value = createTensor({new_capacity, _meta.nkvh, _meta.dh}, _meta.dtype);
        if (_cache_length > 0) {
            copyContiguous(new_key->slice(0, 0, _cache_length), _key_cache[layer]->slice(0, 0, _cache_length));
            copyContiguous(new_value->slice(0, 0, _cache_length), _value_cache[layer]->slice(0, 0, _cache_length));
        }
        _key_cache[layer] = std::move(new_key);
        _value_cache[layer] = std::move(new_value);
    }
    _cache_capacity = new_capacity;
}

void Model::reset() {
    _cache_length = 0;
}

int64_t Model::infer(const int64_t *token_ids, size_t ntoken) {
    CHECK_ARGUMENT(token_ids != nullptr && ntoken > 0, "Qwen2 inference requires input tokens.");
    CHECK_ARGUMENT(ntoken <= _meta.maxseq - _cache_length, "Qwen2 input exceeds maximum sequence length.");
    for (size_t i = 0; i < ntoken; ++i) {
        CHECK_ARGUMENT(token_ids[i] >= 0 && static_cast<size_t>(token_ids[i]) < _meta.voc, "Qwen2 token ID is out of range.");
    }

    const size_t total_length = _cache_length + ntoken;
    const size_t query_size = _meta.nh * _meta.dh;
    const size_t kv_size = _meta.nkvh * _meta.dh;
    ensureCacheCapacity(total_length);

    auto input_ids = createTensor({ntoken}, LLAISYS_DTYPE_I64);
    input_ids->load(token_ids);
    std::vector<int64_t> positions(ntoken);
    for (size_t token = 0; token < ntoken; ++token) {
        positions[token] = static_cast<int64_t>(_cache_length + token);
    }
    auto position_ids = createTensor({ntoken}, LLAISYS_DTYPE_I64);
    position_ids->load(positions.data());

    auto hidden = createTensor({ntoken, _meta.hs}, _meta.dtype);
    ops::embedding(hidden, input_ids, _weights.in_embed);

    for (size_t layer_index = 0; layer_index < _meta.nlayer; ++layer_index) {
        const auto &layer = _weights.layers[layer_index];
        auto normalized = createTensor({ntoken, _meta.hs}, _meta.dtype);
        ops::rms_norm(normalized, hidden, layer.attn_norm_w, _meta.epsilon);

        auto query_flat = createTensor({ntoken, query_size}, _meta.dtype);
        auto key_flat = createTensor({ntoken, kv_size}, _meta.dtype);
        auto value_destination = _value_cache[layer_index]->slice(0, _cache_length, total_length);
        ops::linear(query_flat, normalized, layer.attn_q_w, layer.attn_q_b);
        ops::linear(key_flat, normalized, layer.attn_k_w, layer.attn_k_b);
        ops::linear(value_destination->view({ntoken, kv_size}), normalized, layer.attn_v_w, layer.attn_v_b);

        auto rotated_query = createTensor({ntoken, _meta.nh, _meta.dh}, _meta.dtype);
        auto key_destination = _key_cache[layer_index]->slice(0, _cache_length, total_length);
        ops::rope(rotated_query, query_flat->view({ntoken, _meta.nh, _meta.dh}), position_ids, _meta.theta);
        ops::rope(key_destination, key_flat->view({ntoken, _meta.nkvh, _meta.dh}), position_ids, _meta.theta);

        auto attention = createTensor({ntoken, _meta.nh, _meta.dh}, _meta.dtype);
        ops::self_attention(attention,
                            rotated_query,
                            _key_cache[layer_index]->slice(0, 0, total_length),
                            _value_cache[layer_index]->slice(0, 0, total_length),
                            1.0f / std::sqrt(static_cast<float>(_meta.dh)));

        auto attention_output = createTensor({ntoken, _meta.hs}, _meta.dtype);
        ops::linear(attention_output, attention->view({ntoken, query_size}), layer.attn_o_w, nullptr);
        auto post_attention = createTensor({ntoken, _meta.hs}, _meta.dtype);
        ops::add(post_attention, hidden, attention_output);

        ops::rms_norm(normalized, post_attention, layer.mlp_norm_w, _meta.epsilon);
        auto gate = createTensor({ntoken, _meta.di}, _meta.dtype);
        auto up = createTensor({ntoken, _meta.di}, _meta.dtype);
        ops::linear(gate, normalized, layer.mlp_gate_w, nullptr);
        ops::linear(up, normalized, layer.mlp_up_w, nullptr);
        auto activated = createTensor({ntoken, _meta.di}, _meta.dtype);
        ops::swiglu(activated, gate, up);
        auto mlp_output = createTensor({ntoken, _meta.hs}, _meta.dtype);
        ops::linear(mlp_output, activated, layer.mlp_down_w, nullptr);
        auto next_hidden = createTensor({ntoken, _meta.hs}, _meta.dtype);
        ops::add(next_hidden, post_attention, mlp_output);
        hidden = std::move(next_hidden);
    }

    _cache_length = total_length;
    auto final_hidden = createTensor({1, _meta.hs}, _meta.dtype);
    ops::rms_norm(final_hidden, hidden->slice(0, ntoken - 1, ntoken), _weights.out_norm_w, _meta.epsilon);
    auto logits = createTensor({1, _meta.voc}, _meta.dtype);
    ops::linear(logits, final_hidden, _weights.out_embed, nullptr);
    auto max_index = createTensor({1}, LLAISYS_DTYPE_I64);
    auto max_value = createTensor({1}, _meta.dtype);
    ops::argmax(max_index, max_value, logits->view({_meta.voc}));
    return *reinterpret_cast<const int64_t *>(max_index->data());
}

} // namespace llaisys::models::qwen2
