#include "self_attention_cpu.hpp"

#include "../../cpu_common.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace llaisys::ops::cpu {
void selfAttention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    dispatchFloatType(attn_val->dtype(), [&](auto type_tag) {
        using T = typename decltype(type_tag)::type;
        auto *output = reinterpret_cast<T *>(attn_val->data());
        const auto *queries = reinterpret_cast<const T *>(q->data());
        const auto *keys = reinterpret_cast<const T *>(k->data());
        const auto *values = reinterpret_cast<const T *>(v->data());
        const size_t query_length = q->shape()[0];
        const size_t key_length = k->shape()[0];
        const size_t heads = q->shape()[1];
        const size_t kv_heads = k->shape()[1];
        const size_t key_dimension = q->shape()[2];
        const size_t value_dimension = v->shape()[2];
        const size_t group_size = heads / kv_heads;
        const size_t prefix_length = key_length - query_length;
        std::vector<float> scores(key_length);

        for (size_t token = 0; token < query_length; ++token) {
            const size_t visible_keys = prefix_length + token + 1;
            for (size_t head = 0; head < heads; ++head) {
                const size_t kv_head = head / group_size;
                float maximum = -std::numeric_limits<float>::infinity();
                for (size_t key_token = 0; key_token < visible_keys; ++key_token) {
                    float score = 0.0f;
                    const size_t q_base = (token * heads + head) * key_dimension;
                    const size_t k_base = (key_token * kv_heads + kv_head) * key_dimension;
                    for (size_t feature = 0; feature < key_dimension; ++feature) {
                        score += toFloat(queries[q_base + feature]) * toFloat(keys[k_base + feature]);
                    }
                    scores[key_token] = score * scale;
                    maximum = std::max(maximum, scores[key_token]);
                }

                float denominator = 0.0f;
                for (size_t key_token = 0; key_token < visible_keys; ++key_token) {
                    scores[key_token] = std::exp(scores[key_token] - maximum);
                    denominator += scores[key_token];
                }
                for (size_t feature = 0; feature < value_dimension; ++feature) {
                    float sum = 0.0f;
                    for (size_t key_token = 0; key_token < visible_keys; ++key_token) {
                        const size_t v_base = (key_token * kv_heads + kv_head) * value_dimension;
                        sum += scores[key_token] / denominator * toFloat(values[v_base + feature]);
                    }
                    output[(token * heads + head) * value_dimension + feature] = fromFloat<T>(sum);
                }
            }
        }
    });
}
} // namespace llaisys::ops::cpu
