#include "llaisys/models/qwen2.h"

#include "llaisys_tensor.hpp"
#include "../models/qwen2/model.hpp"
#include "../utils.hpp"

#include <memory>
#include <vector>

struct LlaisysQwen2Model {
    std::unique_ptr<llaisys::models::qwen2::Model> model;
    LlaisysQwen2Weights weights{};
    std::vector<std::unique_ptr<LlaisysTensor>> handles;
    std::vector<llaisysTensor_t> attn_norm_w, attn_q_w, attn_q_b, attn_k_w, attn_k_b;
    std::vector<llaisysTensor_t> attn_v_w, attn_v_b, attn_o_w, mlp_norm_w;
    std::vector<llaisysTensor_t> mlp_gate_w, mlp_up_w, mlp_down_w;
};

namespace {
llaisysTensor_t makeHandle(LlaisysQwen2Model &model, const llaisys::tensor_t &tensor) {
    auto handle = std::make_unique<LlaisysTensor>();
    handle->tensor = tensor;
    auto *result = handle.get();
    model.handles.push_back(std::move(handle));
    return result;
}

void buildWeightHandles(LlaisysQwen2Model &model) {
    auto &weights = model.model->weights();
    const size_t count = weights.layers.size();
    model.handles.reserve(3 + 12 * count);
    model.weights.in_embed = makeHandle(model, weights.in_embed);
    model.weights.out_embed = makeHandle(model, weights.out_embed);
    model.weights.out_norm_w = makeHandle(model, weights.out_norm_w);

#define RESIZE_WEIGHT_FIELD(FIELD) model.FIELD.resize(count)
    RESIZE_WEIGHT_FIELD(attn_norm_w);
    RESIZE_WEIGHT_FIELD(attn_q_w);
    RESIZE_WEIGHT_FIELD(attn_q_b);
    RESIZE_WEIGHT_FIELD(attn_k_w);
    RESIZE_WEIGHT_FIELD(attn_k_b);
    RESIZE_WEIGHT_FIELD(attn_v_w);
    RESIZE_WEIGHT_FIELD(attn_v_b);
    RESIZE_WEIGHT_FIELD(attn_o_w);
    RESIZE_WEIGHT_FIELD(mlp_norm_w);
    RESIZE_WEIGHT_FIELD(mlp_gate_w);
    RESIZE_WEIGHT_FIELD(mlp_up_w);
    RESIZE_WEIGHT_FIELD(mlp_down_w);
#undef RESIZE_WEIGHT_FIELD

    for (size_t i = 0; i < count; ++i) {
        auto &layer = weights.layers[i];
        model.attn_norm_w[i] = makeHandle(model, layer.attn_norm_w);
        model.attn_q_w[i] = makeHandle(model, layer.attn_q_w);
        model.attn_q_b[i] = makeHandle(model, layer.attn_q_b);
        model.attn_k_w[i] = makeHandle(model, layer.attn_k_w);
        model.attn_k_b[i] = makeHandle(model, layer.attn_k_b);
        model.attn_v_w[i] = makeHandle(model, layer.attn_v_w);
        model.attn_v_b[i] = makeHandle(model, layer.attn_v_b);
        model.attn_o_w[i] = makeHandle(model, layer.attn_o_w);
        model.mlp_norm_w[i] = makeHandle(model, layer.mlp_norm_w);
        model.mlp_gate_w[i] = makeHandle(model, layer.mlp_gate_w);
        model.mlp_up_w[i] = makeHandle(model, layer.mlp_up_w);
        model.mlp_down_w[i] = makeHandle(model, layer.mlp_down_w);
    }

#define BIND_WEIGHT_FIELD(FIELD) model.weights.FIELD = model.FIELD.data()
    BIND_WEIGHT_FIELD(attn_norm_w);
    BIND_WEIGHT_FIELD(attn_q_w);
    BIND_WEIGHT_FIELD(attn_q_b);
    BIND_WEIGHT_FIELD(attn_k_w);
    BIND_WEIGHT_FIELD(attn_k_b);
    BIND_WEIGHT_FIELD(attn_v_w);
    BIND_WEIGHT_FIELD(attn_v_b);
    BIND_WEIGHT_FIELD(attn_o_w);
    BIND_WEIGHT_FIELD(mlp_norm_w);
    BIND_WEIGHT_FIELD(mlp_gate_w);
    BIND_WEIGHT_FIELD(mlp_up_w);
    BIND_WEIGHT_FIELD(mlp_down_w);
#undef BIND_WEIGHT_FIELD
}
} // namespace

__C {
    LlaisysQwen2Model *llaisysQwen2ModelCreate(const LlaisysQwen2Meta *meta,
                                                llaisysDeviceType_t device,
                                                int *device_ids,
                                                int ndevice) {
        CHECK_ARGUMENT(meta != nullptr && device_ids != nullptr && ndevice > 0, "Qwen2 model creation arguments are invalid.");
        auto result = std::make_unique<LlaisysQwen2Model>();
        result->model = std::make_unique<llaisys::models::qwen2::Model>(
            *meta, device, std::vector<int>(device_ids, device_ids + ndevice));
        buildWeightHandles(*result);
        return result.release();
    }

    void llaisysQwen2ModelDestroy(LlaisysQwen2Model *model) {
        delete model;
    }

    LlaisysQwen2Weights *llaisysQwen2ModelWeights(LlaisysQwen2Model *model) {
        CHECK_ARGUMENT(model != nullptr, "Qwen2 model must not be null.");
        return &model->weights;
    }

    void llaisysQwen2ModelReset(LlaisysQwen2Model *model) {
        CHECK_ARGUMENT(model != nullptr, "Qwen2 model must not be null.");
        model->model->reset();
    }

    int64_t llaisysQwen2ModelInfer(LlaisysQwen2Model *model, int64_t *token_ids, size_t ntoken) {
        CHECK_ARGUMENT(model != nullptr, "Qwen2 model must not be null.");
        return model->model->infer(token_ids, ntoken);
    }
}
