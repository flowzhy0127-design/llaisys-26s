# 大模型推理服务系统方向作业详解

这份文档对应当前仓库的真实实现，重点解释 Assignment #1 到 #3 的 CPU
版本。它不是通用大模型教程，也不声称仓库里已经有 CUDA、采样、HTTP 服务
或分布式推理。阅读时可以同时打开文中提到的源码文件逐段对照。

## 1. 这个推理系统在做什么

这个项目把一个大模型的推理拆成三层：

1. `Tensor` 管理数据的形状、步长、类型、设备和内存视图。
2. C++ 算子完成矩阵乘、归一化、位置编码、注意力和激活等数值计算。
3. Qwen2 模型把这些算子按 Transformer 的结构连接起来，并通过 Python
   负责读取配置、加载权重、准备输入和驱动逐 token 生成。

调用关系可以概括为：

```text
Python Qwen2.generate
  -> Python Qwen2.infer
    -> C API llaisysQwen2ModelInfer
      -> C++ Model::infer
        -> embedding / linear / rms_norm / rope
        -> self_attention / add / swiglu
        -> linear(logits) / argmax
      <- 下一个 token ID
  <- token 序列
```

Python 不负责模型的矩阵计算。权重最终存放在 C++ 创建的 `Tensor` 中，推理
主流程也在 C++ 中执行。Python 的角色是配置解析、权重文件读取和生成循环。

当前实现是离线、单请求、CPU、贪心生成。它还不是带 HTTP API、动态批处理、
请求调度和流式响应的生产级“服务”，但它实现了服务引擎最核心的模型执行路径。

## 2. 模型加载流程

入口是 `python/llaisys/models/qwen2.py` 中的 `Qwen2.__init__`：

1. 读取模型目录中的 `config.json`。
2. 检查 dtype、层数、hidden size、head 数、head dimension、词表大小、
   RMSNorm epsilon、RoPE theta、最大序列长度和 EOS token。
3. 构造 `LlaisysQwen2Meta`，调用 `llaisysQwen2ModelCreate`。
4. C++ `Model` 根据配置创建所有权重 tensor，并通过
   `llaisysQwen2ModelWeights` 暴露稳定的 tensor 句柄。
5. Python 的 `Qwen2._build_weight_map` 建立 Hugging Face 权重名到后端
   tensor 句柄的映射。
6. `Qwen2._load_weights` 逐个读取 `.safetensors` 文件，把每个权重的数据
   直接读入 `tensorGetData` 返回的目标内存。

这里没有用 `torch.load`，也没有先把 3.55 GB 权重完整复制到 Python 对象再
复制到后端。流式读取降低了峰值内存，并避开了 Windows 上大文件 mmap 可能需要
额外页面文件的问题。

loader 会验证：

- safetensors header 是否完整且大小合理；
- header 是否为 JSON object；
- tensor 名是否符合模型预期，是否重复或缺失；
- shape、dtype 和字节数是否与目标 tensor 一致；
- `data_offsets` 是否有序、非负、未越过文件结尾；
- 文件短读或截断时是否及时失败。

如果 `tie_word_embeddings=true` 且文件没有单独的 `lm_head.weight`，loader
会通过 runtime 的 `memcpy_sync` 从输入 embedding 复制输出权重。官方
DeepSeek-R1-Distill-Qwen-1.5B 配置为 `false`，所以真实模型会加载独立的
`lm_head.weight`。

## 3. safetensors 权重是什么

safetensors 是一种只保存 tensor 元数据和原始数据的格式。单个文件大致是：

```text
8 字节 little-endian header 长度
JSON header
连续的 tensor 二进制 payload
```

JSON 中每个权重包含：

- `dtype`：例如 `BF16`；
- `shape`：例如 `[151936, 1536]`；
- `data_offsets`：该 tensor 在 payload 中的起止字节位置。

它与 pickle 不同，不需要执行文件里携带的 Python 对象构造代码。格式简单并不
代表可以不校验：损坏的长度、offset 或 shape 仍可能造成越界读取或加载错误，
所以本项目在真正读入目标内存前做了完整性检查。

## 4. BF16 是什么

BF16（Brain Floating Point 16）使用 16 bit：1 bit 符号、8 bit 指数和 7 bit
尾数。它保留了与 FP32 相近的指数范围，但精度更低。对大模型来说，BF16 权重
通常比 FP32 少一半内存，同时比 FP16 更不容易因为数值范围不足而溢出。

本项目的算子通过 `src/ops/cpu_common.hpp` 中的：

- `toFloat`：把 FP32、FP16 或 BF16 元素转成 float 参与累加；
- `fromFloat`：把结果转换回目标类型；
- `dispatchFloatType`：根据运行时 dtype 选择模板类型。

BF16 转回 16 bit 时使用 round-to-nearest-even 的舍入方式。矩阵乘和归一化的
中间累加使用 float，最后再写回 BF16，这比直接用 16 bit 累加稳定。

## 5. Qwen2 / DeepSeek Distill 的推理流程

`src/models/qwen2/model.cpp` 中的 `Model::infer` 接收一段 token ID，并返回
下一个贪心 token。一次前向过程如下：

1. 检查 token 非空、范围合法且不会超过最大序列长度。
2. 创建 `input_ids` 和绝对位置 `position_ids`。
3. `embedding` 从 `model.embed_tokens.weight` 取出 token 向量。
4. 对每个 Transformer layer：
   - `rms_norm` 做 attention 前归一化；
   - 三次 `linear` 生成 query、key、value；
   - `rope` 给 query 和 key 加入位置信息；
   - 把本轮 key/value 写进该层 KV Cache；
   - `self_attention` 对缓存中的全部可见 key/value 做因果注意力；
   - attention 输出经过 `o_proj`，再与 residual 相加；
   - 第二次 `rms_norm`；
   - `gate_proj` 和 `up_proj` 后执行 `swiglu`；
   - `down_proj` 后再与 residual 相加。
5. 最后一行 hidden state 经过模型末尾 `rms_norm`。
6. 与 `lm_head.weight` 做 `linear` 得到整个词表的 logits。
7. `argmax` 返回最大 logit 对应的 token ID。

DeepSeek-R1-Distill-Qwen-1.5B 使用 Qwen2 架构，所以不需要实现 DeepSeek-V3
的 MoE 或 MLA。真实配置是 28 层、hidden size 1536、12 个 query heads、
2 个 KV heads、head dimension 128、intermediate size 8960、词表 151936。

当前 `generate` 接受 `top_k`、`top_p` 和 `temperature` 是为了匹配测试接口，
但实现仍固定使用 argmax。也就是说，相同输入和权重应产生确定性的 token 序列。

## 6. KV Cache 是什么

自回归生成第 N 个 token 时，前 N-1 个 token 的 key 和 value 已经计算过。如果
每一步都把完整上下文重新送进模型，计算量会不断重复。

本项目在 `Model` 中维护：

- `_key_cache`：每层一块 key tensor；
- `_value_cache`：每层一块 value tensor；
- `_cache_length`：已经有效的 token 数；
- `_cache_capacity`：当前已分配容量。

`Model::ensureCacheCapacity` 以 16 为初始容量，之后按 2 倍增长，最大不超过
`maxseq`。扩容时创建更大的 tensor，并由 `copyContiguous` 复制旧的有效前缀。

第一次调用 `infer(prompt_tokens)` 计算整个 prompt。Python 下一轮只调用
`infer([last_token])`。C++ 用 `_cache_length` 生成新位置，并让
`self_attention` 看到缓存前缀和本轮 token。`Model::reset` 只把有效长度归零，
保留已分配内存，下一次独立生成可以复用容量。

专项测试通过 `Qwen2.cache_length` 验证：prompt 后长度增加 prompt 大小，后续
每次只增加 1；reset 后回到 0；换一个不同长度 prompt 后结果仍与 Transformers
一致。

## 7. EOS 是什么

EOS（End Of Sequence）是“序列结束”token。生成出 EOS 后，模型表示回答已经
结束，循环应立即停止，否则可能继续生成无意义内容或越过上下文长度。

Hugging Face 配置中的 `eos_token_id` 既可能是一个整数，也可能是整数列表。
`Qwen2.__init__` 会把它统一保存为 `_end_tokens` 集合；`generate` 每次得到
`next_token` 后检查它是否属于该集合。这样任意一个合法 EOS 都能结束生成。

真实模型在本次 3 轮 benchmark 中都生成 81 个 token，并以 `151643` 结束。

## 8. 本次作业修改的核心代码

| 文件 | 作用 |
| --- | --- |
| `src/tensor/tensor.cpp` | load、contiguous 判断、view、permute、slice |
| `src/ops/cpu_common.hpp` | dtype 分派、BF16 转换、简单 CPU 并行 |
| `src/ops/*/op.cpp` | 算子参数检查与设备分派 |
| `src/ops/*/cpu/*.cpp` | 七个必做算子和 rearrange 的 CPU 实现 |
| `src/models/qwen2/model.hpp` | Qwen2 权重、KV Cache 和 Model 定义 |
| `src/models/qwen2/model.cpp` | 权重分配、cache 扩容、完整前向推理 |
| `src/llaisys/qwen2.cc` | C ABI 模型句柄和权重句柄 |
| `include/llaisys/models/qwen2.h` | 对外公开的 Qwen2 C API |
| `python/llaisys/libllaisys/qwen2.py` | ctypes 结构体、参数和返回类型声明 |
| `python/llaisys/models/qwen2.py` | 配置解析、流式权重加载、生成驱动 |
| `test/test_assignment_edges.py` | tensor 和无 bias linear 边界测试 |
| `test/test_qwen2.py` | tiny 模型、KV Cache、EOS 和 loader 测试 |
| `test/benchmark_qwen2.py` | 真实模型 CPU benchmark 与 JSON 输出 |

## 9. 关键函数的作用

### Tensor

- `Tensor::load`：把 host 数据复制到 tensor，要求目标 contiguous。
- `Tensor::isContiguous`：按最后一维到第一维检查 stride；size 为 1 的维度不
  影响连续性，零元素 tensor 也视为连续。
- `Tensor::view`：在不复制数据的前提下改变 shape；只有新 shape 能按原 stride
  chunk 拆分或合并时才成功。
- `Tensor::permute`：重排 shape 和 stride，不移动底层数据。
- `Tensor::slice`：缩短某一维并调整 byte offset，不复制数据。

### CPU 算子

- `cpu::argmax`：扫描一维 logits，保存最大值和索引。
- `cpu::embedding`：按 int64 token ID 复制权重矩阵中的行。
- `cpu::linear`：计算 `Y = X W^T + b`，bias 可以为空。
- `cpu::rmsNorm`：按最后一维计算均方根并乘可学习 weight。
- `cpu::rope`：按 position ID 旋转 query/key 的两半特征。
- `cpu::selfAttention`：完成 grouped-query causal attention，使用数值稳定
  softmax。
- `cpu::swiglu`：计算 `silu(gate) * up`。
- `cpu::rearrange`：按非连续 stride 读取，写成连续 tensor。

### 模型与绑定

- `Model::createWeights`：按配置创建所有模型权重 tensor。
- `Model::ensureCacheCapacity`：为 KV Cache 扩容并保留有效前缀。
- `Model::infer`：完成一轮前向并返回下一个 token。
- `llaisysQwen2ModelCreate`：创建 C++ Model 并构建 C ABI 句柄。
- `buildWeightHandles`：让 Python 能拿到每个后端权重 tensor 的地址。
- `Qwen2._read_exact` / `_readinto_exact`：正确处理文件 API 的短读。
- `Qwen2._load_weights`：验证并流式加载 safetensors。
- `Qwen2.infer`：在进入 C ABI 前验证 token 和上下文长度，并跟踪 cache 长度。
- `Qwen2.generate`：reset 后先送 prompt，再逐个送新 token，遇 EOS 停止。

## 10. 为什么这样修改

最重要的设计目标是正确性和可复现性：

- Tensor 变形优先共享内存，避免不必要复制，但必须验证 stride 兼容性。
- 算子入口集中做 shape/dtype/device 检查，CPU kernel 可以专注数值循环。
- BF16 乘加转换到 float，降低低精度累计误差。
- safetensors 直接写入 C++ tensor，避免 Windows 上再创建一份巨大权重副本。
- KV Cache 让 decode 每步只计算一个新 token，避免重复执行完整 prompt。
- tiny 模型测试由固定随机种子生成真实权重，与 Transformers 精确对照，既不
  依赖网络，也能覆盖完整 C++ 模型路径。
- benchmark 把加载、prefill 和 decode 分开，并保留原始 JSON，避免只给一个
  无法解释或复现的总耗时。

## 11. 如何运行

先准备 Xmake、C++17 编译器和 Python 3.9+，然后在仓库根目录执行：

```bash
xmake
xmake install
pip install ./python/
```

真实模型推理：

```bash
python test/test_infer.py \
  --model /path/to/DeepSeek-R1-Distill-Qwen-1.5B \
  --device cpu \
  --prompt "Who are you?" \
  --max_steps 32
```

这个官方脚本会先加载 Transformers 参考模型，再加载 LLAISYS。在 16 GB
Windows 机器上可能受内存/页面文件限制。只验证 LLAISYS 性能时使用下一节的
benchmark 脚本，它不会同时加载 PyTorch 1.5B 模型。

## 12. 如何测试

官方基础测试：

```bash
python test/test_runtime.py --device cpu
python test/test_tensor.py
python test/ops/add.py
python test/ops/argmax.py
python test/ops/embedding.py
python test/ops/linear.py
python test/ops/rms_norm.py
python test/ops/rope.py
python test/ops/self_attention.py
python test/ops/swiglu.py
```

新增测试：

```bash
python -m pytest test/test_assignment_edges.py test/test_qwen2.py -q
```

新增测试不需要下载真实模型。它会在 pytest 临时目录创建 tiny Qwen2，测试完成
后由 pytest 管理临时目录。

## 13. 如何 benchmark

安装可选依赖：

```bash
pip install "./python[benchmark]"
```

运行：

```bash
python test/benchmark_qwen2.py \
  --model /path/to/DeepSeek-R1-Distill-Qwen-1.5B \
  --prompt "Who are you?" \
  --max-new-tokens 128 \
  --repeat 3 \
  --output benchmark_qwen2_windows_cpu.json
```

指标含义：

- `load_seconds`：创建后端并加载全部权重的时间；
- `median_prefill_seconds`：输入整个 prompt 并得到第一个新 token 的中位时间；
- `median_decode_tokens_per_second`：后续单 token decode 的中位吞吐；
- `rss_*`：整个进程的 resident memory，不等于权重自身大小；
- `runs`：每一轮的原始耗时、EOS 状态和 token ID。

比较优化前后版本时，应固定机器、电源模式、编译模式、prompt、模型 snapshot、
线程设置和重复次数。先验证 token 完全一致，再讨论速度变化。

## 14. 后续应该学什么

建议按下面顺序继续，而不是一次引入很多框架：

1. 熟悉 tensor stride、view、broadcast 和内存布局，补完 `contiguous`、
   `reshape`、`to` 等挑战功能。
2. 学习 SIMD、cache locality、tiling 和 BLAS，把 naive linear 替换为可测量的
   CPU GEMM 优化，并保留正确性对照。
3. 学习 FlashAttention 的 online softmax，减少 attention 的中间内存和访存。
4. 学习连续 KV Cache、paged attention 和请求级 cache 管理，为多请求服务做
   准备。
5. 实现真正的 temperature、top-k、top-p 采样，并用固定 seed 做可复现测试。
6. 学习量化：先理解 weight-only INT8/INT4，再测精度、内存和吞吐的权衡。
7. 学习 CUDA kernel、warp、shared memory 和 profiler；有完整 CUDA Toolkit 后
   再做 GPU 实现，不以“能编译”代替正确性和性能验证。
8. 学习服务层：continuous batching、调度、取消、超时、流式输出、OpenAI
   兼容 API、指标和 tracing。
9. 最后研究多卡 tensor/pipeline parallel，以及真实生产系统中的容错和容量规划。

这份作业最值得掌握的不是某个函数的答案，而是从文件格式、内存布局、数值算子、
模型结构到逐 token 执行建立一条可验证的完整链路。之后的每次优化都应该同时保留
正确性测试、复现命令和原始性能数据。
