# LLAISYS Assignment Report

## Scope

This implementation completes Assignments #1 through #3 for the CPU backend:

- tensor loading plus metadata-only `view`, `permute`, and `slice` operations;
- FP32, FP16, and BF16 CPU implementations of all required operators;
- Qwen2/DeepSeek-R1-Distill-Qwen-1.5B inference in the C++ backend;
- bounded, streaming safetensors weight loading through C API tensor handles;
- deterministic argmax generation with a dynamically growing per-layer KV cache.

Assignment #4 is not claimed. It requires two supported CUDA-compatible camp
platforms, while this implementation and the results below cover Windows CPU.

The post-submission improvement branch starts from the immutable school
submission commit `dad82ae8ca3f2f7db63de8dc99888646d582e9d6`. The school
`main` branch and that commit were not rewritten.

## Tested Environment

| Component | Tested value |
| --- | --- |
| OS | Windows 11 64-bit, build 26200 |
| CPU | Intel Core i7-14650HX, 16 cores / 24 logical processors |
| RAM | 16 GB |
| Python | 3.12.13 |
| PyTorch | 2.13.0+cpu |
| Transformers | 5.15.0 |
| Xmake | 3.1.0 |
| Compiler | LLVM-MinGW Clang 22.1.8, C++17 |
| Backend | CPU |

The machine has an NVIDIA GeForce RTX 5060 Laptop GPU, but CUDA Toolkit/`nvcc`
was not installed and no CUDA result is reported.

## Build And Reproduction

The official portable commands from the repository root are:

```bash
xmake
xmake install
pip install ./python/
```

The local Windows validation used LLVM-MinGW explicitly:

```powershell
$env:PATH = "D:\llaisys-tools\llvm-mingw\llvm-mingw-20260616-ucrt-x86_64\bin;$env:PATH"
$env:XMAKE_GLOBALDIR = "D:\llaisys-cache\xmake-global"
$xmake = "D:\llaisys-tools\xmake\xmake\xmake.exe"
& $xmake f -p mingw --mingw="D:\llaisys-tools\llvm-mingw\llvm-mingw-20260616-ucrt-x86_64" -m release -c
& $xmake
& $xmake install -o D:\llaisys-install
```

Run the official CPU checks with:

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

Run the added boundary and model checks with:

```bash
python -m pytest test/test_assignment_edges.py test/test_qwen2.py -q
```

`test/test_qwen2.py` generates a two-layer Qwen2 model in pytest's temporary
directory, saves real safetensors weights, and compares five autoregressive
tokens against Transformers. It also covers a second prompt, cache reset,
multiple EOS IDs, short file reads, truncated streams, and Python-side token
validation. It does not download a model.

## Implementation Notes

`Tensor::view` validates reshape compatibility against contiguous stride chunks
instead of changing shape unconditionally. Operator entry points validate shape,
dtype, device, and contiguity before dispatching to CPU kernels. Large linear
outputs are divided across CPU threads while each dot product retains a stable
accumulation order.

The C++ `Model::infer` path owns embedding, attention, MLP, normalization,
logits, and argmax computation. Python parses model metadata and streams each
safetensors payload directly into its destination tensor. Header size, metadata,
offset, dtype, shape, byte count, duplicate/missing weights, short reads, and
truncation are checked before use.

The prompt is evaluated once. Later decode calls submit only the newest token.
`Model::ensureCacheCapacity` grows each layer's K/V storage geometrically and
copies the valid prefix, while `Model::reset` starts an independent generation.

## Validation Results

Validation performed on 2026-08-13:

| Check | Result |
| --- | --- |
| Clean release C++17 build with warnings as errors | Passed |
| Official CPU runtime script | Passed |
| Official tensor script | Passed |
| Official add plus seven assignment operator scripts | Passed |
| Official large shapes and FP32/FP16/BF16 variants | Passed |
| Added boundary and tiny-Qwen2 suite | 10 passed |
| Tiny Qwen2 vs Transformers, five greedy decode steps | Exact token match |
| Tiny Qwen2 second prompt and KV-cache reset | Passed |
| Real 1.5B safetensors integrity | SHA-256 matched |
| Real 1.5B weight loading | 339 weights loaded |
| Real 1.5B generation | 81 tokens, stopped on EOS 151643 |

The reused model file was 3,554,214,621 bytes with SHA-256
`58858233513D76B8703E72EED6CE16807B523328188E13329257FB9594462945`.
No model file is stored in Git.

## Performance Baseline

Command:

```bash
python test/benchmark_qwen2.py \
  --model /path/to/DeepSeek-R1-Distill-Qwen-1.5B \
  --prompt "Who are you?" \
  --max-new-tokens 128 \
  --repeat 3 \
  --output benchmark_qwen2_windows_cpu.json
```

The three runs reused one loaded model and produced identical token IDs:

| Metric | Result |
| --- | ---: |
| Prompt length | 9 tokens |
| Generated length | 81 tokens, including EOS |
| Weight load | 2.782 s |
| Median prefill/first-token latency | 0.902 s |
| Decode throughput, run 1 | 3.329 token/s |
| Decode throughput, run 2 | 3.321 token/s |
| Decode throughput, run 3 | 3.165 token/s |
| Median decode throughput | 3.321 token/s |
| RSS after model load | 3,964,592,128 bytes |
| RSS after inference | 3,971,502,080 bytes |

RSS is whole-process resident memory and includes Python, tokenizer, loaded
libraries, model weights, and runtime allocations. It is not a measurement of
model weights alone. The raw result is in
`benchmark_qwen2_windows_cpu.json`.

This post-submission work improves validation and loader reliability; it does
not change the mathematical kernels or claim a performance speedup over the
school submission. Therefore the table is a reproducible performance baseline,
not an optimized-versus-baseline claim.

## Known Limitations

- Generation is greedy argmax only. `top_k`, `top_p`, and `temperature` are
  accepted for compatibility but are not implemented as sampling controls.
- Qwen2 model execution is CPU-only. CUDA and camp accelerator backends are not
  implemented or tested.
- The full official `test_infer.py --test` PyTorch reference path could not be
  completed locally. Loading both the Transformers reference model and the
  backend model exceeded practical Windows memory/page-file limits; the
  Transformers process previously exited with Windows code `0xC0000005` before
  comparison. The official test was not modified or bypassed. Real backend
  inference and a smaller exact Transformers comparison were completed instead.
- No GitHub Actions result existed for the school `main` commit at the time of
  this report. Cross-platform support is not represented as locally verified.
- The project-wide C API predates this implementation and uses C++ exceptions
  for argument errors. Public Python paths validate expected bad input before
  entering the Qwen2 C ABI, but a future ABI-wide error-code design would be
  safer for arbitrary foreign-language callers.
