from ctypes import byref, c_int, c_int64, c_size_t, c_ubyte
import json
import math
from pathlib import Path
import struct
from typing import BinaryIO, Sequence

from ..libllaisys import DataType, DeviceType, LIB_LLAISYS, LlaisysQwen2Meta


_DTYPE_MAP = {
    "bfloat16": DataType.BF16,
    "float16": DataType.F16,
    "float32": DataType.F32,
}

_MAX_SAFETENSORS_HEADER_SIZE = 100_000_000


class Qwen2:
    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        self._model = None
        self._model_path = Path(model_path).resolve()
        device = DeviceType(device)
        if device != DeviceType.CPU:
            raise ValueError("Qwen2 assignment backend supports CPU inference only")
        config_path = self._model_path / "config.json"
        if not self._model_path.is_dir():
            raise FileNotFoundError(f"Model directory not found: {self._model_path}")
        if not config_path.is_file():
            raise FileNotFoundError(f"Model config not found: {config_path}")

        config = json.loads(config_path.read_text(encoding="utf-8"))
        dtype_name = config.get("torch_dtype", config.get("dtype"))
        if dtype_name not in _DTYPE_MAP:
            raise ValueError(f"Unsupported model dtype: {dtype_name}")
        dimensions = {
            "num_hidden_layers": config["num_hidden_layers"],
            "hidden_size": config["hidden_size"],
            "num_attention_heads": config["num_attention_heads"],
            "num_key_value_heads": config["num_key_value_heads"],
            "intermediate_size": config["intermediate_size"],
            "max_position_embeddings": config["max_position_embeddings"],
            "vocab_size": config["vocab_size"],
        }
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in dimensions.values()
        ):
            raise ValueError("Model config contains invalid dimensions")
        head_dim = config.get(
            "head_dim", config["hidden_size"] // config["num_attention_heads"]
        )
        if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0:
            raise ValueError("Model config contains an invalid head_dim")
        if config["hidden_size"] != config["num_attention_heads"] * head_dim:
            raise ValueError("hidden_size must equal num_attention_heads * head_dim")
        if config["num_attention_heads"] % config["num_key_value_heads"] != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even")
        end_tokens = config["eos_token_id"]
        if not isinstance(end_tokens, list):
            end_tokens = [end_tokens]
        if (
            not end_tokens
            or any(
                isinstance(token, bool) or not isinstance(token, int)
                for token in end_tokens
            )
            or any(token < 0 or token >= config["vocab_size"] for token in end_tokens)
        ):
            raise ValueError("Model config contains invalid eos_token_id values")
        self._end_tokens = frozenset(end_tokens)
        rope_theta = config.get("rope_theta")
        if rope_theta is None:
            rope_theta = config.get("rope_parameters", {}).get("rope_theta")
        if rope_theta is None:
            raise ValueError("Model config does not define rope_theta")
        epsilon = config["rms_norm_eps"]
        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not math.isfinite(epsilon)
            or epsilon <= 0
        ):
            raise ValueError("Model config contains an invalid rms_norm_eps")
        if (
            isinstance(rope_theta, bool)
            or not isinstance(rope_theta, (int, float))
            or not math.isfinite(rope_theta)
            or rope_theta <= 0
        ):
            raise ValueError("Model config contains an invalid rope_theta")

        self._meta = LlaisysQwen2Meta(
            dtype=_DTYPE_MAP[dtype_name],
            nlayer=config["num_hidden_layers"],
            hs=config["hidden_size"],
            nh=config["num_attention_heads"],
            nkvh=config["num_key_value_heads"],
            dh=head_dim,
            di=config["intermediate_size"],
            maxseq=config["max_position_embeddings"],
            voc=config["vocab_size"],
            epsilon=epsilon,
            theta=rope_theta,
            end_token=end_tokens[0],
        )
        self._tie_embeddings = bool(config.get("tie_word_embeddings", False))
        self._cache_length = 0

        device_ids = (c_int * 1)(0)
        self._model = LIB_LLAISYS.llaisysQwen2ModelCreate(
            byref(self._meta), device, device_ids, 1
        )
        if not self._model:
            raise RuntimeError("Failed to create Qwen2 backend model")
        try:
            weights = LIB_LLAISYS.llaisysQwen2ModelWeights(self._model)
            if not weights:
                raise RuntimeError("Failed to access Qwen2 backend weights")
            self._weight_map = self._build_weight_map(weights.contents)
            self._load_weights()
        except Exception:
            LIB_LLAISYS.llaisysQwen2ModelDestroy(self._model)
            self._model = None
            raise

    def __del__(self):
        model = getattr(self, "_model", None)
        if model:
            LIB_LLAISYS.llaisysQwen2ModelDestroy(model)
            self._model = None

    def _build_weight_map(self, weights):
        result = {
            "model.embed_tokens.weight": weights.in_embed,
            "model.norm.weight": weights.out_norm_w,
            "lm_head.weight": weights.out_embed,
        }
        layer_fields = {
            "input_layernorm.weight": "attn_norm_w",
            "self_attn.q_proj.weight": "attn_q_w",
            "self_attn.q_proj.bias": "attn_q_b",
            "self_attn.k_proj.weight": "attn_k_w",
            "self_attn.k_proj.bias": "attn_k_b",
            "self_attn.v_proj.weight": "attn_v_w",
            "self_attn.v_proj.bias": "attn_v_b",
            "self_attn.o_proj.weight": "attn_o_w",
            "post_attention_layernorm.weight": "mlp_norm_w",
            "mlp.gate_proj.weight": "mlp_gate_w",
            "mlp.up_proj.weight": "mlp_up_w",
            "mlp.down_proj.weight": "mlp_down_w",
        }
        for layer in range(self._meta.nlayer):
            for suffix, field in layer_fields.items():
                result[f"model.layers.{layer}.{suffix}"] = getattr(weights, field)[
                    layer
                ]
        if not all(result.values()):
            raise RuntimeError("Qwen2 weight handle map is incomplete")
        return result

    @staticmethod
    def _tensor_shape(tensor):
        ndim = LIB_LLAISYS.tensorGetNdim(tensor)
        shape = (c_size_t * ndim)()
        LIB_LLAISYS.tensorGetShape(tensor, shape)
        return tuple(shape)

    @staticmethod
    def _read_exact(data: BinaryIO, size: int, description: str) -> bytes:
        chunks = []
        remaining = size
        while remaining:
            chunk = data.read(remaining)
            if not chunk:
                raise ValueError(f"Truncated {description}")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    @staticmethod
    def _readinto_exact(data: BinaryIO, destination: memoryview, description: str):
        offset = 0
        try:
            while offset < len(destination):
                bytes_read = data.readinto(destination[offset:])
                if not bytes_read:
                    raise ValueError(f"Truncated {description}")
                offset += bytes_read
        finally:
            destination.release()

    def _load_weights(self):
        files = sorted(self._model_path.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No safetensors files found in {self._model_path}")

        expected_dtype = {
            DataType.BF16: "BF16",
            DataType.F16: "F16",
            DataType.F32: "F32",
        }
        loaded = set()
        for weight_file in files:
            print(f"Loading weights from {weight_file.name}")
            with weight_file.open("rb") as data:
                file_size = weight_file.stat().st_size
                header_length_bytes = self._read_exact(
                    data, 8, f"safetensors header length in {weight_file}"
                )
                header_length = struct.unpack("<Q", header_length_bytes)[0]
                if (
                    header_length > _MAX_SAFETENSORS_HEADER_SIZE
                    or header_length > file_size - 8
                ):
                    raise ValueError(f"Invalid safetensors header length: {weight_file}")
                header_bytes = self._read_exact(
                    data, header_length, f"safetensors header in {weight_file}"
                )
                header = json.loads(header_bytes.decode("utf-8"))
                if not isinstance(header, dict):
                    raise ValueError(f"Invalid safetensors header: {weight_file}")
                data_start = 8 + header_length
                data_size = file_size - data_start

                entries = [
                    (name, entry)
                    for name, entry in header.items()
                    if name != "__metadata__"
                ]
                if any(not isinstance(entry, dict) for _, entry in entries):
                    raise ValueError(f"Invalid safetensors entry: {weight_file}")
                if any(
                    not isinstance(entry.get("data_offsets"), list)
                    or len(entry["data_offsets"]) != 2
                    or any(
                        isinstance(offset, bool) or not isinstance(offset, int)
                        for offset in entry["data_offsets"]
                    )
                    for _, entry in entries
                ):
                    raise ValueError(f"Invalid safetensors offsets: {weight_file}")
                entries.sort(key=lambda item: item[1]["data_offsets"][0])
                previous_end = 0
                for name, entry in entries:
                    if name not in self._weight_map:
                        raise KeyError(f"Unexpected model weight: {name}")
                    if name in loaded:
                        raise RuntimeError(f"Duplicate model weight: {name}")
                    target = self._weight_map[name]
                    shape = entry.get("shape")
                    offsets = entry.get("data_offsets")
                    if (
                        not isinstance(shape, list)
                        or any(
                            isinstance(dimension, bool)
                            or not isinstance(dimension, int)
                            or dimension < 0
                            for dimension in shape
                        )
                        or not isinstance(offsets, list)
                        or len(offsets) != 2
                        or any(
                            isinstance(offset, bool) or not isinstance(offset, int)
                            for offset in offsets
                        )
                    ):
                        raise ValueError(f"Invalid safetensors metadata: {name}")
                    if tuple(shape) != self._tensor_shape(target):
                        raise ValueError(f"Weight shape mismatch: {name}")
                    backend_dtype = DataType(LIB_LLAISYS.tensorGetDataType(target))
                    if entry["dtype"] != expected_dtype[backend_dtype]:
                        raise ValueError(f"Weight dtype mismatch: {name}")

                    start, end = offsets
                    if start < previous_end or end < start or end > data_size:
                        raise ValueError(f"Invalid safetensors offsets: {name}")
                    element_size = {
                        DataType.F16: 2,
                        DataType.BF16: 2,
                        DataType.F32: 4,
                    }[backend_dtype]
                    expected_bytes = element_size
                    for dimension in shape:
                        expected_bytes *= dimension
                    if end - start != expected_bytes:
                        raise ValueError(f"Weight byte size mismatch: {name}")

                    data.seek(data_start + start)
                    destination = LIB_LLAISYS.tensorGetData(target)
                    buffer = (c_ubyte * expected_bytes).from_address(destination)
                    view = memoryview(buffer).cast("B")
                    self._readinto_exact(data, view, f"model weight: {name}")
                    loaded.add(name)
                    previous_end = end

        if "lm_head.weight" not in loaded and self._tie_embeddings:
            source = self._weight_map["model.embed_tokens.weight"]
            target = self._weight_map["lm_head.weight"]
            nbytes = self._meta.voc * self._meta.hs * {
                DataType.F16: 2,
                DataType.BF16: 2,
                DataType.F32: 4,
            }[DataType(self._meta.dtype)]
            api = LIB_LLAISYS.llaisysGetRuntimeAPI(DeviceType.CPU)
            api.contents.memcpy_sync(
                LIB_LLAISYS.tensorGetData(target),
                LIB_LLAISYS.tensorGetData(source),
                nbytes,
                0,
            )
            loaded.add("lm_head.weight")

        missing = set(self._weight_map) - loaded
        if missing:
            raise RuntimeError(f"Missing model weights: {', '.join(sorted(missing)[:3])}")
        print(f"Loaded {len(loaded)} model weights")

    @property
    def cache_length(self) -> int:
        return self._cache_length

    @property
    def eos_token_ids(self) -> frozenset[int]:
        return self._end_tokens

    def reset(self):
        LIB_LLAISYS.llaisysQwen2ModelReset(self._model)
        self._cache_length = 0

    def infer(self, token_ids: Sequence[int]) -> int:
        tokens = [int(token) for token in token_ids]
        if not tokens:
            raise ValueError("token_ids must not be empty")
        if any(token < 0 or token >= self._meta.voc for token in tokens):
            raise ValueError("token_ids contain an invalid token ID")
        if self._cache_length + len(tokens) > self._meta.maxseq:
            raise ValueError("inference would exceed the maximum sequence length")

        buffer = (c_int64 * len(tokens))(*tokens)
        next_token = LIB_LLAISYS.llaisysQwen2ModelInfer(
            self._model, buffer, len(tokens)
        )
        self._cache_length += len(tokens)
        return int(next_token)

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = None,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ):
        _ = top_k, top_p, temperature
        tokens = [int(token) for token in inputs]
        if not tokens:
            raise ValueError("inputs must not be empty")
        if any(token < 0 or token >= self._meta.voc for token in tokens):
            raise ValueError("inputs contain an invalid token ID")
        if max_new_tokens is None:
            max_new_tokens = 128
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise ValueError("max_new_tokens must be an integer")
        required_context = len(tokens) + max(0, max_new_tokens - 1)
        if max_new_tokens < 0 or required_context > self._meta.maxseq:
            raise ValueError("requested sequence length is invalid")

        self.reset()
        output = tokens.copy()
        current = tokens
        for _ in range(max_new_tokens):
            next_token = self.infer(current)
            output.append(next_token)
            if next_token in self._end_tokens:
                break
            current = [next_token]
        return output
