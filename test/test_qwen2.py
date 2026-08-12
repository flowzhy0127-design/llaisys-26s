import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import llaisys
from llaisys.models.qwen2 import Qwen2


def _create_tiny_model(model_path: Path):
    torch.manual_seed(7)
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=[62, 63],
        dtype="bfloat16",
    )
    reference = Qwen2ForCausalLM(config).to(dtype=torch.bfloat16).eval()
    reference.save_pretrained(model_path, safe_serialization=True)
    config_path = model_path / "config.json"
    saved_config = json.loads(config_path.read_text(encoding="utf-8"))
    saved_config["eos_token_id"] = [62, 63]
    config_path.write_text(json.dumps(saved_config), encoding="utf-8")
    return reference


def _reference_next_token(model, tokens):
    with torch.inference_mode():
        logits = model(torch.tensor([tokens], dtype=torch.int64)).logits
    return int(torch.argmax(logits[0, -1]).item())


def test_tiny_qwen2_matches_reference_and_reuses_cache(tmp_path):
    reference = _create_tiny_model(tmp_path)
    backend = llaisys.models.Qwen2(tmp_path, llaisys.DeviceType.CPU)

    prompt = [1, 7, 12, 3]
    expected = prompt.copy()
    actual = prompt.copy()
    current = prompt
    for step in range(5):
        next_expected = _reference_next_token(reference, expected)
        next_actual = backend.infer(current)
        assert next_actual == next_expected
        assert backend.cache_length == len(prompt) + step
        expected.append(next_expected)
        actual.append(next_actual)
        current = [next_actual]
    assert actual == expected

    backend.reset()
    assert backend.cache_length == 0
    second_prompt = [4, 2, 9, 6, 5, 11]
    assert backend.infer(second_prompt) == _reference_next_token(reference, second_prompt)
    assert backend.cache_length == len(second_prompt)


def test_generate_stops_at_any_configured_eos():
    model = object.__new__(Qwen2)
    model._meta = SimpleNamespace(voc=16, maxseq=16)
    model._end_tokens = frozenset({7, 9})
    model.reset = lambda: None
    model.infer = lambda _: 9

    assert model.generate([1, 2], max_new_tokens=4) == [1, 2, 9]


def test_generate_allows_output_after_last_context_position():
    model = object.__new__(Qwen2)
    model._meta = SimpleNamespace(voc=16, maxseq=2)
    model._end_tokens = frozenset({15})
    model.reset = lambda: None
    model.infer = lambda _: 3

    assert model.generate([1, 2], max_new_tokens=1) == [1, 2, 3]
    with pytest.raises(ValueError, match="sequence length"):
        model.generate([1, 2], max_new_tokens=2)


class _ShortRead(io.BytesIO):
    def read(self, size=-1):
        if size > 1:
            size = max(1, size // 2)
        return super().read(size)

    def readinto(self, destination):
        return super().readinto(destination[: max(1, len(destination) // 2)])


def test_streaming_helpers_handle_short_reads():
    payload = b"safetensors"
    assert Qwen2._read_exact(_ShortRead(payload), len(payload), "fixture") == payload

    destination = bytearray(len(payload))
    Qwen2._readinto_exact(
        _ShortRead(payload), memoryview(destination), "fixture weight"
    )
    assert destination == payload


def test_streaming_helpers_reject_truncation():
    with pytest.raises(ValueError, match="Truncated fixture"):
        Qwen2._read_exact(io.BytesIO(b"short"), 6, "fixture")

    with pytest.raises(ValueError, match="Truncated fixture weight"):
        Qwen2._readinto_exact(
            io.BytesIO(b"short"), memoryview(bytearray(6)), "fixture weight"
        )


def test_infer_validates_tokens_before_entering_c_api():
    model = object.__new__(Qwen2)
    model._meta = SimpleNamespace(voc=8, maxseq=4)
    model._cache_length = 0

    with pytest.raises(ValueError, match="must not be empty"):
        model.infer([])
    with pytest.raises(ValueError, match="invalid token"):
        model.infer([8])
    model._cache_length = 4
    with pytest.raises(ValueError, match="maximum sequence length"):
        model.infer([1])
