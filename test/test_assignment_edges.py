import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

import llaisys
from test_utils import check_equal, llaisys_device, llaisys_dtype, random_tensor


def test_singleton_dimension_contiguity():
    tensor = llaisys.Tensor((2, 1, 3), dtype=llaisys_dtype("f32"))
    assert tensor.permute(0, 1, 2).is_contiguous()


def test_permuted_tensor_is_noncontiguous():
    tensor = llaisys.Tensor((2, 3, 4), dtype=llaisys_dtype("f32"))
    noncontiguous = tensor.permute(0, 2, 1)
    assert not noncontiguous.is_contiguous()


def test_permuted_empty_tensor_is_contiguous():
    tensor = llaisys.Tensor((0, 3), dtype=llaisys_dtype("f32"))
    assert tensor.permute(1, 0).is_contiguous()


def test_linear_without_bias():
    inp, inp_backend = random_tensor((3, 4), "bf16", "cpu")
    weight, weight_backend = random_tensor((5, 4), "bf16", "cpu")
    expected = torch.nn.functional.linear(inp, weight)
    output = llaisys.Tensor(
        (3, 5), dtype=llaisys_dtype("bf16"), device=llaisys_device("cpu")
    )
    llaisys.Ops.linear(output, inp_backend, weight_backend, None)
    assert check_equal(output, expected, atol=1e-2, rtol=1e-2)
