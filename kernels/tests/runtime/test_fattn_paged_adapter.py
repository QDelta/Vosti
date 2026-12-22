from __future__ import annotations

import math

import pytest
import torch

from triton_kernels import gqa_split
from triton_kernels.attention_inputs import prepare_inputs
from triton_kernels.fattn_paged_swa import fattn_varlen_paged_swa, select_config


class DeviceValueRead(AssertionError):
    pass


class FakeCudaTensor:
    """Metadata-only tensor double that rejects every device-value read."""

    def __init__(self, shape: tuple[int, ...], *, dtype=torch.float16):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = torch.device("cuda")
        self.is_cuda = True

    def is_contiguous(self):
        return True

    def tolist(self):
        raise DeviceValueRead("copying device values to the host")

    def to(self, *args, **kwargs):
        raise DeviceValueRead("casting verified metadata")

    def numel(self) -> int:
        return math.prod(self.shape)

    def __getitem__(self, key):
        raise DeviceValueRead(f"device value read at {key!r}")


def valid_inputs():
    return {
        "q": FakeCudaTensor((2, 16, 128)),
        "k_cache": FakeCudaTensor((2, 64, 8, 128)),
        "v_cache": FakeCudaTensor((2, 64, 8, 128)),
        "cu_seqlens_q": FakeCudaTensor((3,), dtype=torch.int32),
        "cu_seqlens_k": FakeCudaTensor((3,), dtype=torch.int32),
        "max_seqlen_q": 1,
        "max_seqlen_k": 2,
        "block_table": FakeCudaTensor((2, 1), dtype=torch.int32),
    }


def test_verified_caller_mode_performs_no_device_value_reads() -> None:
    args = valid_inputs()
    prepared = prepare_inputs(**args, value_checks=False)
    assert prepared == tuple(args[name] for name in (
        "q", "k_cache", "v_cache", "cu_seqlens_q", "cu_seqlens_k", "block_table",
    ))


def test_checked_mode_retains_device_value_validation_by_default() -> None:
    with pytest.raises(DeviceValueRead):
        prepare_inputs(**valid_inputs())


def test_verified_caller_mode_keeps_host_shape_checks() -> None:
    arguments = valid_inputs()
    arguments["q"] = FakeCudaTensor((16, 128))
    with pytest.raises(ValueError, match="q must have shape"):
        prepare_inputs(**arguments, value_checks=False)


@pytest.mark.parametrize("name", ["cu_seqlens_q", "cu_seqlens_k", "block_table"])
def test_verified_caller_requires_materialized_int32_metadata(name) -> None:
    args = valid_inputs()
    args[name].dtype = torch.int64
    with pytest.raises(ValueError, match="int32"):
        prepare_inputs(**args, value_checks=False)


@pytest.fixture
def host_inputs(monkeypatch):
    # Exercise the real validation and casts without submitting GPU work.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    q = torch.empty((3, 16, 128), dtype=torch.bfloat16)
    k = torch.empty((2, 64, 8, 128), dtype=q.dtype)
    return dict(
        q=q, k_cache=k, v_cache=torch.empty_like(k),
        cu_seqlens_q=torch.tensor([0, 1, 3]), cu_seqlens_k=torch.tensor([0, 1, 5]),
        max_seqlen_q=2, max_seqlen_k=128, block_table=torch.tensor([[0], [1]]),
    )


def test_checked_path_converts_valid_metadata_and_covers_actual_lengths(host_inputs):
    # Each sequence uses one page, even though the declared KV bound is larger.
    *_, cu_q, cu_k, pages = prepare_inputs(**host_inputs)
    assert all(t.dtype == torch.int32 for t in (cu_q, cu_k, pages))
    assert cu_q.tolist() == [0, 1, 3] and cu_k.tolist() == [0, 1, 5]
    assert pages.tolist() == [[0], [1]]


@pytest.mark.parametrize("name,values,reason", [
    ("cu_seqlens_q", [0, 1, 2**32 + 3], "close q"),
    ("cu_seqlens_k", [0, 1, 2**32 + 5], "int32"),
    ("block_table", [[0], [2**32 + 1]], "cache page"),
    ("block_table", [[0, -1], [1, 0]], "cache page"),
    ("block_table", [[0.0], [1.0]], "integers"),
    ("cu_seqlens_q", [0, 0, 3], "q_len"),
    ("cu_seqlens_k", [0, 1, 2], "q_len"),
    ("cu_seqlens_k", [0, 4, 3], "nondecreasing"),
    ("cu_seqlens_k", [0, 1, 66], "every KV row"),
    ("cu_seqlens_k", [0, 1, 130], "maxima"),
])
def test_checked_path_rejects_malformed_values_before_narrowing(host_inputs, name, values, reason):
    host_inputs[name] = torch.tensor(values)
    with pytest.raises(ValueError, match=reason):
        prepare_inputs(**host_inputs)


@pytest.mark.parametrize("shape", [(1, 64, 8, 128), (2, 32, 8, 128)])
def test_cache_page_layouts_must_match(host_inputs, shape):
    host_inputs["v_cache"] = torch.empty(shape, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="identical"):
        prepare_inputs(**host_inputs)


@pytest.mark.parametrize("kind", ["full", "sliding"])
def test_direct_launch_defaults_to_checking_pages(host_inputs, kind):
    args = host_inputs
    args["block_table"][1, 0] = 2**32 + 1
    with pytest.raises(ValueError, match="cache page"):
        if kind == "full":
            gqa_split.launch(
                args["q"], args["k_cache"], args["v_cache"], args["cu_seqlens_q"],
                args["cu_seqlens_k"], args["max_seqlen_q"], args["max_seqlen_k"],
                args["block_table"], softmax_scale=1.0, launch_config=gqa_split.select_config(128, 2),
            )
        else:
            fattn_varlen_paged_swa(**args, window_size=1024, softmax_scale=1.0,
                                    launch_config=select_config(128, 1024))
