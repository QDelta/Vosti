import pytest

from triton_kernels import gqa_merge, gqa_split
from triton_kernels.matmul import (
    CONFIGS,
    CONFIG_INDEX_BY_NK,
    DEFAULT_CONFIG_INDEX,
    select_config,
)
from triton_kernels.fattn_paged import (
    CONFIGS as ATTENTION_CONFIGS,
    DEFAULT_CONFIG_INDEX as ATTENTION_DEFAULT_CONFIG_INDEX,
    select_config as select_attention_config,
)
from triton_kernels.fattn_paged_swa import (
    select_config as select_sliding_attention_config,
)
from triton_kernels.qkv_matmul import (
    CONFIGS as QKV_CONFIGS,
    CONFIG_INDEX_BY_QKV_GEOMETRY,
    DEFAULT_CONFIG_INDEX as QKV_DEFAULT_CONFIG_INDEX,
    select_config as select_qkv_config,
)
from triton_kernels.gemma_rmsnorm import (
    select_config as select_gemma_rmsnorm_config,
)
from triton_kernels.rmsnorm import select_config as select_rmsnorm_config
from triton_kernels.rmsnorm_residual import (
    select_config as select_rmsnorm_residual_config,
)
from triton_kernels.gelu_tanh_mul import (
    select_config as select_gelu_tanh_mul_config,
)
from triton_kernels.silu_mul import select_config as select_silu_mul_config


def test_attention_selectors_have_independent_static_head_geometry_policies() -> None:
    tuned = {
        "BLOCK_M": 16,
        "BLOCK_N": 64,
        "num_warps": 4,
        "num_stages": 2,
        "D_HEAD": 256,
    }
    fallback = {
        **ATTENTION_CONFIGS[ATTENTION_DEFAULT_CONFIG_INDEX],
        "D_HEAD": 128,
    }
    assert select_attention_config(256) == tuned
    assert select_sliding_attention_config(256, 1024) == {**tuned, "num_stages": 3}
    assert select_attention_config(128) == {**tuned, "D_HEAD": 128, "BLOCK_M": 32, "num_stages": 3}
    assert select_sliding_attention_config(128, 4096) == fallback
    for head_dim in (64, 192):
        expected = {**ATTENTION_CONFIGS[ATTENTION_DEFAULT_CONFIG_INDEX], "D_HEAD": head_dim}
        assert select_attention_config(head_dim) == expected
        assert select_sliding_attention_config(head_dim, 1024) == expected


@pytest.mark.parametrize("dim,packs,rows,warps", [
    (128, (2, 3, 4, 8), 64, 4),
    (256, (2,), 32, 4),
    (512, (8, 16), 32, 8),
])
def test_split_attention_static_geometry(dim, packs, rows, warps):
    for pack in packs:
        assert gqa_split.select_config(dim, pack) == dict(
            D_HEAD=dim, PACK=pack, SPLITS=4, BLOCK_M=rows, BLOCK_N=64,
            num_warps=warps, num_stages=2,
        )
    assert gqa_merge.select_config(dim) == dict(
        D_HEAD=dim, SPLITS=4, BLOCK=1, num_warps=1, num_stages=1,
    )


def test_split_selectors_reject_unproved_geometries():
    for dim, pack in ((128, 1), (128, 5), (256, 4), (512, 2), (64, 2)):
        with pytest.raises(ValueError, match="geometry"):
            gqa_split.select_config(dim, pack)
    with pytest.raises(ValueError, match="dimension"):
        gqa_merge.select_config(64)


def test_sliding_attention_policy_does_not_follow_full_attention_tuning(monkeypatch) -> None:
    from triton_kernels import fattn_paged

    expected = select_sliding_attention_config(128, 1024)
    monkeypatch.setitem(fattn_paged.CONFIG_INDEX_BY_HEAD_DIM, 128, 2)
    assert select_attention_config(128)["BLOCK_M"] == 32
    assert select_sliding_attention_config(128, 1024) == expected


def test_norm_selectors_use_tuned_model_widths_and_keep_fallbacks() -> None:
    for width in (2560, 3840, 5376):
        assert select_gemma_rmsnorm_config(width)["num_warps"] == 8
    assert select_gemma_rmsnorm_config(2048)["num_warps"] == 4

    for selector in (select_rmsnorm_config, select_rmsnorm_residual_config):
        assert selector(3072)["num_warps"] == 8
        assert selector(4096)["num_warps"] == 8
        assert selector(1024)["num_warps"] == 4


def test_activation_selectors_share_bounded_static_policy() -> None:
    expected = {
        "BLOCK_M": 1,
        "BLOCK_N": 1024,
        "num_warps": 8,
        "num_stages": 1,
    }
    for width in (8192, 10240, 14336, 15360, 21504, 28672):
        assert select_silu_mul_config(width) == expected
        assert select_gelu_tanh_mul_config(width) == expected


@pytest.mark.parametrize("selector,geometry", [
    (select_config, (4096, 4096)),
    (select_qkv_config, (4096, 1024, 4096)),
])
def test_projection_selectors_return_independent_configs(selector, geometry) -> None:
    chosen = selector(*geometry)
    original = chosen.copy()
    chosen["BLOCK_M"] = 0
    assert selector(*geometry) == original


def test_matmul_selector_uses_exact_finite_nk_policy() -> None:
    for (n, k), index in CONFIG_INDEX_BY_NK.items():
        assert select_config(n, k) == CONFIGS[index]

    assert DEFAULT_CONFIG_INDEX == 0
    assert select_config(2048, 1024) == CONFIGS[0]
    assert select_config(151936, 1024) == CONFIGS[11]
    assert select_config(151936, 4096) == CONFIGS[3]


def test_matmul_selector_uses_small_row_tuned_policies() -> None:
    narrow_k128 = {
        "BLOCK_M": 16,
        "BLOCK_N": 16,
        "BLOCK_K": 128,
        "num_warps": 2,
        "num_stages": 3,
    }
    balanced_k128 = {
        "BLOCK_M": 16,
        "BLOCK_N": 64,
        "BLOCK_K": 128,
        "num_warps": 2,
        "num_stages": 3,
    }
    for n, k in ((128256, 3072), (128256, 8192), (262144, 3840), (262144, 5376)):
        assert select_config(n, k) == balanced_k128
    assert select_config(2048, 2560) == narrow_k128
    assert select_config(1024, 2560) == narrow_k128
    assert select_config(4096, 3840) == narrow_k128
    assert select_config(2048, 3840) == narrow_k128
    assert select_config(1024, 4096) == narrow_k128
    assert select_config(128256, 4096) == balanced_k128
    assert select_config(4096, 5376) == narrow_k128
    assert select_config(2048, 5376) == narrow_k128


def test_matmul_selector_uses_tuned_k256_output_and_down_projections() -> None:
    balanced = {
        "BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 256,
        "num_warps": 4, "num_stages": 3,
    }
    for n, k in (
        (1024, 1024), (1024, 2048), (3072, 3072), (3072, 8192),
        (3840, 8192), (4096, 4096), (4096, 12288),
        (4096, 14336), (5376, 4096), (5376, 8192), (5376, 16384), (5376, 21504),
        (8192, 8192), (8192, 28672),
    ):
        assert select_config(n, k) == balanced
    assert select_config(1024, 3072) == {**balanced, "BLOCK_N": 32}
    for n, k in ((2560, 2048), (2560, 10240), (3840, 4096), (3840, 15360)):
        assert select_config(n, k) == {**balanced, "BLOCK_N": 32, "num_stages": 4}
    for hidden_size in (2560, 3840, 5376):
        assert select_config(262208, hidden_size) == {**balanced, "BLOCK_M": 16}


def test_matmul_selector_balances_prefill_and_decode_for_gate_up() -> None:
    medium = {
        "BLOCK_M": 64,
        "BLOCK_N": 128,
        "BLOCK_K": 64,
        "num_warps": 4,
        "num_stages": 4,
    }
    for n, k in ((6144, 1024), (16384, 3072), (20480, 2560)):
        assert select_config(n, k) == medium
    for n, k in ((30720, 3840), (24576, 4096), (28672, 4096), (57344, 8192)):
        assert select_config(n, k) == {
            **medium, "BLOCK_M": 128, "BLOCK_N": 256, "num_warps": 8,
        }
    assert select_config(43008, 5376) == {**medium, "num_stages": 3}


def test_qkv_selector_uses_only_model_geometry_and_has_a_fallback() -> None:
    for geometry, index in CONFIG_INDEX_BY_QKV_GEOMETRY.items():
        assert select_qkv_config(*geometry) == QKV_CONFIGS[index]

    assert QKV_DEFAULT_CONFIG_INDEX == 0
    assert select_qkv_config(640, 128, 512) == QKV_CONFIGS[0]
    assert select_qkv_config(4096, 1024, 4096) == {
        "BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 128,
        "num_warps": 4, "num_stages": 3,
    }
    for geometry in (
        (4096, 2048, 3840),
        (4096, 2048, 5376),
    ):
        assert select_qkv_config(*geometry) == {
            "BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 256,
            "num_warps": 4, "num_stages": 3,
        }
    assert select_qkv_config(2048, 1024, 2560) == {
        "BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 256,
        "num_warps": 4, "num_stages": 3,
    }
    for geometry in (
        (2048, 1024, 1024), (3072, 1024, 3072),
        (8192, 4096, 5376), (8192, 1024, 8192),
    ):
        assert select_qkv_config(*geometry) == {
            "BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 128,
            "num_warps": 2, "num_stages": 3,
        }
    for geometry in ((8192, 512, 3840), (16384, 2048, 5376)):
        assert select_qkv_config(*geometry) == QKV_CONFIGS[0]
