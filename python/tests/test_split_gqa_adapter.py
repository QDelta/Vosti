"""Verify the two-stage serving path against the engine's mapped attention semantics."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from spec_test_support import attention_adapter_header, attention_relocation_caller

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kernels"))
from triton_kernels import gqa_split, gqa_merge
from scripts.deployment.common import qualify_proof_case
from scripts.verification.verify_attention_interfaces import selected_cases
from vosti_kernels import kernels
from scripts.verification.split_gqa_adapter import render_gqa_stage

VERUS = os.environ.get("VERUS") or shutil.which("verus")


@pytest.fixture(scope="module")
def stages():
    # Mutate the non-power-of-two layout. The catalog checks all other ratios.
    return {c["wrapper"]: (config, qualify_proof_case(c, config, ("bfloat16", "float32")).contracts)
            for c, config, _ in selected_cases()
            if c["wrapper"] in {"gqa_split", "gqa_merge"} and config["D_HEAD"] == 128
            and config.get("PACK", 3) == 3}


@pytest.fixture(scope="module")
def adapters(stages):
    return tuple(render_gqa_stage(name, *stages[name]) for name in ("gqa_split", "gqa_merge"))


def test_stage_binding(adapters, stages):
    split, merge = adapters
    assert split.pack == 3 and merge.pack is None
    assert split.head_dim == merge.head_dim == 128
    implementations = [a.manifest()["raw"]["implementations"][0] for a in adapters]
    assert len({stage["execution_identity"] for stage in implementations}) == 2
    for adapter, impl in zip(adapters, implementations):
        _, proofs = stages["gqa_" + adapter.stage]
        assert [g["raw_contract_digest"] for g in impl["standalone_contracts"]] == [p.digest for p in proofs]
        assert adapter.body.count("#[verifier::external_body]") == len(proofs)
        assert "assume(" not in adapter.adapter_body
    config, proofs = stages["gqa_split"]
    with pytest.raises(ValueError, match="merge_attention"):
        render_gqa_stage("gqa_merge", stages["gqa_merge"][0], proofs[:1])
    with pytest.raises(ValueError, match="split_attention"):
        render_gqa_stage("gqa_split", dict(config, PACK=4), proofs)


@pytest.mark.skipif(VERUS is None, reason="set VERUS to check split GQA composition")
@pytest.mark.parametrize("target,old,new", [
    (None, None, None),
    ("checked_head_layout", "heads[r / 3][3 * g + r % 3]", "heads[r / 3][3 * g + (r + 1) % 3]"),
    ("checked_head_layout", "lse[i / groups][4 * (i % groups) + p]", "lse[i / groups][4 * (i % groups) + (p + 1) % 4]"),
    ("checked_selected_row_projection", "0 <= lane < 3 ==>", "0 <= lane < 2 ==>"),
    ("checked_selected_row_projection",
     "split_selected_row_prefix_equivalence_external_obligation_0(left, right, packed_selector(free, lane))",
     "true"),
    ("project_head", "forall|hs: int| 0 <= hs < a.HS ==> #[trigger] a.lse[i][hs] == b.lse[j][hs]", "true"),
    ("project_head", "3 * t + h % 3, 3 * u + h % 3", "3 * t, 3 * u"),
])
def test_composition(adapters, tmp_path, target, old, new):
    split, merge = adapters
    body = (f"mod {merge.name} {{ use vstd::prelude::*;\n" + merge.body
            + "\n}\nmod generated { use vstd::prelude::*;\n" + split.body)
    if target:
        assert body.count(old) == 1
        body = body.replace(old, new)
    else:
        body += attention_relocation_caller(128, heads=24, kv_heads=8)
    path = tmp_path / "split_gqa.rs"
    path.write_text(attention_adapter_header() + "\n" + body + "\n}\n")
    command = [VERUS, str(path), "--triggers-mode", "silent"]
    if target:
        command += ["--verify-only-module", "generated", "--verify-function", target]
    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    if not target:
        assert result.returncode == 0 and "0 errors" in result.stdout, result.stdout + result.stderr
    else:
        failures = [line for line in re.findall(r"^error: (.+)$", result.stderr, re.MULTILINE)
                    if not line.startswith("aborting due to")]
        assert result.returncode and failures and set(failures) <= {
            "assertion failed", "precondition not satisfied", "postcondition not satisfied"
        }, result.stdout + result.stderr


@pytest.mark.parametrize("heads,groups,dim", [
    (16, 8, 128), (24, 8, 128), (32, 8, 128), (64, 8, 128), (32, 16, 128),
    (8, 4, 256), (16, 8, 256), (16, 1, 512), (32, 4, 512),
])
def test_serving_views_match_checked_layout(monkeypatch, heads, groups, dim):
    """Exercise the real Python packing, scratch views and unpacking on CPU."""
    import torch

    # Only the device gate and the two Triton calls are simulated here.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    pack = heads // groups
    config = gqa_split.select_config(dim, pack)
    q = torch.arange(3 * heads, dtype=torch.bfloat16).view(3, heads, 1).expand(-1, -1, dim).contiguous()
    k = torch.zeros((3, 64, groups, dim), dtype=q.dtype)
    v = torch.ones_like(k)
    table = torch.tensor([[1, 0], [2, 0]], dtype=torch.int32)
    cu_q = torch.tensor([0, 1, 3], dtype=torch.int32)
    cu_k = torch.tensor([0, 1, 66], dtype=torch.int32)
    expected = torch.empty_like(q)

    def split(packed, keys, values, pages, offsets, kv_offsets, partials, logs, h, hkv,
              *strides, **meta):
        assert (h, hkv) == (groups, groups) and keys is k and values is v and pages is table
        assert offsets.tolist() == [0, pack, 3 * pack] and kv_offsets is cu_k
        assert meta == dict(scale_log2=dim**-0.5 * 1.4426950408889634,
                            PAGE_BLOCK_SIZE=64, **config)
        assert strides == (*packed.stride(), *k.stride(), *v.stride(), *table.stride(),
                           *partials.stride(), *logs.stride())
        assert partials.shape == (3 * pack, 4 * groups, dim) and logs.shape == (3 * pack, 4 * groups)
        assert partials.dtype == logs.dtype == torch.float32
        for t in range(3):
            for head in range(heads):
                r, g = pack * t + head % pack, head // pack
                assert torch.equal(packed[r, g], q[t, head])
                for p in range(4):
                    index = (heads * t + head) * 4 + p
                    partials[r, 4 * g + p] = index
                    logs[r, 4 * g + p] = -index

    def merge(partials, logs, output, m, *strides, **meta):
        assert m == 3 * heads and output.shape == (m, dim) and output.dtype == q.dtype
        assert meta == gqa_merge.select_config(dim)
        assert strides == (*partials.stride(), *logs.stride(), *output.stride())
        for t in range(3):
            for head in range(heads):
                i = heads * t + (head % pack) * groups + head // pack
                ids = (heads * t + head) * 4 + torch.arange(4, dtype=torch.float32)
                assert torch.equal(partials[i], ids[:, None].expand(4, dim))
                assert torch.equal(logs[i], -ids)
                output[i] = i
                expected[t, head] = i

    monkeypatch.setattr(gqa_split, "split_attention", {(2, 4 * groups, 1): split})
    monkeypatch.setattr(gqa_merge, "merge_attention", {(3 * heads,): merge})
    from types import SimpleNamespace
    configs = {"gqa_split": config, "gqa_merge": gqa_merge.select_config(dim)}

    def lookup(stage, key):
        expected_key = {"head_dim": dim}
        if stage == "gqa_split":
            expected_key["pack"] = pack
        assert key == expected_key
        return configs[stage]

    modules = {"gqa_split": gqa_split, "gqa_merge": gqa_merge}
    runtime = SimpleNamespace(
        runtime_config=lambda: dict(num_heads=heads, num_kv_heads=groups, head_dim=dim),
        verified_for=lambda _: modules,
        static_launch_config=lookup,
        kernel_entrypoint=lambda namespace, stage: namespace[stage].launch,
    )
    actual = kernels.paged_attention_from_verified_caller(q, k, v, cu_q, cu_k, 2, 65, table, runtime)
    assert torch.equal(actual, expected.view(3, -1))
    del configs["gqa_merge"]
    monkeypatch.setattr(gqa_split, "split_attention", None)
    with pytest.raises(KeyError, match="gqa_merge"):
        kernels.paged_attention_from_verified_caller(q, k, v, cu_q, cu_k, 2, 65, table, runtime)


@pytest.mark.parametrize("dim,pack,groups", [(128, 4, 8), (128, 3, 8), (256, 2, 4), (512, 8, 4), (512, 16, 1)])
def test_serving_rejects_overflow_before_allocating_scratch(monkeypatch, dim, pack, groups):
    import torch

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    tokens = 2**31 // (dim * groups * pack * 4) + 1
    pages = 2**31 // (64 * groups * dim) + 1
    options = dict(device="meta", dtype=torch.bfloat16)
    q = torch.empty((tokens, groups * pack, dim), **options)
    k = torch.empty((pages, 64, groups, dim), **options)
    cu = torch.empty(2, device="meta", dtype=torch.int32)
    table = torch.empty((1, 1), device="meta", dtype=torch.int32)
    config = gqa_split.select_config(dim, pack)

    def run(query, cache, max_q):
        gqa_split.launch(query, cache, cache, cu, cu, max_q, max_q, table,
                         softmax_scale=1.0, launch_config=config, value_checks=False)

    with pytest.raises(ValueError, match="packed query extent"):
        run(q, k[:1], 1)
    with pytest.raises(ValueError, match="packed query extent"):
        max_q = config["BLOCK_M"] * 65535 // pack + 1
        run(q[:1], k[:1], max_q)
    with pytest.raises(ValueError, match="cache or page table"):
        run(q[:1], k, 1)
    partials = torch.empty((tokens, pack, groups, 4, dim), device="meta", dtype=torch.float32)
    with pytest.raises(ValueError, match="scratch layout"):
        gqa_merge.launch(partials, partials[..., 0], launch_config=gqa_merge.select_config(dim))
