"""Compare CUDA graph replays with fresh checked launches on changing inputs."""

import pytest
import torch

from triton_kernels import fattn_paged_swa, gqa_merge, gqa_split
from triton_kernels.constants import PAGE_SIZE


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("dim,kv_heads,pack,scale,window", [
    (128, 8, 3, 128**-0.5, None),
    (512, 1, 16, 1.0, None),
    (256, 4, 2, 256**-0.5, 512),
    (128, 16, 2, 168**-0.5, 1024),
    (256, 8, 2, 1.0, 1024),
])
def test_replay_reads_live_attention_inputs(dim, kv_heads, pack, scale, window):
    max_k = 257 if window is None else 8192
    page_count = 2 * ((max_k + PAGE_SIZE - 1) // PAGE_SIZE)
    options = dict(device="cuda", dtype=torch.bfloat16,
                   generator=torch.Generator(device="cuda").manual_seed(121))
    q = torch.randn((3, kv_heads * pack, dim), **options) * 0.25
    k = torch.randn((page_count, PAGE_SIZE, kv_heads, dim), **options) * 0.25
    v = torch.randn(k.shape, **options)
    pages = torch.arange(page_count, device="cuda", dtype=torch.int32).view(2, -1)
    cu_q = torch.tensor([0, 1, 3], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 65, 65 + max_k], device="cuda", dtype=torch.int32)
    if window is None:
        split = gqa_split.select_config(dim, pack)
        merge = gqa_merge.select_config(dim)
    else:
        sliding = fattn_paged_swa.select_config(dim, window)

    def run(*, checked):
        args = (q, k, v, cu_q, cu_k, 2, max_k)
        if window is not None:
            return fattn_paged_swa.fattn_varlen_paged_swa(
                *args, window_size=window, softmax_scale=scale, block_table=pages,
                launch_config=sliding, value_checks=checked,
            )
        partials, logs = gqa_split.launch(
            *args, pages, softmax_scale=scale, launch_config=split, value_checks=checked,
        )
        return gqa_merge.launch(partials, logs, launch_config=merge)

    previous = run(checked=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run(checked=False)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(checked=False)

    # Change one input at a time. The checked launch must see a real change,
    # and the replay must match it byte for byte without recapturing.
    for update in ("query lengths", "KV lengths", "pages", "queries"):
        if update == "query lengths":
            cu_q[1] = 2
        elif update == "KV lengths":
            cu_k[1] = max_k
        elif update == "pages":
            pages.copy_(pages.flip(1))
        else:
            q.copy_(torch.randn(q.shape, **options))
        graph.replay()
        expected = run(checked=True)
        assert not torch.equal(previous, expected), update
        assert torch.equal(captured.view(torch.uint8), expected.view(torch.uint8)), update
        previous = expected
