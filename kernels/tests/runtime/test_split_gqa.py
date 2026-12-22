"""Numerical and bitwise checks on both physical split-KV launches."""

import pytest
import torch

from triton_kernels import gqa_merge, gqa_split
from triton_kernels.fattn_paged import _sdpa_reference


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("heads,kv_heads,dim,scale", [
    (16, 8, 128, 128**-0.5),  # Qwen 3 0.6B
    (24, 8, 128, 128**-0.5),  # Llama 3.2 3B, groups straddle tile boundaries
    (32, 8, 128, 128**-0.5),  # Llama 3.1 and Qwen 3 8B
    (64, 8, 128, 128**-0.5),  # Llama 3.3 70B
    (8, 4, 256, 256**-0.5),   # Gemma 3 4B
    (16, 8, 256, 256**-0.5),  # Gemma 3 12B
    (32, 16, 128, 168**-0.5), # Gemma 3 27B
    (16, 1, 512, 1.0),        # Gemma 4 12B
    (32, 4, 512, 1.0),        # Gemma 4 31B
])
def test_ragged_split_gqa_matches_sdpa_and_exact_prefix_replays(heads, kv_heads, dim, scale):
    split = gqa_split.select_config(dim, heads // kv_heads)
    merge = gqa_merge.select_config(dim)

    def attention(q, k, v, cu_q, cu_k, max_q, table):
        # Keep the same padded KV bound even for a replay with just one live page.
        partials, logs = gqa_split.launch(
            q, k, v, cu_q, cu_k, max_q, 257, table, softmax_scale=scale, launch_config=split,
        )
        return gqa_merge.launch(partials, logs, launch_config=merge)

    # Empty partitions, ragged queries spanning tiles, and a fifth page that
    # wraps back to partition zero. Shuffle physical pages independently.
    generator = torch.Generator(device="cuda").manual_seed(143)
    options = dict(device="cuda", dtype=torch.bfloat16, generator=generator)
    amplitude = 0.25 if scale == 1.0 else 1.0
    q = torch.randn((41, heads, dim), **options) * amplitude
    k = torch.randn((15, 64, kv_heads, dim), **options) * amplitude
    v = torch.randn(k.shape, **options)
    table = torch.randperm(15, device="cuda", dtype=torch.int32, generator=generator).view(3, 5)
    cu_q = torch.tensor([0, 1, 4, 41], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 1, 66, 323], device="cuda", dtype=torch.int32)
    actual = attention(q, k, v, cu_q, cu_k, 37, table)
    expected = _sdpa_reference(q, k, v, cu_q, cu_k, 37, 257, block_table=table, softmax_scale=scale)
    torch.testing.assert_close(actual, expected, atol=0.015625, rtol=0.01)

    # Relocate an entire sequence to a singleton batch.
    single = attention(q[4:], k, v, cu_q[2:] - 4, cu_k[2:] - 66, 37, table[2:])
    assert torch.equal(actual[4:].view(torch.uint8), single.view(torch.uint8))

    # The first row sees 221 tokens. Overwrite the still-loaded masked
    # suffix of the fourth page with finite adversarial data.
    changed = v.clone()
    changed[table[2, 3], 29:] = 100
    perturbed = attention(q, k, changed, cu_q, cu_k, 37, table)
    assert torch.equal(actual[4].view(torch.uint8), perturbed[4].view(torch.uint8))

    # Replay rows as singleton decodes ending at the causal endpoint,
    # including either side of the non-divisible three-head tile boundary.
    one = cu_q[:2]
    for row, batch, visible in ((0, 0, 1), (1, 1, 63), (2, 1, 64), (3, 1, 65),
                                (4, 2, 221), (24, 2, 241), (25, 2, 242), (26, 2, 243),
                                (39, 2, 256), (40, 2, 257)):
        pages = table[batch:batch + 1, :(visible + 63) // 64].contiguous()
        replay = attention(q[row:row + 1], k, v, one, one * visible, 1, pages)
        assert torch.equal(actual[row].view(torch.uint8), replay[0].view(torch.uint8))
