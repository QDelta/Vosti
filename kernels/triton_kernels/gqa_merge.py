"""Fixed-order reduction of split-KV attention partials."""

import torch
import triton
import triton.language as tl

from triton_kernels.runtime_contracts import require_dense_launch_tensors


def select_config(head_dim: int) -> dict:
    if head_dim not in (128, 256, 512):
        raise ValueError("unsupported split GQA merge dimension")
    return dict(SPLITS=4, D_HEAD=head_dim, BLOCK=1, num_warps=1, num_stages=1)


# @params(
#   tensor(partials, float, shape(M, SPLITS, D_HEAD), strides(pm, ps, pd)),
#   tensor(logs, float, shape(M, SPLITS), strides(lm, ls)),
#   tensor(output, float, shape(M, D_HEAD), strides(om, od)),
# )
# @grid(cdiv(M, BLOCK))
# @verif(batch_invariance,
#   same(SPLITS, D_HEAD),
#   pre(
#      right(M) == 1, b >= 0, b < left(M),
#      left(partials)[b:b+1, 0:SPLITS, 0:D_HEAD] == right(partials)[0:1, 0:SPLITS, 0:D_HEAD],
#      left(logs)[b:b+1, 0:SPLITS] == right(logs)[0:1, 0:SPLITS],
#   ),
#   post(left(output)[b:b+1, 0:D_HEAD] == right(output)[0:1, 0:D_HEAD]),
# )
@triton.jit
def merge_attention(
    partials, logs, output, M, pm, ps, pd, lm, ls, om, od,
    SPLITS: tl.constexpr, D_HEAD: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK
    log_ptr = tl.make_block_ptr(
        logs + row * lm, shape=(SPLITS,), strides=(ls,), offsets=(0,),
        block_shape=(SPLITS,), order=(0,),
    )
    partial_ptr = tl.make_block_ptr(
        partials + row * pm, shape=(SPLITS, D_HEAD), strides=(ps, pd),
        offsets=(0, 0), block_shape=(SPLITS, D_HEAD), order=(1, 0),
    )
    output_ptr = tl.make_block_ptr(
        output, shape=(M, D_HEAD), strides=(om, od), offsets=(row, 0),
        block_shape=(BLOCK, D_HEAD), order=(1, 0),
    )
    log_values = tl.load(log_ptr, boundary_check=(0,), padding_option="zero")
    values = tl.load(partial_ptr, boundary_check=(0,), padding_option="zero")
    # Every valid query sees at least one key. Empty partitions have
    # log-normalizer -inf and receive zero weight in this fixed reduction.
    log_row = tl.reshape(log_values, (1, SPLITS))
    largest = tl.max(log_row, axis=1)
    weights = tl.exp2(log_values - tl.broadcast_to(largest, (SPLITS,)))
    weight_row = tl.reshape(weights, (1, SPLITS))
    denominator = tl.sum(weight_row, axis=1)
    weighted = values * weights[:, None]
    numerator = tl.sum(weighted, axis=0)
    result = numerator[None, :] * (1.0 / denominator)[:, None]
    tl.store(output_ptr, result.to(output.dtype.element_ty), boundary_check=(0,))


# @kernel-bridge-begin gqa_merge::physical_launch_adapter
def launch(partials, logs, *, launch_config):
    """Reduce one packed (query, KV head) per program and restore logical head order."""
    dim, splits = launch_config["D_HEAD"], launch_config["SPLITS"]
    if (partials.ndim != 5 or logs.shape != partials.shape[:-1]
            or partials.shape[-2:] != (splits, dim) or splits != 4 or launch_config["BLOCK"] != 1
            or not 0 < partials.numel() <= 2**31
            or partials.dtype != torch.float32 or logs.dtype != torch.float32):
        raise ValueError("invalid split GQA scratch layout")
    tokens, pack, heads = partials.shape[:3]
    values = partials.view(-1, splits, dim)
    normalizers = logs.view(-1, splits)
    output = torch.empty((len(values), dim), device=partials.device, dtype=torch.bfloat16)
    require_dense_launch_tensors(
        readonly=dict(partials=values, logs=normalizers), writable=dict(output=output),
    )
    merge_attention[(len(values),)](
        values, normalizers, output, len(values), *values.stride(),
        *normalizers.stride(), *output.stride(), **launch_config,
    )
    return output.view(tokens, pack, heads, dim).transpose(1, 2).contiguous().view(tokens, heads * pack, dim)
# @kernel-bridge-end gqa_merge::physical_launch_adapter
