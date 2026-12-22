"""Paged split-KV attention with one packed row per query head in a KV group."""

import torch
import triton
import triton.language as tl

from triton_kernels.attention_inputs import prepare_inputs
from triton_kernels.runtime_contracts import require_dense_launch_tensors
from triton_kernels.constants import PAGE_SIZE


def select_config(head_dim: int, pack: int) -> dict:
    """Choose one tile for the entire model, including singleton decode."""
    if PAGE_SIZE != 64 or (head_dim, pack) not in {
        (128, 2), (128, 3), (128, 4), (128, 8), (256, 2), (512, 8), (512, 16),
    }:
        raise ValueError("unsupported split GQA geometry")
    return dict(
        PACK=pack, SPLITS=4, D_HEAD=head_dim,
        BLOCK_M=64 if head_dim == 128 else 32, BLOCK_N=64,
        num_warps=8 if head_dim == 512 else 4,
        num_stages=2,
    )


# @params(
#   scalar(B, int),
#   scalar(max_seqlen_q, int),
#   tensor(q, float, shape(Tq, H, D_HEAD), strides(stride_qt, stride_qh, stride_qd)),
#   tensor(k_cache, float, shape(NUM_PAGES, PAGE_BLOCK_SIZE, Hkv, D_HEAD), strides(stride_kcb, stride_kcs, stride_kch, stride_kcd)),
#   tensor(v_cache, float, shape(NUM_PAGES, PAGE_BLOCK_SIZE, Hkv, D_HEAD), strides(stride_vcb, stride_vcs, stride_vch, stride_vcd)),
#   tensor(block_table, int32, shape(B, MAX_NUM_PAGES), strides(stride_btb, stride_bts)),
#   tensor(o, float, shape(Tq, HS, D_HEAD), strides(stride_ot, stride_oh, stride_od)),
#   tensor(lse, float, shape(Tq, HS), strides(stride_lset, stride_lseh)),
#   tensor(cu_seqlens_q, int32, shape(add(B, 1))),
#   tensor(cu_seqlens_k, int32, shape(add(B, 1))),
#   scalar(scale_log2, float),
# )
# @grid(B, HS, cdiv(max_seqlen_q, BLOCK_M))
# @verif(batch_invariance,
#   same(H, HS, Hkv, D_HEAD, scale_log2),
#   pre(
#     right(B) == 1,
#     left(B) > 0,
#     left(Tq) > 0, right(Tq) > 0,
#     left(NUM_PAGES) > 0, right(NUM_PAGES) > 0,
#     H > 0, Hkv > 0, HS == H * SPLITS,
#     left(MAX_NUM_PAGES) > 0, right(MAX_NUM_PAGES) > 0,
#     left(max_seqlen_q) > 0, right(max_seqlen_q) > 0,
#     x >= 0, x < left(B),
#     Hkv <= H,
#     H % Hkv == 0,
#     left(cu_seqlens_q)[0] == 0, left(cu_seqlens_k)[0] == 0,
#     right(cu_seqlens_q)[0] == 0, right(cu_seqlens_k)[0] == 0,
#     left(cu_seqlens_q)[left(B)] == left(Tq),
#     left(cu_seqlens_k)[left(B)] == left(Tk),
#     right(cu_seqlens_q)[1] == right(Tq),
#     right(cu_seqlens_k)[1] == right(Tk),
#     forall(i, j, implies(and(i >= 0, i < j, j <= left(B)), and(left(cu_seqlens_q)[i] < left(cu_seqlens_q)[j], left(cu_seqlens_k)[i] < left(cu_seqlens_k)[j]))),
#     right(cu_seqlens_q)[0] < right(cu_seqlens_q)[1],
#     right(cu_seqlens_k)[0] < right(cu_seqlens_k)[1],
#     left(cu_seqlens_q)[x+1] - left(cu_seqlens_q)[x] <= left(max_seqlen_q),
#     right(cu_seqlens_q)[1] - right(cu_seqlens_q)[0] <= right(max_seqlen_q),
#     left(cu_seqlens_q)[x+1] - left(cu_seqlens_q)[x] == right(cu_seqlens_q)[1] - right(cu_seqlens_q)[0],
#     left(cu_seqlens_k)[x+1] - left(cu_seqlens_k)[x] == right(cu_seqlens_k)[1] - right(cu_seqlens_k)[0],
#     cdiv(left(cu_seqlens_k)[x+1] - left(cu_seqlens_k)[x], PAGE_BLOCK_SIZE) <= left(MAX_NUM_PAGES),
#     cdiv(right(cu_seqlens_k)[1] - right(cu_seqlens_k)[0], PAGE_BLOCK_SIZE) <= right(MAX_NUM_PAGES),
#     forall(bi_idx, si_idx, implies(and(bi_idx >= 0, bi_idx < left(B), si_idx >= 0, si_idx < left(MAX_NUM_PAGES)), and(left(block_table)[bi_idx, si_idx] >= 0, left(block_table)[bi_idx, si_idx] < left(NUM_PAGES)))),
#     forall(bi_idx, si_idx, implies(and(bi_idx >= 0, bi_idx < 1, si_idx >= 0, si_idx < right(MAX_NUM_PAGES)), and(right(block_table)[bi_idx, si_idx] >= 0, right(block_table)[bi_idx, si_idx] < right(NUM_PAGES)))),
#     left(q)[left(cu_seqlens_q)[x]:left(cu_seqlens_q)[x+1], 0:H, 0:D_HEAD] == right(q)[right(cu_seqlens_q)[0]:right(cu_seqlens_q)[1], 0:H, 0:D_HEAD],
#     forall(cache_page, implies(and(cache_page >= 0, cache_page < cdiv(left(cu_seqlens_k)[x+1] - left(cu_seqlens_k)[x], PAGE_BLOCK_SIZE)), left(k_cache)[left(block_table)[x, cache_page]:left(block_table)[x, cache_page]+1, 0:PAGE_BLOCK_SIZE, 0:Hkv, 0:D_HEAD] == right(k_cache)[right(block_table)[0, cache_page]:right(block_table)[0, cache_page]+1, 0:PAGE_BLOCK_SIZE, 0:Hkv, 0:D_HEAD])),
#     forall(cache_page, implies(and(cache_page >= 0, cache_page < cdiv(left(cu_seqlens_k)[x+1] - left(cu_seqlens_k)[x], PAGE_BLOCK_SIZE)), left(v_cache)[left(block_table)[x, cache_page]:left(block_table)[x, cache_page]+1, 0:PAGE_BLOCK_SIZE, 0:Hkv, 0:D_HEAD] == right(v_cache)[right(block_table)[0, cache_page]:right(block_table)[0, cache_page]+1, 0:PAGE_BLOCK_SIZE, 0:Hkv, 0:D_HEAD])),
#   ),
#   post(
#     left(o)[left(cu_seqlens_q)[x]:left(cu_seqlens_q)[x+1], 0:HS, 0:D_HEAD] == right(o)[right(cu_seqlens_q)[0]:right(cu_seqlens_q)[1], 0:HS, 0:D_HEAD],
#     left(lse)[left(cu_seqlens_q)[x]:left(cu_seqlens_q)[x+1], 0:HS] == right(lse)[right(cu_seqlens_q)[0]:right(cu_seqlens_q)[1], 0:HS]
#   ),
#   singleton(bi left=x right=0),
# )
# @verif(selected_row_prefix_equivalence,
#   same(H, HS, Hkv, D_HEAD, scale_log2),
#   pre(
#     left(B) == 1, right(B) == 1,
#     left(Tq) > 0, right(Tq) > 0,
#     left(Tk) > 0, right(Tk) > 0,
#     cdiv(left(Tq), PACK) <= left(Tk), cdiv(right(Tq), PACK) <= right(Tk),
#     left(Tq) <= left(max_seqlen_q),
#     right(Tq) <= right(max_seqlen_q),
#     H > 0, Hkv > 0, HS == H * SPLITS,
#     left(NUM_PAGES) > 0, right(NUM_PAGES) > 0,
#     left(MAX_NUM_PAGES) > 0, right(MAX_NUM_PAGES) > 0,
#     cdiv(left(Tk), PAGE_BLOCK_SIZE) <= left(MAX_NUM_PAGES),
#     cdiv(right(Tk), PAGE_BLOCK_SIZE) <= right(MAX_NUM_PAGES),
#     forall(si_idx, implies(and(si_idx >= 0, si_idx < cdiv(left(Tk), PAGE_BLOCK_SIZE)), and(left(block_table)[0, si_idx] >= 0, left(block_table)[0, si_idx] < left(NUM_PAGES)))),
#     forall(si_idx, implies(and(si_idx >= 0, si_idx < cdiv(right(Tk), PAGE_BLOCK_SIZE)), and(right(block_table)[0, si_idx] >= 0, right(block_table)[0, si_idx] < right(NUM_PAGES)))),
#     selected_left_row >= 0, selected_left_row < left(Tq),
#     selected_right_row >= 0, selected_right_row < right(Tq),
#     left(Tk) - cdiv(left(Tq), PACK) + selected_left_row // PACK == right(Tk) - cdiv(right(Tq), PACK) + selected_right_row // PACK,
#     left(cu_seqlens_q)[0] == 0, right(cu_seqlens_q)[0] == 0,
#     left(cu_seqlens_k)[0] == 0, right(cu_seqlens_k)[0] == 0,
#     left(cu_seqlens_q)[1] == left(Tq), right(cu_seqlens_q)[1] == right(Tq),
#     left(cu_seqlens_k)[1] == left(Tk), right(cu_seqlens_k)[1] == right(Tk),
#     left(q)[selected_left_row:selected_left_row+1, 0:H, 0:D_HEAD] == right(q)[selected_right_row:selected_right_row+1, 0:H, 0:D_HEAD],
#     forall(prefix_tile, implies(and(prefix_tile >= 0, prefix_tile < cdiv(left(Tk) - cdiv(left(Tq), PACK) + selected_left_row // PACK + 1, BLOCK_N)), left(k_cache)[left(block_table)[0, prefix_tile * BLOCK_N // PAGE_BLOCK_SIZE]:left(block_table)[0, prefix_tile * BLOCK_N // PAGE_BLOCK_SIZE]+1, 0:min(PAGE_BLOCK_SIZE, left(Tk) - cdiv(left(Tq), PACK) + selected_left_row // PACK + 1 - (prefix_tile * BLOCK_N // PAGE_BLOCK_SIZE) * PAGE_BLOCK_SIZE), 0:Hkv, 0:D_HEAD] == right(k_cache)[right(block_table)[0, prefix_tile * BLOCK_N // PAGE_BLOCK_SIZE]:right(block_table)[0, prefix_tile * BLOCK_N // PAGE_BLOCK_SIZE]+1, 0:min(PAGE_BLOCK_SIZE, right(Tk) - cdiv(right(Tq), PACK) + selected_right_row // PACK + 1 - (prefix_tile * BLOCK_N // PAGE_BLOCK_SIZE) * PAGE_BLOCK_SIZE), 0:Hkv, 0:D_HEAD])),
#     forall(prefix_tile, implies(and(prefix_tile >= 0, prefix_tile < cdiv(left(Tk) - cdiv(left(Tq), PACK) + selected_left_row // PACK + 1, BLOCK_N)), left(v_cache)[left(block_table)[0, prefix_tile * BLOCK_N // PAGE_BLOCK_SIZE]:left(block_table)[0, prefix_tile * BLOCK_N // PAGE_BLOCK_SIZE]+1, 0:min(PAGE_BLOCK_SIZE, left(Tk) - cdiv(left(Tq), PACK) + selected_left_row // PACK + 1 - (prefix_tile * BLOCK_N // PAGE_BLOCK_SIZE) * PAGE_BLOCK_SIZE), 0:Hkv, 0:D_HEAD] == right(v_cache)[right(block_table)[0, prefix_tile * BLOCK_N // PAGE_BLOCK_SIZE]:right(block_table)[0, prefix_tile * BLOCK_N // PAGE_BLOCK_SIZE]+1, 0:min(PAGE_BLOCK_SIZE, right(Tk) - cdiv(right(Tq), PACK) + selected_right_row // PACK + 1 - (prefix_tile * BLOCK_N // PAGE_BLOCK_SIZE) * PAGE_BLOCK_SIZE), 0:Hkv, 0:D_HEAD])),
#   ),
#   post(
#     left(lse)[selected_left_row:selected_left_row+1, 0:HS] == right(lse)[selected_right_row:selected_right_row+1, 0:HS],
#     left(o)[selected_left_row:selected_left_row+1, 0:HS, 0:D_HEAD] == right(o)[selected_right_row:selected_right_row+1, 0:HS, 0:D_HEAD]
#   ),
#   singleton(bi left=0 right=0),
# )
@triton.jit
def split_attention(
    q,  # [total_q, H, D]
    k_cache,  # [num_blocks, page_block_size, Hkv, D]
    v_cache,  # [num_blocks, page_block_size, Hkv, D]
    block_table,  # [B, max_num_blocks_per_seq]
    cu_seqlens_q,  # [B + 1]
    cu_seqlens_k,  # [B + 1]
    o,  # [packed_rows, H * SPLITS, D]
    lse,  # [packed_rows, H * SPLITS], base-2 log normalizers
    H,
    Hkv,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kcb,
    stride_kcs,
    stride_kch,
    stride_kcd,
    stride_vcb,
    stride_vcs,
    stride_vch,
    stride_vcd,
    stride_btb,
    stride_bts,
    stride_ot,
    stride_oh,
    stride_od,
    stride_lset,
    stride_lseh,
    scale_log2,
    PACK: tl.constexpr,
    SPLITS: tl.constexpr,
    D_HEAD: tl.constexpr,
    PAGE_BLOCK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    bi = tl.program_id(axis=0)
    hs = tl.program_id(axis=1)
    qi = tl.program_id(axis=2) * BLOCK_M
    hi = hs // SPLITS
    partition = hs % SPLITS

    q_start = tl.load(cu_seqlens_q + bi)
    q_end = tl.load(cu_seqlens_q + bi + 1)
    k_start = tl.load(cu_seqlens_k + bi)
    k_end = tl.load(cu_seqlens_k + bi + 1)

    q_len = q_end - q_start
    k_len = k_end - k_start
    if qi >= q_len:
        return

    hkvi = hi * Hkv // H
    # Each token occupies PACK consecutive rows for every KV head.
    q_shift = k_len - tl.cdiv(q_len, PACK)
    q_block_end = min(q_len, qi + BLOCK_M)
    causal_k_end = max(0, min(k_len, q_shift + tl.cdiv(q_block_end, PACK)))

    q_indices = qi + tl.arange(0, BLOCK_M)
    q_mask = q_indices < q_len
    q_block_ptr = tl.make_block_ptr(
        base=q + q_start * stride_qt + hi * stride_qh,
        shape=(q_len, D_HEAD),
        strides=(stride_qt, stride_qd),
        offsets=(qi, 0),
        block_shape=(BLOCK_M, D_HEAD),
        order=(0, 1),
    )
    q_block = tl.load(q_block_ptr, boundary_check=(0,), padding_option="zero")

    acc = tl.zeros((BLOCK_M, D_HEAD), dtype=tl.float32)
    logsum = tl.zeros((BLOCK_M,), dtype=tl.float32)
    scores_max = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)

    # Logical page p always belongs to partition p % SPLITS, even when the
    # selected row moves within its query tile across different chunkings.
    for ki in tl.range(tl.cdiv(max(0, tl.cdiv(causal_k_end, BLOCK_N) - partition), SPLITS), loop_unroll_factor=1):
        k_tile_start = (ki * SPLITS + partition) * BLOCK_N
        k_indices = k_tile_start + tl.arange(0, BLOCK_N)

        page_slot = k_tile_start // PAGE_BLOCK_SIZE
        page_offset = k_tile_start % PAGE_BLOCK_SIZE
        page_id = tl.load(block_table + bi * stride_btb + page_slot * stride_bts)
        page_len = tl.minimum(PAGE_BLOCK_SIZE, k_len - page_slot * PAGE_BLOCK_SIZE)

        k_block_ptr = tl.make_block_ptr(
            base=k_cache + page_id * stride_kcb + hkvi * stride_kch,
            shape=(page_len, D_HEAD),
            strides=(stride_kcs, stride_kcd),
            offsets=(page_offset, 0),
            block_shape=(BLOCK_N, D_HEAD),
            order=(0, 1),
        )
        k_block = tl.load(k_block_ptr, boundary_check=(0,), padding_option="zero")

        qk = tl.dot(q_block, tl.trans(k_block))

        attn_mask = q_mask[:, None] & (k_indices[None, :] <= (q_indices[:, None] // PACK + q_shift))
        # Make an all-false query row an explicit state no-op.  Relying on
        # algebraic cancellation is not IEEE-safe: 0*NaN and inf-inf can make
        # a causally invisible tile change the online-softmax state. Its
        # first key is visible exactly when the row can see any key in the tile.
        row_has_any = q_mask & (k_tile_start <= q_indices // PACK + q_shift)

        scores = qk * scale_log2
        masked_scores = tl.where(attn_mask, scores, float("-inf"))
        next_max = tl.maximum(scores_max, tl.max(masked_scores, axis=1))
        alpha = tl.exp2(scores_max - next_max)
        p = tl.where(attn_mask, tl.exp2(scores - next_max[:, None]), 0.0)

        next_acc = acc * alpha[:, None]
        next_logsum = logsum * alpha + tl.sum(p, axis=1)

        v_block_ptr = tl.make_block_ptr(
            base=v_cache + page_id * stride_vcb + hkvi * stride_vch,
            shape=(page_len, D_HEAD),
            strides=(stride_vcs, stride_vcd),
            offsets=(page_offset, 0),
            block_shape=(BLOCK_N, D_HEAD),
            order=(0, 1),
        )
        v_block = tl.load(v_block_ptr, boundary_check=(0,), padding_option="zero")
        next_acc = tl.dot(p.to(v_cache.dtype.element_ty), v_block, next_acc)

        acc = tl.where(row_has_any[:, None], next_acc, acc)
        logsum = tl.where(row_has_any, next_logsum, logsum)
        scores_max = tl.where(row_has_any, next_max, scores_max)

    out = acc * tl.where(logsum > 0.0, 1.0 / logsum, 0.0)[:, None]

    o_block_ptr = tl.make_block_ptr(
        base=o + q_start * stride_ot + hs * stride_oh,
        shape=(q_len, D_HEAD),
        strides=(stride_ot, stride_od),
        offsets=(qi, 0),
        block_shape=(BLOCK_M, D_HEAD),
        order=(0, 1),
    )
    tl.store(o_block_ptr, out.to(o.dtype.element_ty), boundary_check=(0,))

    lse_vals = tl.where(
        logsum > 0.0,
        tl.log2(logsum) + scores_max,
        float("-inf"),
    )
    lse_block_ptr = tl.make_block_ptr(
        base=lse + q_start * stride_lset + hs * stride_lseh,
        shape=(q_len,),
        strides=(stride_lset,),
        offsets=(qi,),
        block_shape=(BLOCK_M,),
        order=(0,),
    )
    tl.store(lse_block_ptr, lse_vals, boundary_check=(0,))


# @kernel-bridge-begin gqa_split::physical_launch_adapter
def launch(
    q, k, v, cu_q, cu_k, max_q, max_k, table, *,
    softmax_scale, launch_config, value_checks=True,
):
    """Pack each group of adjacent query heads into consecutive token rows."""
    pack, splits, dim = launch_config["PACK"], launch_config["SPLITS"], launch_config["D_HEAD"]
    if (type(pack) is not int or pack <= 0 or splits != 4 or launch_config["BLOCK_N"] != PAGE_SIZE
            or k.ndim != 4 or k.shape[3] != dim or q.shape[1:] != (k.shape[2] * pack, dim)):
        raise ValueError("invalid split GQA head or page geometry")
    # Scratch holds SPLITS FP32 vectors per logical head. Check its furthest
    # element offset and the CUDA grid's two 16-bit axes before packing.
    heads = k.shape[2]
    tiles = triton.cdiv(pack * max_q, launch_config["BLOCK_M"])
    if (not 0 < q.numel() * splits <= 2**31 or not 0 < tiles <= 65535
            or heads * splits > 65535):
        raise ValueError("invalid packed query extent")
    if q.dtype != torch.bfloat16:
        raise ValueError("split GQA requires BF16 queries and cache")
    q, k, v, cu_q, cu_k, table = prepare_inputs(
        q, k, v, cu_q, cu_k, max_q, max_k, table, value_checks=value_checks,
    )
    # Logical head g*pack + lane at token t becomes head g at row t*pack + lane.
    packed = q.view(-1, heads, pack, dim).transpose(1, 2).contiguous().view(-1, heads, dim)
    offsets = cu_q * pack
    partials = torch.empty((len(packed), heads * splits, dim), device=q.device, dtype=torch.float32)
    logs = torch.empty((len(packed), heads * splits), device=q.device, dtype=torch.float32)
    require_dense_launch_tensors(
        readonly=dict(q=packed, k=k, v=v, cu_q=offsets, cu_k=cu_k, table=table),
        writable=dict(o=partials, lse=logs),
    )
    grid = (table.shape[0], heads * splits, tiles)
    split_attention[grid](
        packed, k, v, table, offsets, cu_k, partials, logs, heads, heads,
        *packed.stride(), *k.stride(), *v.stride(), *table.stride(),
        *partials.stride(), *logs.stride(), scale_log2=softmax_scale * 1.4426950408889634,
        PAGE_BLOCK_SIZE=PAGE_SIZE, **launch_config,
    )
    layout = (len(q), pack, heads, splits)
    return partials.view(*layout, dim), logs.view(*layout)
# @kernel-bridge-end gqa_split::physical_launch_adapter
