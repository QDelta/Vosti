"""Host-side representation checks shared by the paged attention kernels."""

import torch

from triton_kernels.constants import PAGE_SIZE


def _check_values(
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    table: torch.Tensor,
    *,
    total_q: int,
    num_pages: int,
    max_q: int,
    max_k: int,
    allow_empty_rows: bool,
) -> None:
    """Check the original integer values before narrowing any of them to int32."""
    # Subtract as Python integers. Malformed offsets can overflow even a
    # signed int64 tensor subtraction before their monotonicity is known.
    queries, keys = cu_q.tolist(), cu_k.tolist()
    if queries[0] != 0 or keys[0] != 0 or queries[-1] != total_q:
        raise ValueError("cumulative lengths must start at zero and close q")
    if keys[-1] >= 2**31:
        raise ValueError("cumulative KV length exceeds int32 indexing")
    capacity = table.shape[1] * PAGE_SIZE
    for i in range(len(queries) - 1):
        q_len = queries[i + 1] - queries[i]
        k_len = keys[i + 1] - keys[i]
        if q_len < 0 or k_len < 0:
            raise ValueError("cumulative lengths must be nondecreasing")
        if not allow_empty_rows and not 0 < q_len <= k_len:
            raise ValueError("causal attention requires 0 < q_len <= k_len")
        if q_len > max_q or k_len > max_k:
            raise ValueError("sequence maxima do not cover cumulative lengths")
        if k_len > capacity:
            raise ValueError("block_table does not cover every KV row")

    # The imported batch contract covers padding as well as used slots.
    if table.numel():
        smallest, largest = torch.aminmax(table)
        if int(smallest) < 0 or int(largest) >= num_pages:
            raise ValueError("every block_table entry must name an in-bounds cache page")


def prepare_inputs(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    block_table: torch.Tensor,
    *,
    value_checks: bool = True,
    allow_empty_rows: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the six launch tensors in logical (unpacked) query order.

    The verified caller establishes the values via paged_attention_launch_ready
    and the int32 materializers. Its path must not read device values or cast
    metadata. Only the standalone comparison kernel permits all-masked rows.
    """
    if type(value_checks) is not bool:
        raise ValueError("value_checks must be a boolean")
    if q.ndim != 3:
        raise ValueError("q must have shape [total_q, nheads, headdim]")
    if k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("k_cache and v_cache must have identical rank-4 shapes")
    total_q, heads, dim = q.shape
    pages, page_size, kv_heads, cache_dim = k_cache.shape
    if pages <= 0 or page_size != PAGE_SIZE:
        raise ValueError("attention requires a nonempty cache with the fixed page size")
    if kv_heads <= 0 or heads <= 0 or heads % kv_heads or dim <= 0 or dim != cache_dim:
        raise ValueError("incompatible query and KV head geometry")
    if not (q.is_cuda and q.device == k_cache.device == v_cache.device):
        raise ValueError("q, k_cache, and v_cache must be on one CUDA device")
    if not q.dtype == k_cache.dtype == v_cache.dtype:
        raise ValueError("q, k_cache, and v_cache must have the same dtype")
    if cu_seqlens_q.ndim != 1 or cu_seqlens_k.shape != cu_seqlens_q.shape:
        raise ValueError("cumulative lengths must be equally sized vectors")
    batch = cu_seqlens_q.numel() - 1
    if (batch <= 0 or block_table is None or block_table.ndim != 2
            or block_table.shape[0] != batch):
        raise ValueError("block_table must have one row per sequence in a nonempty batch")
    if not allow_empty_rows and (total_q == 0 or block_table.shape[1] == 0):
        raise ValueError("attention requires nonempty queries and block_table rows")
    if max(q.numel(), k_cache.numel(), block_table.numel()) > 2**31 or batch >= 2**31:
        raise ValueError("query, cache or page table exceeds int32 indexing")
    minimum = 0 if allow_empty_rows else 1
    if (type(max_seqlen_q) is not int or not minimum <= max_seqlen_q < 2**31
            or type(max_seqlen_k) is not int or not minimum <= max_seqlen_k <= 2**31 - PAGE_SIZE):
        # The kernel rounds the causal endpoint up to the next page.
        raise ValueError("invalid attention sequence maxima for int32 indexing")

    metadata = cu_seqlens_q, cu_seqlens_k, block_table
    if value_checks:
        if any(t.dtype not in (torch.int32, torch.int64) for t in metadata):
            raise ValueError("attention metadata must contain int32 or int64 integers")
        _check_values(
            *metadata, total_q=total_q, num_pages=pages, max_q=max_seqlen_q,
            max_k=max_seqlen_k, allow_empty_rows=allow_empty_rows,
        )
        metadata = tuple(t.to(device=q.device, dtype=torch.int32).contiguous() for t in metadata)
        data = tuple(t.contiguous() if t.stride(-1) != 1 else t for t in (q, k_cache, v_cache))
        return (*data, *metadata)

    if any(t.dtype != torch.int32 or t.device != q.device or not t.is_contiguous() for t in metadata):
        raise ValueError("verified attention metadata must already be contiguous int32 on the query device")
    return q, k_cache, v_cache, cu_seqlens_q, cu_seqlens_k, block_table
