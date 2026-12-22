#!/usr/bin/env python3
"""Bounded symbolic causal suffix-independence check for paged attention.

Symbolically evaluate the standalone, sliding-window and split-KV readers.
Check which physical K/V lanes occur in each output vector, including both
split scratch tensors before the merge. The exact window and partition checks
are bounded to the listed shapes and a reduced head width.
The unbounded conditional prefix contracts are checked separately.

Usage:
    uv run python scripts/verify_suffix_independence.py
"""

from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import z3  # noqa: E402

from ir.subst import expand_let_bindings, specialize_kernel_constants  # noqa: E402
from diagnostics.suffix_independence import (  # noqa: E402
    Evaluator,
    TensorVal,
    free_reals,
)
from ir.translate import translate_kernel_source  # noqa: E402

from triton_kernels.constants import PAGE_SIZE  # noqa: E402
from triton_kernels.gqa_split import select_config  # noqa: E402

B, H, HKV = 1, 1, 1

TOY = dict(BLOCK_M=2, BLOCK_N=2, D_HEAD=2, PAGE=2, NUM_PAGES=4)
CONFIGS = [
    dict(Q_LEN=2, K_LEN=4, MAXP=2, BT=[[0, 1]], **TOY),
    dict(Q_LEN=3, K_LEN=5, MAXP=3, BT=[[0, 1, 2]], **TOY),
    dict(Q_LEN=17, K_LEN=65, MAXP=2, BT=[[0, 1]], BLOCK_M=16, BLOCK_N=64,
         D_HEAD=8, PAGE=64, NUM_PAGES=3),
    # The first page is entirely expired, the second is partially visible.
    dict(Q_LEN=17, K_LEN=129, MAXP=3, BT=[[2, 0, 1]], BLOCK_M=16, BLOCK_N=64,
         D_HEAD=2, PAGE=64, NUM_PAGES=4, WINDOW_SIZE=49),
    # All four partitions participate. The fifth page wraps to partition zero.
    dict(Q_LEN=3, K_LEN=9, MAXP=5, BT=[[3, 4, 0, 2, 1]], BLOCK_M=4, BLOCK_N=2,
         D_HEAD=2, PAGE=2, NUM_PAGES=5, PACK=3, SPLITS=4),
]


def deployed_config() -> dict:
    """Use a three-head group crossing a split-kernel query tile."""
    page = PAGE_SIZE
    cfg = select_config(128, 3)
    bm, bn = cfg["BLOCK_M"], cfg["BLOCK_N"]
    # Reduce the dot width to keep bounded symbolic execution tractable.
    d_head = int(os.environ.get("VOSTI_SUFFIX_D_HEAD", "8"))
    q_len = bm // cfg["PACK"] + 1
    k_len = bn + 1
    maxp = -(-k_len // page)
    return dict(Q_LEN=q_len, K_LEN=k_len, MAXP=maxp,
                BT=[list(range(maxp))],
                BLOCK_M=bm, BLOCK_N=bn, D_HEAD=d_head, PAGE=page,
                NUM_PAGES=maxp + 1, PACK=cfg["PACK"], SPLITS=cfg["SPLITS"])


def sym_tensor(name: str, shape) -> TensorVal:
    lanes = []

    def build(prefix, dims):
        if not dims:
            lanes.append(z3.Real(f"{name}_" + "_".join(map(str, prefix))))
            return
        for i in range(dims[0]):
            build(prefix + [i], dims[1:])

    build([], list(shape))
    return TensorVal(tuple(shape), lanes)


def int_tensor(shape, data) -> TensorVal:
    flat = []

    def flatten(x):
        if isinstance(x, list):
            for y in x:
                flatten(y)
        else:
            flat.append(int(x))

    flatten(data)
    return TensorVal(tuple(shape), flat)


def kv_var(bt, page_size: int, name: str, pos: int, h: int, d: int) -> str:
    page, slot = bt[0][pos // page_size], pos % page_size
    return f"{name}_{page}_{slot}_{h}_{d}"


def reader(cfg: dict) -> tuple[str, str]:
    if "PACK" in cfg:
        return "gqa_split", "split_attention"
    if "WINDOW_SIZE" in cfg:
        return "fattn_paged_swa", "fattn_varlen_paged_swa_kernel"
    return "fattn_paged", "fattn_varlen_paged_fwd_block_ptr_kernel"


def check_dependencies(cfg: dict, stores: dict[str, TensorVal]) -> list[str]:
    """Compare symbolic dependencies with the intended logical positions.

    Work in physical page coordinates, including any permutation in BT. A
    missing store fails even on a partition whose correct result is constant.
    """
    q_len, k_len, width = cfg["Q_LEN"], cfg["K_LEN"], cfg["D_HEAD"]
    pack, splits = cfg.get("PACK", 1), cfg.get("SPLITS", 1)
    window = cfg.get("WINDOW_SIZE", k_len)
    failures = []

    def check(label, lanes, expected):
        if any(lane is None for lane in lanes):
            failures.append(f"{label} has unwritten lanes")
            return
        used = {name for lane in lanes for name in free_reals(lane)
                if name.startswith(("k_", "v_"))}
        if extra := used - expected:
            failures.append(f"{label} depends on invisible K/V lanes, e.g. {min(extra)}")
        if missing := expected - used:
            failures.append(f"{label} misses visible K/V lanes, e.g. {min(missing)}")

    for row in range(q_len * pack):
        end = k_len - q_len + row // pack + 1
        for partition in range(splits):
            positions = [p for p in range(max(0, end - window), end)
                         if (p // cfg["BLOCK_N"]) % splits == partition]
            keys = {kv_var(cfg["BT"], cfg["PAGE"], "k", p, 0, d)
                    for p in positions for d in range(width)}
            values = {kv_var(cfg["BT"], cfg["PAGE"], "v", p, 0, d)
                      for p in positions for d in range(width)}
            label = f"row {row} partition {partition}"
            output = [stores["o"].get((row, partition, d)) for d in range(width)]
            check(f"{label} output", output, keys | values)
            if "PACK" in cfg:
                check(f"{label} lse", [stores["lse"].get((row, partition))], keys)
    return failures


def check_config(source: str, cfg: dict) -> list[str]:
    q_len, k_len, maxp, bt = cfg["Q_LEN"], cfg["K_LEN"], cfg["MAXP"], cfg["BT"]
    BLOCK_M, BLOCK_N = cfg["BLOCK_M"], cfg["BLOCK_N"]
    D_HEAD, PAGE, NUM_PAGES = cfg["D_HEAD"], cfg["PAGE"], cfg["NUM_PAGES"]
    needed_pages = -(-k_len // PAGE) if PAGE > 0 else 0
    config_errors = []
    if min(q_len, k_len, maxp, BLOCK_M, BLOCK_N, D_HEAD, PAGE, NUM_PAGES) <= 0:
        config_errors.append("all suffix-checker dimensions must be positive")
    if ("PACK" in cfg) != ("SPLITS" in cfg) or min(cfg.get("PACK", 1), cfg.get("SPLITS", 1)) <= 0:
        config_errors.append("split packing and partition count must be positive and supplied together")
    if q_len > k_len:
        config_errors.append(f"q_len={q_len} exceeds k_len={k_len}")
    if "WINDOW_SIZE" in cfg and ("PACK" in cfg or cfg["WINDOW_SIZE"] <= 0):
        config_errors.append("only the sliding reader accepts a positive window")
    if BLOCK_N > 0 and PAGE % BLOCK_N != 0:
        config_errors.append(
            f"page={PAGE} is not divisible by BLOCK_N={BLOCK_N}")
    if maxp < needed_pages:
        config_errors.append(
            f"block table width {maxp} does not cover {needed_pages} logical pages")
    if len(bt) != B or any(len(row) != maxp for row in bt):
        config_errors.append(f"block table shape does not equal ({B}, {maxp})")
    if any(page_id < 0 or page_id >= NUM_PAGES for row in bt for page_id in row):
        config_errors.append(
            f"block table contains a page outside [0, {NUM_PAGES})")
    if config_errors:
        return [f"invalid suffix-checker config: {error}" for error in config_errors]
    split = "PACK" in cfg
    pack = cfg.get("PACK", 1)
    rows = q_len * pack
    output_heads = H * cfg.get("SPLITS", 1)
    _, name = reader(cfg)
    constants = dict(BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, D_HEAD=D_HEAD, PAGE_BLOCK_SIZE=PAGE)
    if split:
        constants.update(PACK=pack, SPLITS=cfg["SPLITS"])
    kernel = expand_let_bindings(specialize_kernel_constants(
        translate_kernel_source(source, name), constants,
    ))

    scalar_env = {
        "B": B, "H": H, "Hkv": HKV,
        "Tq": rows, "Tk": k_len, "HS": output_heads,
        "NUM_PAGES": NUM_PAGES, "MAX_NUM_PAGES": maxp,
        "max_seqlen_q": rows, "max_seqlen_k": k_len,
        "scale_log2": 1,
    }
    if "WINDOW_SIZE" in cfg:
        scalar_env["window_size"] = cfg["WINDOW_SIZE"]
    tensors = {
        "q": sym_tensor("q", (rows, H, D_HEAD)),
        "k_cache": sym_tensor("k", (NUM_PAGES, PAGE, HKV, D_HEAD)),
        "v_cache": sym_tensor("v", (NUM_PAGES, PAGE, HKV, D_HEAD)),
        "o": TensorVal((rows, output_heads, D_HEAD), [None] * (rows * output_heads * D_HEAD)),
        "lse": TensorVal((rows, output_heads) if split else (H, rows), [None] * (output_heads * rows)),
        "block_table": int_tensor((B, maxp), bt),
        "cu_seqlens_q": int_tensor((B + 1,), [0, rows]),
        "cu_seqlens_k": int_tensor((B + 1,), [0, k_len]),
    }

    ev = Evaluator(kernel, scalar_env, tensors)
    grid_vars = [it.var.name for it in kernel.grid.iters]
    assert len(grid_vars) == 3, grid_vars
    # Include empty partitions and padded rows in the final tile.
    q_blocks = -(-rows // BLOCK_M)
    for bi in range(B):
        for hi in range(output_heads):
            for mb in range(q_blocks):
                ev.run_grid_instance(
                    {grid_vars[0]: bi, grid_vars[1]: hi, grid_vars[2]: mb},
                    tracked_outputs={"o", "lse"} if split else {"o"},
                )
    return check_dependencies(cfg, ev.stores)


def main() -> None:
    import time
    failures = []
    for cfg in CONFIGS + [deployed_config()]:
        name, _ = reader(cfg)
        with open(os.path.join(REPO_ROOT, "triton_kernels", f"{name}.py")) as f:
            source = f.read()
        t0 = time.monotonic()
        failures.extend(f"{name}: {failure}" for failure in check_config(source, cfg))
        print(f"  [{name}] q={cfg['Q_LEN']} k={cfg['K_LEN']} "
              f"BLOCK_M={cfg['BLOCK_M']} BLOCK_N={cfg['BLOCK_N']} "
              f"page={cfg['PAGE']} d_head={cfg['D_HEAD']} "
              f"elapsed={time.monotonic() - t0:.1f}s")
    if failures:
        for failure in failures:
            print(f"FAILED {failure}")
        sys.exit(1)
    print("Bounded suffix independence checked for the listed reader shapes.")


if __name__ == "__main__":
    main()
