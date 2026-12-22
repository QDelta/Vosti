#!/usr/bin/env python3
"""Test causal confinement for split-KV and sliding-window attention on CUDA.

Query row j can read KV positions in [0, k_len - q_len + j + 1).
Perturbing an unmapped page or slots beyond k_len must preserve every
output bit. A change visible only to the later rows of request A must
preserve its early rows and every row of request B. At least one later
row must change to show that the perturbation reached the computation.

Run from the repository root with an idle GPU selected.

    uv run --locked python scripts/checks/causal_confinement.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[2]
kernel_root = os.path.abspath(
    os.environ.get(
        "VOSTI_KERNEL_ROOT",
        os.path.join(repo_root, "kernels"),
    )
)
sys.path.insert(0, kernel_root)
sys.path.insert(0, str(repo_root / "python"))

import torch  # noqa: E402
from triton_kernels import fattn_paged_swa, gqa_merge, gqa_split  # noqa: E402
from triton_kernels.constants import PAGE_SIZE as PAGE  # noqa: E402
from vosti_kernels.kernel_interfaces import load_attention_interfaces  # noqa: E402

DEV, DT = "cuda", torch.bfloat16
# Use two KV heads to distinguish group and row addressing at every width.
HKV = 2
NUM_PAGES = 8
MAXP = 3

# Request A has five queries and uses two full pages plus two KV slots.
# Request B has three queries and uses three slots on page 3.
Q_LENS = [5, 3]
K_LENS = [2 * PAGE + 2, 3]
CU_Q = [0, 5, 8]
CU_K = [0, K_LENS[0], K_LENS[0] + K_LENS[1]]
BT = [[0, 1, 2], [3, 0, 0]]  # B reads only its first page.


def check_layout(dim: int, pack: int | None) -> None:
    heads = HKV * (pack or 2)
    tq = CU_Q[-1]
    q = torch.randn(tq, heads, dim, device=DEV, dtype=DT)
    k_cache = torch.randn(NUM_PAGES, PAGE, HKV, dim, device=DEV, dtype=DT)
    v_cache = torch.randn_like(k_cache)
    cu_q = torch.tensor(CU_Q, device=DEV, dtype=torch.int32)
    cu_k = torch.tensor(CU_K, device=DEV, dtype=torch.int32)
    bt = torch.tensor(BT, device=DEV, dtype=torch.int32)

    def run(k, v):
        if pack is None:
            out = fattn_paged_swa.fattn_varlen_paged_swa(
                q, k, v, cu_q, cu_k, max(Q_LENS), max(K_LENS),
                window_size=1024, softmax_scale=dim**-0.5, block_table=bt,
                launch_config=fattn_paged_swa.select_config(dim, 1024),
            )
        else:
            partials, logs = gqa_split.launch(
                q, k, v, cu_q, cu_k, max(Q_LENS), max(K_LENS), bt,
                softmax_scale=dim**-0.5,
                launch_config=gqa_split.select_config(dim, pack),
            )
            out = gqa_merge.launch(partials, logs, launch_config=gqa_merge.select_config(dim))
        # Byte equality also distinguishes the signs of zero.
        return out.contiguous().view(torch.uint8).clone()

    base = run(k_cache, v_cache)
    failures = []

    # Change pages 4 through 7, which neither request reads.
    kc, vc = k_cache.clone(), v_cache.clone()
    kc[4:] = torch.randn_like(kc[4:])
    vc[4:] = torch.randn_like(vc[4:])
    out = run(kc, vc)
    if not torch.equal(out, base):
        failures.append("Changing an unmapped page affected the output.")

    # Change unused slots on the last page of each request.
    kc, vc = k_cache.clone(), v_cache.clone()
    kc[2, 2:] = torch.randn_like(kc[2, 2:])
    vc[2, 2:] = torch.randn_like(vc[2, 2:])
    kc[3, 3:] = torch.randn_like(kc[3, 3:])
    vc[3, 3:] = torch.randn_like(vc[3, 3:])
    out = run(kc, vc)
    if not torch.equal(out, base):
        failures.append("Changing slots beyond the key length affected the output.")

    # Only rows 2 through 4 of A can read the last slot on page 1.
    kc, vc = k_cache.clone(), v_cache.clone()
    kc[1, PAGE - 1] = torch.randn_like(kc[1, PAGE - 1])
    vc[1, PAGE - 1] = torch.randn_like(vc[1, PAGE - 1])
    out = run(kc, vc)
    eq = [torch.equal(out[r], base[r]) for r in range(tq)]
    # The first two rows of A and every row of B must stay unchanged.
    for r in [0, 1, 5, 6, 7]:
        if not eq[r]:
            failures.append(f"Row {r} changed even though it cannot read the modified slot.")
    # Check that the perturbation actually affected a visible row.
    if all(eq[r] for r in [2, 3, 4]):
        failures.append("The modified slot had no effect on any row that can read it.")

    label = f"split group={pack}" if pack is not None else "sliding"
    if failures:
        raise RuntimeError(f"{label} d={dim} " + ", ".join(failures))
    changed = [r for r in [2, 3, 4] if not eq[r]]
    print(f"PASS {label} d={dim}, visible perturbation changed rows {changed}")


def main() -> None:
    torch.manual_seed(0)
    manifest = load_attention_interfaces()
    for stage in manifest["split_gqa"]:
        if stage["stage"] == "split":
            check_layout(stage["head_dim"], stage["pack"])
    for interface in manifest["interfaces"]:
        if not interface["sliding_window"]:
            raise RuntimeError("unhandled single-stage attention implementation")
        check_layout(interface["head_dim"], None)


if __name__ == "__main__":
    main()
