# Kernel contracts

The kernel verifier establishes properties of individual Triton launches.
The engine proof needs properties of model operations, which can involve
several launches and a change of layout. This guide explains how the
generated Verus interfaces connect the two.

```text
annotated Triton + fixed specialization
    -> typed kernel IR and typed propositions
    -> qualified relational or exact-effect analysis
    -> source-bound ContractIR
    -> generated raw Verus assumptions
    -> checked representation adapters
    -> engine composition and determinism theorems
```

## From annotations to contracts

[`verify_kernel_goal`](../kernels/ir/kernel_verifier.py) chooses an analysis
from the typed propositions in the [annotations](../kernels/README.md#annotation-propositions-and-the-supported-proof-fragment).
Goals for the same source and specialization share preparation. The names
of goals, kernels, parameters and architectures have no proof significance.

| Analysis | What it checks | Result |
| --- | --- | --- |
| [Relational dataflow](../kernels/ir/relational_dataflow.py) | Positions, guarded dependencies, equality of regions and scalars, and operation order across executions | `VerifiedDataflowContract` |
| [Exact effects](../kernels/ir/exact_effects.py) | Which values reach a copy, whether writers cover the destination without overlap, whether dtypes agree and whether framed regions stay untouched | `VerifiedExactEffectContract` |

Each result records its source, specialization, goal, outputs and evidence.
Relational proofs also require satisfiable annotation premises, including
quantified premises. Satisfiability alone says little about whether a real
GPU can realize the premises. Numerical assumptions from the analysis remain
separate obligations.

[`verify_kernel_contracts.py`](../scripts/verification/verify_kernel_contracts.py)
qualifies the distinct cases across all model families once. Those cases
supply both the deployment receipts and the engine interfaces.

## Raw Verus assumptions

The [relational](../kernels/ir/verus_contract.py) and
[exact-effect](../kernels/ir/verus_exact_effect.py) exporters describe
launches as opaque Verus functions. Goals about one execution share its
function and launch state. Each goal keeps its own premises. The kernel IR
lists every output written, even when a goal relates only some of them.
For example, an attention kernel can write both `o` and `lse` while the
goal establishes equality only for `o`. A mutation contract also records
before and after states and physical dtypes.

Each analyzer assumption or external obligation becomes a separate
uninterpreted predicate. The manifest retains its label and kind.
A consumer must represent the condition or reject the contract. For
example, finiteness at runtime can remain a premise of the theorem.
Transparent helpers preserve quantified premises and provide Verus triggers.

The exporters reject unknown fields, mixed executions, duplicate goals,
symbol collisions and unbound execution iterators.

## Checked engine adapters

[Engine bindings](../scripts/verification/engine_kernel_bindings.py) assign
roles to attention tensors and coordinates and give each required property
a default goal name. A scope can substitute distinct names for those roles
via `proof_goals`. The binding identifies a contract. Verus checks the
adapter that uses it.

- **Rectangular kernels.** The adapter infers row and shared axes and
  semantic dimensions from tensor types. Axis normalization requires a
  complete supported projection and preserves the raw domain.
- **Paged attention.** The adapter derives geometry from the bound tensors.
  Layout lemmas justify reshapes, page-table validity and the correspondence
  between logical and physical regions. The engine page size is fixed at
  compile time, independently of kernel tile choices.
- **Scatter.** The adapter infers the source, destination, indices and row
  width from the typed effect. Copy and frame lemmas tell the cache proof
  which values changed and which survived. Batch invariance alone cannot
  establish either fact.

A model that uses an existing layout can reuse its adapter. A new layout
may require a new adapter even if the annotation language can express its
contract. The generator rejects unknown layouts.

### Attention

Two properties describe the same launch. **Batch projection** compares
a request across batches given equal contents of all referenced pages.
**Selected-row projection** compares a query row given equality through
its causal endpoint, including just the visible part of the final page.
Sliding-window attention also uses the full causal prefix as a conservative
bound. The proof gives no basis for evicting KV pages outside the window.

Full attention uses two launches. The model fixes the head dimension and
group size `G = query_heads / kv_heads`. The split specialization depends
on both. The merge specialization depends only on head dimension.
Gemma's sliding-window layers use one separate launch.

| Model | Query heads | KV heads | Head dimension | G |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 16 | 8 | 128 | 2 |
| Llama 3.2 3B | 24 | 8 | 128 | 3 |
| Llama 3.1 8B and Qwen3 8B | 32 | 8 | 128 | 4 |
| Llama 3.3 70B | 64 | 8 | 128 | 8 |
| Gemma 3 4B | 8 | 4 | 256 | 2 |
| Gemma 3 12B | 16 | 8 | 256 | 2 |
| Gemma 3 27B | 32 | 16 | 128 | 2 |
| Gemma 4 12B | 16 | 1 | 512 | 16 |
| Gemma 4 31B | 32 | 4 | 512 | 8 |

For token `t` and query head `h`, the packed row is `G * t + h % G` and the
KV head is `h // G`. Dividing the packed row index by `G` recovers the token
index even when a group crosses a query tile boundary. The split kernel
assigns logical page `p` to partition `p % 4`. It writes FP32 partial outputs
and log-normalizers. The merge kernel combines the four partitions in a
fixed order and restores BF16 outputs in query-head order. Batch size,
request lengths and scheduling cannot select another reduction order.

Both split projections cover **both scratch tensors**. The composition proof
applies the merge batch contract twice, comparing each launch to a common
one-row invocation. It checks the head mapping separately because a consistent
permutation could preserve equality while returning the wrong heads.
The numerical premise on masked values applies to every packed row.

| Implementation | Responsibility |
| --- | --- |
| [Launch plan](../python/vosti_kernels/dense_launch_plan.py) and [dispatch](../python/vosti_kernels/kernels.py) | Derive the stage keys and resolve each stage of the sealed plan |
| [Input checks](../kernels/triton_kernels/attention_inputs.py) | Validate queries, cache, cumulative lengths and page tables |
| [Split](../kernels/triton_kernels/gqa_split.py) and [merge](../kernels/triton_kernels/gqa_merge.py) | Pack queries, compute partials and combine them |
| [Split adapter](../scripts/verification/split_gqa_adapter.py) | Bind both contracts to the checked layout |
| [Templates](../scripts/verification/templates/attention/) | Share batch, prefix, canonical-row and model proofs across layouts. Keep layout proofs in `single/` and `split_gqa/` |
| [Interface catalog](../scripts/verification/attention_interface_catalog.py) | Generate dispatch for the model operation, raw outputs, premises and launch proof |

**Metadata checks.** Direct callers supply integer offsets and page indices.
The adapter checks their values before converting to int32. Each sequence
must fit the declared maxima, which may include padding. Its KV length must
fit its page-table row. Even padding slots must contain valid page indices.

The engine establishes these constraints through `paged_attention_launch_ready`
and the int32 materializers. It supplies contiguous int32 metadata on the
query device and sets `value_checks=False` to avoid copying GPU values to
the host during CUDA graph capture. Shape and representation checks still run.

### Static alternatives

Each alternative has a separate qualification, execution identity and proof
identity. The interface generator checks that their logical theories and
adapters agree. The engine theorem fixes one implementation. It makes no
claim that different tile choices produce equal numerical results.

## What remains trusted

The Python analyzer, translation and raw exporter remain trusted. The
argument for equal floating-point results relies on equal dependencies
and the same ordered operations. Z3 does not simulate floating-point tensor
execution bit by bit. The connection to physical tensors, non-aliasing,
allocation, source and launch correspondence, numerical premises and
compiler and GPU behavior remain external obligations.

[Backend probes](deployment.md#what-backend-probes-establish) test some
of these assumptions on a device. They cannot prove them. Neither the
adapter nor the engine theorem establishes numerical correctness, agreement
with a reference or equivalence between fused and unfused models.

## Reviewing a change

Start with the [analysis invariants](../kernels/README.md#analysis-review-invariants)
and focused tests for the producer, exporter and adapter. Check that
consistent renaming preserves acceptance and that incorrect geometry,
shortened regions and missing numerical premises fail at the intended
obligation. A solver timeout leaves a negative test inconclusive.

| Attention test | Coverage |
| --- | --- |
| [Composition](../python/tests/test_split_gqa_adapter.py) | Verus proof, invalid variants and CPU layout |
| [Admission](../python/tests/test_kernel_interface_admission.py) | Missing stages, swapped roles and mismatched receipts |
| [Metadata](../kernels/tests/runtime/test_fattn_paged_adapter.py) | Invalid offsets, page indices, narrowing and materialized representations |
| [Split and merge](../kernels/tests/runtime/test_split_gqa.py) | All nine head layouts on CUDA, tolerance against PyTorch math SDPA and bitwise equality across batch and prefix replays |
| [Graph replay](../kernels/tests/runtime/test_attention_graph.py) | Independent changes to query lengths, KV lengths, page indices and queries for both attention paths |

Each stage has its own source digest, proof case and backend probe context.
When these inputs change, run [`make generate`](setup.md#focused-checks-and-regeneration),
review the diff and prepare a new deployment bundle. [`make check`](setup.md#cpu-side-checks)
runs the CPU checks. CUDA tests, the [trusted code inventory](../audit/README.md)
and [source accounting](../scripts/effort/README.md) run separately.
