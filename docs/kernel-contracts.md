# Kernel contracts

The generator turns verified kernel annotations into Verus assumptions and
checked adapters for the engine. For annotation syntax, see
[`kernels/README.md`](../kernels/README.md); for the surrounding proof, see
[verification](verification.md).

## Pipeline and ownership

```text
annotated Triton + fixed specialization
    -> typed kernel IR and typed propositions
    -> qualified relational or exact-effect analysis
    -> source-bound ContractIR
    -> generated raw Verus assumptions
    -> checked representation adapters
    -> engine composition and determinism theorems
```

`ir.kernel_verifier.verify_kernel_goal` selects the analysis from typed
propositions, not kernel, architecture, parameter, or goal names. Preparation
is shared across goals for one source and specialization.

- `ir.relational_dataflow` combines forward positional facts, guarded backward
  dependencies, regional/scalar equality, and ordered operation alignment.
  Successful qualified proofs produce `VerifiedDataflowContract`.
- `ir.exact_effects` checks the supported temporal copy/frame fragment:
  reaching copied values, writer coverage/disjointness, dtype identity, and
  absence of writes in framed regions. It produces `VerifiedExactEffectContract`.
- `ir.verus_contract` and `ir.verus_exact_effect` lower these artifacts to raw
  Verus execution models, premises, conclusions, and imported certificates.
- `scripts/verification/verify_kernel_contracts.py` qualifies the union of model-family
  inventories once. The same qualified cases feed deployment receipts and
  shared attention, rectangular, and mutation interface generation.

Each artifact records its source, specialization, goal, outputs, and analysis
evidence. A relational proof is accepted only if it succeeds and its annotation
premises are satisfiable, including quantified premises. This check does not
establish that the premises describe a physically realizable GPU execution or
discharge numerical assumptions added by the analysis. The analyzer remains trusted.

The [annotation language and supported proof fragment](../kernels/README.md#annotation-propositions-and-the-supported-proof-fragment)
and [analysis review invariants](../kernels/README.md#analysis-review-invariants)
are documented with the verifier.

## Raw Verus assumptions

Goals for the same typed source execution share one opaque execution function
and launch-state representation. Each goal retains its own complete premises.
The written-output inventory comes from IR, not only from the selected goal:
an attention goal may relate `o` without relating the also-written `lse`.
Temporal exports retain before/after states and physical dtype premises.

Analyzer assumptions and external obligations become separate uninterpreted
precondition predicates. Their exact labels and kinds remain in the manifest;
diagnostic text is neither parsed as a theorem nor silently discharged.
Consumers without a representation for a condition must reject it. In
particular, runtime finiteness may remain an explicit assumption.

Unknown schema fields, mixed source executions, duplicate goals, colliding
symbols, and unbound execution iterators are rejected. Transparent helpers
preserve quantified premises and expose usable Verus triggers.

## Checked engine adapters

Identifier bindings are integration declarations, not semantic evidence.
`scripts/verification/engine_kernel_bindings.py` declares attention port/coordinate roles
and the default labels for engine-required properties. A scope can override
`proof_goals` with distinct goal names for exactly those roles. Adding a model
using existing interfaces changes its inventory, not the verifier rules.

- Rectangular adapters infer row/shared roles and semantic dimensions from
  qualified tensor types. The axis normalizer accepts only complete supported
  projections and preserves the exact raw domain.
- Paged-attention adapters infer geometry from explicitly bound tensors. Shared
  layout lemmas establish reshapes, page-table validity, and logical-to-physical
  region correspondence. The compiled engine page size is fixed, not a new
  deployment option or a proof-visible kernel tile.
- Scatter adapters infer source, destination, indices, and row width from the
  qualified typed effect. Checked copy/frame lemmas feed the paged-cache update
  proof; batch invariance alone cannot justify mutation semantics.

Verus checks the adapters' bodies. Generating a file does not verify it.
A new representation may need a new adapter even if the annotation language
already expresses its contract. Unknown layouts are rejected.

### Attention

Batch projection requires equality of complete referenced pages. Selected-row
projection requires equality through the causal endpoint, including a clipped
final page. Both projections refer to the same execution of the attention
kernel. Sliding-window attention conservatively depends on the whole causal
prefix, so these proofs do not justify window-only KV eviction.

Every supported model uses two launches for full attention. The model profile
fixes the head dimension and the group size `G = query_heads / kv_heads`.
The split kernel is specialized by both values. All groups of the same head
dimension share one merge kernel. Gemma's sliding-window layers use a separate
single launch. Request lengths, batch size and scheduling decisions cannot
change the reduction order.

| Head dimension | G | Full-attention profiles |
| --- | --- | --- |
| 128 | 2 | Qwen 3 0.6B, Gemma 3 27B |
| 128 | 3 | Llama 3.2 3B |
| 128 | 4 | Llama 3.1 8B, Qwen 3 8B |
| 128 | 8 | Llama 3.3 70B |
| 256 | 2 | Gemma 3 4B and 12B |
| 512 | 8 | Gemma 4 31B |
| 512 | 16 | Gemma 4 12B |

| Where to look | Responsibility |
| --- | --- |
| `python/vosti_kernels/dense_launch_plan.py` | Derive the two full-attention stage keys from the head geometry |
| `python/vosti_kernels/kernels.py` | Resolve every stage of the sealed plan, then call the physical adapters |
| `kernels/triton_kernels/attention_inputs.py` | Check shared query, cache, cumulative length and page-table representations before packing |
| `kernels/triton_kernels/gqa_split.py` | Pack the queries, assign logical pages to four partitions and produce FP32 partial outputs and log-normalizers |
| `kernels/triton_kernels/gqa_merge.py` | Merge the four partitions in a fixed order and restore BF16 query-head order |
| `scripts/verification/split_gqa_adapter.py` | Bind the split and merge contracts to the checked layout |
| `scripts/verification/templates/attention/` | Share the batch, prefix, canonical-row and model proofs in `shared/`. Keep layout-specific proofs in `single/` and `split_gqa/` |
| `scripts/verification/attention_interface_catalog.py` | Generate a common dispatch for the model operation, raw output, premises and launch proof |

For token `t` and query head `h`, the packed row is `G*t + h%G` and the KV
head is `h//G`. A row's causal position follows from its index divided by
`G`, including when a group spans two query tiles. Independently of `G`,
the split kernel assigns logical page `p` to partition `p%4`.
Both its batch and prefix contracts cover **both** scratch tensors. The
composition proof uses the merge kernel's batch contract twice, comparing
each launch to the same one-row invocation. It also checks the head mapping
independently, since a consistent permutation could preserve row equality.
The numeric premise on masked values still applies to every packed row.

Direct calls validate the original integer offsets and page indices before
converting them to int32. Each actual sequence must fit the declared maxima
and its KV length must fit its page-table row. The maxima can include padding.
Every physical page index must be valid, including padding slots.

The Engine establishes those value constraints through
`paged_attention_launch_ready` and the int32 materializers. It supplies
contiguous int32 metadata on the query device and sets `value_checks=False`
so the adapter can run during CUDA graph capture without reading GPU values
back to the host. The shape and representation checks still run.

Each stage has a separate source digest, proof case and backend probe context.
Regenerate the catalog through the [project gates](setup.md) and prepare a new
deployment bundle after a change.

Focused tests cover different parts of the integration.

* `python/tests/test_split_gqa_adapter.py` checks the composition in Verus,
  tests invalid proof variants and exercises the physical layout on CPU.
* `python/tests/test_kernel_interface_admission.py` rejects mismatched proof
  receipts, including missing stages and swapped roles.
* `kernels/tests/runtime/test_fattn_paged_adapter.py` checks invalid offsets,
  page indices, narrowing and the materialized metadata requirements.
* `kernels/tests/runtime/test_split_gqa.py` runs all nine distinct full-attention
  head layouts on CUDA.
  It compares against PyTorch math SDPA with a numerical tolerance and requires
  bitwise equality across batch and prefix replays of the same implementation.
* `kernels/tests/runtime/test_attention_graph.py` changes query lengths,
  KV lengths, page indices and queries separately between graph replays
  for both split and sliding-window attention.

### Static alternatives

Static alternatives are separately qualified. The interface assembler checks
that their complete logical theories and adapters agree, while retaining
distinct execution/proof identities. The engine interface denotes one fixed
deployed implementation; this comparison does not prove numerical equality
between configurations. Tile selection remains outside the engine theorem.

## Residual trust

The Python analyzer, translation, and raw exporter remain trusted. Tensor
floating-point execution is not modeled bit-for-bit in Z3: congruent ordered
operations plus equal dependencies support a trusted semantic argument.
Physical tensor/object correspondence, non-aliasing, allocation, source-to-launch
correspondence, numeric premises, and compiler/GPU behavior remain external
obligations.

Deployment probes provide bounded empirical evidence, not proofs of these
obligations. Neither the engine theorem nor this bridge proves model numerical
correctness, equivalence to a reference implementation, or equivalence between
fused and unfused model formulations.

## Adapter review

Engine-side tests additionally cover checked adapters, consistently renamed
bindings, altered geometry, shortened regions, and omitted numeric premises.
Negative Verus callers must fail for the intended proof obligation; a timeout
does not establish rejection. Tests and engineering review are not a
machine-checked soundness proof of the analyzer.

## Validation

For a bridge change, first run focused producer, exporter and adapter
regressions. If generated artifacts change, run `make generate`, regenerate
the TCB inventory with `python3 scripts/audit/tcb.py` and review the diff.
Run [`make check`](setup.md#cpu-side-checks) for the full CPU gate. It includes
whole-crate Verus, compiler/source trust agreement, deployed kernel cases,
generated freshness, architecture and claim checks, diagnostics and tests.
The HTTP fixture needs loopback socket access. CUDA tests and optional
[source-effort accounting](../scripts/effort/README.md) run separately.
