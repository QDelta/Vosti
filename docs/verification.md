# Verification

## The claim

For a fixed model and qualified kernel plan, take any two legal finite
executions from initialization. Pick a request in each with the same prompt
tokens and initial sampler state. **The shorter output sequence is a prefix
of the longer one.** Each output includes both the logits used for sampling
and the emitted token.

For example, if one request emits four tokens and the other emits six, the
first four logit vectors and tokens must agree. Request IDs, admission times,
batching, chunking, cache state and stopping rules may differ. End-of-sequence
(EOS) settings, `ignore_eos` and `max_tokens` can change the output length.
The theorem imposes no requirement that either request make progress.

[`lemma_serving_deterministic`](../src/proof.rs) proves
`deterministic(system(model, plan))` under `paged_attention_numeric_domain()`
and the [trust assumptions](#what-remains-trusted). Logits are sequences
of opaque `Scalar` values. The specification gives them no numerical
interpretation or byte encoding. [Device experiments](../scripts/determinism_tests/README.md)
compare actual logit bits separately.

## From engine calls to observable outputs

[`spec.rs`](../src/spec.rs) fixes the observable data. Only the state type
is abstract. An execution contains initial requests, a sequence of states
and steps that record admissions and outputs. A request ID can enter once.
Outputs must belong to admitted requests. The function `view` keeps all
outputs for one ID in step order.

[`interpretation.rs`](../src/proof/serving/interpretation.rs) defines
`system(model, plan)` for the engine. Initialization fixes the semantic
model and 256-bit plan identity. The postconditions of `Engine::add_request`
and `Engine::step` preserve the runtime. The interpretation takes tokens
from the engine's emitted map and logits from the batched rows used for
sampling. Agreement with a reference run is a conclusion of the proof.

| Source | Role in the argument |
| --- | --- |
| [`transitions.rs`](../src/proof/serving/transitions.rs) | Describes initialization, admission and computation using the engine's API contracts. |
| [`records.rs`](../src/proof/serving/records.rs) | Shows that the output map contains exactly the emitting requests, their tokens and their sampling rows. |
| [`trace.rs`](../src/proof/serving/trace.rs) | Converts a chain of API calls into a legal execution. In the other direction it reconstructs API events with the same records and endpoints. The accepted-ID ledger establishes freshness. |
| [`refinement.rs`](../src/proof/serving/refinement.rs) | Establishes and preserves the serving invariant and proves that selected logits match the reference. |
| [`consistency.rs`](../src/proof/serving/consistency.rs) | Shows that each request's view is a prefix of a reference run determined by its input and model. Two prefixes of that run agree wherever both have an output. |

The specification and structural transitions do not require witnesses of
reference agreement. Tests inspect the compiler's dependency graph to check
this separation. The supplementary [continuation theorem](../src/proof/serving/continuation_agreement/mod.rs)
`lemma_request_prefix_agreement` also handles partially generated histories.
The main theorem is independent of it.

## One engine step

[`architecture_persistent_semantic_runtime_inv`](../src/proof/engine/refinement.rs)
relates the paged engine to an independent batch model (IBM). The IBM has one
private request machine per live request. Initialization establishes the
invariant. Admission adds a machine while preserving existing cache values.
A step advances the scheduled requests as appropriate and leaves the others
unchanged.

The following call sequence traces an executable step and its proof.

```text
architecture_persistent_semantic_refinement_observable_step_exec
  Engine::step
    CacheScheduler::plan
    step_core
      exec::model::model_forward
        exec::model_families::<selected family>::model_forward
      select last query rows
      deterministic sample
    CacheScheduler::commit
  architecture_persistent_semantic_refinement_observable_step
    lemma_architecture_step_samples_match_reference
      lemma_architecture_step_logits_match_reference_with_ibm
    architecture_persistent_semantic_refinement_step
      abstract_step::architecture_stepped_ibm
      proof::cache::semantics
      proof::cache::coherence
```

`independent_batch_model::ibm_step` takes a sample map as input.
`architecture_engine_step_relation` ties those samples to rows of the actual
batched forward pass. The proof first establishes equality of the logits
without relying on the sampled token. Equal logits and sampler states then
give equal tokens. Induction extends this argument to finite executions.

Verus checks the bodies of initialization, planning, model orchestration,
row selection and commit. When a CUDA graph is enabled, the executable step
also requires a supported graph and faithful replay. A shared proof projects
padded decode batches onto the real requests. It covers both full and
sliding-window layers in Gemma.

## Model coverage

Qwen3 and Llama 3 use the `dense_swiglu` decoder proofs. Gemma 3 and
Gemma 4 use `four_norm_gated`. All four text families reach the same theorem
through the following interfaces.

| Interface | What it checks or supplies |
| --- | --- |
| `tensor_runtime::model_execution_valid` | The physical weights, permissions and architecture agree with a backend-qualified plan. |
| `exec::model::model_forward` | The matching family adapter runs the checked forward pass. |
| `proof::model::architecture` | The corresponding semantics supply logits, KV updates, shapes and request isolation. |
| `cache_refinement_supported` | The family satisfies the cache laws used in the step proof. |

The [family proof contract](models.md#common-proof-contract) also covers
empty batches, cold reference logits, per-layer KV writes and relocation.
The [architecture guide](architecture.md) explains how the executable and
proof dispatchers select the same composition.

## Cache coherence and fidelity

**Coherence** means that the paged engine and the private machine agree
on the cache entries a request can read. **Fidelity** means those entries
equal the KV values computed from the same token history starting with an
empty cache. A reused page must satisfy both properties even if its original
request has finished.

| Source under `src/proof/` | Role |
| --- | --- |
| `model/architecture.rs` and `model/family_layout.rs` | Relate per-layer KV rows to logical and physical positions. |
| `cache/plan_witnesses.rs` | Identify the rows and requests the step leaves untouched. |
| `engine/abstract_step.rs` | Construct the successor IBM with `architecture_stepped_ibm`. |
| `cache/coherence.rs` | Relate the engine's cache reads to the IBM's. |
| `cache/semantics.rs` and `cache/provenance.rs` | Preserve canonical KV values through admission, writes, reuse, release and eviction. |

The [prefix cache](prefix-cache.md) records each page's physical parent.
If two requests create separate copies of the same prefix, both need valid
contents. Only the copy reachable through the lookup index can supply
further hits. `provenance_cache_fidelity` covers both chains.

## What remains trusted

A reader must judge whether the public definition and engine interpretation
express the intended property. The [claim ledger](../audit/claims.md) lists
the statements, their premises and the kernel certificates they use. The
[trusted computing base](../audit/tcb.md) lists the declarations and tools
outside the checked proofs.

| Evidence | Scope |
| --- | --- |
| Verus | Checks the theorem, invariants and refinement using the declared contracts. External bodies and uninterpreted numerical operations remain trusted. |
| [Kernel contracts](kernel-contracts.md) | Import relational properties or exact copy and frame effects for specific launches. The analyzer, translation and solver encoding remain trusted. |
| Source and import audits | Match reviewed source spans, declarations, kernel specializations and direct callers. Matching digests cannot establish behavior. |
| [Backend probes](deployment.md#what-backend-probes-establish) | Exercise assumptions on a particular device and software stack. They cannot establish compiler or GPU correctness for all inputs. |
| Device comparisons | Can expose a discrepancy for the tested inputs. Agreement alone gives no universal result. |

### Open gaps

- **Attention values.** Every value lane consumed by a deployed attention
  dot product must be finite, including masked lanes used in arithmetic.
  This premise excludes unused cache storage. The opaque scalar model
  cannot derive it from the tensors.
- **Runtime correspondence.** PyO3 handles, PyTorch values, physical
  layouts, storage separation, compilation and CUDA execution must implement
  their contracts. Source digests do not identify the final GPU binary.
- **Numerical scope.** The theorem establishes agreement within one plan.
  It does not establish numerical accuracy, equivalence of fused and
  unfused operations, or agreement across hardware, builds or launch plans.
- **Cache and scheduling.** Sliding-window attention retains the full causal
  prefix. Evicting rows outside the window needs an independence proof.
  Scheduling safety gives no fairness or completion guarantee.
- **Other architectures.** Mixture-of-experts routing, multimodal inputs and
  linear-attention state need additional models or contracts.

## Reviewing a proof change

For each external operation, compare the Verus preconditions and
postconditions with the wrapper's actual arguments, pinned Triton source,
specialization, generated ContractIR, checked adapter and direct caller.
The [audit guide](../audit/README.md) explains how to trace these records.

- Only trusted allocators and binders can create `TensorPerm` values.
  A permission must be unique and tied to the handle's logical identity
  and representation. It must not implement `Clone` or `Copy`.
- State every freshness and separation fact used by the proof. Writable
  tensors must respect those facts in physical storage. Borrow only the
  permissions a call needs so that unrelated values stay unchanged.
- Bind the source, specialization and launch identity to the imported
  certificate. The deployment seal must cover static choices that can
  change behavior outside the theorem.

Use closed specification functions for large invariants and reveal only
the facts a caller needs. Separate collection lemmas from scheduler state
where possible. A trigger on `cu[r]` that produces `cu[r + 1]` can fire
indefinitely. When tuning expensive queries, record solver seeds and worker
counts, check callers with and without the required premises, and compare
whole-crate runs as well as isolated timings.

[`make verify`](setup.md#verification) checks both provers and the generated
interfaces. `make check` also runs claim linkage, examples, CPU tests and
independent diagnostics.
