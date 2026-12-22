# Architecture

Vosti batches requests in Rust, stores keys and values (KV) in pages, and
calls Python kernels through PyO3. The [proof](verification.md) relates this
shared execution to a separate machine for each request. All
[supported families](../README.md#supported-models) use the same scheduler
and determinism theorem.

## From checkpoint to serving

### Prepare a deployment

Offline preparation resolves the checkpoint configuration and selects the
kernel launches for that profile. It checks each specialization, probes the
backend on the target GPU and writes a [sealed bundle](deployment.md).

At startup, `static_runtime.admit_runtime` checks the device, data type,
source files and bundle. The loader binds the physical weights to their
roles and checks shapes, layouts and permitted aliases. The runtime keeps
the family's numerical policy and a fixed map of launches.

The Rust startup code binds tracked permissions to the weights and constructs
a `ModelRuntime` with a `QualifiedKernelPlan`. The plan records the architecture,
the `BackendQualified` state and a 256-bit `KernelPlanId` derived from the
sealed deployment. `model_execution_valid` requires the weights, permissions,
runtime and plan to agree. The correspondence between Python objects and
their mathematical representations remains a trusted assumption.

### Serve requests

`Engine::init` takes the weights, runtime, permissions, scheduler configuration
and cache allocation. The plan stays fixed for the life of the engine.
Scheduling, batching, cache reuse and eviction can change at every step.

`Engine::add_request` admits a request. `Engine::step` then performs the
following work.

1. The scheduler selects requests and builds the packed input tensors.
2. `exec::model::model_forward` dispatches on the matching weights and
   runtime. Execution can run eagerly or replay a qualified CUDA graph.
3. The engine selects the appropriate logit rows and samples tokens.
4. The scheduler commits cache and request updates.

The postcondition `architecture_engine_step_relation` connects the schedule,
tensor layout, cache, logits and samples. The [step proof](verification.md#one-engine-step)
uses this relation for every family.

CUDA graphs support exact launch signatures and padded batches of decode
requests. A shared proof shows that padding preserves the real rows. Each
family supplies the row isolation and KV shape properties it needs. The
proof assumes that replay faithfully implements the captured launch.

## Scheduler and cache

The scheduler tracks each request's history, block table and place in the
queue. Its invariants cover block ownership, page bounds, free and cached
queues, and the provenance of reusable pages. Shared pages are immutable.
Each writable tail belongs to one request, and no two writes target the
same slot.

`StepReprs` describes the step in the proof. It records packed token IDs
and positions, cumulative lengths, slot mappings, block tables, maximum
lengths, sampling masks and request order. It contains no model weights.

The `IndependentBatchModel` gives each live request a private contiguous
cache. Three properties connect that model to the paged engine.

- **Request state.** Both machines agree on each live request's state.
- **Cache coherence.** At resident positions, the engine reads the same KV
  values as the private cache.
- **Cache fidelity.** The private cache contains the values the model would
  compute from the token prefix with an empty cache.

The proof isolates one request from the batch and maps its paged cache to
a contiguous layout. It covers decode, fresh and cached prefill, and
page-aligned prompt chunks. A non-final chunk fills the cache without
advancing the request's output sequence. A page can remain reusable after
the request that produced it has finished. See [prefix caching](prefix-cache.md)
for the matching and eviction rules.

## Model families

`ModelWeightsRepr` describes the common layer data.
`ModelWeightsArchitectureRepr` holds the family-specific semantic data
derived from the physical weights. Rust enums distinguish physical weights,
runtimes and architecture data. The executable dispatcher in `exec::model`
handles matching pairs. The scheduler never branches on the model family.

`proof::model::architecture` supplies the corresponding logits, KV updates,
reference logits, request projections and cache laws. Four families share
two decoder implementations and their proofs.

| Families | Shared decoder | Family-specific choices |
| --- | --- | --- |
| Qwen3 and Llama 3 | `dense_swiglu` | Checkpoint roles, query/key normalization, rotary embeddings and weight tying |
| Gemma 3 and Gemma 4 | `four_norm_gated` with scaled embeddings, Gemma normalization, GELU and a tied output head | Layer geometry, numerical policy and the choice of full or sliding-window attention per layer |

The loader resolves whether embeddings and output weights share storage.
Sliding-window layers mask attention but still retain the entire causal KV
prefix. Evicting older rows would need a stronger proof.

Family adapters live in `src/boundary/model_families/<family>/` and
`src/exec/model_families/<family>/`. Compatible families share proofs in
`src/proof/model/families/<composition>/`. The
[architecture manifest](../audit/model_architecture_ownership.json) lists the
families, compositions and kernel interfaces. The [model guide](models.md)
explains how to extend them.

## Tensor and runtime boundary

`Tensor` wraps a Python object. Its tracked permission, `TensorPerm`, ties
the handle's logical identity to a mathematical value. Predicates such as
`tensor_repr_2d` describe this relationship. Verus tracks which permissions
each call can use.

| Operation | Permission and effect |
| --- | --- |
| Read | Borrow `Tracked<&TensorPerm>`. Read-only roles such as tied embeddings and output weights can share storage. |
| Allocate | Return a fresh handle and owned `Tracked<TensorPerm>`. The cache allocator returns all KV handles and their permissions together. |
| Mutate | Borrow `Tracked<&mut TensorPerm>`. A KV scatter updates the cache representation at the specified slots. Other slots retain their values. |

Only trusted allocators and binders can create permissions. The proof relies
on writable tensors having separate storage wherever it uses that separation.
Verus checks permission use. The runtime must honor the corresponding
physical layout and aliasing assumptions.

Host adapters construct the token, position, slot, length and block-table
tensors and implement row selection and sampling. Digests identify the
reviewed Rust and Python source spans. A digest detects a change to a span.
It cannot establish that Python, PyTorch or CUDA implements its contract.
See [kernel contracts](kernel-contracts.md) for the properties checked across
this boundary.

## Module map

Rust paths in this table are relative to `src/`.

| Area | Where to look |
| --- | --- |
| Request, token, block and slot IDs | `types.rs` and `exec/request_state.rs` |
| Shared configuration and family constants | `model_config.rs` and `boundary/model_families/<family>/config.rs` |
| Scheduler, model dispatch and engine | `exec/cache_scheduler/`, `exec/model.rs`, `exec/engine.rs` |
| External contracts, runtime, sampling and imported certificates | `boundary/`, especially `tensor_runtime.rs`, `model_deployment.rs`, `model_forward_graph.rs` and `dense_layer_primitives.rs` |
| Model semantics and tensor geometry | `proof/model/` and `proof/tensor/` |
| Independent request and batch machines | `proof/reference/request_machine.rs` and `proof/reference/independent_batch_model.rs` |
| Scheduler, cache and relocation proofs | `proof/scheduler/`, `proof/cache/` and `proof/model/relocation.rs` |
| Refinement and execution traces | `proof/engine/` and `proof/serving/` |
| Public definition and engine theorem | [`spec.rs`](../src/spec.rs) and [`proof.rs`](../src/proof.rs) |

Outside Rust, [`python/vosti_kernels/`](../python/vosti_kernels/) contains
the runtime and checkpoint loaders. [`kernels/`](../kernels/README.md)
contains Triton kernels and their verifier. [`audit/`](../audit/README.md)
records claims and imported certificates.

The page size is compiled into `src/types.rs` and
`kernels/triton_kernels/constants.py`. Changing it affects scheduler
arithmetic, cache layouts, proofs, kernel specializations and deployment
bundles.
