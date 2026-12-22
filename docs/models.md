# Adding a model

Start with the closest [supported checkpoint](../README.md#supported-models).
A **profile** fixes the configuration and kernel launches for a particular
model. A **family** defines how to load the weights, run the layers and
interpret their outputs. Families with the same decoder can share a proof.

## Adding a profile

A new size can use an existing family if the checkpoint roles, layer order,
attention policy, state and mathematical operations stay the same. For
example, changing a hidden dimension may require new kernel specializations
without changing the decoder.

1. Add the full resolved configuration and its static launches to
   `python/vosti_kernels/model_families/<family>/scope.json`.
2. Check that the launch plan derived from the configuration agrees with
   the declared plan. Profile selection compares the entire configuration
   and rejects unknown specializations.
3. Reuse the generated proof for each existing specialization. Qualify
   any new ones and include them in the shared interface.

[`model_profile.load_scope`](../python/vosti_kernels/model_profile.py)
resolves every wrapper's kernel name through the shared
[`kernel_catalog.json`](../python/vosti_kernels/kernel_catalog.json).
The catalog owns kernel paths and source digests. A family scope cannot
override them.

## Adding a family

If the new checkpoint changes a role, layer composition or attention
semantics, review the family adapters and their proofs. Choose an existing
decoder composition when its semantics fit.

| Families | Composition | What the adapters supply |
| --- | --- | --- |
| Qwen3 and Llama 3 | `dense_swiglu` | Weight roles, query/key normalization, rotary embedding policy and weight tying |
| Gemma 3 and Gemma 4 | `four_norm_gated` | Checkpoint geometry, numerical policy and the schedule of full and sliding-window layers |

### Files to extend

Rust paths are relative to `src/`. The engine and scheduler use the shared
interfaces and need no family-specific branches.

| Area | Change |
| --- | --- |
| `model_config.rs` and `proof/model/types.rs` | Add the architecture tag and the corresponding semantic data. Keep family-specific roles in the family payload. |
| `boundary/model_families/<family>/` | Define the checkpoint configuration and constants in `config.rs`. Implement weight loading, deployment and architecture adapters. |
| `boundary/tensor_runtime.rs` and `boundary/model_deployment.rs` | Add weight and runtime variants, KV geometry, permission binding and the case that validates execution with a qualified plan. |
| `exec/model_families/<family>/` and `exec/model.rs` | Prove readiness, implement the checked forward call and dispatch on matching weights and runtime. |
| `proof/model/families/<composition>/` | Reuse the decoder proof or implement the common contract below for a new composition. |
| `proof/model/architecture.rs`, `proof/model/relocation.rs` and `proof/engine/architecture.rs` | Connect the family to the shared semantics, relocation proofs and engine readiness checks. |
| `python/vosti_kernels/model_families/<family>/` | Load the checkpoint, bind tensors to roles, select profiles and construct the runtime. |
| `scripts/deployment/model_families/` | Provide the family's preparation and scope policies. |

Declare the modules in both `boundary/model_families/mod.rs` and
`exec/model_families/mod.rs`. Register the family, proof composition and
`kernel_qualification` in the [architecture manifest](../audit/model_architecture_ownership.json).
Reuse the shared `kernel_interfaces`. Python discovers installed families
from their scopes. Update the example, reference and smoke test tables
that enumerate supported families.

## Common proof contract

The checked dispatcher connects each family to the
[serving theorem](verification.md#model-coverage). A family must show that
its forward pass is ready to run and satisfies the common semantics.

- Specify the logits and KV state after a forward pass, including the
  shapes, the effect of an empty batch and the last-row logits for a cold
  run over the entire history.
- Isolate one request's logits and KV rows from a packed batch. Show how
  the logical prefix moves between cache layouts.
- Relate each layer's KV rows to the scatter writes. Show that the update
  preserves cache shapes and the [cache invariant](prefix-cache.md#proof-structure).
- For CUDA graphs, supply the row isolation, padding and replay contracts
  used by the shared adapter.

Sliding-window layers still store and reason about the full causal prefix.
Dropping older rows would require a proof of independence from every row
outside the window and corresponding changes to allocation and cache fidelity.

## Reusing and adding primitives

Parameterize shared operations by shape or policy. Keep concrete geometry
and launch choices in the family profile. The checked Rust forward pass
composes the resulting contracts.

A new elementwise or row-wise operation needs a semantic definition, a
verified kernel specialization, a runtime wrapper, source attestation and a
checked adapter for shapes and row projection. Standalone axis-projection
certificates stay in offline qualification. The engine imports the
[shared contracts](kernel-contracts.md). The numerical operation and its
correspondence to Python, PyTorch and CUDA remain trusted unless proved.

An operation that changes persistent state also needs an update contract,
projection and relocation laws, a cache invariant and scheduler conditions
for its launch. Linear attention is one example.

## Validation

Use `make test SUITE=runtime` for loader and plan changes. With checkpoints
installed, `make test SUITE=checkpoint` checks their configurations and
plans without loading the weights. For family registration or dispatch
changes, run `uv run --locked python scripts/project.py architecture`.

Update affected source digests and run `make generate` if generated
interfaces change. [`make check`](setup.md#cpu-side-checks) covers both
provers, examples, claim linkage and CPU tests.

For [device comparisons](deployment.md#model-level-device-checks), record
the checkpoint, deployment seal, hardware, backend versions, workload,
output comparison and any GPU contention.
