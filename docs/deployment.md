# Deployment and kernel qualification

Before serving, Vosti selects a kernel plan for one checkpoint configuration
and tests it on the target GPU. Startup checks the resulting **deployment
bundle** against the actual model and environment. The engine keeps that
plan for its lifetime.

## Prepare a sealed bundle

Use the [preparation command](setup.md#cuda-deployment-and-model-checks)
with a supported checkpoint and a new or empty output directory. The
preparation tool reads `config.json` and observes the visible GPUs, driver,
PyTorch, Triton and CUDA versions.

1. **Select the profile.** Match the entire resolved configuration and check
   the kernel and support files named by the family scope.
2. **Derive the launches.** For each call site, record the wrapper, static
   lookup key, specialization, tile sizes, warp count and pipeline stages.
3. **Verify each distinct case.** Run the kernel verifier in the preparation
   process for each combination of source, kernel and specialization.
   Check batch invariance, selected-row equivalence or exact writes as
   required by the interface.
4. **Probe the backend.** Bind each launch to its proof case. Export the
   assumptions the analyzer used and test each distinct requirement in
   every applicable execution context.
5. **Seal the plan.** Require complete passing probe coverage and an unchanged
   environment. Bind the candidate, report, model configuration, sources,
   environment and launches into one deployment identity.

Preparation verifies the selected profile. `make verify-kernels` checks the
union of all family inventories and compares the generated interfaces with
the checked-in files. See [kernel contracts](kernel-contracts.md).

## Bundle contents

| File | Contents |
| --- | --- |
| `deployment-candidate.json` | Configuration, sources, environment, proof cases, required probes and proposed launches |
| `backend-qualification-report.json` | Probe results for this candidate |
| `deployment.json` | Final plan and deployment digest |

All three records use schema version 5. Backend requirements use version 2.
Startup rejects other versions. The optional `provenance.base_revision`
records a Git revision for reference. It has no effect on compatibility
or the deployment digest.

The SHA-256 digest supplies the 256-bit `KernelPlanId` used by the
[determinism theorem](verification.md#the-claim). The theorem compares
executions with the same semantic model and plan.

## Bind the runtime at startup

Set `MODEL_PATH` to the checkpoint and `VOSTI_DEPLOYMENT_BUNDLE` to the
directory containing all three records. For example, after choosing an idle
GPU and preparing a Qwen3 bundle, run the following from the repository root.

~~~bash
CUDA_VISIBLE_DEVICES=3 CUDA_DEVICE=cuda:0 MODEL_PATH=/path/to/model \
VOSTI_DEPLOYMENT_BUNDLE=/path/to/deployment-bundle \
  uv run --locked python scripts/launch.py --kind engine --family qwen3
~~~

Use `gemma3`, `gemma4` or `llama3` with the corresponding checkpoint and
bundle. Physical GPU 3 appears as `cuda:0` in this example.

Startup reconstructs the seal and checks the resolved configuration,
`config.json` digest, source paths of the imported modules, source digests,
scope and observed environment. It derives the expected launches again and
rejects missing, extra, duplicate or changed entries. A missing or malformed
bundle also stops startup.

The loader checks weight roles. The Rust binder associates the weights
with tracked permissions. The checked assembler establishes
`model_execution_valid` for those weights, permissions, runtime and
`BackendQualified` plan before `Engine::init`. The engine checks runtime
identity again at the forward boundary.

Each engine holds its own runtime object and immutable launch map. Engines
in the same process may use different qualified plans. Once a runtime exists,
environment variables cannot change its implementation.

### Reusing a bundle

| Change | Can the same bundle be used? |
| --- | --- |
| Another GPU with the same recorded properties and software | Yes. Startup does not compare GPU UUIDs. |
| Different GPU model, compute capability or memory capacity | No. Prepare a new bundle. |
| Different weights with identical configuration and a supported layout | Yes. The bundle does not hash weight values. |
| Changed `config.json`, even with identical tensor shapes | No. Both the file digest and the resolved configuration must match. |
| Changed PyTorch, Triton, CUDA runtime or driver version | No. Prepare a new bundle. |
| Moved checkout or documentation edits | Yes, provided all bound sources and contracts still match. |

The check covers the number and order of visible devices and each device's
name, compute capability and total memory. A deployment requires the same
model of GPU and compute capability across all visible devices. Keep the
same device visibility for preparation and startup. Neither needs a clean
Git checkout.

With fine-tuned weights, repeat the device checks below. Reusing a compatible
bundle says nothing about agreement between the original and fine-tuned
weights. You still need a verified framework build, a supported
[profile](models.md) and enough GPU memory for the model and its cache.

### Model-level device checks

[`make test-gpu FAMILY=<family>`](setup.md#cuda-deployment-and-model-checks)
runs four checks in sequence.

| Check | What it exercises |
| --- | --- |
| KV store | Written and untouched rows, cache identity and agreement between batched and single-request runs |
| Engine | Model assembly and several serving steps |
| Transformers reference | Token agreement and bounded error for complete float32 vocabulary rows at the sampling boundary |
| Causal confinement | Whether changes outside the visible prefix affect attention output |

The reference checker defaults to a minimum gap of `1.0` between the two
highest Transformers logits and a maximum absolute logit error of `1.0`. Thresholds must be
finite and nonnegative. With `--check-kv` it also observes each layer's
cache scatter. It requires a byte-for-byte match between each stored row
and its input, then compares the row with the corresponding Transformers
values. The default maximum absolute KV error is `1.0`.

The default prompt and `--prompt` are raw completion text. `--chat-prompt`
renders one user turn with the checkpoint's chat template and generation
prompt. It encodes the result without adding special tokens a second time.
Both systems receive identical token IDs. To try a Gemma 4 chat input,
select an idle GPU and use the matching checkpoint and bundle.

```sh
CUDA_VISIBLE_DEVICES=3 CUDA_DEVICE=cuda:0 MODEL_PATH=/path/to/model \
VOSTI_DEPLOYMENT_BUNDLE=/path/to/new-bundle \
  uv run --locked python scripts/checks/reference.py gemma4 \
    --chat-prompt 'What is the capital of France? Answer with the city name only.'
```

**Gemma 4 12B.** For text-only comparison of this Unified checkpoint, the
locked Transformers 5.8 loader omits the audio and vision towers and checks
that all decoder weights load. The default raw prompt can exceed the logit
error limit even when the greedy token agrees. Report chat and raw results
separately because the inputs differ. Neither comparison proves bitwise
determinism.

To save evidence, pass a new file outside the checkout to `--output`. This
option requires a clean checkout and matching deployment. The checker hashes
checkpoint files and checks for changes during the run.

[`reference_suite.py`](../scripts/checks/reference_suite.py) compares retained
logit rows from a complete, passing strict Vosti suite with Transformers.
It first checks the suite's inputs, results and evidence of cache reuse.

## Fixed and dynamic choices

Matrix multiplication uses the model and call-site dimensions `(N, K)` to
choose the launch. The token dimension `M` varies at runtime. The engine
compiles in a fixed KV page size.

| Fixed during preparation | May vary within the proof's bounds |
| --- | --- |
| Model profile and resolved configuration | Arrivals, admission, scheduling and batching |
| Kernel and support sources, contracts and launch settings | Mix of prefill and decode, token counts, query and KV lengths |
| Hardware and software environment | Page allocation, prefix reuse and eviction |

CUDA graphs are optional. Replay requires a matching graph capability and
the [replay assumption](verification.md#one-engine-step).

## What backend probes establish

The verifier derives kernel properties from assumptions about primitive
operations. It requires a supported proof, a matching typed artifact and
evidence that the annotation premises, including quantified premises, are
satisfiable. Satisfiability alone cannot establish physical realizability
or discharge extra numerical conditions introduced by the analyzer.

Probes exercise the shapes, data types and warp/stage settings in the
candidate. They cover arithmetic, casts, reductions, dot products, memory
access, address calculations, control flow, grid behavior, masks and
BF16/FP32 conversions. The registry rejects unknown operations, properties,
probe families and routing.

For determinism, locality and exact identities, probes compare shapes,
data types and element bytes, including the signs of zeros and NaN payloads.
A numerical zero test accepts either sign. It cannot establish bitwise
additive identity or remove multiplication's dependence on the sign.

## Limits of qualification

A passing report covers the cases exercised in the recorded environment.
The mapping from analyzer rules to backend requirements and the inventory
of possible launches still require human review. Block-pointer records omit
some stride and order expressions. The seal does not include compiler binary
identity, all compiler flags or hashes of the resulting GPU binaries.

The verifier and its translation, physical tensor representations and memory
safety, compilation and GPU execution remain part of the
[trusted computing base](../audit/tcb.md). The [claim ledger](../audit/claims.md)
lists the assumptions used in the proof.
