# Triton kernels and verifier

The verifier checks two kinds of claims about a restricted subset of Triton.
A **relational claim** compares selected output regions across two executions.
An **exact effect** specifies which cells a launch writes, which values it
copies and which cells it leaves unchanged.

For example, a query row can appear in the middle of a prefill batch or
alone in a decode step. The attention proof establishes equal outputs when
the query and its visible KV prefix agree under the declared premises.
The KV scatter proof tells the engine what that prefix contains after a
write. See [kernel contracts](../docs/kernel-contracts.md) for how Verus
uses both results.

## Quick start

Run these commands at the repository root. The engine and kernels share
[`pyproject.toml`](../pyproject.toml) and [`uv.lock`](../uv.lock).
The proofs, diagnostics and CPU tests work without a CUDA device.

```bash
uv sync --locked

# Core verifier regression suite
make test SUITE=kernels

# Unified batch and selected-row certificates at deployed geometry
make verify-kernels

# Optional independent diagnostics
uv run --locked python scripts/project.py diagnostics
```

For a single example, run [`example.py`](example.py) from `kernels/`.
It checks the annotated matmul kernel, prints the intermediate
representation (IR) and reports each proof obligation.

```bash
uv run --locked python example.py
```

## Writing annotations

Put one `@params` and one `@grid` block before `@triton.jit` when the
translator needs to reconstruct tensors from pointer offsets or scalar
loads. Each `@verif` block states a separate goal. This excerpt from
[SiLU multiplication](triton_kernels/silu_mul.py) compares row `b`
of a batch with row zero of a one-row launch.

```python
# @params(
#   tensor(x, float, shape(M, N), strides(stride_xm, stride_xn)),
#   tensor(y, float, shape(M, N), strides(stride_ym, stride_yn)),
#   tensor(o, float, shape(M, N), strides(stride_om, stride_on)),
# )
# @grid(cdiv(M, BLOCK_M), cdiv(N, BLOCK_N))
# @verif(batch_invariance,
#   same(N),
#   pre(
#     right(M) == 1,
#     b >= 0, b < left(M),
#     left(x)[b:b+1, 0:N] == right(x)[0:1, 0:N],
#     left(y)[b:b+1, 0:N] == right(y)[0:1, 0:N],
#   ),
#   post(
#     left(o)[b:b+1, 0:N] == right(o)[0:1, 0:N]
#   ),
# )
```

`same(N)` fixes the width. The first two lines of `pre` make the right
launch a singleton and select a valid left row. The next two lines require
equal values in the selected rows of `x` and `y`. Other rows can differ.
`post` requires equality of the corresponding output rows. Writing
`same(x)` would assume equality of the entire tensor.

- `@params` declares tensors with element kind `float` or `int32`, shape
  and optional strides. `scalar(name, int|float|bool)` declares a scalar
  or logical launch parameter.
- `@grid` lists the grid extents. Expressions can use `cdiv`, `add`, `sub`
  and `mul`.
- Each goal needs a name and a nonempty `post`. The `same`, `pre` and
  `singleton` clauses are optional. Select a goal by name when a kernel
  declares several.

### Annotation propositions and the supported proof fragment

Use `==` for equality and `=` for named bindings such as
`singleton(bi left=0 right=0)`. Scalar comparisons and region equalities
share a [proposition type](ir/annotations.py). The parser represents
`and`, `or`, `not`, `implies` and integer `forall`. The public syntax
excludes `exists` and the internal form `forall_region`.

**Relational goals.** The verifier accepts positive conjunctions, scalar
comparisons, universal scalar formulas and input-region equalities
guarded by scalar conditions. Write a guarded universal premise as
`forall(i, implies(guard, relation))`. Output claims are conjunctions of
region equalities. Lowering rejects unsupported connectives, nested
quantifiers and region equalities in antecedents.

Region bounds can use binary integer `min` and `max`. The range
`0:min(page_size, prefix_end - page_start)` clips the last page to its
visible part. The selected-row attention proof uses that range. The
separate batch proof assumes equality of complete pages.

Explicit `left` and `right` coordinates keep their execution identity
even inside a reference on the opposite side. Use a shared logical index
and explicit constraints to relate dynamic iterators across runs. Direct
cross-run iterator references are invalid. Internal aliases add no premises.

For quantified input regions, the verifier tries substitutions suggested
by common SMT terms, then candidates from execution iterators. It never
searches under binders. For each candidate it must prove the entire guard
and domain before checking the demanded regions on both sides. Failure or
an unknown result skips that candidate. This search uses no kernel names
or special relationships between pages and tiles. It leaves the exported
contract unchanged.

**Exact effects.** Use `before`, `after` and `dtype` for guarded universal
copy and frame equalities. The verifier requires proven index bounds and
identical dtypes. Even an empty region needs valid endpoints. The supported
fragment excludes reads of mutable state, loop-carried values and unproved
arithmetic or conversions. See [KV scatter](triton_kernels/store_kv_cache.py).

## Supported Triton subset

| Construct | Scope |
| --- | --- |
| Memory | `tl.make_block_ptr` with `tl.load` and `tl.store`, plus unmasked scalar lookups such as `tl.load(cu_seqlens + bi)` |
| Tensor operations | Two- and three-argument `tl.dot`, `tl.trans`, `tl.arange`, `tl.zeros` and `tl.full` |
| Reductions | `tl.max` and `tl.sum`. Propagating positional constants requires a statically positive reduced extent |
| Elementwise operations | `tl.exp2`, `tl.log2`, `tl.maximum`, `tl.minimum`, `tl.where` and `tl.broadcast_to` |
| Shapes | `tl.reshape` adding or removing size-one dimensions. A tuple containing `None` must use full `:` slices for every other index |
| Casts | Modeled floating casts and redundant `.to(tl.int32)` on scalar loads from declared `int32` tensors |
| Branches | `tl.constexpr` branches specialized at translation time and scalar data-dependent branches represented as IR `If` |
| Iteration | `for` loops over `range(start, stop)` |
| Python expressions | `min`, `max`, `float("-inf")`, `float("inf")` and augmented assignment with `+=`, `-=`, `*=`, `/=`, `&=` or `\|=` |

The front end rejects raw-pointer stores, atomics, inline assembly,
tensor-valued branch conditions, explicit range steps and data-dependent
gathers with noncontiguous indices within a tile. Every path to a local
read must assign the local first. A scalar captured by a live pointer
or alias must keep its value.

## How the proof works

[Preparation](ir/proof_preparation.py) translates the current source,
checks names and read-only index tensors, specializes constants, expands
local bindings and infers types. A proof requires concrete local tensor
extents and no residual shape equations. [Goal selection](ir/kernel_verifier.py)
then dispatches on the propositions.

### Relational analysis

[Dataflow analysis](ir/relational_dataflow.py) propagates facts about
positions forward and traces dependencies backward from each requested
output. It checks four conditions.

1. **Output coverage.** For every cell in `post`, construct and check a
   grid and loop witness for a source write. Unsupported tilings fail.
   A goal may cover only some outputs. The engine must account for every
   output it uses.
2. **Input coverage.** Every tensor dependency must fit corresponding
   regions of an equality premise. Masks can narrow the regions. The
   analysis uses conservative rectangles, so the actual GPU loads may differ.
3. **Scalar equality.** Scalar values broadcast into the computation and
   conditions controlling contributing writes must agree.
4. **Operation order.** Pair contributing iterations in source order.
   Grid positions can differ. An iteration present on only one side must
   leave the relevant state bitwise unchanged.

The analysis handles straight-line code, branch joins, stateless loop maps
and ordered folds with equal ranges. Unequal ascending ranges need identity
proofs for every extra iteration. Cyclic tensor updates require elementwise
region propagation. Unsupported nested recurrences and partial state updates
fail. Each use follows reaching definitions, including back edges and the
path that skips an empty loop.

Floating values are opaque. The scalar solver uses congruence, so applying
the same operation to equal operands gives equal results. It cannot cancel
terms or reassociate sums. Signed-zero literals are distinct. Annotation
arithmetic describes integer geometry. Floating annotation values support
equality only.

In particular, a zero contribution need not preserve bits. With finite
`x`, the sign of `x * 0` can depend on `x` and `x + 0` can change negative
zero. Attention explicitly guards state updates for fully masked rows.
The reported finiteness assumptions and the backend rule for dot products
with zero lanes still apply.

### Qualification

Inconsistent premises make an implication vacuously true. To qualify a
relational result, the verifier separately requires
`annotation_preconditions_satisfiable: true`. This query includes scalar
and quantified premises, tensor-region equalities and shape constraints.
A bounded search can find a witness. Only an unrestricted query can
establish unsatisfiability. Search bounds never restrict the theorem.
Unknown results prevent qualification. Strengthened internal contexts,
such as paired effectful iterators, also need satisfiability checks.

[`verify_annotations`](ir/relational_verifier.py) checks the evidence
against the prepared theorem before issuing a `VerifiedDataflowContract`.
It records the typed kernel and goal, declared and specialized types,
constants, clauses, source digest, guarded dependencies and evidence for
operation order. The [exact-effect analysis](ir/exact_effects.py) checks
copy values, writer coverage, disjointness, dtype identity and frame
conditions, producing a `VerifiedExactEffectContract`.

A satisfying input pair need not be physically realizable on a GPU.
The caller still owes each launch premise, including any numerical
assumptions the analysis introduced.

## Exporting a contract to Verus

The typed contract representation (ContractIR) ties a theorem to one
source and specialization. The shared schema validator rejects unknown or
noncanonical data before normalization or export.

From `kernels/`, export the SiLU example at its deployed tile size. Run
`verus` from your `PATH` or use the path from [setup](../docs/setup.md#verus).

```bash
uv run --locked python scripts/transpile_verus_contract.py \
  triton_kernels/silu_mul.py silu_mul_kernel \
  --constant BLOCK_M=1 --constant BLOCK_N=1024 \
  --standalone --output ./silu-contract.rs \
  --manifest ./silu-contract.json
verus ./silu-contract.rs
```

The Python verifier proves the kernel property. The standalone module
imports the result as an `external_body` assumption. Verus can therefore
report `0 verified, 0 errors` for this file. To exercise actual callers,
set `VERUS` to the executable and run the
[shared execution tests](tests/frontend/test_shared_execution_contract.py).

Repeat `--goal` to export several goals over the same opaque execution.
All goals must verify for the same specialization. Each retains its own
premises. The typed IR supplies the complete set of written outputs.

### What the exporter preserves

[Relational export](ir/verus_contract.py) emits typed launch state, free
variables, rectangular shape predicates and the original clauses, including
`given`, quantified premises and singleton bindings. The abstract execution
leaves written values uninterpreted and preserves allocation shapes and
unwritten fields. The certificate states the implication from the raw
precondition to the raw postcondition.

The exporter rejects malformed ranks, unguarded universal clauses, floating
specialization constants in expressions and arithmetic or ordering on opaque
floats. An execution iterator cannot appear as a free annotation coordinate.
A premise that must hold at every iteration needs explicit quantification.

The raw exporter represents extra analyzer assumptions as uninterpreted
predicates. The manifest records their kinds and labels. Interpreting
them remains a trusted step. Verus checks the
[engine adapters](../docs/kernel-contracts.md#checked-engine-adapters)
that connect framework tensors to this execution and establish its premises.

### When a row theorem applies

[Axis normalization](ir/axis_projection_contract.py) requires complete
selected rows on all outputs. Inputs may supply complete rows or entire
shared regions. The singleton and bounds premises must agree exactly.
Non-batch dimensions and scalar parameters must be explicitly shared.
Constant and composite extents must match their declared origins and
specialization.

The normalizer discharges a scalar equality only when a complete rank-one
projection implies that exact element equality. It preserves other domain
premises and rejects extra analyzer assumptions. A partial-output theorem
can support a regional claim only. Paged attention uses its two raw goals
directly through the checked adapters.

## Kernel coverage

The [launch plan](../python/vosti_kernels/dense_launch_plan.py) uses split-KV
attention for full causal layers and a single launch for sliding-window
layers. Each model profile selects fixed specializations.

| Operation | Source in [`triton_kernels/`](triton_kernels/) | Contract |
| --- | --- | --- |
| Linear and QKV projections | `matmul.py`, `qkv_matmul.py` | Row equality across batches, including all QKV outputs |
| Split-KV attention | `gqa_split.py` | Batch and selected-row equality for partial outputs `o` and log-normalizers `lse` across four partitions |
| Split-KV merge | `gqa_merge.py` | Batch projection of `output`. The [composition proof](../docs/kernel-contracts.md#attention) checks the head mapping |
| Sliding-window attention | `fattn_paged_swa.py` | Batch projection of `o` and `lse`, selected-row equality of `o` given the full causal KV prefix |
| RMSNorm and residual RMSNorm | `rmsnorm.py`, `rmsnorm_residual.py` | Row equality including both residual outputs. The grid covers arbitrary widths and deployed launches use one column tile |
| Row and pointwise operations | `rope.py`, `silu_mul.py`, `qk_norm.py` | Complete row projections, including all SiLU column tiles |
| Gemma operations | `add.py`, `gelu_tanh_mul.py`, `gemma_qk_norm.py`, `gemma_rmsnorm.py`, `scale.py`, `softcap.py` | Row projections for the selected profile |
| Embeddings | `embedding.py`, `scaled_embedding.py` | Row equality with explicit token ID dependencies |
| KV scatter | `store_kv_cache.py` | Copy and frame guarantees under bounded, injective slot assignments |

[Single-launch full attention](triton_kernels/fattn_paged.py) also declares
batch equality for `o` and `lse` and selected-row equality for `o`. Its
contract is separate from the deployed split and merge contracts.

Regression tests cover declared matmul and paged-attention candidates.
`make verify-kernels` checks the exact cases admitted by the profiles.
Runtime autotuning lies outside the modeled subset.

## Trust boundary

The translator, type and region analyses, SMT encoding and Verus exporters
are trusted. Z3 checks structural obligations. The inference from equal
dependencies and ordered operations to equal floating-point outputs still
depends on the semantics of those operations and loop iterations.

- **Floating point.** The IR preserves casts and `tl.log2` as explicit
  operations. Proofs use pointwise congruence. For example, equality of
  `lse` says nothing about the numerical accuracy of `tl.log2`.
- **Layout.** `@params` supplies logical types and shapes that raw pointers
  cannot express. A tensor declared `int32` must hold signed int32 values at
  runtime. The front end checks annotation scope, grid axes, stride mappings
  and direct block-pointer shapes. The launch code must match dtypes and
  full allocation shapes, including offset views.
- **Memory.** An axis without a boundary check represents a physical
  access. Launch geometry and preconditions must keep it in bounds. The
  verifier has no general memory-safety pass. Physical layout, aliasing,
  address arithmetic and correspondence between analyzed and executed
  launches remain external obligations.

### Independent diagnostics

[Logical race analysis](diagnostics/race.py) compares all pairs of store
sites on a logical tensor across distinct program instances. It accounts
for branches, inner loops, store masks and quantified premises such as KV
slot injectivity. The IR omits numerical strides and treats tensor parameters
as separate address spaces. Physical race freedom therefore still requires
injective layouts and non-aliasing of writable tensors. The runtime
`require_writable_tensors` check covers part of this obligation.

[Suffix analysis](diagnostics/suffix_independence.py) unrolls small causal,
sliding-window and split-KV examples. It checks output stores and compares
symbolic dependencies with physical page positions. Each split partial
should depend on the visible keys and values of its partition. Its
log-normalizer should depend only on those keys. The check can detect
missing and extra dependencies for the tested shapes.

Neither diagnostic participates in proof acceptance.

### Deployment backend probes

[Requirement extraction](ir/backend_requirements.py) records which operations
and properties the proof uses for the selected shapes. The
[probe contract](backend/probe_contract.py) maps those pairs to permitted
[CUDA probes](backend/probes.py) and independently reconstructs conditional
requirements for arithmetic and casts. It checks consumer labels and rejects
unknown fields, operations, properties and probe families. A failed
observation prevents sealing the deployment.

Probes run for each exported obligation, applicable BF16 or FP32 dtype and
sealed `num_warps` and `num_stages` combination. They sample lane locality,
repeatability, nonnegative integer address arithmetic, masking, reductions,
shape mappings, memory behavior and selected IEEE-754 cases.

The probes sample a finite set of inputs and cover only some combinations
of block-pointer strides and axis orders. Compiler and binary provenance also remain
incomplete. The requirement mapping and probe implementations are trusted.
See [deployment](../docs/deployment.md) for environment matching, sealing
and reuse.

## Analysis review invariants

Use these [tests](tests/) when changing a proof rule.

| Area | Invariant | Regression examples |
| --- | --- | --- |
| Scope | Keep execution sides and lexical binders distinct. Fresh names cannot create equality | `analysis/test_annotation_binder_scope.py`, `analysis/test_symbol_isolation.py`, `analysis/test_relational_names.py` |
| Positions | A missing fact leaves the result unknown. Partial writes invalidate affected facts | `analysis/test_positional.py`, `analysis/test_positional_corners.py` |
| Coordinates | Preserve broadcast and reduction axes and offsets in both directions | `analysis/test_coordinate_transport.py`, `analysis/test_regions_masked.py` |
| Loops | Account for back edges, live outputs and extra iterations. An initializer need not hold later | `analysis/test_loop_boundaries.py`, `analysis/test_identity_transition.py` |
| Definitions | Follow each use through joins and zero-iteration paths. A later overwrite cannot justify an earlier use | `analysis/test_discrete_definitions.py` |
| Floating point | Preserve operation order and signed zeros. Keep dot-product assumptions explicit | `analysis/test_scalar_float_values.py`, `analysis/test_bitwise_zero_rules.py` |
| Qualification | Reject missing evidence, vacuity and unknown results. Keep witness bounds out of the theorem | `analysis/test_annotation_satisfiability.py`, `analysis/test_relational_verifier.py` |
| Import | Preserve source, configuration, written outputs, theorem and every premise | `frontend/test_unified_consumers.py`, `frontend/test_verus_contract.py`, `frontend/test_verus_exact_effect.py` |

## Offline tuning

Run these commands from the repository root. Use an idle GPU for timings.
The [GPU monitor](../scripts/common/gpu_monitor.py) can record contention.

```sh
uv run --locked python kernels/benchmarks/attention.py --help
uv run --locked python kernels/benchmarks/matmul.py --help
```

The benchmarks save seeds, candidates, source hashes, raw timings and
sampled bytewise row comparisons. They leave the selectors unchanged.
A new deployment configuration still needs verification and device probes.
