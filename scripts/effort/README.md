# Counting implementation, specification and proof lines

The effort counter measures physical source lines in the current checkout.
It produces a LaTeX table and a per-file breakdown. The sum of specification
and proof lines estimates verification effort. It cannot tell you how much
executable code is verified or how large the
[trusted computing base](../../audit/README.md) is.

For the [comparison with Table 2](../../docs/artifact.md#check-the-source-counts),
use the three common components. The submitted table used earlier sources
and combined the three specification columns.

## Count the sources

Run these commands from the root of a Git checkout with
[Verus installed](../../docs/setup.md#verus). The dependency extractor
runs Cargo offline. If you have not built or verified the engine on this
machine, run `cargo fetch --locked` first to cache its dependencies.

```sh
cargo build --locked --manifest-path scripts/effort/rust/Cargo.toml --target-dir target/effort-accounting
python3 scripts/effort/dependencies.py
python3 scripts/effort/account.py
python3 scripts/effort/account.py --check
```

| Output under `target/effort/` | Contents |
| --- | --- |
| `effort_dependencies.json` | Compiler-resolved Verus dependency graph and source hashes |
| `effort.json` | Selected files, line ranges, classifications, declaration roles and totals in schema `paper.effort.v3` |
| `effort.tex` | Table grouped by each file's role in the system |

Refresh the graph after changing Rust sources, compiler inputs or the
extractor. Keep a copy of the outputs with the measured revision.
`--check` recounts the sources and compares hashes, classifications, line
ranges, totals and the table. A new Git revision alone does not change
the count.

The Python driver needs only the standard library. It defaults to this
checkout regardless of the working directory. Use `--root` to count a
different checkout.

## What counts

[`source_inventory`](account.py) selects tracked paths and reads their
working copies, including staged and unstaged edits. Shared files count
once across model families. The tool checks kernel and support digests
and detects changes to selected files during counting.

The selection covers the engine, models, proofs, Rust boundary, selected
serving helpers, Python runtime, Triton kernels, verifier, certificate and
deployment code, and backend probes. It excludes tests, benchmarks, ordinary
examples, metadata, generated certificates and third-party dependencies.
Selected files include optional and CPU fallback paths. Static imports
help identify files but cannot establish full runtime reachability.

Each counted line belongs to one syntax category. Blank lines, ordinary
comments and documentation are excluded. Specification takes precedence
over proof on mixed lines.

| Category | Examples |
| --- | --- |
| Implementation | Executable code, including the verifier and tools |
| Specification | Contracts, spec functions and constants, ghost or tracked state, assumed declarations and structured Triton annotations |
| Proof | Proof functions and blocks, Verus assertions, reveal and hide expressions, and ghost or tracked local bindings |

The [Rust classifier](rust/) parses `verus!` bodies with `verus_syn`.
Python classification uses syntax trees and token positions. The counter
performs no general macro expansion, semantic erasure or proof verification.

## How the counter groups specification lines

The table has separate columns for the abstract specification, concrete
instantiation and runtime contracts. It counts auxiliary specifications
under **Proof**. The JSON preserves both the original dependency categories
(`specification_parts`) and the table categories (`purpose_counts` and
`purpose_lines`).

[Dependency extraction](dependencies.py) reads the compiler's declarations.
[Specification accounting](specification.py) starts with the contract of
`proof::lemma_serving_deterministic` and the trusted declarations. It follows
references in signatures, contracts and specification bodies, skipping
proof and executable bodies. The initialization and one-step logit
theorems do not start additional traversals.

| Purpose | What belongs here |
| --- | --- |
| Abstract specification | Generic traces, systems, legality, observations and consistency in [`src/spec.rs`](../../src/spec.rs). Only the state type varies. Tests limit external dependencies to opaque scalar and sampler-state types |
| Concrete instantiation | The satisfaction theorem, model and weights, execution states and steps, cache correspondence, graph padding, concrete traces and the tensor, shape, permission and admission definitions |
| Runtime contracts | Imported or assumed Rust runtime declarations and Triton annotations. Only the Rust subset must exactly match the trusted-assumption lines |
| Auxiliary proof | Specification outside the retained dependencies and selected invariants for queues, reference counts and provenance, plus helper conditions used in the proof |

For example, the meaning of a cached page belongs to the concrete
instantiation. The invariant that maintains its reference count contributes
to proof effort.

[`purposes.py`](purposes.py) sets defaults by file and overrides individual
declarations. Checks detect unclassified files, stale overrides, conflicting
line assignments and unreviewed trusted declarations.

## Test the counter

```sh
cargo test --offline --locked --manifest-path scripts/effort/rust/Cargo.toml --target-dir target/effort-accounting
uv run --locked python -m pytest -q python/tests/test_effort.py
```

The specification tests obtain the typed graph on demand and reuse the
whole-crate Verus output during `make check`. They leave saved counts untouched.
