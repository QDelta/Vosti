# Audit records

The [claim ledger](claims.md) identifies what the engine proof assumes and
which checked functions call each kernel theorem. The [trusted computing
base](tcb.md) lists the trusted declarations, source locations and tools.
Run `make verify` to check the proofs.

## Sources and generated files

| File | Purpose | How to check it |
| --- | --- | --- |
| [`claim_surface.json`](claim_surface.json) | Reviewed properties, deployment assumptions, trusted declarations and their source digests | `python3 scripts/audit/claim_ledger.py` |
| [`model_architecture_ownership.json`](model_architecture_ownership.json) | Registered families, proof compositions, kernel cases and shared interfaces | `uv run --locked python scripts/project.py architecture` |
| `attention_kernel_interfaces.json` and `*_kernel_interface.json` | Generated receipts linking kernel cases, annotations, Verus interfaces and representation assumptions | `make verify-kernels` |
| [`claims.md`](claims.md) | Generated ledger of properties, assumptions and direct callers | `python3 scripts/audit/claim_ledger.py` |
| [`tcb.md`](tcb.md) | Generated source inventory and counts | `python3 scripts/audit/tcb.py --check` |

The architecture check compares the registry with family modules, deployment
assembly, certificate coverage, imports and dispatch sites. Rust and Verus
check signatures and proof obligations. Python tests exercise loading and
deployment.

The ledger uses `claim_supporting` for a certificate with at least one
direct call from a checked module. A `qualification_only` certificate has no
such caller. The audit checks the list of direct calls. It does not establish
a transitive path from every import to a top-level theorem.

The TCB inventory counts nonblank Python lines that do not start with
`#` or `//` after indentation. This includes docstrings. The
[paper's source counts](../scripts/effort/README.md) exclude docstrings
and include structured kernel annotations. Use the paper counter to
reproduce the table.

## Source bindings

The [kernel catalog](../python/vosti_kernels/kernel_catalog.json) records
digests of whole kernel and support files. Each model family's `scope.json`
also identifies the Rust and Python code that connects a kernel to the
engine. The [binding check](../scripts/audit/runtime_bridge_scope.py) hashes
the text between `@kernel-bridge-begin` and `@kernel-bridge-end`, including
comments and whitespace.

## Updating the records

When a claim, trusted declaration or family changes, check the implementation
against its contract before updating the corresponding manifest or digest.

- For a change to kernel interfaces or specializations, run `make generate`.
  It verifies the inventory and writes the contracts, receipts and ledger.
- For a change confined to the claim manifest, regenerate the ledger with
  `python3 scripts/audit/claim_ledger.py --write`.
- To refresh the source counts, run `python3 scripts/audit/tcb.py`.

Review the generated diff alongside its inputs. [`make check`](../docs/setup.md#cpu-side-checks)
runs both verifiers, checks the ledger and runs the CPU suites. TCB counts
and [paper accounting](../scripts/effort/README.md) have separate checks.
