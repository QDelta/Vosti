# Editing Vosti

- Check the [source bindings](audit/README.md#source-bindings) before reformatting kernel
  files or code marked `@kernel-bridge-begin`. Even a comment can change
  a pinned digest.
- Edit [contract generators and templates](docs/kernel-contracts.md).
  `make generate` writes the interfaces, receipts and claim ledger.
  `python3 scripts/audit/tcb.py` refreshes the trusted code inventory.
- Start with a [focused test](docs/setup.md#cpu-side-checks). For changes
  to the verified claim, `make check` runs both verifiers and the CPU suites.
  Report proofs, test results and trust assumptions separately.
- GPU tests need a compatible checkpoint and deployment bundle. On a
  shared machine, select an idle GPU explicitly.
