# scripts/project.py implements the verification and test commands.
.DEFAULT_GOAL := help
UV ?= uv
UV_SYNC_FLAGS ?= --locked
SUITE ?= all
VERUS ?= $(HOME)/.local/verus/verus
CARGO_VERUS ?= $(HOME)/.local/verus/cargo-verus
export VERUS CARGO_VERUS
export KERNELS_DIR VERUS_CLAIM_TARGET_DIR VERUS_CLAIM_VIR_LOG_DIR
export PYO3_PYTHON ?= $(CURDIR)/.venv/bin/python
export FAMILY MODEL_PATH VOSTI_DEPLOYMENT_BUNDLE

.PHONY: help setup build verify verify-engine verify-kernels test test-gpu check generate clean

help:
	@printf '%s\n' \
	  'setup           Install the locked Python environment' \
	  'build           Build the Rust library' \
	  'verify          Run the engine and kernel proofs' \
	  'verify-engine   Verify the crate and check its trusted declarations' \
	  'verify-kernels  Verify every deployed case and check generated interfaces' \
	  'test            Run CPU tests (SUITE=rust, runtime, python, kernels or checkpoint)' \
	  'test-gpu        Test FAMILY with the selected GPU, checkpoint and bundle' \
	  'check           Run proofs, claim checks, examples, CPU tests and diagnostics' \
	  'generate        Rebuild kernel interfaces, receipts and the claim ledger' \
	  'clean           Remove Cargo build artifacts and keep .venv' \
	  'See docs/setup.md for test suites and GPU settings.'

setup:
	$(UV) sync $(UV_SYNC_FLAGS)

build:
	$(UV) run --locked cargo build

test:
	$(UV) run --locked python scripts/project.py test --suite "$(SUITE)"

verify verify-engine verify-kernels test-gpu check generate:
	$(UV) run --locked python scripts/project.py $@

clean:
	cargo clean
