# Setup

This guide covers native installation on Linux x86-64.
For containerized setup and serving, see [Running Vosti in Docker](docker.md).
The container sets `UV_PROJECT_ENVIRONMENT` and `PYO3_PYTHON` to use the
environment under `/opt/vosti-env`.

You can check the proofs and run CPU tests without a GPU or model weights.
Deployment, inference and device tests require CUDA.

## Pinned inputs

| Component | Version or source |
| --- | --- |
| Rust | `1.97.1` and the components in `rust-toolchain.toml` |
| Rust dependencies | `Cargo.lock` |
| Python | `3.12` as specified in `.python-version` and `pyproject.toml` |
| Python dependencies | `uv.lock`, including PyTorch 2.13.0, Triton 3.7.1 and Transformers 5.8.0 |
| Kernels and verifier | `kernels/`, the shared kernel catalog and each family's `scope.json` |

The lockfile selects CUDA 13.0 packages on Linux x86-64. Vosti serves
attention with the kernel bound to the deployment. A missing binding or
failed launch stops execution. PyTorch's math attention implementation is
a test reference. Vosti does not require FlashAttention.

## Prerequisites

Install `rustup`, `uv` and a C/C++ toolchain such as `build-essential` on
Ubuntu. Git is needed for tracked-source accounting and frozen benchmark
campaigns. Install the Rust toolchain from the repository root.

```bash
rustup toolchain install 1.97.1
```

### Verus

Engine verification and compiler-backed tests use Verus with its matching
Rust toolchain, Z3 and libraries. The [Dockerfile](../Dockerfile) pins
Verus `0.2026.08.23.fbbbbcf` for `1.97.1-x86_64-unknown-linux-gnu`.
Check an existing installation with `/path/to/verus --version`.

Make looks for the two executables here.

```text
~/.local/verus/verus
~/.local/verus/cargo-verus
```

For a new installation, download the [pinned release](https://github.com/verus-lang/verus/releases/tag/release%2F0.2026.08.23.fbbbbcf)
and extract the complete archive outside the checkout. Keep these exports
in the shell where you run Make.

```bash
unzip /path/to/verus-0.2026.08.23.fbbbbcf-x86-linux.zip -d /path/to/new/verus-install
export VERUS=/path/to/new/verus-install/verus-x86-linux/verus
export CARGO_VERUS=/path/to/new/verus-install/verus-x86-linux/cargo-verus
"$VERUS" --version
```

You can also supply both paths for one command.

```bash
make verify VERUS=/path/to/verus CARGO_VERUS=/path/to/cargo-verus
```

See the [Verus installation guide](https://github.com/verus-lang/verus/blob/main/INSTALL.md)
for platform requirements and source builds.

## Provision the repository

From the repository root, create the shared Python environment.

```bash
make setup
```

This runs `uv sync --locked`. The engine and `kernels/` share one
`.venv/`. The default groups include NetworkX and Z3 for verification and
pytest for tests. Make selects the Python interpreter and shared library
path for PyO3. If the system temporary directory is unsuitable, set
`TMPDIR` to a short, writable path.

For a quick check, choose the suite closest to your change.

```bash
make test SUITE=rust
make test SUITE=runtime
```

### Kernel sources

A normal checkout includes the kernels and verifier. To compare the kernel
and support files with all family scopes, run the source check.

```bash
uv run --locked python scripts/audit/check_kernel_sources.py
```

To compare an alternate source tree with the recorded digests, pass
`--kernel-root /path/to/kernels` to that command. The Make targets use
`KERNELS_DIR` for the source check. The verifier checks the proofs and
generated interfaces in the checkout. [Deployment and startup](deployment.md)
check the same files and work without Git metadata.

## CPU-side checks

CPU Make targets hide CUDA devices. You can also run a single test file
directly from the root.

```bash
uv run --locked python -m pytest -q python/tests/test_model_profile.py
CUDA_VISIBLE_DEVICES="" uv run --locked python -m pytest -q kernels/tests/analysis/test_relational_verifier.py
```

### Test suites

| Command | Coverage | Additional inputs |
| --- | --- | --- |
| `make test SUITE=rust` | Rust, PyO3 and HTTP server tests | None |
| `make test SUITE=runtime` | Loaders, profiles, launch plans and CPU runtime tests | None |
| `make test SUITE=checkpoint` | Local configurations and launch plans without loading weights | `VOSTI_MODEL_ROOT` with at least one supported checkpoint |
| `make test SUITE=python` | All of `python/tests`, including deployment, proofs, architecture and experiment tools | Verus |
| `make test SUITE=kernels` | Kernel verifier and CPU kernel tests | Verus |
| `make test` | Rust, example builds, Python and kernel tests | Verus |

The checkpoint suite runs only when selected. Without Git metadata, pytest
skips the tracked-file inventory checks. If the environment denies
loopback socket access, it skips the streaming HTTP fixture. A test that
runs for 120 seconds triggers a thread stack dump to help diagnose stalls.

### Verification

| Command | Coverage |
| --- | --- |
| `make verify-engine` | Whole-crate Verus proof and comparison of trusted declarations with fresh compiler output |
| `make verify-kernels` | Pinned sources, deployed kernel proofs for every family and generated interface checks |
| `make verify` | Both verification commands |
| `make check` | Both verifiers, claim linkage, example verification, CPU tests and independent diagnostics |

Focused tests can exercise local edits before you update kernel digests.
Specification tests extract the compiler's dependency graph on demand.
During `make check` they reuse the Verus intermediate representation (VIR)
from that run.

Use the [audit commands](../audit/README.md) to check the claim ledger
or refresh the line counts in `audit/tcb.md`. The [source counter](../scripts/effort/README.md)
measures implementation, specification and proof lines separately.

### Focused checks and regeneration

Verify the examples or check family registration and dispatch separately.

```bash
uv run --locked python scripts/project.py examples
uv run --locked python scripts/project.py architecture
```

`VERUS_CLAIM_TARGET_DIR` and `VERUS_CLAIM_VIR_LOG_DIR` override the build
and log directories. Use dedicated directories. Engine verification clears
this package's build cache and the previous VIR because Cargo's cache key
can omit flags forwarded to Verus.

To check one family's cases without regenerating shared files, run both
commands below.

```sh
uv run --locked python scripts/audit/check_kernel_sources.py
uv run --locked python scripts/verification/verify_kernel_contracts.py --family gemma4
```

For changes that affect shared interfaces, review the source changes,
update the affected digests and run `make generate`. It verifies the full
inventory and writes the interfaces and claim ledger. Review the generated
diff alongside the inputs. Use `make check` to validate the complete claim.

### Independent diagnostics

```sh
uv run --locked python scripts/project.py diagnostics
```

`verify_deployed_kernel_races.py` checks that logical writes do not overlap.
`verify_suffix_independence.py` checks selected layouts for the causal reader,
sliding-window reader and both split-KV outputs. It checks that the kernel
writes every expected output and uses exactly the visible keys and values
for each row and partition. Both diagnostics run in `make check`. Neither
establishes physical memory safety.

`python3 scripts/audit/tcb.py --time` includes compilation and command
overhead in the verification times. `make clean` removes Cargo build
artifacts. Keep bundles, models and results outside the build directory.

## CUDA deployment and model checks

Choose an idle GPU with room for weights, KV cache and workspace. The
commands do not reserve it. In this example physical GPU 3 appears as
`cuda:0`. Start with a local checkpoint and a new or empty bundle directory.

```bash
CUDA_VISIBLE_DEVICES=3 \
  uv run --locked python scripts/prepare_deployment.py --family gemma4 /path/to/model \
  --output /path/to/new-bundle

CUDA_VISIBLE_DEVICES=3 MODEL_PATH=/path/to/model CUDA_DEVICE=cuda:0 \
VOSTI_DEPLOYMENT_BUNDLE=/path/to/new-bundle \
  uv run --locked python scripts/launch.py --kind engine --family gemma4

CUDA_VISIBLE_DEVICES=3 MODEL_PATH=/path/to/model CUDA_DEVICE=cuda:0 \
VOSTI_DEPLOYMENT_BUNDLE=/path/to/new-bundle \
  make test-gpu FAMILY=gemma4
```

Use `qwen3`, `gemma3`, `gemma4` or `llama3` with the corresponding checkpoint
and bundle. Preparation verifies the selected cases and probes the GPU.
Startup checks the bundle and loads its plan. See [bundle reuse](deployment.md#reusing-a-bundle)
for changes to the weights, device or environment. Pass example arguments
after `--`.

`make test-gpu` runs KV store, engine, reference and causal confinement
checks in sequence. You can also run `scripts/checks/kv_store_effect.py`,
`scripts/checks/engine.py` or `scripts/checks/reference.py` with the family as
a positional argument and the same environment. The reference check uses
raw text by default. See [device checks](deployment.md#model-level-device-checks)
for `--chat-prompt` and the Gemma 4 12B numerical caveat.

`MODEL_PATH` names one checkpoint. Benchmarks and the checkpoint suite use
`VOSTI_MODEL_ROOT`, which defaults to `models/` in this checkout. Keep
subdirectory names such as `Llama-3.1-8B` and `gemma-3-4b-it`. The checkpoint
suite ignores capitalization. Some runners also accept `--model-path`.

### HTTP serving

The server keeps one engine alive and admits requests between steps.
Start it with the same checkpoint and sealed bundle.

```bash
CUDA_VISIBLE_DEVICES=3 MODEL_PATH=/path/to/model CUDA_DEVICE=cuda:0 \
VOSTI_DEPLOYMENT_BUNDLE=/path/to/new-bundle \
VOSTI_SERVED_MODEL_NAME=gemma4 VOSTI_CUDA_GRAPH=1 \
  uv run --locked python scripts/launch.py --kind server --family gemma4
```

`--kind server` uses a release build. `--kind engine` uses a development
build. The server exposes `/health`, `/metrics`, `/v1/models`, `/v1/completions`
and `/v1/chat/completions`. Both completion endpoints support JSON and
streaming server-sent events (SSE). They reject unsupported sampling options.

Try the [example request](docker.md#send-an-http-request) from another terminal
on the host. Set the JSON `model` field to the served name, here `gemma4`.

The default address is `127.0.0.1:8000`. The server has no authentication
or TLS. Keep it on loopback or behind an access-controlled proxy. The
determinism theorem makes no claim about HTTP security.

### KV cache sizing

One page stores 64 token positions across all layers. To override the
default pool size, set one of these variables before startup.

| Setting | Effect |
| --- | --- |
| `VOSTI_NUM_BLOCKS` | A positive page count overrides the memory fraction. Use it if the CUDA allocator lacks requested-byte statistics. |
| `VOSTI_GPU_MEMORY_UTILIZATION` | A fraction strictly between 0 and 1 sets the target for total device memory in use, including the KV pool. |

With neither variable set, the server uses `0.90` and the standalone engine
example uses 32 pages. In automatic mode the server loads the model, measures
the bytes requested for one page, releases it and reads free and total
device memory. It subtracts memory already in use from the target and
rounds the remaining budget down to whole pages. The startup log reports
these values. Allow room for activations and graph capture at peak load.

Llama 3.3 70B has about 131.4 GiB of BF16 weights. That already exceeds
90% of the 139.8 GiB available to CUDA on the example H200. The loader
releases the separate gate and up projections as it packs each layer.
A four-request run with 4,096 cached tokens per request and a 1,024-token
batch budget used `VOSTI_NUM_BLOCKS=280` and
`PYTORCH_ALLOC_CONF=expandable_segments:True`. This reserves 17,920 token
slots at 20 MiB per page.

## Optional baseline environments

The [serving benchmarks](../scripts/serving_benchmark/README.md) and
[determinism tests](../scripts/determinism_tests/README.md) use separate
environments for Vosti, vLLM and SGLang. From the root of a native checkout,
create a new stack outside the repository.

```bash
export VOSTI_BENCH_STACK=/path/to/new/engine-stack
mkdir -p "$VOSTI_BENCH_STACK/vosti"
ln -s "$PWD/.venv" "$VOSTI_BENCH_STACK/vosti/.venv"
uv venv --python 3.12 "$VOSTI_BENCH_STACK/vllm/.venv"
uv venv --python 3.12 "$VOSTI_BENCH_STACK/sglang/.venv"
uv pip install --python "$VOSTI_BENCH_STACK/vllm/.venv/bin/python" \
  'vllm==0.28.0' 'torch==2.13.0' 'triton==3.7.1' 'cuda-bindings==13.0.3'
uv pip install --python "$VOSTI_BENCH_STACK/sglang/.venv/bin/python" \
  'sglang==0.5.19' 'torch==2.13.0' 'triton==3.7.1' 'cuda-bindings==13.0.3'
uv pip freeze --python "$VOSTI_BENCH_STACK/vllm/.venv/bin/python" > "$VOSTI_BENCH_STACK/vllm/requirements.txt"
uv pip freeze --python "$VOSTI_BENCH_STACK/sglang/.venv/bin/python" > "$VOSTI_BENCH_STACK/sglang/requirements.txt"
```

These commands pin the main numerical packages. Keep the resolved requirements
with each run. To restore them, run `uv pip sync --python ENV/bin/python requirements.txt`.
Use the original package inventories to reproduce an older campaign. Check
each backend and run a small test before taking measurements. The
[agent benchmark](../scripts/agent_benchmark/README.md#environment) has its
own optional environment.

Keep outputs outside the checkout. Telemetry can include host names, device
IDs and process command lines. Keep credentials out of recorded commands
and review logs before sharing them.

## Updating dependencies

For Rust changes, edit `Cargo.toml` and use `cargo update`. For Python
changes, edit `pyproject.toml` and regenerate `uv.lock`. When kernel or
support sources change, review the shared catalog's digests and regenerate
the affected records.

Follow the local Rust and Verus formatting. Reformatting source spans can
invalidate their digests. Avoid whole-tree formatting and edit generated
contracts through their generators. Use `make check` for changes to the
verified claim and prepare new bundles where compatibility changes.

Keep [supported features](../README.md#supported-models) and
[proof assumptions](verification.md) in sync with the implementation.
