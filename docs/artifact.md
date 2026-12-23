# Evaluating the Vosti artifact

## Artifact versions

The `asplos27-ae` branch starts from [Vosti on December 22, 2026](https://github.com/QDelta/Vosti/commit/f43707d80a64d0a04282adb39d7027974254dfeb).
Use this branch for the proofs, tests and new measurements. Development
continues on `main`. Record `git rev-parse HEAD` with each run.

The September submission used the name *Verdict*. For the original Table 1
counts and the timings behind Figures 5 and 6, see the
[September results and source revisions](../artifact/september/README.md).
To recompute the reported performance ratios with just Python 3, run
the following command from the repository root.

```bash
python3 artifact/september/figures.py
```

### Changes since the September submission

- **Attention and projections.** Full causal attention now packs grouped
  query heads, partitions KV pages four ways and merges partial results
  in a fixed order. The [kernel proofs](kernel-contracts.md#attention)
  cover both stages. Gemma retains a separate sliding-window path.
  We also retuned linear and QKV matrix tiles by shape.
- **Scheduling and memory.** After running decode requests, the scheduler
  resumes chunked prefills ahead of new prompts and budgets for decode
  growth. It avoids redundant prefix scans and keeps unreachable duplicate
  chains out of the [reuse index](prefix-cache.md). The server can now
  [size its KV pool](setup.md#kv-cache-sizing) from a GPU memory budget.
  Use `VOSTI_NUM_BLOCKS` to hold capacity fixed in comparisons.
- **Verification and tooling.** The engine and kernel verifier now share a
  repository. The [deployment checks](deployment.md) validate the selected
  launches against the model profile. Prepare a new bundle for this revision.
  The [source counter](../scripts/effort/README.md) measures this checkout.
  For example, the engine implementation row has 14,145 lines at
  `f43707d` and 13,334 in the submitted Table 2. The code and accounting
  rules both changed.

The [determinism guarantee](verification.md#the-claim) compares executions
with the same model and qualified kernel plan. A change in reduction order
between revisions can change the logits. Compare logit bits **within** a
deployment and label timing results with the revision that produced them.

## Run this version

Start with the CPU checks. For a first GPU run, prepare one checkpoint
and send eight requests before attempting the larger experiments.

| Paper result | Entry point | GPU required |
| --- | --- | --- |
| Engine theorem | `make verify-engine`, [statement](../src/spec.rs) and [proof](../src/proof.rs) | No |
| Kernel properties | `make verify-kernels` and [kernel guide](../kernels/README.md) | No |
| Logit comparisons | [Expanded report suite](../scripts/determinism_tests/README.md#expanded-report-suite) | Yes |
| Prefill and decode throughput | [Controlled phases](../scripts/serving_benchmark/aligned/README.md) | Yes |
| Session completion time | [Multi-session replay](../scripts/serving_benchmark/README.md#multi-session-replay) | Yes |
| Source counts | [Effort accounting](../scripts/effort/README.md) | No |

## Build the environment

Use Docker on Linux x86-64. Start from a standalone clone of `asplos27-ae`
so the container can access the Git metadata needed by the source counter.
A linked worktree can point to metadata outside the mounted directory.
From the repository root, run these commands as your usual non-root user.

```bash
docker build --build-arg VOSTI_UID="$(id -u)" --build-arg VOSTI_GID="$(id -g)" \
  -t vosti-artifact .
docker run --rm -it --mount type=bind,src="$PWD",dst=/workspace \
  vosti-artifact
```

The [image](../Dockerfile) supplies Rust, Verus, Z3 and the locked Python
environment in `/opt/vosti-env`. The commands mount your checkout at
`/workspace`. Build outputs persist under `target/`, so a separate clone
keeps host and container builds apart. Rebuild the image after changing
lockfiles or the toolchain.

Allow network access for the image build and Cargo downloads. Even the CPU
setup installs CUDA-enabled PyTorch, but it needs no GPU or host driver.
Budget disk space for the image, build caches, weights and results.
For installation without Docker, see [native setup](setup.md).

## Basic test

After installation, run the following command inside the container.

```bash
make test SUITE=runtime
```

This CPU test needs no weights. At `f43707d`, the two summaries show 73
Python tests and 53 kernel runtime tests passing. The command hides GPUs,
so 113 CUDA tests skip. Run the verifiers separately to check the proofs.

## Check the proofs

Run these commands inside the container.

```bash
make verify-engine
make verify-kernels
make test
```

- Verus should report zero errors for the engine. The build also checks the
  emitted trust declarations against the manifest.
- The kernel verifier checks each deployed static case and checks that the
  generated interfaces are current. Look for `[QUALIFIED]` entries followed
  by `[PASS]`.
- `make test` runs CPU regressions and builds the examples. CUDA tests may
  skip.

`make check` runs all three steps, checks the links between proofs and claims,
verifies the examples and runs independent diagnostics. See the
[verification guide](verification.md) for the assumptions and the
[audit guide](../audit/README.md) for the separate trusted code inventory.

The paper times the core verifiers. Wall time for `make verify` also includes
compilation, orchestration and audits. CPU resources, build caches and
solver behavior affect both measurements.

## First GPU run

The paper used an H200 NVL. For another GPU, check kernel support and allow
memory for weights, the KV cache and workspace. Pick an idle device. Docker
exposes the selected GPU to the container without reserving it.

Install a compatible host driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
NVIDIA lists driver 580 as the minimum for the CUDA 13 family used here.
Check [JIT compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)
for your driver. The container supplies the rest of the toolchain.

### Start the GPU container

Obtain Gemma 3 4B under the publisher's license. Place its configuration,
tokenizer and weights in `gemma-3-4b-it` under your model directory.
Exit the CPU container. On the host, substitute your paths and GPU index
in this command from the repository root.

```bash
mkdir -p /path/to/results
docker run --rm -it --name vosti-artifact-run --gpus device=0 --shm-size=8g \
  --mount type=bind,src="$PWD",dst=/workspace \
  --mount type=bind,src=/path/to/models,dst=/models,readonly \
  --mount type=bind,src=/path/to/results,dst=/results \
  -e VOSTI_MODEL_ROOT=/models vosti-artifact
```

### Prepare the bundle and check the model

Inside the container the selected GPU is device 0. Use a new or empty
output directory under the mounted `/results` so the bundle persists.

```bash
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE=cuda:0
export MODEL_PATH=/models/gemma-3-4b-it
export VOSTI_DEPLOYMENT_BUNDLE=/results/gemma3-4b-deployment
python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0))'
uv run --locked python scripts/prepare_deployment.py --family gemma3 "$MODEL_PATH" \
  --output "$VOSTI_DEPLOYMENT_BUNDLE"
make test-gpu FAMILY=gemma3
```

Preparation verifies the selected kernel cases and probes the backend on
this GPU. The engine checks the resulting bundle against the checkpoint
configuration, kernel sources, GPU and software at startup. The device
tests exercise KV writes, engine execution, agreement with a reference and
causal confinement.

For a different GPU model, prepare a new bundle on that device. Fine-tuned
weights may reuse a bundle if the configuration and weight layout still
match. The bundle records a digest of `config.json` and leaves weight values
unconstrained. Check the [reuse conditions](deployment.md#reusing-a-bundle)
and run the device tests on each checkpoint. Changing GPUs or weights
requires no new engine proof. The theorem takes the model and kernel plan
as parameters, and the backend probes provide empirical evidence only.

### Start the server

Keep the same shell so the environment variables remain set. The example
uses the replay's capacity settings. Reduce the cache or workload if needed
to fit your device and record the change.

```bash
VOSTI_SERVED_MODEL_NAME=gemma3-4b VOSTI_CUDA_GRAPH=1 \
VOSTI_MAX_SEQS=4 VOSTI_MAX_BATCHED_TOKENS=4096 \
VOSTI_NUM_BLOCKS=2560 VOSTI_MAX_MODEL_LEN=32768 \
  uv run --locked python scripts/launch.py --kind server --family gemma3
```

The server listens on the container's loopback interface without
authentication or TLS. Open a second terminal on the host.

```bash
docker exec -it vosti-artifact-run bash
```

In the new container shell, check that the server is ready.

```bash
curl --fail http://127.0.0.1:8000/health
```

## Try a serving workload

Use that second shell to prepare and send four sessions of two turns each.

```bash
uv run --locked python scripts/serving_benchmark/multi_turn.py prepare \
  --tokenizer /models/gemma-3-4b-it --sessions 4 --turns 2 \
  --initial-tokens 1024 --suffix-tokens 256 --suffix-includes-separator \
  --output-tokens 128 --think-seconds 0.5 --seed 42 \
  --output /results/smoke-workload.json
uv run --locked python scripts/serving_benchmark/multi_turn.py run \
  --tokenizer /models/gemma-3-4b-it --workload /results/smoke-workload.json \
  --base-url http://127.0.0.1:8000 --model gemma3-4b \
  --engine-label vosti-padded-graph --concurrency 4 --context-limit 32768 \
  --request-rate 2 --arrival-process poisson --arrival-seed 42 --stagger-seconds 0 \
  --output /results/smoke-result.json
```

Check `/results/smoke-result.json` for eight successful requests with
128 output tokens each. It records timings, generated text, token counts,
cache observations and aggregate latency and throughput. This run includes
first-use costs. For performance measurements, start each experiment with
a fresh server and exclude warmup.

## Run the paper workloads on this revision

Direct replays work inside the container. The optional campaign runners
record source and environment details and monitor GPU contention. Run them
[natively](setup.md) so they can see host process IDs.

### Determinism

The [expanded report suite](../scripts/determinism_tests/README.md#expanded-report-suite)
compares full logit rows across two executions of the same engine and
configuration. Each model and mode uses seed `0x5EED2026` and 784 pairs.

| What varies | Pairs |
| --- | ---: |
| Batch composition | 296 |
| Prefill chunking | 90 |
| Prefill versus decode | 384 |
| Prefix reuse | 14 |

Start with one Vosti row using `native_report.py run`. The cross-engine
table covers Llama 3.1 8B and Gemma 3 4B. The Vosti evaluation also includes
Llama 3.2 3B, Gemma 3 12B and 27B, and Gemma 4 12B and 31B. Each baseline
uses its own [environment](setup.md#optional-baseline-environments).
The smaller core matrix has different coverage.

Report exact matches out of valid comparisons. List missing and invalid
pairs separately. A finite set of matches gives evidence for the tested
cases. The engine theorem addresses the general property under its stated
assumptions.

### Performance

The paper uses Gemma 3 4B, Llama 3.1 8B, Gemma 3 27B and Gemma 4 31B.

| Engine | Modes |
| --- | --- |
| Vosti | Padded CUDA graphs |
| vLLM | Default, batch-invariant FA3, batch-invariant Triton |
| SGLang | Default, deterministic FA3, deterministic Triton |

Record the backend each default selects. On Gemma 4, vLLM's invariant
FA3 variant uses FA3 for local attention and Triton for global attention.
SGLang's deterministic FA3 mode is unsupported on that model.

**Session completion time.** The [multi-session preset](../scripts/serving_benchmark/README.md#multi-session-replay)
runs four sessions of six turns. Each initial prompt has 8,193 shared and
8,192 session-specific tokens. Later turns append 256 tokens. Each turn
requests 768 output tokens. The seeded Poisson schedule targets two requests
per second. A session waits for its previous response and another 0.5 seconds
before sending its next turn, so the observed rate can be lower. Use the
same saved inputs and arrival schedule for all engines. Exclude cache and
decode warmups. For an existing server, follow the
[direct replay recipe](../scripts/serving_benchmark/README.md#replay-against-a-running-server).

**Phase throughput.** The [aligned adapter](../scripts/serving_benchmark/aligned/README.md)
checks that four requests actually execute together at cached lengths of
0, 4K, 8K, 12K and 16K tokens. Prefill adds 256 tokens per request. Decode
requests 128 output tokens and times the 127 steps after the first token.
Four concurrent HTTP requests alone cannot establish the physical batch.
Report these engine timings separately from client-observed time to first
token (TTFT) and time per output token (TPOT).

## Interpreting a rerun

Keep the Git revision, image ID, package versions, model revision, bundle,
GPU and driver details, workload seed, logs and raw results. Source counts
can change between revisions. Driver and dependency differences can affect
both performance and baseline mismatch counts.

Use the same idle GPU, workload and numerical dependencies for comparisons.
Report actual token counts, cache reuse, TTFT, TPOT and completion time.
Label any smaller workload as an adapted run and mark unsupported modes
explicitly.
