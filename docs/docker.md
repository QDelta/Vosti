# Running Vosti in Docker

Build the image once, then [serve requests](#first-gpu-run) with a GPU
and a local Gemma 3 4B checkpoint or [run the CPU checks](#run-tests-and-proofs).
For development without Docker, see [native setup](setup.md).

## Build the environment

Use Docker on Linux x86-64. From the root of a fresh clone, run these
commands as your usual non-root user.

```bash
docker build --build-arg VOSTI_UID="$(id -u)" --build-arg VOSTI_GID="$(id -g)" \
  -t vosti-dev .
docker run --rm -it --mount type=bind,src="$PWD",dst=/workspace \
  vosti-dev
```

The [image](../Dockerfile) supplies Rust, Verus, Z3 and the locked Python
environment in `/opt/vosti-env`. The commands mount your checkout at
`/workspace`. Build outputs persist under `target/`, so a separate clone
keeps host and container builds apart. Rebuild the image after changing
lockfiles or the toolchain.

The image build and Cargo downloads need network access. The image
includes CUDA-enabled PyTorch and occupies about 8 GB on disk.
Allow additional space for build caches, weights and results.

## Run tests and proofs

Inside the container, start with a quick check of the model loaders,
kernel selection and CPU runtime. CUDA tests will skip.

```bash
make test SUITE=runtime
```

Run the two verifiers and the full CPU test suite separately to see
which stage produced each result.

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

## First GPU run

Choose an idle GPU with space for weights, the KV cache and workspace.
The example uses an H200 NVL. Check [cache sizing](setup.md#kv-cache-sizing)
for other memory budgets. Docker exposes the selected GPU to the container
without reserving it.

Install a compatible host driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
NVIDIA lists driver 580 as the minimum for the CUDA 13 family used here.
Check [JIT compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)
for your driver. The container supplies the rest of the toolchain.

### Start the GPU container

Obtain [Gemma 3 4B](https://huggingface.co/google/gemma-3-4b-it) under
the publisher's license. Place its configuration, tokenizer and weights
in `gemma-3-4b-it` under your model directory.
Exit the CPU container. On the host, substitute your paths and GPU index
in this command from the repository root.

```bash
mkdir -p /path/to/results
docker run --rm -it --name vosti-server --gpus device=0 --shm-size=8g \
  --mount type=bind,src="$PWD",dst=/workspace \
  --mount type=bind,src=/path/to/models,dst=/models,readonly \
  --mount type=bind,src=/path/to/results,dst=/results \
  -e VOSTI_MODEL_ROOT=/models vosti-dev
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
allows four concurrent requests with contexts up to 32K tokens.

```bash
VOSTI_SERVED_MODEL_NAME=gemma3-4b VOSTI_CUDA_GRAPH=1 \
VOSTI_MAX_SEQS=4 VOSTI_MAX_BATCHED_TOKENS=4096 \
VOSTI_NUM_BLOCKS=2560 VOSTI_MAX_MODEL_LEN=32768 \
  uv run --locked python scripts/launch.py --kind server --family gemma3
```

The server listens on the container's loopback interface without
authentication or TLS. Open a second terminal on the host.

```bash
docker exec -it vosti-server bash
```

### Send an HTTP request

In the new shell, check the server and request a completion.

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma3-4b","prompt":"The capital of France is","max_tokens":8,"temperature":0}'
```

The completion response includes generated text in `choices[0].text`
and token counts in `usage`. The server supports greedy decoding.
See [HTTP serving](setup.md#http-serving) for the other endpoints.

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

For larger experiments, see the [serving benchmarks](../scripts/serving_benchmark/README.md)
and [determinism tests](../scripts/determinism_tests/README.md). Run the
campaign tools on the host so they can track GPU processes by PID.
