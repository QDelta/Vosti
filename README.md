# Vosti

Vosti is a single-GPU serving engine for deterministic LLM inference.
It keeps a request's logits bitwise identical across changes in batching,
prompt chunking and prefix reuse. We verify the Rust engine with Verus
and check the Triton kernels with a relational verifier.

## What Vosti guarantees

For a fixed model and qualified kernel plan, two requests with the same
prompt tokens and initial sampler state produce identical logits and
sampled tokens at every position they both reach. They can run in different
batches, follow different schedules and reuse different amounts of cached
history.

One request may stop earlier. The [theorem](src/proof.rs) proves this
[agreement property](src/spec.rs) under the [runtime and kernel assumptions](docs/verification.md).
It does not guarantee completion, numerical correctness or agreement
across plans or hardware.

## Supported models

| Family | Dense text checkpoints |
| --- | --- |
| Qwen3 | 0.6B, 8B |
| Gemma 3 | 4B, 12B, 27B |
| Gemma 4 | 12B, 31B |
| Llama 3 | 3.1 8B, 3.2 3B, 3.3 70B |

The engine supports continuous batching, chunked prefill, reuse of prompt
and generated prefixes, and CUDA graph replay. The scheduler admits new
requests during decoding and reclaims cached pages under memory pressure.
All ten profiles use [packed split-KV attention](docs/kernel-contracts.md#attention)
for full causal layers. Gemma's sliding-window layers use a separate kernel
and retain the full causal KV prefix.

Vosti supports dense text inference only. Multimodal inputs, mixture-of-experts
models and linear attention are outside its scope.

## Getting started

On Linux x86-64, build the [Docker image](docs/docker.md) from the
repository root or follow the [native setup guide](docs/setup.md).

```bash
docker build --build-arg VOSTI_UID="$(id -u)" --build-arg VOSTI_GID="$(id -g)" \
  -t vosti-dev .
docker run --rm -it --mount type=bind,src="$PWD",dst=/workspace \
  vosti-dev
```

To serve a model, prepare a deployment bundle for your checkpoint and GPU.
The [Docker walkthrough](docs/docker.md#first-gpu-run) takes you from a
Gemma 3 checkpoint to your first HTTP request. For a native installation,
see [CUDA deployment](docs/setup.md#cuda-deployment-and-model-checks)
and [HTTP serving](docs/setup.md#http-serving).

## Development

Run these checks inside the container or after native setup. They work
without a GPU or model weights.

```bash
make test SUITE=runtime  # Check loaders, launch plans and runtime code
make test SUITE=rust     # Exercise the engine and HTTP server
make verify              # Check the engine and kernel proofs
```

Both focused test suites work without Verus.
`make check` runs the proofs, CPU tests, examples and diagnostics.

## Documentation

| Guide | What you'll find |
| --- | --- |
| [Docker](docs/docker.md) | Build the image, check a model and serve requests |
| [Setup](docs/setup.md) | Native installation, tests and server commands |
| [Architecture](docs/architecture.md) | How the engine serves requests and where the code lives |
| [Verification](docs/verification.md) | Specification, proof and trust assumptions |
| [Kernel contracts](docs/kernel-contracts.md) | How Verus uses kernel proofs |
| [Deployment](docs/deployment.md) | Preparing, validating and reusing a bundle |
| [Models](docs/models.md) | Adding a profile, model family or primitive |
| [Prefix cache](docs/prefix-cache.md) | Page reuse, eviction and the cache proof |
| [Kernels](kernels/README.md) | Triton annotations, verifier and tuning tools |
| [Scripts](scripts/README.md) | Experiment drivers and analysis tools |
| [Audit](audit/README.md) | Manifests, [claims](audit/claims.md) and [trusted computing base](audit/tcb.md) |

The Rust library is `vosti_verus` and the Python package is `vosti_kernels`.
Environment variables use the `VOSTI_` prefix. Benchmark commands use `vosti`
for this engine and `vllm` for the vLLM baseline.

## Research

[*Vosti: Specifying, Implementing, and Verifying Deterministic LLM Inference*](https://arxiv.org/abs/2609.38981)
describes the design and the proof. Development continues on `main`.
For the ASPLOS 2027 experiments, use the
[evaluation branch](https://github.com/QDelta/Vosti/tree/asplos27-ae)
and its [reproduction guide](https://github.com/QDelta/Vosti/blob/asplos27-ae/docs/artifact.md).

## License

Vosti uses the [MIT License](LICENSE). Dependencies, model checkpoints,
datasets and container images retain their own licenses.
