# Vosti

**ASPLOS 2027 artifact evaluation.** The September submission calls the
system *Verdict*. This branch uses the December implementation at
`f43707d`. For ongoing development, see [main](https://github.com/QDelta/Vosti/tree/main).

- [Run the CPU tests and proofs](docs/artifact.md#build-the-environment) without weights.
- [Check the September results](artifact/september/README.md) and regenerate Figures 5 and 6 from saved timings.
- [Run Gemma 3 4B on one GPU](artifact/gemma3/README.md) to compare logit bits and measure Vosti and vLLM.

Vosti is a research prototype for deterministic LLM inference. It combines
a Rust serving engine verified with Verus and Triton kernels checked by a
relational verifier. This repository contains the artifact for
[*Vosti: Specifying, Implementing, and Verifying Deterministic LLM Inference*](https://arxiv.org/abs/2609.38981).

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

## Run the artifact

Build the environment from the repository root on Linux x86-64.

```bash
docker build --build-arg VOSTI_UID="$(id -u)" --build-arg VOSTI_GID="$(id -g)" \
  -t vosti-artifact .
docker run --rm -it --mount type=bind,src="$PWD",dst=/workspace \
  vosti-artifact
```

Run the [basic test](docs/artifact.md#basic-test) inside the container.
Expect 73 Python and 53 kernel runtime tests to pass, with 113 CUDA tests
skipped. The full CPU check includes the engine and kernel proofs. Neither
command needs a GPU or model weights.

```bash
make test SUITE=runtime  # About 10 seconds after installation
make check               # About 27 minutes on our test host
```

The [evaluation guide](docs/artifact.md) lists the expected verification
results, trusted assumptions and source counts. It also describes how
the current implementation differs from the September submission.
For the GPU experiments, follow the [one-GPU walkthrough](artifact/gemma3/README.md).
To try the HTTP server in Docker, see the
[serving example](docs/artifact.md#first-gpu-run).

## Documentation

| Guide | What you'll find |
| --- | --- |
| [Artifact](docs/artifact.md) | Docker setup, first GPU run and paper experiments |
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

## License

Vosti uses the [MIT License](LICENSE). Dependencies, model checkpoints,
datasets and container images retain their own licenses.
