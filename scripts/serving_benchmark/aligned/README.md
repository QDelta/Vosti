# Controlled prefill and decode throughput

This benchmark measures four requests executing in one physical batch.
Four simultaneous [HTTP requests](../README.md) can land in different
batches. The adapters wait until all four requests are queued, then check
the actual request IDs, query lengths and cached lengths. A split batch or
an unexpected cache hit or miss invalidates the trial.

## Reading the curves

Each point fixes the cached context per request at 0, 4,096, 8,192, 12,288
or 16,384 tokens. Two warmup batches precede five measured batches by
default. Divide the tokens in the last column by the median measured
interval in seconds to get **aggregate tokens per second**.

| Phase | New input per request | Output per request | Timed work | Tokens per batch |
| --- | ---: | ---: | --- | ---: |
| Prefill | 256 | 1 | Batch construction through first-token sampling | 1,024 input |
| Decode | 1 | 128 | The 127 steps after the first token | 508 output |

Timing starts after admission and includes scheduling, forward execution
and sampling. Synchronization occurs at the interval boundaries. Decode
uses one continuous interval with no added per-token synchronization.
All four requests must stay together as their contexts grow. The timer
excludes HTTP transport, client serialization, admission waits and response
processing. Results include the individual intervals, median, minimum and
maximum.

[Input generation](../cached_phases.py) uses seed 42 and distinct first
tokens across requests and batches. For a cached length `L > 0`, an untimed
request shares the first `L` tokens and differs at the next token. Its
total length is `L + 1`. The scheduler and response cache counts must both
equal `L`. Zero-context trials skip this request. Each batch finishes
before the next starts.

## Run a matrix

Supply a frozen checkout, a compatible Vosti deployment and one
`MODEL/MODE/launch.json` per model and mode. The runner uses the available
modes unless you specify `--modes`. A missing requested mode is an error.

From the repository root, choose fresh output paths and an idle GPU.
For a short trial, add `--models gemma3-4b --contexts 0 --measured 1`
and choose a mode from your launch directory.

```sh
python -m scripts.serving_benchmark.aligned.build_native \
  --frozen /path/to/qualified-checkout --output /path/to/results/NEW-BUILD
python -m scripts.serving_benchmark.aligned.campaign \
  --native-build /path/to/results/NEW-BUILD \
  --launches /path/to/qualified-launches --gpus 0 \
  --output /path/to/results/NEW-MATRIX --detach
```

[`campaign.py`](campaign.py) processes Gemma 3 4B, Llama 3.1 8B, Gemma 3 27B
and Gemma 4 31B in order and summarizes each model. It assigns one trial
per idle GPU and monitors contention. The Vosti driver accepts all four
family IDs in `checkpoint.model` (`llama3`, `qwen3`, `gemma3` and `gemma4`).
When sizing `VOSTI_NUM_BLOCKS`, include the cached context, uncached prompt
and generated tokens for all four sequences.

## How each engine is measured

- [Vosti](native.rs) admits the requests with `Engine::try_add_request`
  and calls `Engine::step`, including normal sampling and commit work.
  Every timed step must emit for all four requests. Decode must replay a
  CUDA graph without a new capture or eager execution. An exact-size
  graph needs no padding.
- [vLLM](vllm_hook.py) waits for all four requests to reach EngineCore.
  It checks the scheduled batch and times scheduling, execution and
  sampling. It requires the single-GPU in-process executor and keeps
  the mode's default asynchronous scheduling policy.
- [SGLang](sglang_hook.py) keeps overlap enabled. It may launch an extra
  decode before the CPU observes the one-token limit. The adapter records
  this lookahead separately and excludes it from prefill timing.

[`build_native.py`](build_native.py) builds the Vosti driver separately
against the frozen crate. For the baselines,
[`sitecustomize.py`](hooks/sitecustomize.py) installs hooks only when
`VOSTI_ALIGNED_PHASE_RECORDS` is set. Missing installation or batch records
invalidate the trial. The adapters leave installed packages, kernels,
deployments and proofs unchanged.

Check each new adapter on GPU before using its measurements. Keep the
driver, build record, controller and serving source snapshots, inputs,
commands, logs, responses, batch records, telemetry and exit status in the
run directory. The supervisor stops on failure. Retry in a new directory.
