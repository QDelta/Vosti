# HTTP serving benchmarks

The client sends raw prompts to the OpenAI-compatible `/v1/completions`
endpoint and measures the response stream. Choose the workload that
matches the question.

| Question | Workload |
| --- | --- |
| How long does a session take in the paper's experiment? | [Four sessions of six turns](#multi-session-replay) |
| How do prompt size and concurrency affect client latency? | [HTTP phase measurements](#token-counted-phase-measurements) |
| How fast is prefill or decode in a known physical batch? | [Controlled phases](aligned/README.md) |
| How does serving respond to natural prompts? | [ShareGPT](#sharegpt-client-and-timing) |
| How do answer length and arrival rate affect later turns? | [Custom sessions](#synthetic-multi-turn-sessions) |

Run from the repository root. For native comparisons, set up the
[engine environments](../../docs/setup.md#optional-baseline-environments)
and set `VOSTI_MODEL_ROOT` to the parent of the checkpoint directories.
Use a fresh output path outside the checkout, an idle GPU and a fresh
server for each experiment. Disable determinism-suite logit observers
during timing.

## Multi-session replay

For Figure 6, the [Gemma 3 example](../../artifact/gemma3/README.md#session-completion-time-figure-6)
uses the September pool size of 1,024 KV blocks. The general Vosti
launcher below defaults to 2,560.

The [session preset](multi_session_replay.py) prepares one workload and
arrival schedule for all selected modes. This command writes the inputs
and launch plans on CPU. It starts no servers.

```sh
uv run --locked python scripts/serving_benchmark/prepare.py multi-session-replay \
  --checkpoint gemma3-4b --stack-root /path/to/engine-stack --gpu-index 3 \
  --mode vosti-padded-graph --mode vllm-invariant-flash-attn \
  --mode sglang-deterministic-fa3 --seed 42 --output /path/to/new-replay
```

Each of four sessions has six turns. The initial prompt contains 8,193
shared tokens and 8,192 session-specific tokens. Follow-ups append 256
tokens including the separator. Every turn requests 768 output tokens.
Each engine's generated text becomes part of its next prompt, so later
token counts can differ.

The saved Poisson schedule targets two requests per second. Each follow-up
must also wait for the preceding response and a 0.5-second think delay.
This can lower the observed request rate.

The same server runs three warmup stages before measurement.

1. A separate prompt generates one token to populate the decode cache.
2. Four sessions each generate 5,952 tokens to exercise decode shapes.
3. An 8,197-token prompt populates the shared prefix for measurement.

Measure actual hits. Page boundaries and recomputation can reduce reuse.
The [campaign runner](#server-trials-and-campaigns) can execute the plan.
Check support for the selected checkpoint and backend before interpreting
any result.

### Replay against a running server

For a direct replay, start the [artifact server](../../docs/artifact.md#start-the-server)
with Gemma 3 4B mounted under `/models`, four sequences, a 32K context
limit and port 8000. Run the following in the second container shell.
The plan mentions `/results/stack`, but this path need not exist for a
client-only replay.

```sh
uv run --locked python scripts/serving_benchmark/prepare.py multi-session-replay \
  --checkpoint gemma3-4b --stack-root /results/stack --gpu-index 0 \
  --mode vosti-padded-graph --seed 42 --output /results/replay-inputs
uv run --locked python scripts/serving_benchmark/multi_turn.py run \
  --tokenizer /models/gemma-3-4b-it \
  --workload /results/replay-inputs/measured.json \
  --warmup-workload /results/replay-inputs/decode-donor.json \
  --warmup-workload /results/replay-inputs/decode-warmup.json \
  --warmup-workload /results/replay-inputs/prefix-warmup.json \
  --arrival-trace /results/replay-inputs/arrivals.json --stagger-seconds 0 \
  --base-url http://127.0.0.1:8000 --model gemma3-4b \
  --engine-label vosti-padded-graph --concurrency 4 --context-limit 32768 \
  --output /results/replay-result.json
```

Expect 24 successful measured requests after warmup. Add `--validate-only`
to the `run` command to check the tokenizer, workloads and trace without
sending requests. Reuse the files on each baseline with the matching
endpoint, model and label and a new result path.

Direct replay saves client observations. Record server versions, launch
settings, deployment, actual backend, GPU and contention separately.
The `--engine-label` value identifies the intended mode. Confirm the
backend in the startup log.

## Reading the metrics

The [HTTP client](run.py) starts each timer just before sending the request
and stops it when the stream completes. This includes transport, queueing,
server tokenization, model execution and detokenization. It excludes
dataset loading, client tokenization, request construction and time waiting
to send.

| Metric | How the client measures it |
| --- | --- |
| Time to first token (TTFT) | Send start to the first stream event with nonempty text or token IDs |
| Time per output token (TPOT) | Time from the first output event through stream completion divided by the completion token count minus one, for at least two tokens |
| Inter-event latency | Time between consecutive output events |
| Scheduling lag | Delay between the offered arrival and the actual send |
| Token throughput | Total counted tokens divided by the workload's measured duration |

An event can combine several tokens. Final usage supplies completion counts.
Server-reported token IDs are supplemental. A response containing only
skipped special tokens can have valid usage and no observable first output.
In that case TTFT and TPOT remain unknown. Report observation coverage.

**Cache reuse.** Vosti snapshots each request's initially reused full
KV pages immediately after scheduling, before execution or commit can
remove them. The HTTP wrapper and native benchmark keep the first snapshot,
including for partial prefill or first-step completion. Later chunks cannot
add self-reuse to this count. Scheduling and model execution never consume
the snapshot.

For streaming, request `stream_options.include_usage`. The server reports
`usage.prompt_tokens_details.cached_tokens`. Zero means an observed cold
allocation. Missing counts remain unknown. The cached fraction weights
requests by prompt tokens and includes only those with observed counts.
Report coverage alongside the fraction.

**Comparing runs.** Keep actual input and output counts, observed cache
hits, latency distributions and server logs. Vosti's `/metrics` snapshots
include the bundle digest, CUDA graph counters, engine steps and peak and
overlap counts. They can show whether requests actually overlapped.
Check compilation and graph capture during measurement, since a finite
warmup may miss some shapes.

## Synthetic multi-turn sessions

The [multi-turn client](multi_turn.py) follows the configurable prefix,
input and output lengths used by vLLM's multi-turn generator. It uses
synthetic text and no live tools. For task outcomes, see the
[SWE-bench Lite pilot](../agent_benchmark/README.md).

### Closed-loop sessions

Prepare once per tokenizer and share the file across engines. A short
two-session, two-turn run is useful for checking compatibility before
trying this larger example.

```bash
.venv/bin/python scripts/serving_benchmark/multi_turn.py prepare \
  --tokenizer /path/to/models/Llama-3.2-3B \
  --sessions 16 --turns 4 --initial-tokens 8192 \
  --suffix-tokens 256 --output-tokens 1024 --think-seconds 0.5 \
  --seed 42 --output /path/to/results/multi-turn/llama3-3b-workload.json
```

The initial length includes tokenizer special tokens. This example uses
distinct initial text without a deliberate shared prefix. The suffix
budget excludes the two separating newlines by default. Add
`--suffix-includes-separator` to count them inside the budget. The
generator checks token lengths locally with a seeded random generator.

Start a server configured for the required context limit. A 2,048-token
limit is too small for this example. To check inputs offline, append
`--validate-only`.

```bash
.venv/bin/python scripts/serving_benchmark/multi_turn.py run \
  --tokenizer /path/to/models/Llama-3.2-3B \
  --workload /path/to/results/multi-turn/llama3-3b-workload.json \
  --base-url http://127.0.0.1:8000 --model llama3-3b \
  --engine-label vosti-padded-graph \
  --concurrency 4 --context-limit 16384 --stagger-seconds 0.1 \
  --output /path/to/results/multi-turn/vosti-c4.json
```

Concurrency limits active sessions. Each client lane handles a fixed subset
of sessions with at most one outstanding turn per session. After a response
and the think delay, the client appends the actual answer and next suffix to
the previous prompt. A free lane moves to its next assigned session.

A failure or context overflow stops that session. The client retains failed
and unattempted turns and lets other sessions finish. It never truncates,
retries or substitutes an answer. Missing usage, short output, invalid
cache counts or disagreement on prompt length fail the turn.

Compare setup, warmup and actual per-turn token counts before comparing
timings.

```bash
.venv/bin/python scripts/serving_benchmark/multi_turn.py compare \
  --left /path/to/results/multi-turn/vosti-c4.json \
  --right /path/to/results/multi-turn/vllm-c4.json \
  --output /path/to/results/multi-turn/comparison-c4.json
```

The result includes generated text, available output IDs, prompt and token
ID hashes, nominal and actual context lengths, retokenized output lengths
and retained input prefixes. Retokenization can change token boundaries.
Treat results as potentially sensitive when using your own prompts.

Separate first and follow-up turns. Their position alone cannot identify
cache misses or hits. Throughput for every subset uses the full workload
duration, including think time, client processing and drain. A sample of
16 sessions is too small for reliable extreme-tail estimates.

### Saved arrivals

To compare offered rates, save the schedule once and replay it alongside
the workload. The sample rate below is illustrative.

```sh
.venv/bin/python -m scripts.serving_benchmark.multi_turn prepare-trace \
  --workload /path/to/measured-workload.json --request-rate 2 \
  --arrival-process poisson --arrival-seed 42 --output /path/to/arrivals.json
.venv/bin/python -m scripts.serving_benchmark.multi_turn run \
  --tokenizer /path/to/checkpoint --model served-name --engine-label vosti-padded-graph \
  --base-url http://127.0.0.1:8000 --workload /path/to/measured-workload.json \
  --warmup-workload /path/to/disjoint-warmup.json --arrival-trace /path/to/arrivals.json \
  --concurrency 8 --stagger-seconds 0 --context-limit 40960 --output /path/to/result.json
```

The trace stores each session, turn and offered offset, the process,
rate and seed, and digests of the workload and trace. All first turns
come before second turns in the offered order, and so on. The first
offset is zero. Poisson intervals have mean `1 / request_rate`. The client
rejects damaged or mismatched traces and conflicting flags before sending.

The earliest dispatch is the later of the offered deadline and the
preceding response completion plus think time. Results preserve actual
sends, completions, causal delays, scheduling lag and time from offered
arrival to completion. Only the offered schedule is reproducible.

To generate a trace during the run, use `--request-rate QPS`,
`--arrival-process poisson`, `--arrival-seed SEED` and `--stagger-seconds 0`.
Set `--concurrency` to at least the number of sessions. The server's
sequence limit is independent. Omitting both rate and trace selects
closed-loop execution. Warmup always runs closed-loop.

### Warmup

Use `--warmup-workload PATH` with a different seed and the intended warmup
lengths. Repeat the option for ordered stages. The client validates all
workloads before sending. Identical initial prompts between measured and
warmup inputs are invalid, though partial prefixes can still overlap.
The client neither flushes the cache nor forces compilation or graph capture.

The result retains each stage's workload digest, requests, timings and
errors under `warmup` or `warmup_stages`. Warmup time is excluded. Failure
skips the remaining stages and measurement and leaves measured throughput
unknown. The client captures metrics before warmup, before measurement and
afterward. Replaying the measured file on a live server can warm its
initial prefixes.

## Preparation commands

Use `uv run --locked python scripts/serving_benchmark/prepare.py PRESET --help`
for [preset options](prepare.py). All seven presets write files only.
They require a new output directory.

| Preset | Output |
| --- | --- |
| `pilot` | Short session trial, optionally with three small phase tests or a saved job list |
| `multi-session-replay` | Four-session replay with ordered warmup and saved arrivals |
| `multi-workloads` | Measured and warmup session workloads shared by all modes |
| `phase-workloads` | Cold prefill, decode and cached extension workloads |
| `multi-trials` | Session server plans, optionally using calibrated rates |
| `phase-trials` | One server trial per checkpoint and mode |
| `capacity-trials` | Separate checks near the context limit |

### Short pilot

`pilot` defaults to four sessions, three turns, an 8K initial context,
a 128-token suffix, 256 output tokens and 0.5 requests per second.
Warmup uses the same lengths with a distinct seed. For longer decode,
`--turns 12 --output-tokens 512 --request-rate 0.4` brings the nominal
context close to the 16K limit. Neither rate estimates capacity.

Default modes are Vosti, vLLM invariant FA3 and SGLang deterministic FA3.
For Gemma 4, choose `--checkpoint gemma4-31b` and explicit supported modes.
Its 512-wide global heads prevent all-FA3 execution on H200.

- `vllm-invariant-fa3-local-triton-global` uses FA3 for `sliding_window`
  groups and Triton for `full_attention` groups.
- `vllm-invariant-auto` enables batch invariance and lets vLLM select
  attention. These two serving variants leave the determinism matrix
  unchanged.
- `vllm-fast-auto` and `sglang-fast-auto` leave attention unpinned.

`--phase-screen` adds three small jobs to a new pilot. To rerun only Vosti
on an existing pilot, use `--mode vosti-padded-graph` and
`--replay-jobs /path/to/previous/plan/jobs.json` with the same checkpoint
and stack and a new output path. This reuses the saved workloads and
offsets. The new campaign records its own source. Use `multi_turn compare`
to check the results.

## Broader matrix

The [matrix](matrix.py) includes six checkpoints. Gemma 3 contributes
4B, 12B and 27B. The others are Gemma 4 31B, Llama 3.2 3B and Llama 3.1 8B.
The plan lists seven modes and three repetitions. Some backend combinations
may be unsupported.

```sh
.venv/bin/python -m scripts.serving_benchmark.matrix --output /path/to/new-plan.json
.venv/bin/python -m scripts.serving_benchmark.prepare multi-workloads \
  --output /path/to/new-workloads
```

Each session workload pairs 8K initial tokens with 512 outputs per turn,
or 32K with 1,024. Eight measured sessions and four warmup sessions have
four turns each, a 128-token suffix including the separator and a
0.5-second think delay. Reuse each workload pair across modes. The
closed-loop runs use concurrency one and four.

### Calibrate a common rate

The plan leaves light and moderate rates unset until the concurrency-four
pilot has run. [`calibrate_rates.py`](calibrate_rates.py) needs each
checkpoint, mode, context and repetition. It checks warmup, completion,
positive follow-up reuse and matching telemetry.

```sh
.venv/bin/python -m scripts.serving_benchmark.calibrate_rates \
  --pilots /path/to/pilots.json --output /path/to/new-rates.json
```

For each model, take the median throughput of three repetitions for each
mode and context. The lowest median sets the reference. All engines use
50% of that rate for light load and 80% for moderate load. The reference
applies to this finite workload. Saturation capacity can differ.

Pass `--rates /path/to/new-rates.json` to `prepare.py multi-trials`.
It writes one trace per checkpoint, context, load and repetition using
arrival seed `42 + repetition`. Workload seeds are independent. Each
result embeds the shared trace.

For unavailable modes, give calibration and the campaign the same
`--exclusions exclusions.json` mapping from `checkpoint/mode` to the
reason. Missing data for any other pair stops calibration.

## Token-counted phase measurements

[`phases.py`](phases.py) measures streaming HTTP requests at concurrency
one and four. These are the 20 settings per checkpoint and repetition.

| Phase | Context or cached prefix | New prompt tokens | Requested outputs |
| --- | --- | --- | ---: |
| Cold prefill | 0 | 512, 2K or 8K | 1 |
| Decode | 1K, 8K or 32K initial tokens | Included in the initial prompt | 256 |
| Cached extension | 8K or 32K cached | 128 or 1K | 1 |

Each of six checkpoints has 20 settings and three repetitions. The seven
modes share the resulting 360 manifests. The planner groups the 2,520
measurements into 42 server trials and writes `plan.json`. Both preparation
commands run on CPU.

```sh
.venv/bin/python -m scripts.serving_benchmark.prepare phase-workloads \
  --output /path/to/new/phase-workloads
.venv/bin/python -m scripts.serving_benchmark.prepare phase-trials \
  --workloads /path/to/new/phase-workloads --stack-root /path/to/engine-stack \
  --output /path/to/new/phase-trials
```

To replay a single manifest against a running server, supply its tokenizer,
served model name and context limit.

```sh
.venv/bin/python -m scripts.serving_benchmark.phases run \
  --tokenizer /path/to/checkpoint --workload /path/to/phase-workload.json \
  --model served-name --engine-label vosti-padded-graph \
  --base-url http://127.0.0.1:8000 --context-limit 40960 \
  --output /path/to/new/result.json
```

Each manifest has one disjoint warmup batch and four measured batches.
A cached extension first populates the prefix on the same server. Those
donor calls are untimed and any failure stops measurement. The client
checks token round trips, unchanged donor prefixes and server usage
against both input and requested output counts.

Compare observed cached and uncached lengths. Page boundaries, final-logit
recomputation and eviction can lower reuse. An unexpected hit invalidates
a cold measurement. Phase throughput divides tokens by the sum of measured
batch durations, excluding warmup, donors and gaps. It describes these
batches only. For physical batch timing, use the
[aligned adapter](aligned/README.md).

## Server trials and campaigns

[`server_config.py`](server_config.py) sets the serving limits and mode
switches. Vosti uses a sealed bundle and CUDA graphs with padding.
vLLM and SGLang enable per-request cache reports. SGLang uses its decode
graph option. The performance environment removes inherited engine
overrides and logit hooks. Confirm final settings in the server logs.

Run [`server_trial.py`](server_trial.py) with `--spec launch.json`,
`--jobs jobs.json` and `--output NEW_DIRECTORY` to run a list of jobs on
one server. Add `--validate-only` to check the tokenizer, token counts and
cross-job prefix separation before launching. Use unique job IDs. Phase
jobs supply a workload. Session jobs add warmup and concurrency, and
scheduled jobs include the arrival trace. The trial saves server logs,
client results and snapshots of `/server_info`, `/metrics` and `/v1/models`.
For a standalone trial, wrap the command in the
[GPU monitor](../common/gpu_monitor.py) to check contention throughout.
To cancel a monitored trial, press Ctrl+C in the foreground terminal
or send SIGTERM to the monitor. It asks the worker to stop its server
and waits for the worker to exit. Discard interrupted runs.

Use `--root` to bind trial plans to a separate frozen serving checkout.
Run the controller from frozen sources too. The [campaign](campaign.py)
checks source, packages, binaries, workloads and traces, qualifies Vosti
bundles and monitors each trial.

```sh
.venv/bin/python -m scripts.serving_benchmark.campaign \
  --root /path/to/frozen --stack-root /path/to/stack --build /path/to/build \
  --plan /path/to/capacity/plan.json --plan /path/to/phase-trials/plan.json \
  --output /path/to/new-campaign
```

Plans run in the order supplied. The capacity preset tests four concurrent
requests with 40,704 inputs and 256 outputs each, using one warmup batch
and one probe batch. These checks are separate from measured repetitions.

`--resume` rechecks completed evidence. It requires unchanged sources and
uses fresh servers and output directories for retries. A measurement error
stops the campaign. Excluded cases remain unrun and yield `partial.json`.
Completion covers only the supplied plans. Sequence independent campaigns
in the shell or scheduler.

## ShareGPT client and timing

Prepare disjoint measured and warmup files from a local ShareGPT download.

```bash
.venv/bin/python scripts/serving_benchmark/workloads/sharegpt.py \
  --dataset /path/to/ShareGPT_V3_unfiltered_cleaned_split.json \
  --tokenizer-path /path/to/models/Llama-3.2-3B \
  --output-dir /path/to/results/serving/workloads/llama3-3b \
  --requests 128
```

The generator writes natural prompts and prefix-sharing pairs. In each
pair, a donor precedes a different continuation of the same initial
prompt. The default measured and warmup seeds are 42 and 43.

Start a Vosti server with a matching [deployment bundle](../../docs/deployment.md)
on your selected GPU. The example uses device 0.

```bash
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE=cuda:0 \
MODEL_PATH=/path/to/models/Llama-3.2-3B \
VOSTI_DEPLOYMENT_BUNDLE=/path/to/bundle \
VOSTI_SERVED_MODEL_NAME=llama3-3b \
VOSTI_CUDA_GRAPH=1 VOSTI_NUM_BLOCKS=4096 \
  uv run --locked python scripts/launch.py --kind server --family llama3
```

In a second shell, run the client against the server.

```bash
workloads=/path/to/results/serving/workloads/llama3-3b
.venv/bin/python scripts/serving_benchmark/run.py \
  --base-url http://127.0.0.1:8000 \
  --engine-label vosti-padded-graph --model llama3-3b \
  --tokenizer /path/to/models/Llama-3.2-3B \
  --workload "$workloads/sharegpt_seed42.json" \
  --warmup-workload "$workloads/sharegpt_seed43_warmup.json" \
  --request-rate 2 --output /path/to/results/serving/result.json
```

Use the same workload, tokenizer, endpoint type, arrival seed, process and
rate for every engine. Greedy sampling and `ignore_eos=true` request fixed
output lengths. The client retains each request and reports throughput in
requests and tokens per second. It summarizes latency, TTFT, TPOT, event
intervals and scheduling lag with mean, p50, p90 and p99. Existing results
are never overwritten.

## Diagnostic decode profiling

[`profile_decode.py`](profile_decode.py) runs a Vosti server under Nsight
Systems. After two warmup batches it traces a short decode batch with a
repeated prefix at CUDA graph node granularity. A new capture in that
interval invalidates the profile. The bundle must match the model,
kernel and support sources, and environment.

```sh
.venv/bin/python scripts/common/gpu_monitor.py \
  --gpu-index 3 --output /path/to/new-telemetry.json -- \
  .venv/bin/python -m scripts.serving_benchmark.profile_decode \
  --spec /path/to/native-launch.json --workload /path/to/measured.json \
  --deployment-bundle /path/to/fresh-qualified-bundle \
  --concurrency 4 --tokens 256 --output /path/to/new-profile
nsys stats --report cuda_gpu_kern_sum,cuda_api_sum /path/to/new-profile/decode.nsys-rep
```

Local edits are allowed for diagnosis. The report sets `source` for a
clean checkout and records `base_revision` and `dirty` when Git metadata
is available. Keep published measurements tied to frozen sources.

Tracing affects timing. CUDA API duration can include GPU waits. Confirm
changes in uninstrumented serving runs. The [offline kernel benchmarks](../../kernels/README.md#offline-tuning)
measure fixed shapes and sample row consistency without changing deployed
selectors.
