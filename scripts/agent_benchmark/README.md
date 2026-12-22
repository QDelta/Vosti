# SWE-bench Lite pilot

This pilot measures how often an agent resolves issues and how long it
takes. Model responses and tool actions shape later prompts, so two
engines can do different amounts of work on the same issue. Compare
task outcomes alongside request timings and token counts.

The runner uses mini-swe-agent 1.17.5 with its text-based Bash protocol.
It accepts a model, concurrency and serving modes. Modes run one at a
time on the selected GPU.

## Environment

Use a local Docker daemon and a separate Python 3.12 environment. From the
repository root, choose new paths outside the checkout.

```sh
export VOSTI_AGENT_ENV=/path/to/new/agent-env
uv venv --python 3.12 "$VOSTI_AGENT_ENV"
uv pip install --python "$VOSTI_AGENT_ENV/bin/python" \
  'mini-swe-agent==1.17.5' 'swebench==5.0.2' 'datasets==5.0.1' \
  'docker==7.2.0' 'PyYAML==6.0.3' 'httpx==0.28.1' \
  'transformers==5.8.0' 'pytest==9.1.1'
uv pip freeze --python "$VOSTI_AGENT_ENV/bin/python" > "$VOSTI_AGENT_ENV/requirements.txt"
git clone --branch v1.17.5 --depth 1 https://github.com/SWE-agent/mini-swe-agent.git /path/to/new/agent-source
"$VOSTI_AGENT_ENV/bin/python" -m scripts.agent_benchmark.prepare --help
"$VOSTI_AGENT_ENV/bin/python" -m pytest -q scripts/agent_benchmark/test_protocol.py
```

Keep `requirements.txt` with the run. Recreate the environment with
`uv pip sync --python ENV/bin/python requirements.txt`. Use the agent
interpreter for the pilot commands below. Model servers keep their
[own environments](../../docs/setup.md#optional-baseline-environments).

## Prepare the tasks

[`prepare.py`](prepare.py) records the upstream agent commit and configuration
and pins the SWE-bench Lite test split. It sorts issues by the SHA-256
digest of `seed:instance_id` and takes the requested count. Filtering by
difficulty happens before selection. The selection uses no model results.

Choose the model key and mode ID from a completed
[serving campaign](../serving_benchmark/README.md). Repeat `--mode` for
other modes. Image downloads can be large.

```sh
"$VOSTI_AGENT_ENV/bin/python" -m scripts.agent_benchmark.prepare \
  --agent-source /path/to/new/agent-source --output /path/to/pilot \
  --model gemma3-4b --mode vosti-padded-graph --seed 42 --count 10 --concurrency 1
"$VOSTI_AGENT_ENV/bin/python" -m scripts.agent_benchmark.images \
  --pilot /path/to/pilot
```

For an easier subset, add `--difficulty '<15 min fix>'`. To reuse a cached
split, pass `--dataset-arrow` with its exact `--revision`. Subsets can
overlap. `images --reuse-from OLD_PILOT` keeps image identities for shared
tasks. Retain the original artifacts.

### Budgets and isolation

| Limit | Pilot setting |
| --- | ---: |
| Model calls per task | 40 |
| Output tokens per call | 2,048 |
| Generated tokens per task | 16,384 |
| Task timeout | 30 minutes |
| Tool timeout | 60 seconds |
| Container resources | 2 CPUs, 8 GiB |

The pilot preserves the upstream prompts and enables EOS. Context overflow
ends the attempt. These budgets are specific to the pilot. Results are
unsuitable for leaderboard comparisons.

Give the agent only the problem statement and a clean base repository.
Keep hints, reference patches, evaluator tests and grades outside the
agent container. Disable host mounts, networking, GPU access and access
to the Docker socket. Use pinned images and identical resource limits
across modes. Grading and reference runs limit BLAS and OpenMP to two
threads to fit the CPU and process limits.

## Replay a qualified serving mode

Run one mode from the serving campaign against the prepared tasks.
Use a fresh output directory for each invocation.

```sh
"$VOSTI_AGENT_ENV/bin/python" -m scripts.agent_benchmark.campaign \
  --previous-pilot /path/to/pilot --serving-campaign /path/to/serving-campaign \
  --mode vosti-padded-graph --output /path/to/new-run
```

[`campaign.py`](campaign.py) reuses the issues, agent configuration, images
and concurrency. Override concurrency with `--concurrency`. The runner checks
source, packages, binaries, telemetry and Vosti deployment records. It
archives the harness, records the exact inputs and adjusts capacity flags
while preserving the selected attention backend and mode.

The campaign uses the checkpoint's default template. It checks that one
sample user prompt produces the same token IDs with the default settings
and with `enable_thinking=False`. This check covers only that prompt.
A separate warmup chat with a system message checks that the client and
server agree on the prompt token count.

Baseline launches
prepend a [text adapter](text_content.jinja) to the checkpoint's template.
Strings pass through unchanged. Arrays of text parts join without extra
separators. The adapter rejects other inputs and is checked against saved
prompt token IDs. The run stores both the adapter and the resulting template.
SGLang's `--skip-server-warmup` disables its built-in image request for
vision-language checkpoints. Initialization, CUDA graph capture and the
text warmup still run.

Inference finishes before official grading begins. Use a distinct grading
run ID for each mode to avoid reusing a grade for a different patch.

## Read the results

Report resolved tasks out of all attempts, including failed and exhausted
attempts. Report infrastructure errors separately and use affected runs
for diagnosis only. Retain wall time, resolved tasks per hour, request
latency, token and cache counts, trajectories, patches, server counters,
GPU telemetry and the harness archive with its execution lock.

- **Model calls.** Each record includes the request, client prompt tokens,
  timestamped server-sent events (including partial streams on error), raw
  output, finish reason and server usage. The action parser strips only
  terminal EOS strings from the checkpoint.
- **Tasks.** Records include tool timings, calls, summed model latency,
  wall time and the termination reason. Setup, warmup, patch extraction
  and grading fall outside task execution.
- **Modes.** Summaries use the model and concurrency in the plan. They
  include mean, median, p95 and maximum latency, token throughput and
  task throughput. Campaign time includes dispatch gaps and result writes.

Time to first token (TTFT) ends at the first nonempty text event. Time per
output token (TPOT) estimates the interval from first to last text divided
by the completion token count minus one. A single event can carry several
tokens. These client measurements include scheduling and transport.

Active request time counts overlapping intervals once. Summed request
latency counts them once per call and separates time to first text, text
generation, trailing stream completion and calls without visible text.
The rate estimates use summed intervals and count subsequent decode tokens
as completion tokens minus one per call. The report also gives output
tokens per active second and throughput over the entire campaign.
Unavailable cache counts stay unknown. Timed runs use no synchronizing
GPU profiler.

## Run several modes in the background

Repeat `--qualified-mode CAMPAIGN MODE` for each mode.

```sh
"$VOSTI_AGENT_ENV/bin/python" -m scripts.agent_benchmark.launch \
  --previous-pilot /path/to/pilot --output /path/to/new-comparison \
  --qualified-mode /path/to/serving-campaign vosti-padded-graph
```

The launcher records the detached supervisor's PID and start time. Logs
go directly to files, so closing the terminal or log viewer is safe. The
supervisor checks source hashes before each mode and records start and exit
status. The harness archive includes the shared process and timing helpers.

`complete.json` indicates that every mode finished and produced inference,
grading and report artifacts. On failure, inspect `failed.json`. Later
modes remain unrun. There is no automatic retry or resume.

## Tests

The standard CPU suite includes the launcher and timing regressions.

```sh
uv run --locked python -m pytest -q python/tests/test_agent_launch.py python/tests/test_benchmark_common.py
```

Run [`test_protocol.py`](test_protocol.py) with the optional agent environment
as shown in [Environment](#environment).
