# Testing determinism with raw logits

Each comparison uses the full vocabulary row from two executions of the
**same engine and configuration**. The tests record exact agreement and
whether the highest-ranked token changed. Copying logits to the CPU affects
timing. Use the [serving benchmarks](../serving_benchmark/README.md) for
performance.

| Suite | Use it for | Unit of coverage |
| --- | --- | --- |
| [Expanded report](#expanded-report-suite) | The paper's determinism table and additional Vosti rows | 784 pairs per checkpoint and mode, one seed |
| [Core matrix](#core-matrix) | Shorter tests across seven checkpoints and seven modes | Four relations per checkpoint, mode and seed |
| [Additional experiments](#additional-experiments) | Context boundaries, scheduling, generated prefixes and graph replay | Each plan defines its own cases and required observations |

Run commands from a [native checkout](../../docs/setup.md) with the project
environment in `.venv`. Set `VOSTI_MODEL_ROOT` to the directory containing
the [checkpoint folders](protocol.py). The default is `models/` in the
checkout. Replace example GPU indices with an idle physical device and
use fresh output paths outside the repository.

## Expanded report suite

The [plan](report_plan.py) uses seed `0x5EED2026`. The default table covers
Llama 3.1 8B and Gemma 3 4B in seven modes each. Vosti uses padded CUDA
graphs. vLLM uses default, batch-invariant FA3 and batch-invariant Triton.
SGLang uses default, deterministic FA3 and deterministic Triton. Record which
backend each default actually selects.

| Relation | Pairs | What [the suite](report_suite.py) compares |
| --- | ---: | --- |
| Batch | 296 | Different sizes, orders and companions against isolated requests, plus fresh-process checks |
| Chunk | 90 | Observed prefill chunks around page, budget, context and sliding-window boundaries |
| Prefill versus decode | 384 | Each generated prediction against teacher-forced prefill of the same history |
| Prefix reuse | 14 | Cold execution against partial and full hits, diverging suffixes and generated prefixes |

For a prediction `y[i]`, the teacher input is `prompt + y[:i]`. Each engine
supplies its own generated sequence. Donor and reuse requests share one
engine lifetime. A pass requires every pair to be present, valid, finite
and byte-identical. Record missing or invalid evidence separately from
numerical mismatches. Equal top tokens alone do not establish exact equality.

### Run one Vosti row

Use clean controller and worker checkouts, the worker binary and a [sealed deployment](../../docs/deployment.md).
The controller and worker revisions are recorded separately.

```bash
.venv/bin/python -m scripts.determinism_tests.native_report run \
  --checkpoint gemma3-4b --gpu-index 0 \
  --worker-root /path/to/worker \
  --worker-python /path/to/worker/.venv/bin/python \
  --binary /path/to/worker/target/release/examples/verus_engine_gemma3 \
  --deployment-bundle /path/to/gemma3-4b-bundle \
  --output /path/to/new-report
```

[`native_report.py`](native_report.py) first checks row mapping, capacity
at 32K tokens, padded graph replay and generated-prefix reuse. The default
768 cache blocks cover the largest eight-prompt batch and the long single
requests. `engine.multi_call` keeps the engine and CUDA graph state alive
between calls. Cold calls reclaim unused pages. Warm calls retain them.

- `run` accepts the seven core checkpoints plus Gemma 4 12B. It measures
  one Vosti row and leaves the default table unchanged.
- `prepare` builds deployments, checks the adapter and runs both default
  Vosti rows when the selected GPU is idle.
- `smoke` runs just the adapter and capacity checks on a default report
  checkpoint. Run each subcommand with `--help` for its inputs.

The run writes `inputs.json`, `smoke/`, `suite/` and `complete.json`.
The terminal reports progress every 30 seconds and logs completion or
failure. Retain the raw logits, prediction positions, scheduler and cache
observations, source and deployment identities, backend choices and GPU
telemetry.

### Baselines and audit

[`report_campaign.py`](report_campaign.py) runs selected rows using the
[baseline environments](../../docs/setup.md#optional-baseline-environments).
The smaller `expanded_suite.py --pilot` checks the SGLang FA3 harness.
`--request-identity-smoke` checks the mapping from requests to observations.

Correctness workers can share a GPU only when the run tracks the exact
worker group, fixes each worker's cache budget and measures enough free
memory. Unregistered jobs or leftover children invalidate the run. Use
an exclusive GPU for performance.

Recheck saved reports with the independent [audit](report_audit.py).

```bash
.venv/bin/python -m scripts.determinism_tests.report_audit \
  --campaign /path/to/campaign --output /path/to/new-audit.json
```

Repeat `--campaign` to combine distinct rows. The audit rejects duplicate
executed rows, rereads the bytes, checks descriptors, coverage and telemetry
hashes, and recalculates rank divergence. It relies on the original
instrumentation for scheduler and cache observations. Finite comparisons
cannot establish determinism for untested executions.

## Core matrix

[`matrix.py`](matrix.py) defaults to H200. Seven checkpoints, seven modes,
three seeds and four relations give **588 cells**. Five strict modes account
for 420 cells. The two engine-selected baseline modes account for 168
observational cells. The checkpoints are Llama 3.2 3B, Llama 3.1 8B,
Gemma 3 4B, 12B and 27B, Gemma 4 31B and Qwen3 8B.

Print the full plan or select the first 196 cells by seed. The other seeds
add 10,000 and 20,000 to the first.

```bash
.venv/bin/python -m scripts.determinism_tests.matrix --pretty
```

```bash
.venv/bin/python -m scripts.determinism_tests.matrix --hardware h200 --seed 0x5EED2026 --pretty
```

`--hardware` labels the campaign (`h200` or `a100`). Check it against the
recorded device name. `--gpu-index` selects the physical GPU, which the
worker sees as `cuda:0`. Check backend support before running the matrix,
especially for Gemma 4's 512-wide global heads. Explicit FA modes use FA3.
`run.py` also accepts `sglang-deterministic-fa4` outside the default plan.

### One suite

[`run.py`](run.py) executes all four relations for one hardware label,
model, mode and seed. Use the worker interpreter for that engine.

```bash
.venv/bin/python -m scripts.determinism_tests.run \
  --hardware h200 --gpu-index 2 \
  --model qwen3 --model-path /path/to/qwen3 \
  --execution-config sglang-deterministic-fa3 \
  --worker-python /path/to/sglang/.venv/bin/python \
  --output /path/to/new-result-directory
```

For Vosti, supply a binary and bundle from the same clean source revision
and hardware environment.

```bash
.venv/bin/python -m scripts.determinism_tests.run \
  --hardware h200 --gpu-index 2 \
  --model qwen3 --model-path /path/to/qwen3 \
  --execution-config vosti-padded-graph \
  --worker-python .venv/bin/python \
  --vosti-binary target/debug/examples/verus_engine_qwen3 \
  --deployment-bundle /path/to/new-qwen3-bundle \
  --output /path/to/new-vosti-result
```

Always pass `--model-path`. When changing families, update `--model`, the
checkpoint, binary and deployment together. Use `--seed INTEGER` for a
different reproducible input set.

### Relations and acceptance

Prompts start with the model's BOS token. Subsequent IDs come from a seeded
sample that excludes added and special tokens.

- Each isolated batch reference gets a fresh engine.
- The 1,089-token chunk prompt exceeds all four budgets (64, 128, 256 and
  512), so every execution must chunk the prompt.
- Prefill and decode use the same prediction history.
- A cold donor and a warm request share a cache-enabled engine. The warm
  request must report positive reuse.

[Test hooks](hooks/sitecustomize.py) install the Vosti and SGLang observers
at process startup without changing installed packages. vLLM uses its
`raw_logits` mode. Strict comparisons require matching shapes and dtypes,
finite values and identical bits across the full row represented losslessly
as float32. Observational modes retain the same diagnostics. This test
can exceed a baseline's documented guarantee.

### Full campaign

[`campaign.py`](campaign.py) runs 147 suites sequentially on H200. Use a
clean, frozen checkout and a stack containing `vosti/.venv`, `vllm/.venv`
and `sglang/.venv`. The runner prepares fresh Vosti deployments and saves
package versions, commits, commands, statuses, unrun cells and rank analysis.

```bash
.venv/bin/python -m scripts.determinism_tests.campaign \
  --stack-root /path/to/common-stack --gpu-index 3 \
  --output /path/to/results/new-campaign
```

The runner waits for an idle GPU. Numerical mismatches let other cells
proceed. Worker, configuration and telemetry failures stop the campaign.
`--resume` requires unchanged source, packages, inputs and configuration.
It reuses a completed execution only with matching telemetry and keeps new
attempts separate. Preserve the original backend labels and evidence.

To continue after inspecting an error, pass `--defer-case CHECKPOINT/MODE`,
`--defer-reason 'explanation'` and `--defer-evidence /path/to/failure.log`.
Repeat `--defer-case` for each affected pair. Deferred cases stay unrun.
Unresolved cases produce `partial.json` instead of `complete.json`.

## Additional experiments

These commands write plans only. The core campaign does not run them.

```bash
.venv/bin/python -m scripts.determinism_tests.context_relations \
  --profile long-context --matrix --output /path/to/new-long-plan.json
.venv/bin/python -m scripts.determinism_tests.context_relations \
  --profile window-boundary --matrix --output /path/to/new-window-plan.json
.venv/bin/python -m scripts.determinism_tests.schedule_stress \
  --matrix --output /path/to/new-schedule-plan.json
```

| Plan | Cases with the current checkpoint configs | Relations per case |
| --- | ---: | ---: |
| Long context | 294 (seven checkpoints, two lengths, seven modes, three seeds) | 2 |
| Window boundary | 252 (four applicable checkpoints, three lengths, seven modes, three seeds) | 2 |
| Vosti scheduling | 21 (seven checkpoints, three seeds) | 4 |

### Context lengths

[`context_relations.py`](context_relations.py) checks chunking and prefix
reuse at 8K and 32K tokens with budgets of 512, 2,048 and 4,096. The window
profile reads the configured sliding window and tests one token below,
at and one above that length with budgets of 64, 256 and 512.

Each execution retains the prediction at the final prompt token. Check
for a cold miss in a fresh engine and positive reuse in the engine shared
by the donor and warm request. Missing observations invalidate the test.
The comparison checks determinism around the window boundary. It cannot
establish that the attention mask is correct.

For one case, supply profile, length, family, model path, mode, worker
Python, GPU, seed and output. Vosti also needs a binary and bundle.
`--worker-root` sets the subprocess working directory and import paths.
The pool capacity varies with context length. The page size stays fixed.

### Scheduling and graph replay

[`schedule_stress.py`](schedule_stress.py) compares eight fresh singleton
references with queued batches, staggered arrivals, memory pressure and
padded graph replay. It checks generated IDs and the bits of the final
prediction logits. To run a case, pass `--checkpoint` and the worker,
binary, deployment, GPU, seed and output options from `--help`.

| Input | Setting |
| --- | --- |
| Prompt lengths | 17, 63, 64, 65, 127, 129, 257, 385 |
| Output length | 16 tokens per request |
| Nonreference limits | Four active sequences, 128 tokens per step |
| Staggered arrival steps | 0, 0, 2, 4, 8, 12, 16, 20 |
| Cache capacity | 128 blocks, reduced to 32 under pressure |
| Padded case | Prime a four-request graph before warmup |

`engine.trace_steps=true` records request IDs in row order, emitted tokens
(null on a chunk-only row) and cache observations. [`step_trace.py`](step_trace.py)
matches these records to logit rows by step and request as batches change.
Use a matching instrumented binary and qualified deployment. Core runs
leave this trace disabled.

`arrival_steps` gives one nonnegative engine step per prompt. The optional
third TSV column defaults to zero. The engine submits requests before the
specified step. These step numbers have no wall-clock rate. The trace must
show the declared arrivals, overlap with unfinished generation, actual
removal or replacement of a registered prefix page under pressure and
the required graph replays. Prefix snapshots include physical IDs, tokens
and provenance. Missing or inconsistent observations invalidate the case.

For a shorter test, [`native_cover_smoke.py`](native_cover_smoke.py) checks
two covered decode steps and six full-vocabulary pairs. Supply a checkpoint,
clean worker root, Python interpreter, binary, bundle, GPU and new output
directory.

### Generated-prefix qualification

Add `--generated-prefix-only` to the Vosti `run` command to replace the four
core relations with a generated-KV test. It starts three engine instances.

1. Generate 128 tokens from a seeded 1,024-token prompt.
2. Run a cold follow-up on that entire history plus a seeded 65-token suffix.
3. Repeat the donor and follow-up together so the latter can reuse the cache.

Each instance first runs two 1,280-token prompts with four outputs each
to capture a graph that can cover the singleton requests. Primer rows have
a separate phase and the cache remains live. The cold calls must still
miss. Each follow-up requests two outputs. The test compares the full row
predicting the first, before follow-up decode.

The last sampled donor token has no KV entry yet. Rounding `1,024 + 128 - 1`
down to a whole 64-token page gives **1,088 cached tokens**. Require that
exact hit count, observed padded replay, equal donor IDs and byte-identical
donor and follow-up rows across the corresponding instances.

## External model reference

After a strict Vosti core run, compare the retained rows with Transformers
on the same checkpoint.

```bash
CUDA_VISIBLE_DEVICES=2 CUDA_DEVICE=cuda:0 \
  .venv/bin/python scripts/checks/reference_suite.py \
  /path/to/strict-suite/summary.json \
  --model /path/to/model \
  --output /path/to/new-reference-report.json \
  --min-reference-margin 0.1 \
  --max-logit-abs-error 0.5
```

The [checker](../checks/reference_suite.py) verifies the required executions,
source and deployment agreement, input and artifact hashes, telemetry,
cache reuse and byte equality of the paired rows before evaluating the 11
unique contexts. It requires a clean checkout, hashes each checkpoint shard
and writes to a new output file.

For a fresh multistep comparison of logits and KV values, use the
[family-independent checker](../checks/reference.py). Substitute the
matching family, checkpoint and bundle.

```bash
CUDA_VISIBLE_DEVICES=2 CUDA_DEVICE=cuda:0 \
MODEL_PATH=/path/to/model \
VOSTI_DEPLOYMENT_BUNDLE=/path/to/matching-bundle \
  .venv/bin/python scripts/checks/reference.py llama3 \
  --max-tokens 8 --check-kv \
  --min-reference-margin 0.5 \
  --max-logit-abs-error 0.5 --max-kv-abs-error 0.5 \
  --output /path/to/new-reference-report.json
```

Both checks provide empirical evidence. Neither adds a premise to the
engine theorem.

## Ranked-logit divergence

[`rank_divergence.py`](rank_divergence.py) checks each raw row against its
recorded SHA-256 digest. It sorts by descending float32 logit, breaking ties
by ascending token ID. It reports the first one-based rank where the ID or
logit differs, distinguishing `logit_only`, `token_only` and `token_and_logit`.
It also flags top-token changes and ties. Ranking requires no softmax.

```bash
.venv/bin/python -m scripts.determinism_tests.rank_divergence \
  --summary run=/path/to/retained/summary.json \
  --output /path/to/new-ranked-logit-result.json
```
