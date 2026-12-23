# Gemma 3 4B on one GPU

This walkthrough runs Vosti's 784 logit comparisons and the Gemma 3 4B
workloads from Figures 5 and 6. It compares Vosti with vLLM in batch-invariant
mode using Triton attention. To measure Vosti alone, skip the vLLM
installation and add `--vosti-only` to each benchmark command.

Run the GPU experiments **on the Linux host** so the drivers can
detect competing processes by their host IDs. The [CPU checks](../../docs/artifact.md#basic-test)
and [September analysis](../september/README.md) work without a GPU.
We used Ubuntu 24.04, one H200 NVL with driver 590.48.01, Python
3.12, uv 0.12.4, PyTorch 2.13.0 with CUDA 13.0 and Triton 3.7.1.

Allow about 40 minutes for one pass after setup and model download.
This includes both engines, their warmups and the logit comparisons.
The timings below come from the December implementation at
[`667c0e2`](https://github.com/QDelta/Vosti/tree/667c0e2071c8808a1fb408aea87c61e036fcb842)
with the [benchmark script](benchmark.py) in this directory. This
branch adds the instructions, driver and a fix for interrupted
benchmark cleanup. The measured engine is unchanged. The
[September results](../september/README.md) use older code.

The checkpoint, both Python environments, compiled code and one set
of results total about 29 GiB if counted separately. Allow extra space
for downloads and compiler caches. To save space, uv can share files
between the two environments.

## Set up the checkout

Start from the root of a clean clone of `asplos27-ae`. If you ran the
Docker checks, use a separate clone of the same revision to keep the
build directories apart.
Install [the native prerequisites](../../docs/setup.md#prerequisites)
and keep the same shell for all steps. The GPU commands need Git,
Python 3.12, uv, Rust 1.97.1, a C/C++ toolchain and the NVIDIA driver.
Set `WORK` outside the checkout on a filesystem with room for results.

```bash
make setup
WORK=$(mktemp -d "$HOME/vosti-run.XXXXXXXX")
echo "$WORK"
export VOSTI_MODEL_ROOT="$WORK/models"
export VOSTI_BENCH_STACK="$WORK/stack"
export VOSTI_DEPLOYMENT_BUNDLE="$WORK/bundle"
export MODEL_PATH="$VOSTI_MODEL_ROOT/gemma-3-4b-it"
export PYO3_PYTHON="$PWD/.venv/bin/python"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false

cargo build --locked --release --features openai-server \
  --example verus_engine_gemma3 --example verus_server_gemma3
```

With an empty uv cache, `make setup` took 33 seconds and the Vosti
environment used 4.8 GiB. The release build took 16 seconds with cached
Rust dependencies and used about 0.5 GiB. Times exclude toolchain and
checkpoint downloads. Network speed affects setup time.

### Checkpoint

Use [Google's Gemma 3 4B instruction-tuned checkpoint](https://huggingface.co/google/gemma-3-4b-it).
Request access on the model page if necessary. Log in with an account
that has access, then download the [tested revision](https://huggingface.co/google/gemma-3-4b-it/tree/093f9f388b31de276ce2de164bdc2081324b9767).
The checkpoint occupies 8.05 GiB. Vosti uses the text model.

```bash
.venv/bin/hf auth login
.venv/bin/hf download google/gemma-3-4b-it \
  --revision 093f9f388b31de276ce2de164bdc2081324b9767 \
  --local-dir "$MODEL_PATH"
```

If you already have this checkpoint, set `VOSTI_MODEL_ROOT` to the
directory containing `gemma-3-4b-it` and set `MODEL_PATH` accordingly.
The workloads use synthetic inputs generated locally with this tokenizer.

### Select one idle GPU and prepare Vosti

Set `GPU` to the physical index of an idle device. The example assumes
the only GPU is device 0. Keep it exclusive for each experiment. Vosti
sees the selected device as `cuda:0`. The benchmark's `--gpu-index` takes
the physical index.

```bash
nvidia-smi
GPU=0
export CUDA_VISIBLE_DEVICES="$GPU" CUDA_DEVICE=cuda:0
.venv/bin/python scripts/prepare_deployment.py --family gemma3 "$MODEL_PATH" \
  --output "$VOSTI_DEPLOYMENT_BUNDLE"
make test-gpu FAMILY=gemma3
```

Preparation took 50 seconds and passed 300 backend probes. Look for
`[QUALIFIED]` and `[BACKEND PROBES]`. The device tests took 77 seconds
including the build. They exercise KV writes, engine execution and
causal masking, and compare Vosti with Transformers. The following
test checks for exact agreement between two Vosti executions.

## Logit comparisons (Table 1)

```bash
.venv/bin/python -m scripts.determinism_tests.native_report run \
  --checkpoint gemma3-4b --gpu-index "$GPU" \
  --worker-root "$PWD" --worker-python "$PWD/.venv/bin/python" \
  --binary "$PWD/target/release/examples/verus_engine_gemma3" \
  --deployment-bundle "$VOSTI_DEPLOYMENT_BUNDLE" --output "$WORK/report"
```

The [expanded suite](../../scripts/determinism_tests/README.md#expanded-report-suite)
starts with checks for graph padding, long prompts and cache reuse.
Follow `report/heartbeat.json` and `report/suite/progress.json` under
`$WORK`. In `report/complete.json`, expect `status` to be `pass` and
`equal`, `compared` and `expected` to agree for all four relations.

| Key | Variation | Exact matches |
| --- | --- | ---: |
| `batch` | Composition, position and fresh processes | 296/296 |
| `chunk` | Prefill chunk size | 90/90 |
| `pd` | Prefill versus decode at the same token history | 384/384 |
| `cache` | Cached versus recomputed prefixes | 14/14 |

All 784 pairs matched on the H200. The run took 18 minutes 35 seconds
and wrote 7.4 GiB, including the saved logits. The highest GPU memory
sample was 23.0 GiB.

Every element of each full logit row must agree bitwise. Report missing
or invalid comparisons separately. In `report/suite/summary.json`, the
cache cases with 15, 16 and 17 matching tokens reuse zero tokens because
a KV page holds 64. The longer cases exercise reuse of both prompt and
generated tokens.

### Recheck a saved run

This optional CPU check reads the saved logits and recomputes the
comparison counts. Run it before moving the output directory because
the report stores absolute paths.

```bash
.venv/bin/python - "$WORK/report" <<'PY'
import json
from pathlib import Path
import sys
from scripts.determinism_tests.report_audit import audit_row
from scripts.determinism_tests.report_plan import make_plan

root = Path(sys.argv[1])
inputs = json.loads((root / "inputs.json").read_text())
done = json.loads((root / "complete.json").read_text())
report = audit_row(root / "suite/summary.json", make_plan("gemma3-4b"), inputs["gpu"])
for key, counts in report["cells"].items():
    print(key, counts["status"], counts["equal"], "of", counts["expected"])
if report["cells"] != done["cells"] or done["status"] != "pass":
    raise SystemExit("Check the reported comparisons and cache observations")
PY
```

The check reread 1,241 selected rows in 45 seconds on our host. Expect
four passing results with the exact counts above.

## Performance

### Install the baseline

The [package list](vllm.txt) pins the September vLLM 0.28.0
environment. Keep it separate from Vosti. The commands below create
a new environment under `$WORK`.

```bash
uv venv --python 3.12 "$VOSTI_BENCH_STACK/vllm/.venv"
uv pip sync --strict --python "$VOSTI_BENCH_STACK/vllm/.venv/bin/python" \
  artifact/gemma3/vllm.txt
```

The vLLM environment used 7.7 GiB. Installing it after Vosti took
another 15 seconds with the same uv cache. The two environments can
share downloaded files.

The [benchmark script](benchmark.py) runs the two engines sequentially.
It sets `VLLM_BATCH_INVARIANT=1` and selects `TRITON_ATTN`. vLLM
uses a 90% GPU memory budget. Use a new output directory
for each run. Keep the GPU, model and software fixed. The servers
use local ports `18400 + GPU` for phases and `18300 + GPU` for sessions.

### Prefill and decode throughput (Figure 5)

```bash
.venv/bin/python -m scripts.serving_benchmark.aligned.build_native \
  --frozen "$PWD" --target-dir "$PWD/target" --output "$WORK/driver"
.venv/bin/python artifact/gemma3/benchmark.py phases \
  --gpu-index "$GPU" --native-build "$WORK/driver" --output "$WORK/phases"
```

The [phase driver](../../scripts/serving_benchmark/aligned/README.md)
uses a 1,024-token batch budget and 1,152 KV blocks for Vosti. It checks
a physical batch of four at each of five cached context lengths.
After two warmups it times five batches at each point. It divides
1,024 prefill or 508 decode tokens by the median duration. Results are
aggregate tokens per second. Read `phases/summary/REPORT.md` and
`phases/summary/measurements.csv`. With both engines, the audit checks
140 batches and reports 20 points.

### Session completion time (Figure 6)

```bash
.venv/bin/python artifact/gemma3/benchmark.py sessions \
  --gpu-index "$GPU" --output "$WORK/sessions"
```

The [session preset](../../scripts/serving_benchmark/README.md#multi-session-replay)
uses a saved arrival schedule and three warmup stages. One warmup
generates 5,952 tokens per session to cover the decode shapes, so setup
can take longer than the timed workload. Both servers then process four
six-turn sessions with 768 output tokens per turn. Vosti uses 1,024 KV
blocks as in the September run. Read `sessions/summary.json`.
Each session spans first dispatch through final completion, including
inter-turn delays. The reported time is the mean over four sessions.

Check `sessions/runs/<mode>/multi-session-replay.json` for three completed
warmups and 24 successful measured requests (18,432 output tokens). The
`server_cached_prompt_tokens` field records actual cache reuse on each
turn. In the September run both engines reused 8,192 tokens on the first
turn and 17,152, 18,176, 19,200, 20,224 and 21,248 on subsequent turns.
If these counts differ, report the change when comparing timings.

### Inspecting a run

The phase driver stores the final commands in
`phases/runs/gemma3-4b/<mode>/launch.json`. Session commands are in
`sessions/launches/`. In both cases, `runs/` holds server logs and
results. The telemetry files record GPU use. If another job starts on
the same GPU, the monitor can interrupt the run. To cancel a foreground
trial, press Ctrl+C once and give the worker time to stop the server.
Check `nvidia-smi` before retrying. Discard incomplete or contended
timings and use a fresh output directory on an idle device. Keep raw
outputs private if they contain model text, host information or other
users' process details.

## H200 reference measurements

We ran each experiment three times, with a fresh process for each mode
and the same inputs. Each pair used one idle H200 NVL. Other GPUs on the host
were shared. These results describe the December code. For the submitted
figures, see the [September data](../september/README.md).

**Throughput.** The table gives the median of three aggregate rates
in tokens per second. For each row of [phase-times.csv](phase-times.csv),
divide `tokens_per_batch` by the median of the five recorded batch
durations in seconds. Group rates by engine, phase and cached length.

| Cached tokens per request | Vosti prefill | vLLM prefill | Vosti decode | vLLM decode |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 28,014 | 43,230 | 790.0 | 306.3 |
| 4,096 | 25,532 | 24,971 | 630.0 | 241.8 |
| 8,192 | 24,686 | 21,387 | 606.6 | 226.1 |
| 12,288 | 23,978 | 18,230 | 582.3 | 212.2 |
| 16,384 | 23,195 | 18,536 | 559.2 | 200.0 |

**Session time.** In [session-times.csv](session-times.csv), average
`total_s` over the four sessions in each run. The median of those three
means was **43.62 s** for Vosti and **99.16 s** for vLLM, a
2.27× speedup. The timing excludes preparation and warmup.

**Variation.** The table shows the largest absolute percentage
difference between a run and its three-run median. For throughput,
we took the maximum over all five context lengths.

| Engine | Prefill | Decode | Session time |
| --- | ---: | ---: | ---: |
| Vosti | 1.3% | 1.3% | 8.6% |
| vLLM | 24.6% | 0.9% | 0.3% |

For a comparable H200 NVL, we suggest ±5% around the medians for Vosti
throughput and vLLM decode. For session time we suggest ±10% for Vosti
and ±5% for vLLM. The suggested ranges for vLLM prefill are ±10%, ±5%,
±10%, ±25% and ±15% in order of increasing context length.
At 12,288 cached tokens, for example, the three rates were 17,830,
18,230 and 22,713 tokens/s. We kept all completed runs.

For each point we rounded the largest deviation up to a multiple of
five percentage points, with a minimum of 5%. These ranges describe
three runs on one GPU. If a result falls outside them, check the
backend, GPU load and cache counts. Repeat the command with fresh
output directories and report the median and range. Other devices
can give different rates. Logit comparisons always require exact
agreement.

The [comparison script](compare.py) prints each median, minimum and maximum
from the two CSV files. It uses only the Python standard library. To
compare fresh results, pass either output directory or both. An asterisk
marks points outside the suggested range.

```bash
python3 artifact/gemma3/compare.py
python3 artifact/gemma3/compare.py --phases "$WORK/phases" --sessions "$WORK/sessions"
```

A paired run includes startup, warmup, both engines and the result
checks. We measured 6 min 19 s to 7 min 23 s for throughput and
8 min 18 s to 9 min 12 s for session time. During these experiments
GPU memory samples reached 20.9 GiB with Vosti and
126.5 GiB with vLLM. These observations reflect the
selected cache budgets. They are not minimum hardware requirements.
