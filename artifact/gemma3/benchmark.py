"""Measure the Gemma 3 4B rows of Figures 5 and 6 on a single idle GPU."""

import argparse
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from scripts.determinism_tests.protocol import CHECKPOINTS
from scripts.serving_benchmark.campaign import inspect_trial, read, source_identity
from scripts.serving_benchmark.server_config import (
    PERFORMANCE_EXECUTION_CONFIGS, ServerSettings, server_spec,
)
from scripts.serving_benchmark.multi_turn import write_new

MODEL = "gemma3-4b"
VOSTI = "vosti-padded-graph"
VLLM = "vllm-invariant-triton-attn"


def run(module, *args):
    subprocess.run([sys.executable, "-m", "scripts." + module, *map(str, args)], check=True)


def phases(out, gpu, modes, stack, bundle, build):
    """Give the controlled-phase driver one qualified launch per mode."""
    checkpoint = next(c for c in CHECKPOINTS if c.key == MODEL)
    for key in modes:
        mode = next(m for m in PERFORMANCE_EXECUTION_CONFIGS if m.key == key)
        spec = server_spec(root=ROOT, stack=stack, checkpoint=checkpoint, mode=mode,
                           settings=ServerSettings(gpu_index=gpu), cache=out / "cache" / key,
                           build=ROOT / "target", bundle=bundle)
        # aligned.campaign sets the phase batch budget and 1,152-page pool.
        spec["benchmark_frozen_root"] = str(ROOT)
        write_new(out / "launches" / MODEL / key / "launch.json", spec)
    run("serving_benchmark.aligned.campaign", "--models", MODEL, "--gpus", gpu,
        "--native-build", build, "--launches", out / "launches", "--output", out / "runs")
    run("serving_benchmark.aligned.audit", out / "runs", "--output", out / "summary")
    print((out / "summary/REPORT.md").read_text())


def session_times(result):
    """Time from first dispatch to last completion, including delays between turns."""
    if not result["complete"] or result["session_failures"]:
        raise ValueError("Incomplete session replay")
    groups = {}
    for row in result["requests"]:
        if not row["success"] or row["output_tokens"] != 768:
            raise ValueError("Expected 768 output tokens per successful request")
        if row["prompt_tokens"] != 16385 + row["turn"] * (768 + 256):
            raise ValueError("Unexpected prompt length")
        groups.setdefault(row["session_id"], []).append(row)
    if len(groups) != 4:
        raise ValueError("Expected four sessions")
    elapsed = {}
    for key, rows in groups.items():
        rows.sort(key=lambda r: r["turn"])
        if [row["turn"] for row in rows] != list(range(6)):
            raise ValueError(f"Missing or repeated turn in session {key}")
        elapsed[key] = rows[-1]["completed_offset_s"] - rows[0]["send_started_offset_s"]
    return elapsed


def sessions(out, gpu, modes, stack, bundle):
    """Run both servers sequentially with the same inputs, warmups and arrivals."""
    inputs = out / "inputs"
    run("serving_benchmark.prepare", "multi-session-replay",
        "--checkpoint", MODEL, "--stack-root", stack, "--gpu-index", gpu,
        "--port", 18300 + gpu, "--seed", 42, "--output", inputs,
        *(arg for mode in modes for arg in ("--mode", mode)))

    summary = {}
    for mode in modes:
        spec = read(inputs / f"{mode}-launch.json")
        if mode == VOSTI:
            # Reuse the qualified bundle and the pool size of the September replay.
            spec["command"] = [str(ROOT / "target/release/examples/verus_server_gemma3")]
            spec["settings"]["vosti_num_blocks"] = 1024
            spec["environment"]["VOSTI_NUM_BLOCKS"] = "1024"
            spec["environment"]["VOSTI_DEPLOYMENT_BUNDLE"] = str(bundle)
        launch = out / "launches" / f"{mode}.json"
        write_new(launch, spec)
        trial = out / "runs" / mode
        telemetry = out / f"{mode}-telemetry.json"
        print(f"Running {mode} on GPU {gpu}", flush=True)
        run("common.gpu_monitor", "--gpu-index", gpu, "--output", telemetry, "--",
            sys.executable, "-m", "scripts.serving_benchmark.server_trial",
            "--spec", launch, "--jobs", inputs / "jobs.json", "--output", trial)
        inspect_trial(trial, telemetry)
        times = session_times(read(trial / "multi-session-replay.json"))
        summary[mode] = {"sessions_s": times, "mean_s": mean(times.values())}
        print(f"{mode} mean session time {summary[mode]['mean_s']:.3f} s", flush=True)
    write_new(out / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["phases", "sessions"])
    parser.add_argument("--gpu-index", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory outside the checkout")
    parser.add_argument("--native-build", type=Path, help="Directory produced by aligned.build_native")
    parser.add_argument("--vosti-only", action="store_true", help="Skip vLLM")
    args = parser.parse_args()
    if args.experiment == "phases" and not args.native_build:
        parser.error("phases requires --native-build")
    modes = [VOSTI] if args.vosti_only else [VOSTI, VLLM]
    out = args.output.resolve()
    stack = Path(os.environ["VOSTI_BENCH_STACK"]).resolve()
    bundle = Path(os.environ["VOSTI_DEPLOYMENT_BUNDLE"]).resolve()
    source = source_identity(ROOT)
    out.mkdir(parents=True, exist_ok=False)
    write_new(out / "source.json", source)
    if args.experiment == "phases":
        phases(out, args.gpu_index, modes, stack, bundle, args.native_build.resolve())
    else:
        sessions(out, args.gpu_index, modes, stack, bundle)


if __name__ == "__main__":
    main()
