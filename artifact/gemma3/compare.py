"""Show the Gemma 3 4B H200 results and optionally compare a fresh run."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
ENGINES = {"vosti-padded-graph": "Vosti", "vllm-invariant-triton-attn": "vLLM"}


def rows(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def references():
    """Use the median batch duration per point and mean session time per run."""
    results = defaultdict(list)
    for row in rows(HERE / "phase-times.csv"):
        key = row["mode"], row["phase"], int(row["cached_tokens"])
        seconds = median(float(row[f"batch_{n}_s"]) for n in range(1, 6))
        results[key].append(int(row["tokens_per_batch"]) / seconds)

    sessions = defaultdict(list)
    for row in rows(HERE / "session-times.csv"):
        sessions[row["mode"], row["run"]].append(float(row["total_s"]))
    for (mode, _), durations in sessions.items():
        results[mode, "session", None].append(mean(durations))
    return dict(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phases", type=Path, help="Output directory of benchmark.py phases")
    parser.add_argument("--sessions", type=Path, help="Output directory of benchmark.py sessions")
    args = parser.parse_args()

    fresh = {}
    if args.phases:
        for row in rows(args.phases / "summary/measurements.csv"):
            key = row["mode"], row["kind"], int(row["cached_tokens"])
            fresh[key] = float(row["tokens_per_s"])
    if args.sessions:
        for mode, result in json.loads((args.sessions / "summary.json").read_text()).items():
            fresh[mode, "session", None] = result["mean_s"]

    reference = references()
    comparing = args.phases or args.sessions
    keys = sorted(fresh if comparing else reference)
    if not keys:
        parser.error("No measurements found")
    if comparing:
        modes = {key[0] for key in keys}
        expected = {key for key in reference if key[0] in modes and
                    (args.sessions if key[1] == "session" else args.phases)}
        if expected != set(keys) or any(not math.isfinite(x) or x <= 0 for x in fresh.values()):
            parser.error("Expected complete Gemma 3 4B results with positive rates and times")
    print("Prefill and decode in aggregate tokens/s. Session time in seconds.")
    print("Engine  Metric    Cached     Median        Min        Max  Guide" +
          ("        New     Change" if comparing else ""))
    flagged = False
    for key in keys:
        mode, metric, context = key
        values = reference[key]
        center = median(values)
        cached = "-" if context is None else str(context)
        deviation_pct = 100 * max(abs(value / center - 1) for value in values)
        guide = max(5, 5 * math.ceil(deviation_pct / 5))
        line = (f"{ENGINES[mode]:6}  {metric:7}  {cached:>6} "
                f"{center:10.2f} {min(values):10.2f} {max(values):10.2f}  ±{guide:2}%")
        if comparing:
            delta = fresh[key] / center - 1
            line += f" {fresh[key]:10.2f} {delta:+9.1%}"
            if abs(fresh[key] - center) > center * guide / 100:
                line += " *"
                flagged = True
        print(line)
    if flagged:
        print("* Outside the suggested H200 range. Check load, backend and cache reuse.")


if __name__ == "__main__":
    main()
