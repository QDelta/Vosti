"""Recompute the September performance figures from the recorded H200 timings."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
MODELS = [
    ("gemma3-4b", "Gemma3-4B"),
    ("llama3-8b", "Llama3.1-8B"),
    ("gemma3-27b", "Gemma3-27B"),
    ("gemma4-31b", "Gemma4-31B"),
]
MODES = [
    "Verdict", "vLLM default", "vLLM batch-invariant FA3", "vLLM batch-invariant Triton",
    "SGLang default", "SGLang deterministic FA3", "SGLang deterministic Triton",
]
MODE_COLORS = ["#0072B2"] + ["#D55E00"] * 3 + ["#009E73"] * 3


def modes(model):
    """Gemma 4 uses a hybrid backend in the vLLM FA3 slot."""
    for mode in MODES:
        if model == "gemma4-31b" and mode == "vLLM batch-invariant FA3":
            yield "vLLM batch-invariant FA3 local + Triton global"
        else:
            yield mode


def measurements():
    rates = {}
    with (HERE / "figure5.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            seconds = [float(row[f"run_{i}_s"]) for i in range(1, 6)]
            key = row["model"], row["mode"], row["phase"], int(row["cached_tokens"])
            rates[key] = int(row["tokens_per_batch"]) / median(seconds)

    sessions = defaultdict(list)
    with (HERE / "figure6.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            sessions[row["model"], row["mode"]].append(row)
    times = {}
    for key, rows in sessions.items():
        decode = mean(float(row["generation_s"]) for row in rows)
        total = mean(float(row["total_s"]) for row in rows)
        times[key] = decode, total
    return rates, times


def summarize(rates, times):
    print("September H200 NVL results relative to batch-invariant vLLM")
    decode = [rates[model, "Verdict", phase, context] / rate
              for (model, mode, phase, context), rate in rates.items()
              if phase == "decode" and mode.startswith("vLLM batch-invariant")]
    speedup = [total / times[model, "Verdict"][1]
               for (model, mode), (_, total) in times.items()
               if mode.startswith("vLLM batch-invariant")]
    print(f"Figure 5   Decode throughput ratio   {min(decode):.6f} to {max(decode):.6f}")
    print(f"Figure 6   Session speedup           {min(speedup):.6f} to {max(speedup):.6f}")


def plot_phases(rates, output_dir):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    contexts = [0, 4096, 8192, 12288, 16384]
    styles = ['-', ':', '--', '-.', ':', '--', '-.']
    markers = ['o', 's', '^', 'D', 'v', 'P', 'X']
    marker_sizes = [4.8] + [4.0] * 6
    labels = [r'\textbf{Verdict}', 'vLLM Default', 'vLLM Inv. FA3', 'vLLM Inv. Triton',
              'SGLang Default', 'SGLang Det. FA3', 'SGLang Det. Triton']
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 2.95), sharex='col')
    fig.subplots_adjust(left=.085, right=.99, bottom=.16, top=.74,
                        hspace=.32, wspace=.42)
    for column, (model, title) in enumerate(MODELS):
        for offset, kind in enumerate(("prefill", "decode")):
            ax = axes[offset, column]
            for slot, mode in enumerate(modes(model)):
                if model == "gemma4-31b" and mode == "SGLang deterministic FA3":
                    continue
                scale = 1000 if kind == "prefill" else 1
                ax.plot([c / 1024 for c in contexts],
                        [rates[model, mode, kind, c] / scale for c in contexts],
                        color=MODE_COLORS[slot], linestyle=styles[slot],
                        marker=markers[slot], markersize=marker_sizes[slot],
                        markeredgewidth=.3, markeredgecolor='white',
                        linewidth=1.35 if slot == 0 else .75, zorder=5 if slot == 0 else 3)
            if offset == 0:
                ax.set_title(r'\textbf{' + title + '}', fontsize=9, pad=5)
            if column == 0:
                ax.set_ylabel('Prefill (K tok/s)' if kind == 'prefill' else 'Decode (tok/s)',
                              fontsize=9)
            ax.set_xlim(-.6, 16.6)
            ax.set_xticks([0, 4, 8, 12, 16])
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.tick_params(labelsize=9, length=2, pad=1.5)
            ax.grid(color='#E5E7EB', linewidth=.4)
            for spine in ('left', 'bottom'):
                ax.spines[spine].set_color('#999999')
    fig.text(.535, .035, 'Cached context length (K tokens)', ha='center', fontsize=9)
    fig.legend(handles=[Line2D([], [], color=MODE_COLORS[i], linestyle=styles[i],
                              marker=markers[i], markersize=marker_sizes[i],
                              markeredgewidth=.3, markeredgecolor='white',
                              linewidth=1.35 if i == 0 else .75, label=label)
                        for i, label in enumerate(labels)],
               loc='upper center', bbox_to_anchor=(.52, .92), ncol=4, frameon=False,
               fontsize=8, handlelength=1.8, columnspacing=.8, handletextpad=.5, borderaxespad=0)
    fig.savefig(output_dir / "figure5.pdf", bbox_inches="tight", pad_inches=.02)
    plt.close(fig)


def plot_sessions(times, output_dir):
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    from matplotlib.ticker import MaxNLocator

    phases = [("Decode", ""), ("Prefill + others", "////")]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.25), sharey=True)
    fig.subplots_adjust(left=.14, right=.99, bottom=.19, top=.78,
                        wspace=.25)
    positions = [0, 1.2, 2.2, 3.2, 4.5, 5.5, 6.5]
    labels = [r"\textbf{Verdict}", "Default", "Inv. FA3", "Inv. Triton",
              "Default", "Det. FA3", "Det. Triton"]
    for index, ((model, title), ax) in enumerate(zip(MODELS, axes.flat)):
        maximum = max(total for (m, _), (_, total) in times.items() if m == model)
        for slot, mode in enumerate(modes(model)):
            y = positions[slot]
            if model == "gemma4-31b" and mode == "SGLang deterministic FA3":
                ax.text(maximum * .025, y, "N/A", ha="left", va="center",
                        fontsize=8, color="#999999")
                continue
            decode, total = times[model, mode]
            left = 0
            for value, (_, hatch) in zip((decode, total - decode), phases):
                ax.barh(y, value, left=left, height=.68, color=MODE_COLORS[slot],
                        hatch=hatch, edgecolor="#222222", linewidth=.3, zorder=3)
                left += value
            if slot == 0:
                ax.add_patch(Rectangle((0, y - .34), left, .68, fill=False,
                                       edgecolor="#222222", linewidth=.7, zorder=4))
            total_label = f"{left:.0f}"
            if slot == 0:
                total_label = r"\textbf{" + total_label + "}"
            ax.text(left + maximum * .025, y, total_label, ha="left",
                    va="center", fontsize=8,
                    weight="bold" if slot == 0 else "normal")
        ax.set_title(r"\textbf{" + title + "}",
                     loc="center", fontsize=9, weight="bold", pad=5)
        ax.set_yticks(positions, labels, fontsize=8)
        ax.tick_params(axis="y", length=0, pad=5, labelleft=index == 0)
        ax.tick_params(axis="x", labelsize=8, length=2, pad=2)
        ax.set_ylim(7.05, -.65)
        ax.set_xlim(0, maximum * 1.30)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.grid(axis="x", color="#E5E7EB", linewidth=.5, zorder=0)
        ax.spines["left"].set_color("#999999")
        ax.spines["bottom"].set_color("#999999")
    fig.supxlabel("Mean session completion time (s)", x=.565, y=.02, fontsize=9)
    engine_handles = [Patch(facecolor=color, edgecolor="#222222", linewidth=.3,
                            label=label)
                      for label, color in [("Verdict", MODE_COLORS[0]),
                                           ("vLLM", MODE_COLORS[1]),
                                           ("SGLang", MODE_COLORS[4])]]
    fig.legend(handles=engine_handles + [Patch(facecolor="#DDDDDD", edgecolor="#222222",
                              linewidth=.3, hatch=hatch, label=label)
                        for label, hatch in phases],
               loc="upper center", bbox_to_anchor=(.565, .99), ncol=5,
               frameon=False, fontsize=8, handlelength=1.3, columnspacing=1.3)
    fig.savefig(output_dir / "figure6.pdf", bbox_inches="tight", pad_inches=.02)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots", type=Path, metavar="DIR",
                        help="Also write both PDFs (requires Matplotlib and LaTeX)")
    args = parser.parse_args()
    rates, times = measurements()
    summarize(rates, times)
    if args.plots:
        import matplotlib

        matplotlib.use("Agg")
        matplotlib.rcParams.update({
            "text.usetex": True, "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica"], "font.size": 9,
            "axes.spines.top": False, "axes.spines.right": False,
            "hatch.linewidth": .45,
        })
        args.plots.mkdir(parents=True, exist_ok=True)
        plot_phases(rates, args.plots)
        plot_sessions(times, args.plots)


if __name__ == "__main__":
    main()
