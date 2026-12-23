# September 2026 submission results

The submitted paper calls the engine **Verdict**. These files record the
measurements used in the paper. The [evaluation guide](../../docs/artifact.md)
explains how the December Vosti implementation differs and how to run it.

## Inspect the results without a GPU

From the repository root, use Python 3 to recompute the ranges in §6.2.

```bash
python3 artifact/september/figures.py
```

| Result | Included observations | Calculation |
| --- | --- | --- |
| [Table 1](table1.csv) | Matching pairs for 14 model and mode combinations | Read the four columns against denominators 296, 90, 384 and 14. Both Verdict rows match all 784 pairs. |
| [Figure 5](figure5.csv) | Five timed runs at each of 270 points, after two warmups | Divide 1,024 prefill or 508 decode tokens by the median duration in seconds. |
| [Figure 6](figure6.csv) | Four sessions of six turns for each of 27 configurations | Average the four elapsed times from first dispatch to final completion. Each includes inter-turn delays. |

Table 1 contains counts. To compare the underlying logits in a new run,
use the [expanded report suite](../../scripts/determinism_tests/README.md#expanded-report-suite).
The seven-model total in §6.1 includes five more checkpoints than Table 1.

The script compares Verdict with the two batch-invariant vLLM modes on
the same model. Figure 5 also matches the starting context. Decode
throughput ratios (Verdict divided by vLLM) range from 1.363252 to
3.185609. Session speedups (vLLM time divided by Verdict time) range
from 1.134965 to 2.199123. The submission prints 1.14 for the lower
endpoint. Dividing the Llama 3.1 8B FA3 time by the Verdict time
(122.205103 s / 107.673037 s) and rounding once gives **1.13**.

The performance runs used H200 NVL, PyTorch 2.13.0 and Triton 3.7.1. The baselines
used vLLM 0.28.0 and SGLang 0.5.19. For Gemma 4 31B, vLLM's FA3 mode
used Triton for global attention. SGLang's deterministic FA3 mode was
unsupported on that model.

## Regenerate the plots

Rendering the PDFs is optional. It uses a separate Python 3.13 environment
and a LaTeX installation with Helvetica support, `type1cm` and `type1ec`
(PSNFSS and CM-Super). Run these commands on the host with `uv` installed.

```bash
uv run --no-project --isolated --python 3.13 \
  --with-requirements artifact/september/requirements.txt \
  python artifact/september/figures.py --plots target/september
```

The outputs are `target/september/figure5.pdf` and
`target/september/figure6.pdf`. Rendering uses the recorded intervals.
To measure the current engine, follow the [controlled phase](../../scripts/serving_benchmark/aligned/README.md)
and [session replay](../../scripts/serving_benchmark/README.md#multi-session-replay)
instructions.

## Source revisions

The September experiments used separate engine and kernel repositories.
These abbreviated IDs identify the historical sources. They predate the
public Vosti import (`8cf8612`) and cannot be checked out from this branch.

| Result | Engine or controller | Kernels |
| --- | --- | --- |
| Table 1 | `00a3a9c52875` for Verdict and `b05ce04a9bd5` for the baseline controller | `00c541a72b80` for Verdict |
| Figures 5 and 6 | `0032ed16b1e5` | `0fabb39dbf90` |
| Table 2 source counts | `488bfaca1a21` with the accounting update in `1f507a57b7c1` | `0fabb39dbf90` |

The CSVs contain the original numeric observations needed for these
calculations. The historical source trees, model weights, raw logits
and generated text are outside this package. To cite a new run, record
the AE commit and keep its logs separate from these reference values.
