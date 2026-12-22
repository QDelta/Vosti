# Scripts

Run commands from the repository root. For a focused test, use
`make test SUITE=rust` for engine changes or `make test SUITE=runtime`
for loaders, launch plans and runtime code. See [setup](../docs/setup.md#cpu-side-checks)
for the other suites.

## Experiments

| Guide | What it measures |
| --- | --- |
| [Determinism](determinism_tests/README.md) | Exact logit agreement across executions of one engine |
| [Serving](serving_benchmark/README.md) | Client latency and throughput for ShareGPT and synthetic sessions |
| [Controlled phases](serving_benchmark/aligned/README.md) | Engine prefill and decode throughput at fixed batch sizes and cached lengths |
| [Agent](agent_benchmark/README.md) | Task outcomes and runtime on SWE-bench |
| [Source counts](effort/README.md) | Implementation, specification and proof lines |

Keep workloads, plans, logs and reports with the run that produced them.
[ShareGPT preparation](serving_benchmark/workloads/sharegpt.py) reads the
dataset. Synthetic sessions use the shared tokenizer directly.

## Implementation

| Path | Purpose |
| --- | --- |
| [`project.py`](project.py) | Run proofs, tests, diagnostics and audits |
| [`prepare_deployment.py`](prepare_deployment.py) and [`deployment/`](deployment/) | Select model-specific kernel cases, check them and seal a bundle |
| [`launch.py`](launch.py) | Start a model example or HTTP server |
| [`verification/`](verification/) | Generate and check Verus contracts and adapters |
| [`verification/diagnostics/`](verification/diagnostics/) | Run independent logical checks |
| [`audit/`](audit/) | Check architecture and trust assumptions and generate inventories |
| [`checks/`](checks/) | Test model execution, KV writes and reference agreement |
| [`common/`](common/) | Share model discovery, tokenization, timers and monitoring |

For [attention changes](../docs/kernel-contracts.md#attention), edit the
[Rust templates](verification/templates/attention/) and run `make generate`.
Review the generated Rust and JSON receipts together. The
[kernel guide](../kernels/README.md) covers analysis and offline tuning.
