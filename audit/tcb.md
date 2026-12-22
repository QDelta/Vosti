# Trusted computing base and proof inventory

The trusted computing base (TCB) includes code and assumptions on which the [proof](../docs/verification.md) relies. The [claim ledger](claims.md) connects each property to its source and lists imported certificates.

Generate this inventory with `python3 scripts/audit/tcb.py`. Use `python3 scripts/audit/tcb.py --check` to check freshness. The [setup guide](../docs/setup.md#cpu-side-checks) covers verification and tests. The [deployment guide](../docs/deployment.md) covers qualification on a GPU.

## Reading the counts

- Verus checks executable and proof bodies against their specifications under the stated assumptions.
- Host-only functions compile under `#[cfg(not(verus_only))]` and are absent from the Verus intermediate representation (VIR). Verus assumes the postconditions of `external_body` functions. Both groups belong to the TCB.
- Trusted proof functions supply axioms. Uninterpreted functions stand for operations whose meanings the model leaves abstract. The table counts ordinary specification definitions separately.
- The Python runtime, kernel verifier, proof drivers and deployment tools run outside Verus. Backend probes and bounded diagnostics supply evidence for the cases they exercise.

## Rust and Verus by module

The last column counts declarations. The other numeric columns count lines inside functions, excluding blank lines and lines containing only comments.

| Module | Verified code | Host only | Trusted code | Proof | Trusted proof | Specification | Uninterpreted declarations |
|---|---|---|---|---|---|---|---|
| boundary::attention_operator | 0 | 0 | 0 | 124 | 0 | 21 | 1 |
| boundary::backend_certificates::add | 0 | 0 | 0 | 106 | 12 | 102 | 1 |
| boundary::backend_certificates::attention | 0 | 0 | 0 | 4879 | 252 | 4860 | 39 |
| boundary::backend_certificates::embedding | 0 | 0 | 0 | 413 | 48 | 459 | 4 |
| boundary::backend_certificates::gelu_tanh_mul | 0 | 0 | 0 | 106 | 12 | 100 | 1 |
| boundary::backend_certificates::head_rms_norm | 0 | 0 | 0 | 1017 | 120 | 1105 | 10 |
| boundary::backend_certificates::kv_store | 0 | 0 | 0 | 147 | 24 | 358 | 24 |
| boundary::backend_certificates::linear | 0 | 0 | 0 | 104 | 12 | 110 | 1 |
| boundary::backend_certificates::offset_head_rms_norm | 0 | 0 | 0 | 517 | 60 | 560 | 5 |
| boundary::backend_certificates::offset_rms_norm | 0 | 0 | 0 | 102 | 12 | 106 | 1 |
| boundary::backend_certificates::qkv | 0 | 0 | 0 | 190 | 12 | 259 | 3 |
| boundary::backend_certificates::residual_rms_norm | 0 | 0 | 0 | 150 | 12 | 167 | 2 |
| boundary::backend_certificates::rms_norm | 0 | 0 | 0 | 102 | 12 | 106 | 1 |
| boundary::backend_certificates::rotary | 0 | 0 | 0 | 371 | 36 | 363 | 3 |
| boundary::backend_certificates::scale | 0 | 0 | 0 | 98 | 12 | 99 | 1 |
| boundary::backend_certificates::scaled_embedding | 0 | 0 | 0 | 326 | 36 | 372 | 3 |
| boundary::backend_certificates::silu_mul | 0 | 0 | 0 | 106 | 12 | 100 | 1 |
| boundary::backend_certificates::softcap | 0 | 0 | 0 | 96 | 12 | 96 | 1 |
| boundary::backend_certificates::support | 0 | 0 | 0 | 0 | 0 | 110 | 1 |
| boundary::dense_layer_primitives | 46 | 0 | 67 | 98 | 0 | 104 | 2 |
| boundary::dense_swiglu_decoder | 89 | 0 | 0 | 27 | 0 | 68 | 0 |
| boundary::embedding_operator | 0 | 0 | 0 | 36 | 0 | 29 | 1 |
| boundary::four_norm_gated_primitives | 430 | 21 | 518 | 67 | 0 | 147 | 0 |
| boundary::four_norm_gated_weights | 0 | 43 | 0 | 26 | 0 | 87 | 0 |
| boundary::head_normalization_operator | 0 | 0 | 0 | 31 | 0 | 31 | 0 |
| boundary::kv_store_operator | 0 | 0 | 0 | 63 | 0 | 14 | 0 |
| boundary::linear_operator | 0 | 0 | 0 | 30 | 0 | 17 | 0 |
| boundary::model_deployment | 93 | 280 | 0 | 0 | 0 | 9 | 0 |
| boundary::model_families::gemma3::deployment | 113 | 0 | 185 | 0 | 0 | 16 | 0 |
| boundary::model_families::gemma3 | 0 | 0 | 0 | 94 | 0 | 9 | 0 |
| boundary::model_families::gemma3::weights | 0 | 0 | 93 | 78 | 0 | 77 | 0 |
| boundary::model_families::gemma4::config | 18 | 0 | 0 | 0 | 0 | 0 | 0 |
| boundary::model_families::gemma4::deployment | 118 | 0 | 126 | 0 | 0 | 7 | 0 |
| boundary::model_families::gemma4 | 0 | 0 | 0 | 102 | 0 | 9 | 0 |
| boundary::model_families::gemma4::weights | 0 | 33 | 32 | 13 | 0 | 86 | 0 |
| boundary::model_families::llama3::deployment | 94 | 0 | 215 | 0 | 0 | 11 | 0 |
| boundary::model_families::llama3 | 0 | 0 | 0 | 104 | 0 | 9 | 0 |
| boundary::model_families::llama3::primitives | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| boundary::model_families::llama3::weights | 0 | 0 | 87 | 60 | 0 | 77 | 0 |
| boundary::model_families::qwen3::deployment | 96 | 0 | 186 | 0 | 0 | 11 | 0 |
| boundary::model_families::qwen3 | 0 | 0 | 0 | 109 | 0 | 9 | 0 |
| boundary::model_families::qwen3::primitives | 0 | 0 | 0 | 0 | 0 | 6 | 0 |
| boundary::model_families::qwen3::weights | 0 | 0 | 88 | 74 | 0 | 89 | 0 |
| boundary::model_forward_graph | 0 | 0 | 255 | 0 | 0 | 0 | 0 |
| boundary::normalization_operator | 0 | 0 | 0 | 48 | 0 | 46 | 0 |
| boundary::pointwise_operator | 0 | 0 | 0 | 93 | 0 | 54 | 0 |
| boundary::qkv_operator | 0 | 0 | 0 | 34 | 0 | 36 | 0 |
| boundary::rotary_operator | 0 | 0 | 0 | 27 | 0 | 22 | 0 |
| boundary::sampler | 0 | 0 | 3 | 0 | 0 | 0 | 0 |
| boundary::scalar | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| boundary::tensor_runtime | 661 | 39 | 1014 | 1804 | 118 | 988 | 38 |
| exec::cache_scheduler::admission | 1459 | 0 | 0 | 0 | 0 | 0 | 0 |
| exec::cache_scheduler::append | 1025 | 0 | 0 | 0 | 0 | 0 | 0 |
| exec::cache_scheduler::availability_queue | 626 | 0 | 0 | 67 | 0 | 17 | 0 |
| exec::cache_scheduler::commit | 788 | 0 | 0 | 0 | 0 | 0 | 0 |
| exec::cache_scheduler::decode_publication | 291 | 0 | 0 | 0 | 0 | 0 | 0 |
| exec::cache_scheduler::eviction_policy | 32 | 0 | 0 | 12 | 0 | 6 | 0 |
| exec::cache_scheduler | 602 | 0 | 0 | 129 | 0 | 132 | 0 |
| exec::cache_scheduler::planning | 3087 | 0 | 0 | 0 | 0 | 0 | 0 |
| exec::cache_scheduler::prefix_cache | 3244 | 0 | 0 | 57 | 0 | 0 | 0 |
| exec::cache_scheduler::reclamation | 2395 | 0 | 0 | 0 | 0 | 0 | 0 |
| exec::cache_scheduler::request_lifecycle | 1286 | 0 | 0 | 0 | 0 | 0 | 0 |
| exec::cache_scheduler::types | 28 | 0 | 0 | 0 | 0 | 0 | 0 |
| exec::dense_swiglu_decoder | 758 | 0 | 0 | 0 | 0 | 23 | 0 |
| exec::dense_swiglu_model | 790 | 0 | 0 | 60 | 0 | 46 | 0 |
| exec::engine | 1961 | 0 | 0 | 971 | 0 | 550 | 0 |
| exec::four_norm_gated_decoder | 476 | 0 | 0 | 10 | 0 | 35 | 0 |
| exec::four_norm_gated_model | 462 | 0 | 0 | 0 | 0 | 34 | 0 |
| exec::model | 555 | 0 | 0 | 0 | 0 | 32 | 0 |
| exec::model_families::gemma3 | 230 | 0 | 0 | 128 | 0 | 0 | 0 |
| exec::model_families::gemma3::readiness | 0 | 0 | 0 | 218 | 0 | 108 | 0 |
| exec::model_families::gemma4 | 110 | 0 | 0 | 65 | 0 | 19 | 0 |
| exec::model_families::llama3 | 0 | 0 | 0 | 108 | 0 | 0 | 0 |
| exec::model_families | 351 | 0 | 0 | 135 | 0 | 126 | 0 |
| exec::model_families::qwen3 | 0 | 0 | 0 | 112 | 0 | 0 | 0 |
| exec::model_kv_loop | 0 | 0 | 0 | 19 | 0 | 11 | 0 |
| exec::request_state | 224 | 0 | 0 | 129 | 0 | 85 | 0 |
| exec::step_observation | 23 | 0 | 0 | 0 | 0 | 0 | 0 |
| proof::cache::coherence | 0 | 0 | 0 | 1449 | 0 | 32 | 0 |
| proof::cache::plan_layout | 0 | 0 | 0 | 217 | 0 | 0 | 0 |
| proof::cache::plan_witnesses | 0 | 0 | 0 | 64 | 0 | 39 | 0 |
| proof::cache::provenance | 0 | 0 | 0 | 85 | 0 | 116 | 0 |
| proof::cache::semantics | 0 | 0 | 0 | 1825 | 0 | 0 | 0 |
| proof::engine::abstract_step | 0 | 0 | 0 | 594 | 0 | 222 | 0 |
| proof::engine::architecture | 0 | 0 | 0 | 156 | 0 | 0 | 0 |
| proof::engine::refinement | 304 | 0 | 0 | 2377 | 0 | 469 | 0 |
| proof::model::architecture | 0 | 0 | 0 | 918 | 0 | 231 | 0 |
| proof::model::cache | 0 | 0 | 0 | 536 | 0 | 424 | 0 |
| proof::model::dense_swiglu::batch_invariance | 0 | 0 | 0 | 1045 | 0 | 15 | 0 |
| proof::model::dense_swiglu::cache_fidelity | 0 | 0 | 0 | 2364 | 0 | 223 | 0 |
| proof::model::dense_swiglu::cache_semantics | 0 | 0 | 0 | 285 | 0 | 97 | 0 |
| proof::model::dense_swiglu::layer_store_witnesses | 0 | 0 | 0 | 1030 | 0 | 73 | 0 |
| proof::model::dense_swiglu::relational | 0 | 0 | 0 | 2081 | 0 | 12 | 0 |
| proof::model::dense_swiglu::semantics | 0 | 0 | 0 | 527 | 0 | 463 | 0 |
| proof::model::families::dense_swiglu::cache_refinement | 0 | 0 | 0 | 358 | 0 | 6 | 0 |
| proof::model::families::dense_swiglu::layer_witnesses | 0 | 0 | 0 | 482 | 0 | 20 | 0 |
| proof::model::families::dense_swiglu | 0 | 0 | 0 | 328 | 0 | 155 | 0 |
| proof::model::families::four_norm_gated | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| proof::model::families | 0 | 0 | 0 | 0 | 0 | 21 | 0 |
| proof::model::family_layout | 0 | 0 | 0 | 359 | 0 | 188 | 0 |
| proof::model::four_norm_gated::batch_invariance | 0 | 0 | 0 | 1645 | 0 | 203 | 0 |
| proof::model::four_norm_gated::cache_prefix | 0 | 0 | 0 | 1044 | 0 | 0 | 0 |
| proof::model::four_norm_gated::cache_refinement | 0 | 0 | 0 | 401 | 0 | 5 | 0 |
| proof::model::four_norm_gated::capstones | 0 | 0 | 0 | 262 | 0 | 69 | 0 |
| proof::model::four_norm_gated::layer_witnesses | 0 | 0 | 0 | 798 | 0 | 98 | 0 |
| proof::model::four_norm_gated::layers | 0 | 0 | 0 | 67 | 0 | 116 | 0 |
| proof::model::four_norm_gated::model | 0 | 0 | 0 | 595 | 0 | 237 | 0 |
| proof::model::four_norm_gated::relocation | 0 | 0 | 0 | 766 | 0 | 16 | 0 |
| proof::model::graph_cover | 0 | 0 | 0 | 1039 | 0 | 188 | 0 |
| proof::model::layer_properties | 0 | 0 | 0 | 72 | 0 | 0 | 0 |
| proof::model::relocation | 0 | 0 | 0 | 220 | 0 | 123 | 0 |
| proof::model::types | 0 | 0 | 0 | 97 | 0 | 694 | 0 |
| proof::reference::independent_batch_model | 0 | 0 | 0 | 42 | 0 | 53 | 0 |
| proof::reference::request_machine | 0 | 0 | 0 | 79 | 0 | 28 | 0 |
| proof::scheduler::executed_publication | 0 | 0 | 0 | 303 | 0 | 52 | 0 |
| proof::scheduler::invariants | 0 | 0 | 0 | 1732 | 0 | 463 | 0 |
| proof::scheduler::planning_invariants | 0 | 0 | 0 | 634 | 0 | 372 | 0 |
| proof::scheduler::publication | 0 | 0 | 0 | 297 | 0 | 46 | 0 |
| proof::scheduler::transition_invariants | 0 | 0 | 0 | 1667 | 0 | 426 | 0 |
| proof::serving::consistency | 0 | 0 | 0 | 170 | 0 | 36 | 0 |
| proof::serving::continuation_agreement::certified | 0 | 0 | 0 | 209 | 0 | 37 | 0 |
| proof::serving::continuation_agreement::interpretation | 0 | 0 | 0 | 0 | 0 | 28 | 0 |
| proof::serving::continuation_agreement | 0 | 0 | 0 | 138 | 0 | 0 | 0 |
| proof::serving::continuation_agreement::vocabulary | 0 | 0 | 0 | 0 | 0 | 47 | 0 |
| proof::serving::interpretation | 0 | 0 | 0 | 0 | 0 | 57 | 0 |
| proof::serving::records | 0 | 0 | 0 | 153 | 0 | 0 | 0 |
| proof::serving::refinement | 0 | 0 | 0 | 172 | 0 | 31 | 0 |
| proof::serving::trace | 0 | 0 | 0 | 176 | 0 | 30 | 0 |
| proof::serving::transitions | 0 | 0 | 0 | 0 | 0 | 74 | 0 |
| proof::tensor::attention_projection | 0 | 0 | 0 | 129 | 0 | 37 | 0 |
| proof::tensor::geometry | 0 | 0 | 0 | 136 | 0 | 43 | 0 |
| proof::tensor::layout | 0 | 0 | 0 | 119 | 0 | 23 | 0 |
| proof::tensor::paged | 0 | 0 | 0 | 192 | 0 | 34 | 0 |
| proof::tensor::seq_flatten | 0 | 0 | 0 | 157 | 0 | 0 | 0 |
| proof::tensor::shape | 0 | 0 | 0 | 47 | 0 | 26 | 0 |
| proof | 0 | 0 | 0 | 13 | 0 | 0 | 0 |
| spec | 0 | 0 | 0 | 0 | 0 | 60 | 0 |
| **total** | **22865** | **416** | **2869** | **44843** | **814** | **19313** | **146** |

### Functions and opaque types

| Kind | Count |
| --- | ---: |
| Verified executable functions | 144 |
| Host-only functions | 13 |
| Trusted executable functions | 58 |
| Checked proof functions | 911 |
| Trusted proof functions | 69 |
| Specification functions | 1541 |
| Uninterpreted functions | 146 |
| Opaque executable and tracked types | 13 |

`make verify-engine` compares the active trusted declarations in the source with the function and data type records in the VIR emitted by Verus.

## Trusted declarations outside production

No trusted declarations appear in `tests/` or `examples/`.

## Trusted Python runtime

| File | Lines of code |
|---|---|
| python/vosti_kernels/__init__.py | 41 |
| python/vosti_kernels/attention_geometry.py | 24 |
| python/vosti_kernels/backend_evidence.py | 268 |
| python/vosti_kernels/checkpoint.py | 66 |
| python/vosti_kernels/dense_launch_plan.py | 384 |
| python/vosti_kernels/dense_runtime.py | 397 |
| python/vosti_kernels/deployment.py | 474 |
| python/vosti_kernels/graph_overlay.py | 463 |
| python/vosti_kernels/kernel_interfaces.py | 192 |
| python/vosti_kernels/kernel_modules.py | 107 |
| python/vosti_kernels/kernel_selection.py | 35 |
| python/vosti_kernels/kernels.py | 896 |
| python/vosti_kernels/model_families/__init__.py | 1 |
| python/vosti_kernels/model_families/gemma3/__init__.py | 1 |
| python/vosti_kernels/model_families/gemma3/deployment.py | 15 |
| python/vosti_kernels/model_families/gemma3/loader.py | 245 |
| python/vosti_kernels/model_families/gemma3/physical.py | 241 |
| python/vosti_kernels/model_families/gemma3/profile.py | 310 |
| python/vosti_kernels/model_families/gemma3/runtime.py | 365 |
| python/vosti_kernels/model_families/gemma4/__init__.py | 1 |
| python/vosti_kernels/model_families/gemma4/deployment.py | 15 |
| python/vosti_kernels/model_families/gemma4/loader.py | 209 |
| python/vosti_kernels/model_families/gemma4/physical.py | 99 |
| python/vosti_kernels/model_families/gemma4/profile.py | 110 |
| python/vosti_kernels/model_families/gemma4/runtime.py | 156 |
| python/vosti_kernels/model_families/llama3/__init__.py | 1 |
| python/vosti_kernels/model_families/llama3/deployment.py | 15 |
| python/vosti_kernels/model_families/llama3/loader.py | 272 |
| python/vosti_kernels/model_families/llama3/physical.py | 251 |
| python/vosti_kernels/model_families/llama3/profile.py | 248 |
| python/vosti_kernels/model_families/llama3/runtime.py | 107 |
| python/vosti_kernels/model_families/qwen3/__init__.py | 1 |
| python/vosti_kernels/model_families/qwen3/deployment.py | 15 |
| python/vosti_kernels/model_families/qwen3/loader.py | 81 |
| python/vosti_kernels/model_families/qwen3/physical.py | 187 |
| python/vosti_kernels/model_families/qwen3/profile.py | 223 |
| python/vosti_kernels/model_families/qwen3/runtime.py | 104 |
| python/vosti_kernels/model_profile.py | 158 |
| python/vosti_kernels/physical.py | 306 |
| python/vosti_kernels/primitive_runtime.py | 132 |
| python/vosti_kernels/rotary.py | 185 |
| python/vosti_kernels/serving_workload.py | 210 |
| python/vosti_kernels/static_runtime.py | 164 |
| **total** | **7775** |

## Kernels and verification tools

The digest of the kernel and support sources is `815625592b08d288dc9871be4b75f9c7dcc6d646ae68473d2d4fbc9caaede8e9`. The audit checks these files against every family's `scope.json`.

| Component | Lines of code |
| --- | ---: |
| Triton kernels and wrappers | 3287 |
| Trusted verifier, including translation, region analysis and Z3 encoding | 17203 |
| Independent checks for logical write conflicts and bounded suffix independence | 852 |
| Verifier tests | 11025 |

## Proof drivers and interface checks

| File | Lines of code |
|---|---|
| Makefile | 34 |
| audit/claim_surface.json | 894 |
| python/vosti_kernels/kernel_interfaces.py | 192 |
| python/vosti_kernels/model_families/gemma3/scope.json | 971 |
| python/vosti_kernels/model_families/gemma4/scope.json | 1066 |
| python/vosti_kernels/model_families/llama3/scope.json | 459 |
| python/vosti_kernels/model_families/qwen3/scope.json | 320 |
| python/vosti_kernels/runtime_bridge_scope.json | 440 |
| scripts/audit/check_kernel_sources.py | 32 |
| scripts/audit/check_verus_trust_manifest.py | 198 |
| scripts/audit/claim_ledger.py | 661 |
| scripts/audit/kernel_interface_audit.py | 416 |
| scripts/audit/runtime_bridge_scope.py | 142 |
| scripts/audit/rust_source.py | 56 |
| scripts/audit/tcb.py | 656 |
| scripts/common/model_paths.py | 12 |
| scripts/deployment/dense_kernel_scope.py | 427 |
| scripts/deployment/model_families/llama3_scope.py | 47 |
| scripts/deployment/model_families/qwen3_scope.py | 47 |
| scripts/effort/account.py | 288 |
| scripts/effort/dependencies.py | 159 |
| scripts/effort/purposes.py | 128 |
| scripts/effort/specification.py | 90 |
| scripts/project.py | 149 |
| scripts/verification/attention_interface_catalog.py | 97 |
| scripts/verification/diagnostics/verify_deployed_kernel_races.py | 73 |
| scripts/verification/engine_kernel_bindings.py | 67 |
| scripts/verification/kernel_annotation_identity.py | 32 |
| scripts/verification/kernel_contract_codegen.py | 743 |
| scripts/verification/kernel_interface_codegen.py | 93 |
| scripts/verification/kernel_interface_registry.py | 114 |
| scripts/verification/kernel_qualification_inventory.py | 47 |
| scripts/verification/mutation_interface_codegen.py | 236 |
| scripts/verification/paged_attention_adapter_codegen.py | 157 |
| scripts/verification/rectangular_interface_catalog.py | 215 |
| scripts/verification/rectangular_interface_codegen.py | 65 |
| scripts/verification/split_gqa_adapter.py | 87 |
| scripts/verification/verify_attention_interfaces.py | 73 |
| scripts/verification/verify_kernel_contracts.py | 69 |
| scripts/verification/verify_mutation_interfaces.py | 38 |
| scripts/verification/verify_rectangular_interfaces.py | 88 |
| **total** | **10178** |

These trusted tools define the claims, select proof cases and interpret results. The line count excludes generated records such as `audit/attention_kernel_interfaces.json`. Kernel verification compares those records with fresh results.

## Deployment tools

| File | Lines of code |
|---|---|
| kernels/backend/__init__.py | 1 |
| kernels/backend/probe_contract.py | 291 |
| kernels/backend/probes.py | 1365 |
| scripts/deployment/common.py | 279 |
| scripts/deployment/model_families/gemma3.py | 58 |
| scripts/deployment/model_families/gemma4.py | 18 |
| scripts/deployment/model_families/llama3.py | 60 |
| scripts/deployment/model_families/qwen3.py | 59 |
| scripts/prepare_deployment.py | 38 |
| **total** | **2169** |

These tools select cases, run verification and probe the backend before sealing a bundle. They are trusted because an error could admit a deployment with insufficient evidence. The verifier count includes the requirement exporter in `kernels/ir`.

## Trusted declarations by source location

### Host-only functions

- `boundary::four_norm_gated_primitives::attention_kind_name` (`src/boundary/four_norm_gated_primitives.rs:33`)
- `boundary::four_norm_gated_primitives::rms_norm_site_name` (`src/boundary/four_norm_gated_primitives.rs:41`)
- `boundary::four_norm_gated_primitives::add_site_name` (`src/boundary/four_norm_gated_primitives.rs:52`)
- `boundary::four_norm_gated_weights::python_layer_roles` (`src/boundary/four_norm_gated_weights.rs:196`)
- `boundary::four_norm_gated_weights::from_checkpoint_roles` (`src/boundary/four_norm_gated_weights.rs:219`)
- `boundary::model_deployment::load_text_checkpoint_raw` (`src/boundary/model_deployment.rs:36`)
- `boundary::model_deployment::init_runtime_capability_raw` (`src/boundary/model_deployment.rs:178`)
- `boundary::model_deployment::validate_runtime_raw` (`src/boundary/model_deployment.rs:219`)
- `boundary::model_deployment::validate_runtime_model_config_raw` (`src/boundary/model_deployment.rs:244`)
- `boundary::model_deployment::reports_backend_qualified_raw` (`src/boundary/model_deployment.rs:307`)
- `boundary::model_families::gemma4::weights::runtime_config_dict` (`src/boundary/model_families/gemma4/weights.rs:176`)
- `boundary::tensor_runtime::primitive_runtime_argument` (`src/boundary/tensor_runtime.rs:4928`)
- `boundary::tensor_runtime::model_runtime_admitted_by_runtime_gate` (`src/boundary/tensor_runtime.rs:5715`)

### Opaque executable and tracked types

- `boundary::backend_certificates::kv_store::RawDType` (`src/boundary/backend_certificates/kv_store.rs:20`)
- `boundary::backend_certificates::kv_store::RawDType` (`src/boundary/backend_certificates/kv_store.rs:211`)
- `boundary::backend_certificates::kv_store::RawDType` (`src/boundary/backend_certificates/kv_store.rs:402`)
- `boundary::backend_certificates::kv_store::RawDType` (`src/boundary/backend_certificates/kv_store.rs:593`)
- `boundary::sampler::SamplerState` (`src/boundary/sampler.rs:10`)
- `boundary::scalar::Scalar` (`src/boundary/scalar.rs:12`)
- `boundary::tensor_runtime::TensorId` (`src/boundary/tensor_runtime.rs:84`)
- `boundary::tensor_runtime::Tensor` (`src/boundary/tensor_runtime.rs:96`)
- `boundary::tensor_runtime::CudaGraphOverlay` (`src/boundary/tensor_runtime.rs:135`)
- `boundary::tensor_runtime::TensorPerm` (`src/boundary/tensor_runtime.rs:184`)
- `boundary::tensor_runtime::ModelWeightsPerms` (`src/boundary/tensor_runtime.rs:2649`)
- `boundary::tensor_runtime::KVCachePerms` (`src/boundary/tensor_runtime.rs:3206`)
- `boundary::tensor_runtime::RuntimeCapabilityHandle` (`src/boundary/tensor_runtime.rs:4894`)

### Uninterpreted functions

- `boundary::attention_operator::scale_log2` (`src/boundary/attention_operator.rs:20`)
- `boundary::backend_certificates::add::raw_o_cell` (`src/boundary/backend_certificates/add.rs:32`)
- `boundary::backend_certificates::attention::merge_output_cell` (`src/boundary/backend_certificates/attention.rs:26`)
- `boundary::backend_certificates::attention::merge_output_cell` (`src/boundary/backend_certificates/attention.rs:180`)
- `boundary::backend_certificates::attention::merge_output_cell` (`src/boundary/backend_certificates/attention.rs:334`)
- `boundary::backend_certificates::attention::split_o_cell` (`src/boundary/backend_certificates/attention.rs:541`)
- `boundary::backend_certificates::attention::split_lse_cell` (`src/boundary/backend_certificates/attention.rs:549`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_used_assumption_0` (`src/boundary/backend_certificates/attention.rs:771`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_external_obligation_0` (`src/boundary/backend_certificates/attention.rs:778`)
- `boundary::backend_certificates::attention::split_o_cell` (`src/boundary/backend_certificates/attention.rs:1816`)
- `boundary::backend_certificates::attention::split_lse_cell` (`src/boundary/backend_certificates/attention.rs:1824`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_used_assumption_0` (`src/boundary/backend_certificates/attention.rs:2046`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_external_obligation_0` (`src/boundary/backend_certificates/attention.rs:2053`)
- `boundary::backend_certificates::attention::split_o_cell` (`src/boundary/backend_certificates/attention.rs:3091`)
- `boundary::backend_certificates::attention::split_lse_cell` (`src/boundary/backend_certificates/attention.rs:3099`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_used_assumption_0` (`src/boundary/backend_certificates/attention.rs:3321`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_external_obligation_0` (`src/boundary/backend_certificates/attention.rs:3328`)
- `boundary::backend_certificates::attention::split_o_cell` (`src/boundary/backend_certificates/attention.rs:4366`)
- `boundary::backend_certificates::attention::split_lse_cell` (`src/boundary/backend_certificates/attention.rs:4374`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_used_assumption_0` (`src/boundary/backend_certificates/attention.rs:4596`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_external_obligation_0` (`src/boundary/backend_certificates/attention.rs:4603`)
- `boundary::backend_certificates::attention::split_o_cell` (`src/boundary/backend_certificates/attention.rs:5641`)
- `boundary::backend_certificates::attention::split_lse_cell` (`src/boundary/backend_certificates/attention.rs:5649`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_used_assumption_0` (`src/boundary/backend_certificates/attention.rs:5871`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_external_obligation_0` (`src/boundary/backend_certificates/attention.rs:5878`)
- `boundary::backend_certificates::attention::split_o_cell` (`src/boundary/backend_certificates/attention.rs:6916`)
- `boundary::backend_certificates::attention::split_lse_cell` (`src/boundary/backend_certificates/attention.rs:6924`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_used_assumption_0` (`src/boundary/backend_certificates/attention.rs:7146`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_external_obligation_0` (`src/boundary/backend_certificates/attention.rs:7153`)
- `boundary::backend_certificates::attention::split_o_cell` (`src/boundary/backend_certificates/attention.rs:8191`)
- `boundary::backend_certificates::attention::split_lse_cell` (`src/boundary/backend_certificates/attention.rs:8199`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_used_assumption_0` (`src/boundary/backend_certificates/attention.rs:8421`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_external_obligation_0` (`src/boundary/backend_certificates/attention.rs:8428`)
- `boundary::backend_certificates::attention::raw_o_cell` (`src/boundary/backend_certificates/attention.rs:9466`)
- `boundary::backend_certificates::attention::raw_lse_cell` (`src/boundary/backend_certificates/attention.rs:9474`)
- `boundary::backend_certificates::attention::raw_selected_row_prefix_equivalence_used_assumption_0` (`src/boundary/backend_certificates/attention.rs:9694`)
- `boundary::backend_certificates::attention::raw_selected_row_prefix_equivalence_external_obligation_0` (`src/boundary/backend_certificates/attention.rs:9701`)
- `boundary::backend_certificates::attention::raw_o_cell` (`src/boundary/backend_certificates/attention.rs:10555`)
- `boundary::backend_certificates::attention::raw_lse_cell` (`src/boundary/backend_certificates/attention.rs:10563`)
- `boundary::backend_certificates::attention::raw_selected_row_prefix_equivalence_used_assumption_0` (`src/boundary/backend_certificates/attention.rs:10783`)
- `boundary::backend_certificates::attention::raw_selected_row_prefix_equivalence_external_obligation_0` (`src/boundary/backend_certificates/attention.rs:10790`)
- `boundary::backend_certificates::embedding::raw_o_cell` (`src/boundary/backend_certificates/embedding.rs:34`)
- `boundary::backend_certificates::embedding::raw_o_cell` (`src/boundary/backend_certificates/embedding.rs:297`)
- `boundary::backend_certificates::embedding::raw_o_cell` (`src/boundary/backend_certificates/embedding.rs:560`)
- `boundary::backend_certificates::embedding::raw_o_cell` (`src/boundary/backend_certificates/embedding.rs:823`)
- `boundary::backend_certificates::gelu_tanh_mul::raw_o_cell` (`src/boundary/backend_certificates/gelu_tanh_mul.rs:32`)
- `boundary::backend_certificates::head_rms_norm::raw_o_cell` (`src/boundary/backend_certificates/head_rms_norm.rs:34`)
- `boundary::backend_certificates::head_rms_norm::raw_o_cell` (`src/boundary/backend_certificates/head_rms_norm.rs:296`)
- `boundary::backend_certificates::head_rms_norm::raw_o_cell` (`src/boundary/backend_certificates/head_rms_norm.rs:558`)
- `boundary::backend_certificates::head_rms_norm::raw_o_cell` (`src/boundary/backend_certificates/head_rms_norm.rs:820`)
- `boundary::backend_certificates::head_rms_norm::raw_o_cell` (`src/boundary/backend_certificates/head_rms_norm.rs:1082`)
- `boundary::backend_certificates::head_rms_norm::raw_o_cell` (`src/boundary/backend_certificates/head_rms_norm.rs:1344`)
- `boundary::backend_certificates::head_rms_norm::raw_o_cell` (`src/boundary/backend_certificates/head_rms_norm.rs:1606`)
- `boundary::backend_certificates::head_rms_norm::raw_o_cell` (`src/boundary/backend_certificates/head_rms_norm.rs:1868`)
- `boundary::backend_certificates::head_rms_norm::raw_o_cell` (`src/boundary/backend_certificates/head_rms_norm.rs:2130`)
- `boundary::backend_certificates::head_rms_norm::raw_o_cell` (`src/boundary/backend_certificates/head_rms_norm.rs:2392`)
- `boundary::backend_certificates::kv_store::raw_cache_cell` (`src/boundary/backend_certificates/kv_store.rs:35`)
- `boundary::backend_certificates::kv_store::raw_exact_effect_external_obligation_0` (`src/boundary/backend_certificates/kv_store.rs:94`)
- `boundary::backend_certificates::kv_store::raw_exact_effect_external_obligation_1` (`src/boundary/backend_certificates/kv_store.rs:95`)
- `boundary::backend_certificates::kv_store::raw_exact_effect_external_obligation_2` (`src/boundary/backend_certificates/kv_store.rs:96`)
- `boundary::backend_certificates::kv_store::float_dtype` (`src/boundary/backend_certificates/kv_store.rs:139`)
- `boundary::backend_certificates::kv_store::int_dtype` (`src/boundary/backend_certificates/kv_store.rs:140`)
- `boundary::backend_certificates::kv_store::raw_cache_cell` (`src/boundary/backend_certificates/kv_store.rs:226`)
- `boundary::backend_certificates::kv_store::raw_exact_effect_external_obligation_0` (`src/boundary/backend_certificates/kv_store.rs:285`)
- `boundary::backend_certificates::kv_store::raw_exact_effect_external_obligation_1` (`src/boundary/backend_certificates/kv_store.rs:286`)
- `boundary::backend_certificates::kv_store::raw_exact_effect_external_obligation_2` (`src/boundary/backend_certificates/kv_store.rs:287`)
- `boundary::backend_certificates::kv_store::float_dtype` (`src/boundary/backend_certificates/kv_store.rs:330`)
- `boundary::backend_certificates::kv_store::int_dtype` (`src/boundary/backend_certificates/kv_store.rs:331`)
- `boundary::backend_certificates::kv_store::raw_cache_cell` (`src/boundary/backend_certificates/kv_store.rs:417`)
- `boundary::backend_certificates::kv_store::raw_exact_effect_external_obligation_0` (`src/boundary/backend_certificates/kv_store.rs:476`)
- `boundary::backend_certificates::kv_store::raw_exact_effect_external_obligation_1` (`src/boundary/backend_certificates/kv_store.rs:477`)
- `boundary::backend_certificates::kv_store::raw_exact_effect_external_obligation_2` (`src/boundary/backend_certificates/kv_store.rs:478`)
- `boundary::backend_certificates::kv_store::float_dtype` (`src/boundary/backend_certificates/kv_store.rs:521`)
- `boundary::backend_certificates::kv_store::int_dtype` (`src/boundary/backend_certificates/kv_store.rs:522`)
- `boundary::backend_certificates::kv_store::raw_cache_cell` (`src/boundary/backend_certificates/kv_store.rs:608`)
- `boundary::backend_certificates::kv_store::raw_exact_effect_external_obligation_0` (`src/boundary/backend_certificates/kv_store.rs:667`)
- `boundary::backend_certificates::kv_store::raw_exact_effect_external_obligation_1` (`src/boundary/backend_certificates/kv_store.rs:668`)
- `boundary::backend_certificates::kv_store::raw_exact_effect_external_obligation_2` (`src/boundary/backend_certificates/kv_store.rs:669`)
- `boundary::backend_certificates::kv_store::float_dtype` (`src/boundary/backend_certificates/kv_store.rs:712`)
- `boundary::backend_certificates::kv_store::int_dtype` (`src/boundary/backend_certificates/kv_store.rs:713`)
- `boundary::backend_certificates::linear::raw_c_cell` (`src/boundary/backend_certificates/linear.rs:33`)
- `boundary::backend_certificates::offset_head_rms_norm::raw_o_cell` (`src/boundary/backend_certificates/offset_head_rms_norm.rs:34`)
- `boundary::backend_certificates::offset_head_rms_norm::raw_o_cell` (`src/boundary/backend_certificates/offset_head_rms_norm.rs:296`)
- `boundary::backend_certificates::offset_head_rms_norm::raw_o_cell` (`src/boundary/backend_certificates/offset_head_rms_norm.rs:558`)
- `boundary::backend_certificates::offset_head_rms_norm::raw_o_cell` (`src/boundary/backend_certificates/offset_head_rms_norm.rs:820`)
- `boundary::backend_certificates::offset_head_rms_norm::raw_o_cell` (`src/boundary/backend_certificates/offset_head_rms_norm.rs:1082`)
- `boundary::backend_certificates::offset_rms_norm::raw_o_cell` (`src/boundary/backend_certificates/offset_rms_norm.rs:33`)
- `boundary::backend_certificates::qkv::raw_oq_cell` (`src/boundary/backend_certificates/qkv.rs:38`)
- `boundary::backend_certificates::qkv::raw_ok_cell` (`src/boundary/backend_certificates/qkv.rs:46`)
- `boundary::backend_certificates::qkv::raw_ov_cell` (`src/boundary/backend_certificates/qkv.rs:54`)
- `boundary::backend_certificates::residual_rms_norm::raw_o_cell` (`src/boundary/backend_certificates/residual_rms_norm.rs:35`)
- `boundary::backend_certificates::residual_rms_norm::raw_residual_out_cell` (`src/boundary/backend_certificates/residual_rms_norm.rs:43`)
- `boundary::backend_certificates::rms_norm::raw_o_cell` (`src/boundary/backend_certificates/rms_norm.rs:33`)
- `boundary::backend_certificates::rotary::raw_o_cell` (`src/boundary/backend_certificates/rotary.rs:34`)
- `boundary::backend_certificates::rotary::raw_o_cell` (`src/boundary/backend_certificates/rotary.rs:320`)
- `boundary::backend_certificates::rotary::raw_o_cell` (`src/boundary/backend_certificates/rotary.rs:606`)
- `boundary::backend_certificates::scale::raw_o_cell` (`src/boundary/backend_certificates/scale.rs:32`)
- `boundary::backend_certificates::scaled_embedding::raw_o_cell` (`src/boundary/backend_certificates/scaled_embedding.rs:35`)
- `boundary::backend_certificates::scaled_embedding::raw_o_cell` (`src/boundary/backend_certificates/scaled_embedding.rs:311`)
- `boundary::backend_certificates::scaled_embedding::raw_o_cell` (`src/boundary/backend_certificates/scaled_embedding.rs:587`)
- `boundary::backend_certificates::silu_mul::raw_o_cell` (`src/boundary/backend_certificates/silu_mul.rs:32`)
- `boundary::backend_certificates::softcap::raw_o_cell` (`src/boundary/backend_certificates/softcap.rs:32`)
- `boundary::backend_certificates::support::generated_kernel_allocation_cell` (`src/boundary/backend_certificates/support.rs:16`)
- `boundary::dense_layer_primitives::sqrt_hidden_size_scale_repr` (`src/boundary/dense_layer_primitives.rs:28`)
- `boundary::dense_layer_primitives::merge_attention_heads_row_repr` (`src/boundary/dense_layer_primitives.rs:371`)
- `boundary::embedding_operator::scale_parameter` (`src/boundary/embedding_operator.rs:17`)
- `boundary::scalar::positive_float_parameter_valid` (`src/boundary/scalar.rs:19`)
- `boundary::scalar::float_parameter_scalar_repr` (`src/boundary/scalar.rs:23`)
- `boundary::tensor_runtime::id` (`src/boundary/tensor_runtime.rs:111`)
- `boundary::tensor_runtime::cuda_graph_replay_fidelity` (`src/boundary/tensor_runtime.rs:132`)
- `boundary::tensor_runtime::id` (`src/boundary/tensor_runtime.rs:192`)
- `boundary::tensor_runtime::repr_1d` (`src/boundary/tensor_runtime.rs:194`)
- `boundary::tensor_runtime::repr_2d` (`src/boundary/tensor_runtime.rs:195`)
- `boundary::tensor_runtime::int_repr_1d` (`src/boundary/tensor_runtime.rs:196`)
- `boundary::tensor_runtime::block_table_repr` (`src/boundary/tensor_runtime.rs:197`)
- `boundary::tensor_runtime::kv_cache_repr` (`src/boundary/tensor_runtime.rs:198`)
- `boundary::tensor_runtime::view_as_kv_row_repr` (`src/boundary/tensor_runtime.rs:807`)
- `boundary::tensor_runtime::rope_cos_row_with_config_repr` (`src/boundary/tensor_runtime.rs:841`)
- `boundary::tensor_runtime::rope_sin_row_with_config_repr` (`src/boundary/tensor_runtime.rs:845`)
- `boundary::tensor_runtime::paged_attention_numeric_domain` (`src/boundary/tensor_runtime.rs:1427`)
- `boundary::tensor_runtime::sample_from_repr` (`src/boundary/tensor_runtime.rs:1676`)
- `boundary::tensor_runtime::architecture` (`src/boundary/tensor_runtime.rs:2654`)
- `boundary::tensor_runtime::num_layers` (`src/boundary/tensor_runtime.rs:2655`)
- `boundary::tensor_runtime::qwen3_config` (`src/boundary/tensor_runtime.rs:2656`)
- `boundary::tensor_runtime::llama3_config` (`src/boundary/tensor_runtime.rs:2657`)
- `boundary::tensor_runtime::gemma3_config` (`src/boundary/tensor_runtime.rs:2658`)
- `boundary::tensor_runtime::gemma4_config` (`src/boundary/tensor_runtime.rs:2659`)
- `boundary::tensor_runtime::four_norm_gated_weights` (`src/boundary/tensor_runtime.rs:2660`)
- `boundary::tensor_runtime::qwen3_layer` (`src/boundary/tensor_runtime.rs:2673`)
- `boundary::tensor_runtime::llama3_layer` (`src/boundary/tensor_runtime.rs:2674`)
- `boundary::tensor_runtime::gemma3_layer` (`src/boundary/tensor_runtime.rs:2675`)
- `boundary::tensor_runtime::gemma3_attention_kind` (`src/boundary/tensor_runtime.rs:2676`)
- `boundary::tensor_runtime::gemma3_hidden_size` (`src/boundary/tensor_runtime.rs:2677`)
- `boundary::tensor_runtime::gemma3_sliding_window` (`src/boundary/tensor_runtime.rs:2678`)
- `boundary::tensor_runtime::embed_weight_id` (`src/boundary/tensor_runtime.rs:2694`)
- `boundary::tensor_runtime::final_norm_id` (`src/boundary/tensor_runtime.rs:2695`)
- `boundary::tensor_runtime::lm_head_id` (`src/boundary/tensor_runtime.rs:2696`)
- `boundary::tensor_runtime::embed_weight_repr` (`src/boundary/tensor_runtime.rs:2697`)
- `boundary::tensor_runtime::final_norm_repr` (`src/boundary/tensor_runtime.rs:2698`)
- `boundary::tensor_runtime::lm_head_repr` (`src/boundary/tensor_runtime.rs:2699`)
- `boundary::tensor_runtime::len` (`src/boundary/tensor_runtime.rs:3211`)
- `boundary::tensor_runtime::k_id` (`src/boundary/tensor_runtime.rs:3212`)
- `boundary::tensor_runtime::v_id` (`src/boundary/tensor_runtime.rs:3213`)
- `boundary::tensor_runtime::k_repr` (`src/boundary/tensor_runtime.rs:3214`)
- `boundary::tensor_runtime::v_repr` (`src/boundary/tensor_runtime.rs:3215`)
- `boundary::tensor_runtime::extracted` (`src/boundary/tensor_runtime.rs:3221`)

### Trusted proof functions

- `boundary::backend_certificates::add::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/add.rs:93`)
- `boundary::backend_certificates::attention::merge_batch_invariance_certificate` (`src/boundary/backend_certificates/attention.rs:85`)
- `boundary::backend_certificates::attention::merge_batch_invariance_certificate` (`src/boundary/backend_certificates/attention.rs:239`)
- `boundary::backend_certificates::attention::merge_batch_invariance_certificate` (`src/boundary/backend_certificates/attention.rs:393`)
- `boundary::backend_certificates::attention::split_batch_invariance_certificate` (`src/boundary/backend_certificates/attention.rs:712`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_certificate` (`src/boundary/backend_certificates/attention.rs:916`)
- `boundary::backend_certificates::attention::split_batch_invariance_certificate` (`src/boundary/backend_certificates/attention.rs:1987`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_certificate` (`src/boundary/backend_certificates/attention.rs:2191`)
- `boundary::backend_certificates::attention::split_batch_invariance_certificate` (`src/boundary/backend_certificates/attention.rs:3262`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_certificate` (`src/boundary/backend_certificates/attention.rs:3466`)
- `boundary::backend_certificates::attention::split_batch_invariance_certificate` (`src/boundary/backend_certificates/attention.rs:4537`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_certificate` (`src/boundary/backend_certificates/attention.rs:4741`)
- `boundary::backend_certificates::attention::split_batch_invariance_certificate` (`src/boundary/backend_certificates/attention.rs:5812`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_certificate` (`src/boundary/backend_certificates/attention.rs:6016`)
- `boundary::backend_certificates::attention::split_batch_invariance_certificate` (`src/boundary/backend_certificates/attention.rs:7087`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_certificate` (`src/boundary/backend_certificates/attention.rs:7291`)
- `boundary::backend_certificates::attention::split_batch_invariance_certificate` (`src/boundary/backend_certificates/attention.rs:8362`)
- `boundary::backend_certificates::attention::split_selected_row_prefix_equivalence_certificate` (`src/boundary/backend_certificates/attention.rs:8566`)
- `boundary::backend_certificates::attention::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/attention.rs:9635`)
- `boundary::backend_certificates::attention::raw_selected_row_prefix_equivalence_certificate` (`src/boundary/backend_certificates/attention.rs:9836`)
- `boundary::backend_certificates::attention::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/attention.rs:10724`)
- `boundary::backend_certificates::attention::raw_selected_row_prefix_equivalence_certificate` (`src/boundary/backend_certificates/attention.rs:10925`)
- `boundary::backend_certificates::embedding::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/embedding.rs:93`)
- `boundary::backend_certificates::embedding::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/embedding.rs:356`)
- `boundary::backend_certificates::embedding::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/embedding.rs:619`)
- `boundary::backend_certificates::embedding::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/embedding.rs:882`)
- `boundary::backend_certificates::gelu_tanh_mul::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/gelu_tanh_mul.rs:91`)
- `boundary::backend_certificates::head_rms_norm::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/head_rms_norm.rs:91`)
- `boundary::backend_certificates::head_rms_norm::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/head_rms_norm.rs:353`)
- `boundary::backend_certificates::head_rms_norm::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/head_rms_norm.rs:615`)
- `boundary::backend_certificates::head_rms_norm::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/head_rms_norm.rs:877`)
- `boundary::backend_certificates::head_rms_norm::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/head_rms_norm.rs:1139`)
- `boundary::backend_certificates::head_rms_norm::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/head_rms_norm.rs:1401`)
- `boundary::backend_certificates::head_rms_norm::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/head_rms_norm.rs:1663`)
- `boundary::backend_certificates::head_rms_norm::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/head_rms_norm.rs:1925`)
- `boundary::backend_certificates::head_rms_norm::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/head_rms_norm.rs:2187`)
- `boundary::backend_certificates::head_rms_norm::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/head_rms_norm.rs:2449`)
- `boundary::backend_certificates::kv_store::raw_exact_effect_certificate` (`src/boundary/backend_certificates/kv_store.rs:129`)
- `boundary::backend_certificates::kv_store::raw_exact_effect_certificate` (`src/boundary/backend_certificates/kv_store.rs:320`)
- `boundary::backend_certificates::kv_store::raw_exact_effect_certificate` (`src/boundary/backend_certificates/kv_store.rs:511`)
- `boundary::backend_certificates::kv_store::raw_exact_effect_certificate` (`src/boundary/backend_certificates/kv_store.rs:702`)
- `boundary::backend_certificates::linear::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/linear.rs:96`)
- `boundary::backend_certificates::offset_head_rms_norm::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/offset_head_rms_norm.rs:91`)
- `boundary::backend_certificates::offset_head_rms_norm::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/offset_head_rms_norm.rs:353`)
- `boundary::backend_certificates::offset_head_rms_norm::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/offset_head_rms_norm.rs:615`)
- `boundary::backend_certificates::offset_head_rms_norm::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/offset_head_rms_norm.rs:877`)
- `boundary::backend_certificates::offset_head_rms_norm::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/offset_head_rms_norm.rs:1139`)
- `boundary::backend_certificates::offset_rms_norm::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/offset_rms_norm.rs:92`)
- `boundary::backend_certificates::qkv::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/qkv.rs:148`)
- `boundary::backend_certificates::residual_rms_norm::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/residual_rms_norm.rs:114`)
- `boundary::backend_certificates::rms_norm::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/rms_norm.rs:92`)
- `boundary::backend_certificates::rotary::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/rotary.rs:97`)
- `boundary::backend_certificates::rotary::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/rotary.rs:383`)
- `boundary::backend_certificates::rotary::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/rotary.rs:669`)
- `boundary::backend_certificates::scale::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/scale.rs:90`)
- `boundary::backend_certificates::scaled_embedding::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/scaled_embedding.rs:96`)
- `boundary::backend_certificates::scaled_embedding::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/scaled_embedding.rs:372`)
- `boundary::backend_certificates::scaled_embedding::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/scaled_embedding.rs:648`)
- `boundary::backend_certificates::silu_mul::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/silu_mul.rs:91`)
- `boundary::backend_certificates::softcap::raw_batch_invariance_certificate` (`src/boundary/backend_certificates/softcap.rs:87`)
- `boundary::tensor_runtime::tracked_borrow_four_norm_gated_weights` (`src/boundary/tensor_runtime.rs:2665`)
- `boundary::tensor_runtime::tracked_borrow_qwen3_layer` (`src/boundary/tensor_runtime.rs:2706`)
- `boundary::tensor_runtime::tracked_borrow_llama3_layer` (`src/boundary/tensor_runtime.rs:2717`)
- `boundary::tensor_runtime::tracked_borrow_gemma3_layer` (`src/boundary/tensor_runtime.rs:2750`)
- `boundary::tensor_runtime::tracked_borrow_embed_weight` (`src/boundary/tensor_runtime.rs:2764`)
- `boundary::tensor_runtime::tracked_borrow_final_norm` (`src/boundary/tensor_runtime.rs:2776`)
- `boundary::tensor_runtime::tracked_borrow_lm_head` (`src/boundary/tensor_runtime.rs:2788`)
- `boundary::tensor_runtime::tracked_take_layer` (`src/boundary/tensor_runtime.rs:3229`)
- `boundary::tensor_runtime::tracked_put_layer` (`src/boundary/tensor_runtime.rs:3262`)

### Trusted executable functions (`external_body`)

- `boundary::dense_layer_primitives::rotary_embed_raw` (`src/boundary/dense_layer_primitives.rs:231`)
- `boundary::four_norm_gated_primitives::scaled_embed_raw` (`src/boundary/four_norm_gated_primitives.rs:239`)
- `boundary::four_norm_gated_primitives::rms_norm_raw` (`src/boundary/four_norm_gated_primitives.rs:324`)
- `boundary::four_norm_gated_primitives::add_raw` (`src/boundary/four_norm_gated_primitives.rs:414`)
- `boundary::four_norm_gated_primitives::gelu_tanh_mul_raw` (`src/boundary/four_norm_gated_primitives.rs:503`)
- `boundary::four_norm_gated_primitives::qk_norm_raw` (`src/boundary/four_norm_gated_primitives.rs:649`)
- `boundary::four_norm_gated_primitives::rotary_embed_raw` (`src/boundary/four_norm_gated_primitives.rs:790`)
- `boundary::four_norm_gated_primitives::value_norm_raw` (`src/boundary/four_norm_gated_primitives.rs:968`)
- `boundary::four_norm_gated_primitives::scale_raw` (`src/boundary/four_norm_gated_primitives.rs:1046`)
- `boundary::four_norm_gated_primitives::softcap_raw` (`src/boundary/four_norm_gated_primitives.rs:1115`)
- `boundary::four_norm_gated_primitives::paged_attention_raw` (`src/boundary/four_norm_gated_primitives.rs:1229`)
- `boundary::model_families::gemma3::deployment::init_runtime_raw` (`src/boundary/model_families/gemma3/deployment.rs:15`)
- `boundary::model_families::gemma3::deployment::validate_runtime` (`src/boundary/model_families/gemma3/deployment.rs:37`)
- `boundary::model_families::gemma3::deployment::reports_backend_qualified` (`src/boundary/model_families/gemma3/deployment.rs:152`)
- `boundary::model_families::gemma3::deployment::load_checkpoint` (`src/boundary/model_families/gemma3/deployment.rs:204`)
- `boundary::model_families::gemma3::weights::bind_model_weights_perms` (`src/boundary/model_families/gemma3/weights.rs:189`)
- `boundary::model_families::gemma4::deployment::init_runtime_raw` (`src/boundary/model_families/gemma4/deployment.rs:15`)
- `boundary::model_families::gemma4::deployment::validate_runtime` (`src/boundary/model_families/gemma4/deployment.rs:31`)
- `boundary::model_families::gemma4::deployment::reports_backend_qualified` (`src/boundary/model_families/gemma4/deployment.rs:120`)
- `boundary::model_families::gemma4::deployment::load_checkpoint` (`src/boundary/model_families/gemma4/deployment.rs:152`)
- `boundary::model_families::gemma4::weights::bind_model_weights_perms` (`src/boundary/model_families/gemma4/weights.rs:137`)
- `boundary::model_families::llama3::deployment::init_runtime_raw` (`src/boundary/model_families/llama3/deployment.rs:15`)
- `boundary::model_families::llama3::deployment::validate_runtime` (`src/boundary/model_families/llama3/deployment.rs:38`)
- `boundary::model_families::llama3::deployment::reports_backend_qualified` (`src/boundary/model_families/llama3/deployment.rs:160`)
- `boundary::model_families::llama3::deployment::load_checkpoint` (`src/boundary/model_families/llama3/deployment.rs:204`)
- `boundary::model_families::llama3::weights::bind_model_weights_perms` (`src/boundary/model_families/llama3/weights.rs:176`)
- `boundary::model_families::qwen3::deployment::init_runtime_raw` (`src/boundary/model_families/qwen3/deployment.rs:15`)
- `boundary::model_families::qwen3::deployment::validate_runtime` (`src/boundary/model_families/qwen3/deployment.rs:38`)
- `boundary::model_families::qwen3::deployment::reports_backend_qualified` (`src/boundary/model_families/qwen3/deployment.rs:140`)
- `boundary::model_families::qwen3::deployment::load_checkpoint` (`src/boundary/model_families/qwen3/deployment.rs:187`)
- `boundary::model_families::qwen3::weights::bind_model_weights_perms` (`src/boundary/model_families/qwen3/weights.rs:202`)
- `boundary::model_forward_graph::model_forward_cuda_graph_overlay_raw` (`src/boundary/model_forward_graph.rs:27`)
- `boundary::sampler::empty` (`src/boundary/sampler.rs:16`)
- `boundary::tensor_runtime::init_cuda_graph_overlay` (`src/boundary/tensor_runtime.rs:143`)
- `boundary::tensor_runtime::cuda_graph_overlay_stats_json` (`src/boundary/tensor_runtime.rs:162`)
- `boundary::tensor_runtime::linear_raw` (`src/boundary/tensor_runtime.rs:1743`)
- `boundary::tensor_runtime::qkv_linear_raw` (`src/boundary/tensor_runtime.rs:1875`)
- `boundary::tensor_runtime::embed_raw` (`src/boundary/tensor_runtime.rs:2007`)
- `boundary::tensor_runtime::rms_norm_raw` (`src/boundary/tensor_runtime.rs:2086`)
- `boundary::tensor_runtime::add_rms_norm_raw` (`src/boundary/tensor_runtime.rs:2182`)
- `boundary::tensor_runtime::qk_norm_raw` (`src/boundary/tensor_runtime.rs:2289`)
- `boundary::tensor_runtime::view_as_kv` (`src/boundary/tensor_runtime.rs:2377`)
- `boundary::tensor_runtime::merge_attention_heads` (`src/boundary/tensor_runtime.rs:2414`)
- `boundary::tensor_runtime::split_last_axis_halves` (`src/boundary/tensor_runtime.rs:2450`)
- `boundary::tensor_runtime::silu_and_mul_raw` (`src/boundary/tensor_runtime.rs:2536`)
- `boundary::tensor_runtime::from_pylist_2d` (`src/boundary/tensor_runtime.rs:2580`)
- `boundary::tensor_runtime::token_tensor` (`src/boundary/tensor_runtime.rs:3058`)
- `boundary::tensor_runtime::position_tensor` (`src/boundary/tensor_runtime.rs:3084`)
- `boundary::tensor_runtime::slot_tensor` (`src/boundary/tensor_runtime.rs:3110`)
- `boundary::tensor_runtime::block_tables_tensor` (`src/boundary/tensor_runtime.rs:3136`)
- `boundary::tensor_runtime::seq_lens_tensor` (`src/boundary/tensor_runtime.rs:3163`)
- `boundary::tensor_runtime::init_kv_caches` (`src/boundary/tensor_runtime.rs:3374`)
- `boundary::tensor_runtime::init_layer_model_kv_caches_raw` (`src/boundary/tensor_runtime.rs:3442`)
- `boundary::tensor_runtime::store_kv_cache_raw` (`src/boundary/tensor_runtime.rs:4549`)
- `boundary::tensor_runtime::paged_attention_raw` (`src/boundary/tensor_runtime.rs:4672`)
- `boundary::tensor_runtime::select_last_hidden_rows` (`src/boundary/tensor_runtime.rs:4757`)
- `boundary::tensor_runtime::sample_tokens_rows` (`src/boundary/tensor_runtime.rs:4811`)
- `boundary::tensor_runtime::deployment_sha256_plan_id` (`src/boundary/tensor_runtime.rs:5656`)
