# Serving determinism and its assumptions

This ledger connects the [claim manifest](claim_surface.json) to the [engine proof](../src/proof.rs), kernel certificates and trusted declarations. `scripts/audit/claim_ledger.py` checks the references and generates this file. Run `make verify` to check the proofs.

## Coverage

The manifest lists 3 properties, 4 supporting entry points and 3 deployment assumptions.

The table counts imported theorems with direct checked callers. A theorem can serve multiple families. Each implementation of an interface has its own qualification record.

| Family | Shared theorems with checked callers |
|---|---:|
| `gemma3` | 27 |
| `gemma4` | 28 |
| `llama3` | 17 |
| `qwen3` | 17 |

## Properties

Reviewers judge whether each statement captures the intended property. `verus_checked` names the verification method. Generating this ledger does not run Verus.

### `engine_satisfies_parameterized_serving_spec`

[`proof::lemma_serving_deterministic`](../src/proof.rs)

| Field | Manifest entry |
|---|---|
| Role | `intent_trusted_determinism_instantiation` |
| Method | `verus_checked` |
| Premises | `paged_attention_numeric_domain` |
| Conclusions | `deterministic`, `system` |
| Scope | `initialized_execution_with_fresh_requests`, `structural_engine_transition_contracts`, `conditional_numeric_domain`, `logits_token_observations_existing_scalar_representation`, `common_available_prefix_only`, `same_qualified_kernel_plan_only`, `no_progress_or_completion` |

### `initialization_establishes_serving_invariant`

[`proof::serving::refinement::lemma_init_establishes_serving_inv`](../src/proof/serving/refinement.rs)

| Field | Manifest entry |
|---|---|
| Role | `intent_trusted_invariant_establishment` |
| Method | `verus_checked` |
| Premises | `serving_init_relation` |
| Conclusions | `serving_inv` |
| Scope | `valid_fresh_requests_only`, `caller_supplied_deployment_resources`, `gemma3_gemma4_llama3_qwen3_text_closed_dispatch`, `fixed_semantic_model` |

### `one_step_logit_determinism`

[`proof::serving::refinement::lemma_step_logits_match_reference`](../src/proof/serving/refinement.rs)

| Field | Manifest entry |
|---|---|
| Role | `intent_trusted_one_step_property` |
| Method | `verus_checked` |
| Premises | `paged_attention_numeric_domain`, `serving_inv`, `serving_step_relation` |
| Conclusions | `serving_inv`, `step_logits_match_reference` |
| Scope | `conditional_numeric_domain`, `sampler_free_logits_only`, `gemma3_gemma4_llama3_qwen3_text_closed_dispatch`, `fixed_semantic_model`, `no_progress_or_completion` |

## Supporting entry points and corollaries

These functions connect the proof to engine initialization, individual steps and traces.

### `executable_observable_step`

[`proof::engine::refinement::architecture_persistent_semantic_refinement_observable_step_exec`](../src/proof/engine/refinement.rs)

| Field | Manifest entry |
|---|---|
| Role | `supporting_checked_entrypoint` |
| Method | `verus_checked` |
| Premises | `cuda_graph_replay_fidelity`, `paged_attention_numeric_domain`, `architecture_persistent_semantic_runtime_inv` |
| Conclusions | `architecture_step_logits_match_reference`, `architecture_engine_step_relation`, `ibm_step`, `observable_step_agreement`, `architecture_persistent_semantic_runtime_inv` |
| Scope | `cuda_graph_replay_fidelity_when_enabled`, `conditional_numeric_domain`, `gemma3_gemma4_llama3_qwen3_text_closed_dispatch`, `cuda_graph_family_signature_policy`, `no_progress_or_completion` |

### `actual_init_finite_trace`

[`proof::engine::refinement::persistent_semantic_refinement_init_trace_exec`](../src/proof/engine/refinement.rs)

| Field | Manifest entry |
|---|---|
| Role | `supporting_checked_entrypoint` |
| Method | `verus_checked` |
| Premises | `paged_attention_numeric_domain`, `model_execution_valid`, `kv_perms_page_shape`, `initial_request_batch_ready` |
| Conclusions | `observable_serving_trace`, `engine_init_request_relation`, `request_state_view_eq`, `architecture_persistent_semantic_runtime_inv` |
| Scope | `conditional_numeric_domain`, `caller_supplied_runtime_bindings`, `gemma3_gemma4_llama3_qwen3_text_closed_dispatch`, `fixed_semantic_model`, `no_progress_or_completion` |

### `serving_determinism`

[`proof::serving::continuation_agreement::certified::lemma_observable_serving_traces_request_prefix_equal`](../src/proof/serving/continuation_agreement/certified.rs)

| Field | Manifest entry |
|---|---|
| Role | `supporting_checked_entrypoint` |
| Method | `verus_checked` |
| Premises | `observable_serving_trace`, `ibm_semantic_models_equal`, `model_runtime_kernel_plan_id`, `request_sampling_view_eq`, `upto <= trace_samples_for` |
| Conclusions | `left_samples[i] == right_samples[i]` |
| Scope | `certified_traces_only`, `common_available_prefix_only`, `gemma3_gemma4_llama3_qwen3_text_closed_dispatch`, `fixed_semantic_model`, `same_qualified_kernel_plan_only`, `no_progress_or_completion` |

### `dynamic_serving_determinism`

[`proof::serving::continuation_agreement::certified::lemma_dynamic_request_traces_prefix_equal`](../src/proof/serving/continuation_agreement/certified.rs)

| Field | Manifest entry |
|---|---|
| Role | `supporting_checked_entrypoint` |
| Method | `verus_checked` |
| Premises | `dynamic_request_trace`, `arrival_request_view_eq`, `ibm_semantic_models_equal`, `model_runtime_kernel_plan_id`, `upto <= dynamic_trace_samples_for` |
| Conclusions | `left_samples[i] == right_samples[i]` |
| Scope | `certified_traces_only`, `target_id_nonreuse`, `common_available_prefix_only`, `gemma3_gemma4_llama3_qwen3_text_closed_dispatch`, `fixed_semantic_model`, `same_qualified_kernel_plan_only`, `no_progress_or_completion` |

## Imported theorems and direct callers

The audit checks each certificate against its source, specialization and generated module. A `claim_supporting` certificate has at least one direct call from a checked module. The ledger lists all such calls without inferring a transitive path to a top-level theorem.

Each theorem applies to one fixed implementation at a time. Sharing an interface does not establish equality between implementations.

| Interface | Families | Imported theorem | Implementations | Analyzer premises | Direct checked callers |
|---|---|---|---:|---|---|
| `add` | gemma3, gemma4 | `boundary::backend_certificates::add::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::add::row_projection_certificate |
| `attention/merge_d128` | gemma3, llama3, qwen3 | `boundary::backend_certificates::attention::merge_d128::merge_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::attention::merge_d128::project_merge |
| `attention/merge_d256` | gemma3 | `boundary::backend_certificates::attention::merge_d256::merge_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::attention::merge_d256::project_merge |
| `attention/merge_d512` | gemma4 | `boundary::backend_certificates::attention::merge_d512::merge_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::attention::merge_d512::project_merge |
| `attention/split_d128_p2` | gemma3, qwen3 | `boundary::backend_certificates::attention::split_d128_p2::split_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::attention::split_d128_p2::checked_batch_projection |
| `attention/split_d128_p2` | gemma3, qwen3 | `boundary::backend_certificates::attention::split_d128_p2::split_selected_row_prefix_equivalence_certificate` | 1 | `used_assumption` finite(v_block)@masked-backward-dependency (`split_selected_row_prefix_equivalence_used_assumption_0`)<br>`external_obligation` finite(v_block)@masked-backward-dependency (`split_selected_row_prefix_equivalence_external_obligation_0`) | boundary::backend_certificates::attention::split_d128_p2::checked_selected_row_projection |
| `attention/split_d128_p3` | llama3 | `boundary::backend_certificates::attention::split_d128_p3::split_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::attention::split_d128_p3::checked_batch_projection |
| `attention/split_d128_p3` | llama3 | `boundary::backend_certificates::attention::split_d128_p3::split_selected_row_prefix_equivalence_certificate` | 1 | `used_assumption` finite(v_block)@masked-backward-dependency (`split_selected_row_prefix_equivalence_used_assumption_0`)<br>`external_obligation` finite(v_block)@masked-backward-dependency (`split_selected_row_prefix_equivalence_external_obligation_0`) | boundary::backend_certificates::attention::split_d128_p3::checked_selected_row_projection |
| `attention/split_d128_p4` | llama3, qwen3 | `boundary::backend_certificates::attention::split_d128_p4::split_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::attention::split_d128_p4::checked_batch_projection |
| `attention/split_d128_p4` | llama3, qwen3 | `boundary::backend_certificates::attention::split_d128_p4::split_selected_row_prefix_equivalence_certificate` | 1 | `used_assumption` finite(v_block)@masked-backward-dependency (`split_selected_row_prefix_equivalence_used_assumption_0`)<br>`external_obligation` finite(v_block)@masked-backward-dependency (`split_selected_row_prefix_equivalence_external_obligation_0`) | boundary::backend_certificates::attention::split_d128_p4::checked_selected_row_projection |
| `attention/split_d128_p8` | llama3 | `boundary::backend_certificates::attention::split_d128_p8::split_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::attention::split_d128_p8::checked_batch_projection |
| `attention/split_d128_p8` | llama3 | `boundary::backend_certificates::attention::split_d128_p8::split_selected_row_prefix_equivalence_certificate` | 1 | `used_assumption` finite(v_block)@masked-backward-dependency (`split_selected_row_prefix_equivalence_used_assumption_0`)<br>`external_obligation` finite(v_block)@masked-backward-dependency (`split_selected_row_prefix_equivalence_external_obligation_0`) | boundary::backend_certificates::attention::split_d128_p8::checked_selected_row_projection |
| `attention/split_d256_p2` | gemma3 | `boundary::backend_certificates::attention::split_d256_p2::split_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::attention::split_d256_p2::checked_batch_projection |
| `attention/split_d256_p2` | gemma3 | `boundary::backend_certificates::attention::split_d256_p2::split_selected_row_prefix_equivalence_certificate` | 1 | `used_assumption` finite(v_block)@masked-backward-dependency (`split_selected_row_prefix_equivalence_used_assumption_0`)<br>`external_obligation` finite(v_block)@masked-backward-dependency (`split_selected_row_prefix_equivalence_external_obligation_0`) | boundary::backend_certificates::attention::split_d256_p2::checked_selected_row_projection |
| `attention/split_d512_p16` | gemma4 | `boundary::backend_certificates::attention::split_d512_p16::split_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::attention::split_d512_p16::checked_batch_projection |
| `attention/split_d512_p16` | gemma4 | `boundary::backend_certificates::attention::split_d512_p16::split_selected_row_prefix_equivalence_certificate` | 1 | `used_assumption` finite(v_block)@masked-backward-dependency (`split_selected_row_prefix_equivalence_used_assumption_0`)<br>`external_obligation` finite(v_block)@masked-backward-dependency (`split_selected_row_prefix_equivalence_external_obligation_0`) | boundary::backend_certificates::attention::split_d512_p16::checked_selected_row_projection |
| `attention/split_d512_p8` | gemma4 | `boundary::backend_certificates::attention::split_d512_p8::split_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::attention::split_d512_p8::checked_batch_projection |
| `attention/split_d512_p8` | gemma4 | `boundary::backend_certificates::attention::split_d512_p8::split_selected_row_prefix_equivalence_certificate` | 1 | `used_assumption` finite(v_block)@masked-backward-dependency (`split_selected_row_prefix_equivalence_used_assumption_0`)<br>`external_obligation` finite(v_block)@masked-backward-dependency (`split_selected_row_prefix_equivalence_external_obligation_0`) | boundary::backend_certificates::attention::split_d512_p8::checked_selected_row_projection |
| `attention/swa_d128` | gemma3 | `boundary::backend_certificates::attention::swa_d128::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::attention::swa_d128::checked_batch_projection |
| `attention/swa_d128` | gemma3 | `boundary::backend_certificates::attention::swa_d128::raw_selected_row_prefix_equivalence_certificate` | 1 | `used_assumption` finite(v_block)@masked-backward-dependency (`raw_selected_row_prefix_equivalence_used_assumption_0`)<br>`external_obligation` finite(v_block)@masked-backward-dependency (`raw_selected_row_prefix_equivalence_external_obligation_0`) | boundary::backend_certificates::attention::swa_d128::checked_selected_row_projection |
| `attention/swa_d256` | gemma3, gemma4 | `boundary::backend_certificates::attention::swa_d256::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::attention::swa_d256::checked_batch_projection |
| `attention/swa_d256` | gemma3, gemma4 | `boundary::backend_certificates::attention::swa_d256::raw_selected_row_prefix_equivalence_certificate` | 1 | `used_assumption` finite(v_block)@masked-backward-dependency (`raw_selected_row_prefix_equivalence_used_assumption_0`)<br>`external_obligation` finite(v_block)@masked-backward-dependency (`raw_selected_row_prefix_equivalence_external_obligation_0`) | boundary::backend_certificates::attention::swa_d256::checked_selected_row_projection |
| `embedding/geometry_D_1024` | qwen3 | `boundary::backend_certificates::embedding::geometry_D_1024::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::embedding::geometry_D_1024::row_projection_certificate |
| `embedding/geometry_D_3072` | llama3 | `boundary::backend_certificates::embedding::geometry_D_3072::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::embedding::geometry_D_3072::row_projection_certificate |
| `embedding/geometry_D_4096` | llama3, qwen3 | `boundary::backend_certificates::embedding::geometry_D_4096::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::embedding::geometry_D_4096::row_projection_certificate |
| `embedding/geometry_D_8192` | llama3 | `boundary::backend_certificates::embedding::geometry_D_8192::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::embedding::geometry_D_8192::row_projection_certificate |
| `gelu_tanh_mul` | gemma3, gemma4 | `boundary::backend_certificates::gelu_tanh_mul::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::gelu_tanh_mul::row_projection_certificate |
| `head_rms_norm/geometry_D_128_H_16` | qwen3 | `boundary::backend_certificates::head_rms_norm::geometry_D_128_H_16::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::head_rms_norm::geometry_D_128_H_16::row_projection_certificate |
| `head_rms_norm/geometry_D_128_H_32` | qwen3 | `boundary::backend_certificates::head_rms_norm::geometry_D_128_H_32::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::head_rms_norm::geometry_D_128_H_32::row_projection_certificate |
| `head_rms_norm/geometry_D_128_H_8` | qwen3 | `boundary::backend_certificates::head_rms_norm::geometry_D_128_H_8::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::head_rms_norm::geometry_D_128_H_8::row_projection_certificate |
| `head_rms_norm/geometry_D_256_H_16` | gemma4 | `boundary::backend_certificates::head_rms_norm::geometry_D_256_H_16::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::head_rms_norm::geometry_D_256_H_16::row_projection_certificate |
| `head_rms_norm/geometry_D_256_H_32` | gemma4 | `boundary::backend_certificates::head_rms_norm::geometry_D_256_H_32::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::head_rms_norm::geometry_D_256_H_32::row_projection_certificate |
| `head_rms_norm/geometry_D_256_H_8` | gemma4 | `boundary::backend_certificates::head_rms_norm::geometry_D_256_H_8::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::head_rms_norm::geometry_D_256_H_8::row_projection_certificate |
| `head_rms_norm/geometry_D_512_H_16` | gemma4 | `boundary::backend_certificates::head_rms_norm::geometry_D_512_H_16::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::head_rms_norm::geometry_D_512_H_16::row_projection_certificate |
| `head_rms_norm/geometry_D_512_H_1` | gemma4 | `boundary::backend_certificates::head_rms_norm::geometry_D_512_H_1::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::head_rms_norm::geometry_D_512_H_1::row_projection_certificate |
| `head_rms_norm/geometry_D_512_H_32` | gemma4 | `boundary::backend_certificates::head_rms_norm::geometry_D_512_H_32::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::head_rms_norm::geometry_D_512_H_32::row_projection_certificate |
| `head_rms_norm/geometry_D_512_H_4` | gemma4 | `boundary::backend_certificates::head_rms_norm::geometry_D_512_H_4::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::head_rms_norm::geometry_D_512_H_4::row_projection_certificate |
| `kv_store/geometry_KVD_1024` | gemma3, llama3, qwen3 | `boundary::backend_certificates::kv_store::geometry_KVD_1024::raw_exact_effect_certificate` | 1 | `external_obligation` executed source and specialization correspond to the analyzed typed IR (`raw_exact_effect_external_obligation_0`)<br>`external_obligation` physical tensor shapes, strides, element dtypes and metadata match the logical launch state (`raw_exact_effect_external_obligation_1`)<br>`external_obligation` distinct tensor parameters have nonoverlapping physical storage (`raw_exact_effect_external_obligation_2`) | boundary::backend_certificates::kv_store::geometry_KVD_1024::checked_copy, boundary::backend_certificates::kv_store::geometry_KVD_1024::checked_frame |
| `kv_store/geometry_KVD_2048` | gemma3, gemma4 | `boundary::backend_certificates::kv_store::geometry_KVD_2048::raw_exact_effect_certificate` | 1 | `external_obligation` executed source and specialization correspond to the analyzed typed IR (`raw_exact_effect_external_obligation_0`)<br>`external_obligation` physical tensor shapes, strides, element dtypes and metadata match the logical launch state (`raw_exact_effect_external_obligation_1`)<br>`external_obligation` distinct tensor parameters have nonoverlapping physical storage (`raw_exact_effect_external_obligation_2`) | boundary::backend_certificates::kv_store::geometry_KVD_2048::checked_copy, boundary::backend_certificates::kv_store::geometry_KVD_2048::checked_frame |
| `kv_store/geometry_KVD_4096` | gemma4 | `boundary::backend_certificates::kv_store::geometry_KVD_4096::raw_exact_effect_certificate` | 1 | `external_obligation` executed source and specialization correspond to the analyzed typed IR (`raw_exact_effect_external_obligation_0`)<br>`external_obligation` physical tensor shapes, strides, element dtypes and metadata match the logical launch state (`raw_exact_effect_external_obligation_1`)<br>`external_obligation` distinct tensor parameters have nonoverlapping physical storage (`raw_exact_effect_external_obligation_2`) | boundary::backend_certificates::kv_store::geometry_KVD_4096::checked_copy, boundary::backend_certificates::kv_store::geometry_KVD_4096::checked_frame |
| `kv_store/geometry_KVD_512` | gemma4 | `boundary::backend_certificates::kv_store::geometry_KVD_512::raw_exact_effect_certificate` | 1 | `external_obligation` executed source and specialization correspond to the analyzed typed IR (`raw_exact_effect_external_obligation_0`)<br>`external_obligation` physical tensor shapes, strides, element dtypes and metadata match the logical launch state (`raw_exact_effect_external_obligation_1`)<br>`external_obligation` distinct tensor parameters have nonoverlapping physical storage (`raw_exact_effect_external_obligation_2`) | boundary::backend_certificates::kv_store::geometry_KVD_512::checked_copy, boundary::backend_certificates::kv_store::geometry_KVD_512::checked_frame |
| `linear` | gemma3, gemma4, llama3, qwen3 | `boundary::backend_certificates::linear::raw_batch_invariance_certificate` | 7 | none | boundary::backend_certificates::linear::row_projection_certificate |
| `offset_head_rms_norm/geometry_D_128_H_16` | gemma3 | `boundary::backend_certificates::offset_head_rms_norm::geometry_D_128_H_16::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::offset_head_rms_norm::geometry_D_128_H_16::row_projection_certificate |
| `offset_head_rms_norm/geometry_D_128_H_32` | gemma3 | `boundary::backend_certificates::offset_head_rms_norm::geometry_D_128_H_32::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::offset_head_rms_norm::geometry_D_128_H_32::row_projection_certificate |
| `offset_head_rms_norm/geometry_D_256_H_16` | gemma3 | `boundary::backend_certificates::offset_head_rms_norm::geometry_D_256_H_16::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::offset_head_rms_norm::geometry_D_256_H_16::row_projection_certificate |
| `offset_head_rms_norm/geometry_D_256_H_4` | gemma3 | `boundary::backend_certificates::offset_head_rms_norm::geometry_D_256_H_4::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::offset_head_rms_norm::geometry_D_256_H_4::row_projection_certificate |
| `offset_head_rms_norm/geometry_D_256_H_8` | gemma3 | `boundary::backend_certificates::offset_head_rms_norm::geometry_D_256_H_8::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::offset_head_rms_norm::geometry_D_256_H_8::row_projection_certificate |
| `offset_rms_norm` | gemma3 | `boundary::backend_certificates::offset_rms_norm::raw_batch_invariance_certificate` | 2 | none | boundary::backend_certificates::offset_rms_norm::row_projection_certificate |
| `qkv` | gemma3, gemma4, llama3, qwen3 | `boundary::backend_certificates::qkv::raw_batch_invariance_certificate` | 5 | none | boundary::backend_certificates::qkv::row_projection_certificate |
| `residual_rms_norm` | llama3, qwen3 | `boundary::backend_certificates::residual_rms_norm::raw_batch_invariance_certificate` | 3 | none | boundary::backend_certificates::residual_rms_norm::row_projection_certificate |
| `rms_norm` | gemma4, llama3, qwen3 | `boundary::backend_certificates::rms_norm::raw_batch_invariance_certificate` | 3 | none | boundary::backend_certificates::rms_norm::row_projection_certificate |
| `rotary/geometry_D_128_HD_64` | gemma3, llama3, qwen3 | `boundary::backend_certificates::rotary::geometry_D_128_HD_64::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::rotary::geometry_D_128_HD_64::row_projection_certificate |
| `rotary/geometry_D_256_HD_128` | gemma3, gemma4 | `boundary::backend_certificates::rotary::geometry_D_256_HD_128::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::rotary::geometry_D_256_HD_128::row_projection_certificate |
| `rotary/geometry_D_512_HD_256` | gemma4 | `boundary::backend_certificates::rotary::geometry_D_512_HD_256::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::rotary::geometry_D_512_HD_256::row_projection_certificate |
| `scale` | gemma4 | `boundary::backend_certificates::scale::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::scale::row_projection_certificate |
| `scaled_embedding/geometry_D_2560` | gemma3 | `boundary::backend_certificates::scaled_embedding::geometry_D_2560::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::scaled_embedding::geometry_D_2560::row_projection_certificate |
| `scaled_embedding/geometry_D_3840` | gemma3, gemma4 | `boundary::backend_certificates::scaled_embedding::geometry_D_3840::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::scaled_embedding::geometry_D_3840::row_projection_certificate |
| `scaled_embedding/geometry_D_5376` | gemma3, gemma4 | `boundary::backend_certificates::scaled_embedding::geometry_D_5376::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::scaled_embedding::geometry_D_5376::row_projection_certificate |
| `silu_mul` | llama3, qwen3 | `boundary::backend_certificates::silu_mul::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::silu_mul::row_projection_certificate |
| `softcap` | gemma4 | `boundary::backend_certificates::softcap::raw_batch_invariance_certificate` | 1 | none | boundary::backend_certificates::softcap::row_projection_certificate |

## Deployment assumptions

### `boundary::tensor_runtime::paged_attention_numeric_domain` (`assumed`)

Every value lane used by a deployed attention dot product is finite. Unused cache storage is outside this assumption.

### `boundary::tensor_runtime::cuda_graph_replay_fidelity` (`assumed`)

A CUDA graph stays paired with one engine and stable weight and KV addresses. Replay must reproduce the eager launch for the captured exact or padded metadata. The graph_cover proof projects padded decode results onto the real requests.

### `boundary::tensor_runtime::model_runtime_kernel_plan_id` (`runtime_guarded`)

Both executions must use the same sealed deployment, identified by its SHA-256 digest. The theorem does not compare configurations or hardware.

## Trusted runtime functions

| Class | Used by a claim | Deployment setup | Test only |
|---|---:|---:|---:|
| `conditional_kernel_launch` | 3 | 0 | 0 |
| `exact_materializer` | 5 | 4 | 0 |
| `opaque_host_state` | 0 | 6 | 0 |
| `permission_allocator` | 0 | 2 | 0 |
| `permission_binder` | 0 | 4 | 0 |
| `relational_kernel_launch` | 18 | 0 | 0 |
| `test_tensor_adapter` | 0 | 0 | 2 |
| `trusted_exact_adapter` | 9 | 5 | 0 |

The audit checks source spans for all 35 external functions used by the claims.

The following functions have no source attestation and are outside the claims.

- `boundary::sampler::SamplerState::empty`
- `boundary::tensor_runtime::from_pylist_2d`

## Trusted declarations

| Kind | Count |
|---|---:|
| Opaque external types | 13 |
| Trusted proof functions | 69 |
| Uninterpreted specifications | 146 |

The manifest identifies 286 trusted declarations by qualified name and a SHA-256 digest of the attributes, signature and body. It separately records 0 trusted declarations in `tests/` and `examples/` that the production theorem excludes.

## What remains trusted

- The kernel verifier translates Triton, analyzes regions, masks and dependencies, and encodes solver queries. Its analyses and translation to Verus must be sound.
- Verus assumes the imported `external_body` contracts. Checked adapters prove their premises and derive effects such as the logical KV scatter update.
- Host-only Rust and PyO3 functions are absent from the Verus intermediate representation (VIR). The [trusted computing base](tcb.md) lists them separately.
- The proof assumes that Python and PyTorch objects, memory layouts, aliasing, the compiler and CUDA implement the recorded semantics. It also assumes finite attention values.

The [theorem](../docs/verification.md) covers the common output prefix of any two legal finite executions. It gives no fairness, progress or completion guarantee.
