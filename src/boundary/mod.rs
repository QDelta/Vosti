//! External contracts and their checked adapters.
//!
//! All Verus `external_body` and uninterpreted declarations live here.
//! Checked wrappers and lemmas sit beside the assumptions they use.
//! The engine's determinism theorem lives in `proof`.

pub mod backend_certificates;
pub mod attention_operator;
pub mod linear_operator;
pub mod qkv_operator;
pub mod normalization_operator;
pub mod pointwise_operator;
pub mod embedding_operator;
pub mod head_normalization_operator;
pub mod rotary_operator;
pub mod kv_store_operator;
pub mod dense_layer_primitives;
pub mod dense_swiglu_decoder;
pub mod four_norm_gated_weights;
pub mod four_norm_gated_primitives;
pub mod model_deployment;
pub mod model_families;
pub mod model_forward_graph;
pub mod sampler;
pub mod scalar;
pub mod tensor_runtime;
