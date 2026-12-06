//! The various layers that make up NNUE and the characteristics they implement
pub mod feature_transform;
pub mod diff_feature_transform;
// the quantization aware training layer is only instantiated by the GPU trainer
#[cfg(feature = "cuda")]
pub mod quantized_feature_transform;
