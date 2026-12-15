//! Scalar values and typed GPU buffers.
pub mod gpu;
pub mod units;

mod scalar;
mod types;

pub use scalar::ScalarValue;
pub use types::{DataType, IntegerType};
