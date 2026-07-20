use std::fmt;

/// Kōhaku error types
#[derive(Debug, Clone)]
pub enum KohakuError {
    /// Invalid dimension count
    InvalidDimensions { expected: usize, got: usize },
    /// Vector dimension mismatch
    DimensionMismatch { vec1: usize, vec2: usize },
    /// Invalid quantization parameter
    InvalidQuantization(String),
    /// Invalid input parameter
    InvalidInput(String),
    /// Memory store error
    MemoryStoreError(String),
    /// Numerical error (NaN, Inf detected)
    NumericalError(String),
    /// Batch size exceeds limit
    BatchSizeExceeded { max: usize, requested: usize },
    /// Generic error
    Other(String),
}

impl fmt::Display for KohakuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KohakuError::InvalidDimensions { expected, got } => {
                write!(f, "Invalid dimensions: expected {}, got {}", expected, got)
            }
            KohakuError::DimensionMismatch { vec1, vec2 } => {
                write!(f, "Dimension mismatch: {} vs {}", vec1, vec2)
            }
            KohakuError::InvalidQuantization(msg) => write!(f, "Invalid quantization: {}", msg),
            KohakuError::InvalidInput(msg) => write!(f, "Invalid input: {}", msg),
            KohakuError::MemoryStoreError(msg) => write!(f, "Memory store error: {}", msg),
            KohakuError::NumericalError(msg) => write!(f, "Numerical error: {}", msg),
            KohakuError::BatchSizeExceeded { max, requested } => {
                write!(f, "Batch size {} exceeds maximum {}", requested, max)
            }
            KohakuError::Other(msg) => write!(f, "{}", msg),
        }
    }
}

impl std::error::Error for KohakuError {}

pub type Result<T> = std::result::Result<T, KohakuError>;
