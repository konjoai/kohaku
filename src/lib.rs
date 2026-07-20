/// Kōhaku: Episodic memory engine for LLMs
///
/// Core HDC (Hyperdimensional Computing) library with SIMD-optimized operations,
/// associative memory retrieval, and Python FFI bindings.

pub mod hypervector;
pub mod quantization;
pub mod memory_store;
pub mod error;

pub use hypervector::{Hypervector, HypervectorConfig};
pub use quantization::{QuantizationScheme, QuantizedVector};
pub use memory_store::MemoryStore;
pub use error::{KohakuError, Result};

// Re-export commonly used types
pub mod prelude {
    pub use crate::{Hypervector, HypervectorConfig, MemoryStore, QuantizationScheme};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_library_compiles() {
        // Sanity check
        let _config = HypervectorConfig::default();
    }
}
