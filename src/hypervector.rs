use crate::error::{KohakuError, Result};
use std::fmt;

/// Configuration for hypervectors
#[derive(Debug, Clone)]
pub struct HypervectorConfig {
    /// Dimension of hypervector (must be multiple of 64 for SIMD)
    pub dimensions: usize,
    /// Random seed for reproducibility
    pub seed: u64,
}

impl Default for HypervectorConfig {
    fn default() -> Self {
        Self {
            dimensions: 10_240, // 64 * 160
            seed: 42,
        }
    }
}

impl HypervectorConfig {
    pub fn new(dimensions: usize) -> Result<Self> {
        if dimensions == 0 {
            return Err(KohakuError::InvalidDimensions {
                expected: 1,
                got: 0,
            });
        }
        if dimensions % 64 != 0 {
            return Err(KohakuError::InvalidInput(format!(
                "Dimensions must be multiple of 64 for SIMD, got {}",
                dimensions
            )));
        }
        Ok(Self {
            dimensions,
            seed: 42,
        })
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Hypervector: High-dimensional binary or ternary vector
/// Stored as packed bits for efficient operations
#[derive(Clone, Debug)]
pub struct Hypervector {
    /// Bit-packed representation (each u64 holds 64 bits)
    bits: Vec<u64>,
    /// Dimension count
    dimensions: usize,
}

impl Hypervector {
    /// Create a new hypervector with given dimension
    pub fn new(dimensions: usize) -> Result<Self> {
        if dimensions == 0 || dimensions % 64 != 0 {
            return Err(KohakuError::InvalidDimensions {
                expected: 1,
                got: dimensions,
            });
        }
        let num_u64s = dimensions / 64;
        Ok(Self {
            bits: vec![0u64; num_u64s],
            dimensions,
        })
    }

    /// Create from bit vector
    pub fn from_bits(bits: Vec<u64>, dimensions: usize) -> Result<Self> {
        if dimensions == 0 || dimensions % 64 != 0 {
            return Err(KohakuError::InvalidDimensions {
                expected: 1,
                got: dimensions,
            });
        }
        let expected_len = dimensions / 64;
        if bits.len() != expected_len {
            return Err(KohakuError::InvalidInput(format!(
                "Bit vector length {} doesn't match dimensions {}",
                bits.len(),
                expected_len
            )));
        }
        Ok(Self { bits, dimensions })
    }

    /// Get dimensions
    pub fn dimensions(&self) -> usize {
        self.dimensions
    }

    /// Get number of active bits (popcount)
    pub fn popcount(&self) -> u32 {
        self.bits.iter().map(|b| b.count_ones()).sum()
    }

    /// Bind two hypervectors via XOR (element-wise multiplication)
    pub fn bind(&self, other: &Hypervector) -> Result<Hypervector> {
        if self.dimensions != other.dimensions {
            return Err(KohakuError::DimensionMismatch {
                vec1: self.dimensions,
                vec2: other.dimensions,
            });
        }
        let bits = self
            .bits
            .iter()
            .zip(&other.bits)
            .map(|(a, b)| a ^ b)
            .collect();
        Hypervector::from_bits(bits, self.dimensions)
    }

    /// Bundle two hypervectors via bitwise OR (element-wise addition)
    pub fn bundle(&self, other: &Hypervector) -> Result<Hypervector> {
        if self.dimensions != other.dimensions {
            return Err(KohakuError::DimensionMismatch {
                vec1: self.dimensions,
                vec2: other.dimensions,
            });
        }
        let bits = self
            .bits
            .iter()
            .zip(&other.bits)
            .map(|(a, b)| a | b)
            .collect();
        Hypervector::from_bits(bits, self.dimensions)
    }

    /// Compute dot product (Hamming similarity) using SIMD popcount
    /// Returns: (matches, differences)
    pub fn dot_product(&self, other: &Hypervector) -> Result<(u32, u32)> {
        if self.dimensions != other.dimensions {
            return Err(KohakuError::DimensionMismatch {
                vec1: self.dimensions,
                vec2: other.dimensions,
            });
        }

        // XOR gives differing bits, popcount gives Hamming distance
        let hamming_distance: u32 = self
            .bits
            .iter()
            .zip(&other.bits)
            .map(|(a, b)| (a ^ b).count_ones())
            .sum();

        let matches = self.dimensions as u32 - hamming_distance;
        Ok((matches, hamming_distance))
    }

    /// Cosine similarity: matches / dimensions (normalized)
    pub fn cosine_similarity(&self, other: &Hypervector) -> Result<f32> {
        let (matches, _) = self.dot_product(other)?;
        Ok(matches as f32 / self.dimensions as f32)
    }

    /// Jaccard similarity: intersection / union
    pub fn jaccard_similarity(&self, other: &Hypervector) -> Result<f32> {
        if self.dimensions != other.dimensions {
            return Err(KohakuError::DimensionMismatch {
                vec1: self.dimensions,
                vec2: other.dimensions,
            });
        }

        let mut intersection = 0u32;
        let mut union = 0u32;

        for (a, b) in self.bits.iter().zip(&other.bits) {
            let and = a & b;
            let or = a | b;
            intersection += and.count_ones();
            union += or.count_ones();
        }

        if union == 0 {
            Ok(1.0)
        } else {
            Ok(intersection as f32 / union as f32)
        }
    }

    /// Get raw bit representation (immutable reference)
    pub fn bits(&self) -> &[u64] {
        &self.bits
    }

    /// Get mutable reference to bits (for construction)
    pub fn bits_mut(&mut self) -> &mut [u64] {
        &mut self.bits
    }
}

impl PartialEq for Hypervector {
    fn eq(&self, other: &Self) -> bool {
        self.dimensions == other.dimensions && self.bits == other.bits
    }
}

impl Eq for Hypervector {}

impl fmt::Display for Hypervector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Hypervector(dim={})", self.dimensions)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hypervector_creation() {
        let hv = Hypervector::new(64).unwrap();
        assert_eq!(hv.dimensions(), 64);
        assert_eq!(hv.popcount(), 0);
    }

    #[test]
    fn test_invalid_dimensions() {
        assert!(Hypervector::new(0).is_err());
        assert!(Hypervector::new(63).is_err());
        assert!(Hypervector::new(65).is_err());
    }

    #[test]
    fn test_dot_product() {
        let hv1 = Hypervector::new(64).unwrap();
        let hv2 = Hypervector::new(64).unwrap();
        let (matches, dist) = hv1.dot_product(&hv2).unwrap();
        assert_eq!(matches, 64);
        assert_eq!(dist, 0);
    }

    #[test]
    fn test_bind_operation() {
        let mut hv1 = Hypervector::new(64).unwrap();
        hv1.bits_mut()[0] = 0xFF00FF00;

        let mut hv2 = Hypervector::new(64).unwrap();
        hv2.bits_mut()[0] = 0x00FF00FF;

        let bound = hv1.bind(&hv2).unwrap();
        assert_eq!(bound.bits()[0], 0xFF00FF00 ^ 0x00FF00FF);
    }

    #[test]
    fn test_bundle_operation() {
        let mut hv1 = Hypervector::new(64).unwrap();
        hv1.bits_mut()[0] = 0xFF000000;

        let mut hv2 = Hypervector::new(64).unwrap();
        hv2.bits_mut()[0] = 0x00FF0000;

        let bundled = hv1.bundle(&hv2).unwrap();
        assert_eq!(bundled.bits()[0], 0xFF000000 | 0x00FF0000);
    }

    #[test]
    fn test_dimension_mismatch() {
        let hv1 = Hypervector::new(64).unwrap();
        let hv2 = Hypervector::new(128).unwrap();
        assert!(hv1.dot_product(&hv2).is_err());
        assert!(hv1.bind(&hv2).is_err());
    }

    #[test]
    fn test_cosine_similarity() {
        let hv1 = Hypervector::new(1024).unwrap();
        let sim = hv1.cosine_similarity(&hv1).unwrap();
        assert!((sim - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_jaccard_similarity() {
        let hv1 = Hypervector::new(64).unwrap();
        let sim = hv1.jaccard_similarity(&hv1).unwrap();
        assert!((sim - 1.0).abs() < 1e-6);
    }
}
