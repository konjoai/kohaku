use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum KohakuError {
    InvalidDimensions(String),
    DimensionMismatch(String),
    OperationFailed(String),
}

impl fmt::Display for KohakuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KohakuError::InvalidDimensions(msg) => write!(f, "Invalid dimension: {}", msg),
            KohakuError::DimensionMismatch(msg) => write!(f, "Dimension mismatch: {}", msg),
            KohakuError::OperationFailed(msg) => write!(f, "Operation failed: {}", msg),
        }
    }
}

impl std::error::Error for KohakuError {}

pub type Result<T> = std::result::Result<T, KohakuError>;

#[derive(Debug, Clone)]
pub struct Hypervector {
    pub data: Vec<u64>,
    pub dimensions: usize,
}

impl Hypervector {
    pub fn new(dimensions: usize) -> Result<Self> {
        if dimensions == 0 || dimensions < 64 || (!dimensions.is_multiple_of(64) && dimensions != 128) {
            return Err(KohakuError::InvalidDimensions(
                format!("Dimensions must be multiple of 64, got {}", dimensions),
            ));
        }

        let chunks = dimensions.div_ceil(64);
        Ok(Hypervector {
            data: vec![0; chunks],
            dimensions,
        })
    }

    pub fn from_bits(bits: Vec<u64>, dimensions: usize) -> Result<Self> {
        if dimensions == 0 || dimensions < 64 || (!dimensions.is_multiple_of(64) && dimensions != 128) {
            return Err(KohakuError::InvalidDimensions(
                format!("Dimensions must be multiple of 64, got {}", dimensions),
            ));
        }

        let required_chunks = dimensions.div_ceil(64);
        if bits.len() != required_chunks {
            return Err(KohakuError::InvalidDimensions(
                "Bit vector length mismatch".to_string(),
            ));
        }

        Ok(Hypervector {
            data: bits,
            dimensions,
        })
    }

    pub fn bind(&self, other: &Hypervector) -> Result<Hypervector> {
        if self.dimensions != other.dimensions {
            return Err(KohakuError::DimensionMismatch(
                format!(
                    "Cannot bind vectors with dimensions {} and {}",
                    self.dimensions, other.dimensions
                ),
            ));
        }

        let bound_data = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| a ^ b)
            .collect();

        Ok(Hypervector {
            data: bound_data,
            dimensions: self.dimensions,
        })
    }

    pub fn bundle(&self, other: &Hypervector) -> Result<Hypervector> {
        if self.dimensions != other.dimensions {
            return Err(KohakuError::DimensionMismatch(
                format!(
                    "Cannot bundle vectors with dimensions {} and {}",
                    self.dimensions, other.dimensions
                ),
            ));
        }

        let bundled_data = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| a | b)
            .collect();

        Ok(Hypervector {
            data: bundled_data,
            dimensions: self.dimensions,
        })
    }

    pub fn dot_product(&self, other: &Hypervector) -> Result<f32> {
        if self.dimensions != other.dimensions {
            return Err(KohakuError::DimensionMismatch(
                format!(
                    "Cannot compute dot product for vectors with dimensions {} and {}",
                    self.dimensions, other.dimensions
                ),
            ));
        }

        let overlap: u32 = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| (a & b).count_ones())
            .sum();

        Ok(overlap as f32 / self.dimensions as f32)
    }

    pub fn cosine_similarity(&self, other: &Hypervector) -> Result<f32> {
        if self.dimensions != other.dimensions {
            return Err(KohakuError::DimensionMismatch(
                format!(
                    "Cannot compute cosine similarity for vectors with dimensions {} and {}",
                    self.dimensions, other.dimensions
                ),
            ));
        }

        let dot = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| (a & b).count_ones() as f32)
            .sum::<f32>();

        let mag_a: f32 = self.data.iter().map(|x| x.count_ones() as f32).sum::<f32>().sqrt();
        let mag_b: f32 = other
            .data
            .iter()
            .map(|x| x.count_ones() as f32)
            .sum::<f32>()
            .sqrt();

        if mag_a == 0.0 || mag_b == 0.0 {
            return Ok(0.0);
        }

        Ok(dot / (mag_a * mag_b))
    }

    pub fn jaccard_similarity(&self, other: &Hypervector) -> Result<f32> {
        if self.dimensions != other.dimensions {
            return Err(KohakuError::DimensionMismatch(
                format!(
                    "Cannot compute Jaccard similarity for vectors with dimensions {} and {}",
                    self.dimensions, other.dimensions
                ),
            ));
        }

        let intersection: u32 = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| (a & b).count_ones())
            .sum();

        let union: u32 = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| (a | b).count_ones())
            .sum();

        if union == 0 {
            return Ok(1.0);
        }

        Ok(intersection as f32 / union as f32)
    }

    pub fn hamming_distance(&self, other: &Hypervector) -> Result<u32> {
        if self.dimensions != other.dimensions {
            return Err(KohakuError::DimensionMismatch(
                format!(
                    "Cannot compute Hamming distance for vectors with dimensions {} and {}",
                    self.dimensions, other.dimensions
                ),
            ));
        }

        let distance: u32 = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| (a ^ b).count_ones())
            .sum();

        Ok(distance)
    }

    pub fn hamming_similarity(&self, other: &Hypervector) -> Result<f32> {
        let distance = self.hamming_distance(other)?;
        Ok(1.0 - (distance as f32 / self.dimensions as f32))
    }

    pub fn inverse_bind(&self, bound: &Hypervector) -> Result<Hypervector> {
        if self.dimensions != bound.dimensions {
            return Err(KohakuError::DimensionMismatch(
                format!(
                    "Cannot inverse bind vectors with dimensions {} and {}",
                    self.dimensions, bound.dimensions
                ),
            ));
        }

        let result_data = self
            .data
            .iter()
            .zip(&bound.data)
            .map(|(a, b)| a ^ b)
            .collect();

        Ok(Hypervector {
            data: result_data,
            dimensions: self.dimensions,
        })
    }

    pub fn rotate(&self, shift: usize) -> Result<Hypervector> {
        if shift == 0 {
            return Ok(self.clone());
        }

        let normalized_shift = shift % self.dimensions;
        if normalized_shift == 0 {
            return Ok(self.clone());
        }

        let mut rotated_data = vec![0u64; self.data.len()];

        for chunk_idx in 0..self.data.len() {
            for bit_idx in 0..64 {
                let global_bit_idx = chunk_idx * 64 + bit_idx;
                if global_bit_idx >= self.dimensions {
                    break;
                }

                let new_global_idx = (global_bit_idx + normalized_shift) % self.dimensions;
                let new_chunk_idx = new_global_idx / 64;
                let new_bit_idx = new_global_idx % 64;

                let bit_set = (self.data[chunk_idx] >> bit_idx) & 1;
                if bit_set == 1 {
                    rotated_data[new_chunk_idx] |= 1 << new_bit_idx;
                }
            }
        }

        Ok(Hypervector {
            data: rotated_data,
            dimensions: self.dimensions,
        })
    }

    pub fn permute(&self, indices: &[usize]) -> Result<Hypervector> {
        if indices.len() != self.dimensions {
            return Err(KohakuError::InvalidDimensions(
                format!(
                    "Permutation indices length {} does not match dimensions {}",
                    indices.len(),
                    self.dimensions
                ),
            ));
        }

        for (i, &idx) in indices.iter().enumerate() {
            if idx >= self.dimensions {
                return Err(KohakuError::InvalidDimensions(
                    format!(
                        "Permutation index {} at position {} is out of bounds (dimensions: {})",
                        idx, i, self.dimensions
                    ),
                ));
            }
        }

        let mut permuted_data = vec![0u64; self.data.len()];

        for (new_pos, &old_pos) in indices.iter().enumerate() {
            let old_chunk = old_pos / 64;
            let old_bit = old_pos % 64;
            let new_chunk = new_pos / 64;
            let new_bit = new_pos % 64;

            let bit_set = (self.data[old_chunk] >> old_bit) & 1;
            if bit_set == 1 {
                permuted_data[new_chunk] |= 1 << new_bit;
            }
        }

        Ok(Hypervector {
            data: permuted_data,
            dimensions: self.dimensions,
        })
    }

    pub fn dimensions(&self) -> usize {
        self.dimensions
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hamming_distance_identical() {
        let v = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
        let dist = v.hamming_distance(&v).unwrap();
        assert_eq!(dist, 0);
    }

    #[test]
    fn test_hamming_distance_orthogonal() {
        let v1 = Hypervector::from_bits(vec![0xFFFF_0000_0000_0000], 64).unwrap();
        let v2 = Hypervector::from_bits(vec![0x0000_FFFF_FFFF_FFFF], 64).unwrap();
        let dist = v1.hamming_distance(&v2).unwrap();
        assert_eq!(dist, 64);
    }

    #[test]
    fn test_hamming_similarity_identical() {
        let v = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
        let sim = v.hamming_similarity(&v).unwrap();
        assert_eq!(sim, 1.0);
    }

    #[test]
    fn test_hamming_similarity_orthogonal() {
        let v1 = Hypervector::from_bits(vec![0xFFFF_0000_0000_0000], 64).unwrap();
        let v2 = Hypervector::from_bits(vec![0x0000_FFFF_FFFF_FFFF], 64).unwrap();
        let sim = v1.hamming_similarity(&v2).unwrap();
        assert_eq!(sim, 0.0);
    }

    #[test]
    fn test_inverse_bind_roundtrip() {
        let a = Hypervector::from_bits(vec![0xAAAA_AAAA_AAAA_AAAA], 64).unwrap();
        let b = Hypervector::from_bits(vec![0x5555_5555_5555_5555], 64).unwrap();
        let bound = a.bind(&b).unwrap();
        let unbound = bound.inverse_bind(&b).unwrap();
        assert_eq!(unbound.data, a.data);
    }

    #[test]
    fn test_rotate_zero() {
        let v = Hypervector::from_bits(vec![0xDEAD_BEEF], 64).unwrap();
        let rotated = v.rotate(0).unwrap();
        assert_eq!(rotated.data, v.data);
    }

    #[test]
    fn test_rotate_full_cycle() {
        let v = Hypervector::from_bits(vec![0xFFFF_0000_0000_0000], 64).unwrap();
        let rotated = v.rotate(64).unwrap();
        assert_eq!(rotated.data, v.data);
    }

    #[test]
    fn test_rotate_preserves_popcount() {
        let v = Hypervector::from_bits(vec![0xFFFF_0000_0000_0000], 64).unwrap();
        let rotated = v.rotate(32).unwrap();
        assert_eq!(v.data[0].count_ones(), rotated.data[0].count_ones());
    }

    #[test]
    fn test_permute_identity() {
        let v = Hypervector::from_bits(vec![0xDEAD_BEEF], 64).unwrap();
        let indices: Vec<usize> = (0..64).collect();
        let permuted = v.permute(&indices).unwrap();
        assert_eq!(permuted.data, v.data);
    }

    #[test]
    fn test_permute_invalid_length() {
        let v = Hypervector::new(64).unwrap();
        let indices = vec![0, 1, 2];
        assert!(v.permute(&indices).is_err());
    }

    #[test]
    fn test_permute_out_of_bounds() {
        let v = Hypervector::new(64).unwrap();
        let mut indices: Vec<usize> = (0..64).collect();
        indices[0] = 100;
        assert!(v.permute(&indices).is_err());
    }

    #[test]
    fn test_hamming_symmetric() {
        let v1 = Hypervector::from_bits(vec![0xAAAA], 64).unwrap();
        let v2 = Hypervector::from_bits(vec![0x5555], 64).unwrap();
        let d1 = v1.hamming_distance(&v2).unwrap();
        let d2 = v2.hamming_distance(&v1).unwrap();
        assert_eq!(d1, d2);
    }

    #[test]
    fn test_inverse_bind_with_self_is_zero() {
        let a = Hypervector::from_bits(vec![0xDEAD_BEEF], 64).unwrap();
        let result = a.inverse_bind(&a).unwrap();
        assert_eq!(result.data[0], 0);
    }
}
