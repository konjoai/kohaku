//! Hyperdimensional Computing (HDC) engine for efficient vector encoding and similarity.
//!
//! This module implements core HDC operations:
//! - Encoding: convert strings to high-dimensional binary vectors
//! - Similarity: compute cosine similarity between hypervectors
//! - Binding: combine vectors using XOR (element-wise binding)
//! - Bundling: aggregate vectors using majority voting

use crate::Hypervector;

pub const DIMENSION: usize = 10_000;

/// HDC-based hypervector implementation.
pub struct HdcVector;

impl Hypervector for HdcVector {
    /// Encode a string into a hypervector using a deterministic hash-based approach.
    /// Returns a vector of i8 where each element is -1 or 1.
    fn encode(data: &str) -> Vec<i8> {
        let mut vector = vec![1i8; DIMENSION];

        for (idx, byte) in data.bytes().enumerate() {
            for bit in 0..8 {
                let hash_input = format!("{}-{}", idx, bit);
                let pos = hash_combine(&hash_input, byte) % DIMENSION;
                if (byte >> bit) & 1 == 0 {
                    vector[pos] = -vector[pos];
                }
            }
        }

        vector
    }

    /// Compute cosine similarity between two hypervectors.
    /// Returns a value in [-1.0, 1.0] where 1.0 means identical and -1.0 means opposite.
    fn similarity(a: &[i8], b: &[i8]) -> f32 {
        assert_eq!(a.len(), b.len(), "Vector dimensions must match");

        let dot_product: i64 = a.iter().zip(b.iter()).map(|(&x, &y)| (x as i64) * (y as i64)).sum();
        let magnitude_sq = DIMENSION as i64;

        (dot_product as f32) / (magnitude_sq as f32)
    }

    /// Bind two hypervectors using XOR (element-wise multiplication).
    fn bind(a: &[i8], b: &[i8]) -> Vec<i8> {
        assert_eq!(a.len(), b.len(), "Vector dimensions must match");
        a.iter().zip(b.iter()).map(|(&x, &y)| (x * y) as i8).collect()
    }

    /// Bundle multiple hypervectors using majority voting.
    fn bundle(vectors: &[Vec<i8>]) -> Vec<i8> {
        assert!(!vectors.is_empty(), "Cannot bundle empty vector set");
        let dim = vectors[0].len();

        (0..dim)
            .map(|i| {
                let sum: i32 = vectors.iter().map(|v| v[i] as i32).sum();
                if sum > 0 {
                    1i8
                } else if sum < 0 {
                    -1i8
                } else {
                    1i8
                }
            })
            .collect()
    }
}

/// Combine hash values for deterministic position calculation.
fn hash_combine(s: &str, byte: u8) -> usize {
    let mut hash: u64 = 5381;
    for c in s.bytes() {
        hash = hash.wrapping_mul(33).wrapping_add(c as u64);
    }
    hash.wrapping_add(byte as u64) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_encode_produces_correct_dimension() {
        let vec = HdcVector::encode("test");
        assert_eq!(vec.len(), DIMENSION);
    }

    #[test]
    fn test_encode_produces_only_minus_one_or_one() {
        let vec = HdcVector::encode("hello world");
        for &elem in &vec {
            assert!(elem == 1 || elem == -1, "Element must be 1 or -1, got {}", elem);
        }
    }

    #[test]
    fn test_encode_deterministic() {
        let vec1 = HdcVector::encode("deterministic");
        let vec2 = HdcVector::encode("deterministic");
        assert_eq!(vec1, vec2);
    }

    #[test]
    fn test_encode_different_inputs_produce_different_vectors() {
        let vec1 = HdcVector::encode("input1");
        let vec2 = HdcVector::encode("input2");
        assert_ne!(vec1, vec2);
    }

    #[test]
    fn test_similarity_identical_vectors() {
        let vec = HdcVector::encode("identical");
        let similarity = HdcVector::similarity(&vec, &vec);
        assert!((similarity - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_similarity_opposite_vectors() {
        let vec = HdcVector::encode("data");
        let negated: Vec<i8> = vec.iter().map(|&x| -x).collect();
        let similarity = HdcVector::similarity(&vec, &negated);
        assert!((-similarity - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_similarity_range() {
        let vec1 = HdcVector::encode("first");
        let vec2 = HdcVector::encode("second");
        let similarity = HdcVector::similarity(&vec1, &vec2);
        assert!(similarity >= -1.0 && similarity <= 1.0);
    }

    #[test]
    fn test_similarity_symmetric() {
        let vec1 = HdcVector::encode("symmetric1");
        let vec2 = HdcVector::encode("symmetric2");
        let sim1 = HdcVector::similarity(&vec1, &vec2);
        let sim2 = HdcVector::similarity(&vec2, &vec1);
        assert!((sim1 - sim2).abs() < 1e-5);
    }

    #[test]
    fn test_bind_produces_correct_dimension() {
        let vec1 = HdcVector::encode("bind1");
        let vec2 = HdcVector::encode("bind2");
        let result = HdcVector::bind(&vec1, &vec2);
        assert_eq!(result.len(), DIMENSION);
    }

    #[test]
    fn test_bind_produces_only_minus_one_or_one() {
        let vec1 = HdcVector::encode("bind_check1");
        let vec2 = HdcVector::encode("bind_check2");
        let result = HdcVector::bind(&vec1, &vec2);
        for &elem in &result {
            assert!(elem == 1 || elem == -1);
        }
    }

    #[test]
    fn test_bind_commutative() {
        let vec1 = HdcVector::encode("comm1");
        let vec2 = HdcVector::encode("comm2");
        let bind1 = HdcVector::bind(&vec1, &vec2);
        let bind2 = HdcVector::bind(&vec2, &vec1);
        assert_eq!(bind1, bind2);
    }

    #[test]
    fn test_bundle_produces_correct_dimension() {
        let vec1 = HdcVector::encode("bundle1");
        let vec2 = HdcVector::encode("bundle2");
        let vec3 = HdcVector::encode("bundle3");
        let result = HdcVector::bundle(&[vec1, vec2, vec3]);
        assert_eq!(result.len(), DIMENSION);
    }

    #[test]
    fn test_bundle_produces_only_minus_one_or_one() {
        let vectors = vec![
            HdcVector::encode("bundled1"),
            HdcVector::encode("bundled2"),
            HdcVector::encode("bundled3"),
        ];
        let result = HdcVector::bundle(&vectors);
        for &elem in &result {
            assert!(elem == 1 || elem == -1);
        }
    }

    #[test]
    fn test_bundle_single_vector_returns_same_vector() {
        let vec = HdcVector::encode("single");
        let result = HdcVector::bundle(&[vec.clone()]);
        assert_eq!(result, vec);
    }

    #[test]
    fn test_similarity_after_bind() {
        let vec1 = HdcVector::encode("vec1");
        let vec2 = HdcVector::encode("vec2");
        let bound = HdcVector::bind(&vec1, &vec2);

        let sim_with_vec1 = HdcVector::similarity(&bound, &vec1);
        let sim_with_vec2 = HdcVector::similarity(&bound, &vec2);

        assert!(sim_with_vec1 > -1.0 && sim_with_vec1 < 1.0);
        assert!(sim_with_vec2 > -1.0 && sim_with_vec2 < 1.0);
    }

    #[test]
    fn test_nan_inf_checks() {
        let vec1 = HdcVector::encode("nan_test");
        let vec2 = HdcVector::encode("inf_test");
        let similarity = HdcVector::similarity(&vec1, &vec2);

        assert!(!similarity.is_nan(), "Similarity should not be NaN");
        assert!(!similarity.is_infinite(), "Similarity should not be infinite");
    }
}
