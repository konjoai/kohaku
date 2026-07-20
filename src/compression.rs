use crate::hypervector::{Hypervector, KohakuError, Result};
use crate::quantization::QuantizationScheme;

#[derive(Debug, Clone)]
pub struct SemanticCompression {
    pub bundled: Hypervector,
    pub original_count: usize,
    pub fidelity_score: f32,
    pub scheme: QuantizationScheme,
}

impl SemanticCompression {
    pub fn compress(
        vectors: &[Hypervector],
        scheme: QuantizationScheme,
        fidelity_threshold: f32,
    ) -> Result<Self> {
        if vectors.is_empty() {
            return Err(KohakuError::OperationFailed(
                "Cannot compress empty vector list".to_string(),
            ));
        }

        if !(0.0..=1.0).contains(&fidelity_threshold) {
            return Err(KohakuError::OperationFailed(
                format!("Fidelity threshold must be in [0, 1], got {}", fidelity_threshold),
            ));
        }

        let bundled = Self::majority_bundle(vectors)?;

        let fidelity = Self::compute_fidelity(vectors, &bundled)?;

        if fidelity < fidelity_threshold {
            return Err(KohakuError::OperationFailed(
                format!(
                    "Compression fidelity {:.3} below threshold {:.3}",
                    fidelity, fidelity_threshold
                ),
            ));
        }

        Ok(SemanticCompression {
            bundled,
            original_count: vectors.len(),
            fidelity_score: fidelity,
            scheme,
        })
    }

    pub fn majority_bundle(vectors: &[Hypervector]) -> Result<Hypervector> {
        if vectors.is_empty() {
            return Err(KohakuError::OperationFailed(
                "Cannot bundle empty vector list".to_string(),
            ));
        }

        let threshold = vectors.len() / 2;
        let mut result = Hypervector::new(vectors[0].dimensions())?;

        for chunk_idx in 0..result.data.len() {
            let mut bundled: u64 = 0;

            for bit_idx in 0..64 {
                let mut bit_count = 0;

                for vector in vectors {
                    if (vector.data[chunk_idx] >> bit_idx) & 1 == 1 {
                        bit_count += 1;
                    }
                }

                if bit_count > threshold {
                    bundled |= 1 << bit_idx;
                }
            }

            result.data[chunk_idx] = bundled;
        }

        Ok(result)
    }

    pub fn compute_fidelity(vectors: &[Hypervector], compressed: &Hypervector) -> Result<f32> {
        if vectors.is_empty() {
            return Ok(1.0);
        }

        let mut total_similarity = 0.0;

        for vector in vectors {
            let sim = vector.cosine_similarity(compressed)?;
            total_similarity += sim;
        }

        Ok(total_similarity / vectors.len() as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_majority_bundle_identical_vectors() {
        let v = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
        let result = SemanticCompression::majority_bundle(std::slice::from_ref(&v)).unwrap();
        assert_eq!(result.data, v.data);
    }

    #[test]
    fn test_majority_bundle_two_identical() {
        let v = Hypervector::from_bits(vec![0xAAAA_AAAA_AAAA_AAAA], 64).unwrap();
        let result = SemanticCompression::majority_bundle(&[v.clone(), v.clone()]).unwrap();
        assert_eq!(result.data, v.data);
    }

    #[test]
    fn test_majority_bundle_majority_rule() {
        let v1 = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
        let v2 = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
        let v3 = Hypervector::from_bits(vec![0x0000_0000_0000_0000], 64).unwrap();

        let result = SemanticCompression::majority_bundle(&[v1, v2, v3]).unwrap();
        assert_eq!(result.data[0], 0xFFFF_FFFF_FFFF_FFFF);
    }

    #[test]
    fn test_majority_bundle_empty_list() {
        let result = SemanticCompression::majority_bundle(&[]);
        assert!(result.is_err());
    }

    #[test]
    fn test_compute_fidelity_single_vector() {
        let v = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
        let fidelity = SemanticCompression::compute_fidelity(std::slice::from_ref(&v), &v).unwrap();
        assert_eq!(fidelity, 1.0);
    }

    #[test]
    fn test_compute_fidelity_empty_list() {
        let v = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
        let fidelity = SemanticCompression::compute_fidelity(&[], &v).unwrap();
        assert_eq!(fidelity, 1.0);
    }

    #[test]
    fn test_compute_fidelity_orthogonal() {
        let v1 = Hypervector::from_bits(vec![0xFFFF_0000_0000_0000], 64).unwrap();
        let v2 = Hypervector::from_bits(vec![0x0000_FFFF_FFFF_FFFF], 64).unwrap();
        let fidelity = SemanticCompression::compute_fidelity(std::slice::from_ref(&v1), &v2).unwrap();
        assert_eq!(fidelity, 0.0);
    }

    #[test]
    fn test_compress_single_vector() {
        let v = Hypervector::from_bits(vec![0xDEAD_BEEF], 64).unwrap();
        let compression = SemanticCompression::compress(std::slice::from_ref(&v), QuantizationScheme::Int8, 0.95)
            .unwrap();
        assert_eq!(compression.original_count, 1);
        assert!((compression.fidelity_score - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_compress_invalid_threshold() {
        let v = Hypervector::from_bits(vec![0xDEAD_BEEF], 64).unwrap();
        let result = SemanticCompression::compress(&[v], QuantizationScheme::Int8, 1.5);
        assert!(result.is_err());
    }

    #[test]
    fn test_compress_below_threshold() {
        let v1 = Hypervector::from_bits(vec![0xFFFF_0000_0000_0000], 64).unwrap();
        let v2 = Hypervector::from_bits(vec![0x0000_FFFF_FFFF_FFFF], 64).unwrap();
        let result = SemanticCompression::compress(&[v1, v2], QuantizationScheme::Int8, 0.9);
        assert!(result.is_err());
    }

    #[test]
    fn test_compress_low_threshold() {
        let v1 = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
        let v2 = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
        let compression =
            SemanticCompression::compress(&[v1, v2], QuantizationScheme::Int8, 0.5).unwrap();
        assert!(compression.fidelity_score >= 0.5);
    }

    #[test]
    fn test_compress_multiple_vectors() {
        let v1 = Hypervector::from_bits(vec![0xAAAA_AAAA_AAAA_AAAA], 64).unwrap();
        let v2 = Hypervector::from_bits(vec![0xAAAA_AAAA_AAAA_AAAA], 64).unwrap();
        let v3 = Hypervector::from_bits(vec![0xAAAA_AAAA_AAAA_AAAA], 64).unwrap();

        let compression =
            SemanticCompression::compress(&[v1, v2, v3], QuantizationScheme::Int8, 0.95)
                .unwrap();
        assert_eq!(compression.original_count, 3);
        assert!((compression.fidelity_score - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_compress_empty_vectors() {
        let result = SemanticCompression::compress(&[], QuantizationScheme::Int8, 0.85);
        assert!(result.is_err());
    }
}
