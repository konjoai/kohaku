use crate::hypervector::{Hypervector, Result, KohakuError};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct ModalityProjection {
    pub projection_matrix: Vec<Vec<f32>>,
    pub modality_name: String,
}

#[derive(Debug, Clone, Copy)]
pub struct AlignmentScore {
    pub score: f32,
    pub confidence: f32,
}

pub struct CrossModalEncoding {
    projections: HashMap<String, ModalityProjection>,
    embedding_dim: usize,
    alignment_history: Vec<AlignmentScore>,
}

impl CrossModalEncoding {
    pub fn new(embedding_dim: usize) -> Self {
        CrossModalEncoding {
            projections: HashMap::new(),
            embedding_dim,
            alignment_history: Vec::new(),
        }
    }

    pub fn register_modality(&mut self, modality: String, projection: Vec<Vec<f32>>) -> Result<()> {
        if projection.is_empty() || projection[0].len() != self.embedding_dim {
            return Err(KohakuError::InvalidDimensions(
                "Invalid projection dimensions".to_string(),
            ));
        }
        self.projections.insert(
            modality.clone(),
            ModalityProjection {
                projection_matrix: projection,
                modality_name: modality,
            },
        );
        Ok(())
    }

    pub fn encode_text(&self, text_embedding: &[f32]) -> Result<Hypervector> {
        self.project_embedding(text_embedding, "text")
    }

    pub fn encode_metadata(&self, metadata_embedding: &[f32]) -> Result<Hypervector> {
        self.project_embedding(metadata_embedding, "metadata")
    }

    fn project_embedding(&self, embedding: &[f32], modality: &str) -> Result<Hypervector> {
        let projection = self
            .projections
            .get(modality)
            .ok_or_else(|| KohakuError::OperationFailed("Modality not registered".to_string()))?;

        if embedding.len() != self.embedding_dim {
            return Err(KohakuError::InvalidDimensions(
                "Embedding dimension mismatch".to_string(),
            ));
        }

        for (idx, &val) in embedding.iter().enumerate() {
            if !val.is_finite() {
                return Err(KohakuError::InvalidDimensions(
                    format!("Embedding contains non-finite value at index {}: {}", idx, val),
                ));
            }
        }

        let mut projected = vec![0.0f32; self.embedding_dim];
        for (i, row) in projection.projection_matrix.iter().enumerate().take(self.embedding_dim) {
            for (j, &coeff) in row.iter().enumerate().take(self.embedding_dim) {
                projected[i] += embedding[j] * coeff;
            }
        }

        for (idx, &val) in projected.iter().enumerate() {
            if !val.is_finite() {
                return Err(KohakuError::OperationFailed(
                    format!("Projection produced non-finite value at index {}: {}", idx, val),
                ));
            }
        }

        let normalized: Vec<f32> = {
            let norm = (projected.iter().map(|x| x * x).sum::<f32>()).sqrt();
            if norm > 0.0 {
                projected.iter().map(|x| x / norm).collect()
            } else {
                projected
            }
        };

        let mut bits = vec![0u64; 128 / 64];
        for (i, &val) in normalized.iter().enumerate().take(64) {
            if val > 0.5 {
                let chunk = i / 64;
                let bit = i % 64;
                bits[chunk] |= 1u64 << bit;
            }
        }

        Hypervector::from_bits(bits, 128)
    }

    pub fn compute_alignment_score(&mut self, text_hv: &Hypervector, metadata_hv: &Hypervector) -> Result<AlignmentScore> {
        let similarity = text_hv.jaccard_similarity(metadata_hv)?;
        let score = AlignmentScore {
            score: similarity,
            confidence: (similarity * 2.0 - 1.0).abs().clamp(0.0, 1.0),
        };
        self.alignment_history.push(score);
        Ok(score)
    }

    pub fn alignment_history(&self) -> &[AlignmentScore] {
        &self.alignment_history
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new() {
        let cme = CrossModalEncoding::new(768);
        assert_eq!(cme.embedding_dim, 768);
    }

    #[test]
    fn test_register_modality() {
        let mut cme = CrossModalEncoding::new(768);
        let projection = vec![vec![0.1; 768]; 768];
        assert!(cme.register_modality("text".to_string(), projection).is_ok());
    }

    #[test]
    fn test_encode_text() {
        let mut cme = CrossModalEncoding::new(768);
        let projection = vec![vec![0.1; 768]; 768];
        cme.register_modality("text".to_string(), projection).unwrap();

        let embedding = vec![0.5; 768];
        let result = cme.encode_text(&embedding);
        assert!(result.is_ok());
    }

    #[test]
    fn test_alignment_score() -> Result<()> {
        let mut cme = CrossModalEncoding::new(768);
        let hv1 = Hypervector::new(128)?;
        let hv2 = Hypervector::new(128)?;

        let score = cme.compute_alignment_score(&hv1, &hv2)?;
        assert!(score.score >= 0.0 && score.score <= 1.0);
        assert!(score.confidence >= 0.0 && score.confidence <= 1.0);
        Ok(())
    }

    #[test]
    fn test_alignment_history() -> Result<()> {
        let mut cme = CrossModalEncoding::new(768);
        let hv1 = Hypervector::new(128)?;
        let hv2 = Hypervector::new(128)?;

        cme.compute_alignment_score(&hv1, &hv2)?;
        cme.compute_alignment_score(&hv2, &hv1)?;

        assert_eq!(cme.alignment_history().len(), 2);
        Ok(())
    }

    #[test]
    fn test_invalid_projection_dims() {
        let mut cme = CrossModalEncoding::new(768);
        let bad_projection = vec![vec![0.1; 512]; 768];
        let result = cme.register_modality("text".to_string(), bad_projection);
        assert!(result.is_err());
    }

    #[test]
    fn test_modality_not_registered() {
        let cme = CrossModalEncoding::new(768);
        let embedding = vec![0.5; 768];
        let result = cme.encode_text(&embedding);
        assert!(result.is_err());
    }

    #[test]
    fn test_embedding_dimension_mismatch() {
        let mut cme = CrossModalEncoding::new(768);
        let projection = vec![vec![0.1; 768]; 768];
        cme.register_modality("text".to_string(), projection).unwrap();

        let embedding = vec![0.5; 512];
        let result = cme.encode_text(&embedding);
        assert!(result.is_err());
    }

    #[test]
    fn test_normalization() {
        let mut cme = CrossModalEncoding::new(768);
        let projection = vec![vec![0.001; 768]; 768];
        cme.register_modality("text".to_string(), projection).unwrap();

        let embedding = vec![1.0; 768];
        let result = cme.encode_text(&embedding);
        assert!(result.is_ok());
    }

    #[test]
    fn test_multiple_modalities() {
        let mut cme = CrossModalEncoding::new(768);
        let projection1 = vec![vec![0.1; 768]; 768];
        let projection2 = vec![vec![0.2; 768]; 768];

        assert!(cme.register_modality("text".to_string(), projection1).is_ok());
        assert!(cme.register_modality("metadata".to_string(), projection2).is_ok());
    }

    #[test]
    fn test_alignment_score_bounded_finite() -> Result<()> {
        let mut cme = CrossModalEncoding::new(128);
        let hv1 = Hypervector::new(128)?;
        let hv2 = Hypervector::new(128)?;

        let score = cme.compute_alignment_score(&hv1, &hv2)?;
        assert!(score.score.is_finite(), "score is not finite");
        assert!(score.confidence.is_finite(), "confidence is not finite");
        assert!(score.score >= 0.0 && score.score <= 1.0, "score out of bounds");
        assert!(score.confidence >= 0.0 && score.confidence <= 1.0, "confidence out of bounds");
        Ok(())
    }

    #[test]
    fn test_alignment_score_multiple_calls_finite() -> Result<()> {
        let mut cme = CrossModalEncoding::new(128);
        for _ in 0..50 {
            let hv1 = Hypervector::new(128)?;
            let hv2 = Hypervector::new(128)?;
            let score = cme.compute_alignment_score(&hv1, &hv2)?;
            assert!(score.score.is_finite());
            assert!(score.confidence.is_finite());
        }
        Ok(())
    }
}
