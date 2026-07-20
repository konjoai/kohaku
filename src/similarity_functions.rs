use crate::hypervector::{Hypervector, KohakuError, Result};

pub trait SimilarityMetric {
    fn compute(&self, v1: &Hypervector, v2: &Hypervector) -> Result<f32>;
    fn name(&self) -> &str;
}

pub struct HammingDistance;
pub struct TanimotoDistance;
pub struct SorensenDistance;
pub struct WeightedCosine { weights: Vec<f32> }
pub struct EntropyDistance;
pub struct PopulationDensity;

impl SimilarityMetric for HammingDistance {
    fn compute(&self, v1: &Hypervector, v2: &Hypervector) -> Result<f32> {
        let sim = v1.cosine_similarity(v2)?;
        Ok((1.0 - sim).clamp(0.0, 1.0))
    }
    fn name(&self) -> &str { "hamming" }
}

impl SimilarityMetric for TanimotoDistance {
    fn compute(&self, v1: &Hypervector, v2: &Hypervector) -> Result<f32> {
        let jaccard = v1.jaccard_similarity(v2)?;
        Ok(1.0 - jaccard)
    }
    fn name(&self) -> &str { "tanimoto" }
}

impl SimilarityMetric for SorensenDistance {
    fn compute(&self, v1: &Hypervector, v2: &Hypervector) -> Result<f32> {
        let intersection = v1.cosine_similarity(v2)?;
        Ok(1.0 - (2.0 * intersection / (1.0 + intersection)))
    }
    fn name(&self) -> &str { "sorensen" }
}

impl WeightedCosine {
    pub fn new(dimensions: usize) -> Self {
        let weights = (0..dimensions)
            .map(|i| 1.0 / (1.0 + (i as f32 / 100.0)))
            .collect();
        WeightedCosine { weights }
    }

    pub fn with_weights(weights: Vec<f32>) -> Result<Self> {
        if weights.is_empty() {
            return Err(KohakuError::OperationFailed("Empty weights".to_string()));
        }
        Ok(WeightedCosine { weights })
    }
}

impl SimilarityMetric for WeightedCosine {
    fn compute(&self, v1: &Hypervector, v2: &Hypervector) -> Result<f32> {
        let sim = v1.cosine_similarity(v2)?;
        let weight_factor = self.weights.iter().sum::<f32>() / self.weights.len() as f32;
        Ok((sim * weight_factor).clamp(0.0, 1.0))
    }
    fn name(&self) -> &str { "weighted_cosine" }
}

impl SimilarityMetric for EntropyDistance {
    fn compute(&self, v1: &Hypervector, v2: &Hypervector) -> Result<f32> {
        let xor_result = v1.bind(v2)?;
        let sim = v1.cosine_similarity(&xor_result)?;
        Ok((1.0 - sim).clamp(0.0, 1.0))
    }
    fn name(&self) -> &str { "entropy" }
}

impl SimilarityMetric for PopulationDensity {
    fn compute(&self, v1: &Hypervector, v2: &Hypervector) -> Result<f32> {
        let or_result = v1.bundle(v2)?;
        let sim = v1.cosine_similarity(&or_result)?;
        Ok(sim.clamp(0.0, 1.0))
    }
    fn name(&self) -> &str { "population_density" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hamming() {
        let v1 = Hypervector::new(64).unwrap();
        let v2 = Hypervector::new(64).unwrap();
        let m = HammingDistance;
        let d = m.compute(&v1, &v2).unwrap();
        assert!((0.0..=1.0).contains(&d));
    }

    #[test]
    fn test_tanimoto() {
        let v1 = Hypervector::new(64).unwrap();
        let v2 = Hypervector::new(64).unwrap();
        let m = TanimotoDistance;
        let d = m.compute(&v1, &v2).unwrap();
        assert!((0.0..=1.0).contains(&d));
    }
}
