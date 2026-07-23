use crate::hypervector::{Hypervector, Result, KohakuError};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefinementMetrics {
    pub iteration: u32,
    pub cluster_similarity: f32,
    pub recall_improvement: f32,
    pub expansion_threshold_confidence: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct HierarchicalRecallStats {
    pub initial_recall: f32,
    pub final_recall: f32,
    pub refinement_iterations: u32,
    pub boundary_expansions: u32,
    pub convergence_detected: bool,
}

pub struct MultilevelRefinement {
    query_vector: Hypervector,
    cluster_boundaries: Vec<f32>,
    refinement_history: Vec<RefinementMetrics>,
    max_iterations: u32,
    convergence_threshold: f32,
    expansion_threshold: f32,
    similarity_cache: HashMap<u64, f32>,
}

impl MultilevelRefinement {
    pub fn new(
        query: Hypervector,
        max_iterations: u32,
        convergence_threshold: f32,
        expansion_threshold: f32,
    ) -> Result<Self> {
        if !(0.0..=1.0).contains(&convergence_threshold) || convergence_threshold.is_nan() {
            return Err(KohakuError::InvalidDimensions(
                format!("Convergence threshold must be in [0, 1], got {}", convergence_threshold),
            ));
        }

        if !(0.0..=1.0).contains(&expansion_threshold) || expansion_threshold.is_nan() {
            return Err(KohakuError::InvalidDimensions(
                format!("Expansion threshold must be in [0, 1], got {}", expansion_threshold),
            ));
        }

        Ok(MultilevelRefinement {
            query_vector: query,
            cluster_boundaries: vec![0.3, 0.5, 0.7, 0.9],
            refinement_history: Vec::new(),
            max_iterations,
            convergence_threshold,
            expansion_threshold,
            similarity_cache: HashMap::new(),
        })
    }

    pub fn compute_boundary_proximity(&self, hv: &Hypervector) -> Result<f32> {
        let sim = hv.jaccard_similarity(&self.query_vector)?;
        let mut min_distance = 1.0f32;

        for &boundary in &self.cluster_boundaries {
            let distance = (sim - boundary).abs();
            if distance < min_distance {
                min_distance = distance;
            }
        }

        Ok(min_distance)
    }

    pub fn should_expand_at_boundary(&self, proximity: f32) -> bool {
        proximity < self.expansion_threshold
    }

    pub fn refine_query(&mut self, candidates: Vec<Hypervector>) -> Result<HierarchicalRecallStats> {
        if candidates.is_empty() {
            return Err(KohakuError::InvalidDimensions(
                "Cannot refine with empty candidate set".to_string(),
            ));
        }

        let initial_recall = self.compute_initial_recall(&candidates)?;
        let mut best_recall = initial_recall;
        let mut boundary_expansions = 0u32;
        let mut converged = false;

        for iteration in 0..self.max_iterations {
            let cluster_sim = self.compute_cluster_similarity(&self.query_vector, &candidates)?;

            let proximity = self.compute_boundary_proximity(&self.query_vector)?;
            if self.should_expand_at_boundary(proximity) {
                boundary_expansions += 1;
            }

            let new_recall = self.compute_recall_for_query(&self.query_vector, &candidates)?;

            let improvement = if best_recall > 0.0 {
                (new_recall - best_recall) / best_recall
            } else {
                0.0
            };

            let metrics = RefinementMetrics {
                iteration: iteration as u32,
                cluster_similarity: cluster_sim,
                recall_improvement: improvement,
                expansion_threshold_confidence: 1.0 - proximity,
            };

            self.refinement_history.push(metrics);

            if improvement.abs() < self.convergence_threshold {
                converged = true;
                break;
            }

            if new_recall > best_recall {
                best_recall = new_recall;
            }
        }

        Ok(HierarchicalRecallStats {
            initial_recall,
            final_recall: best_recall,
            refinement_iterations: self.refinement_history.len() as u32,
            boundary_expansions,
            convergence_detected: converged,
        })
    }

    fn compute_initial_recall(&self, candidates: &[Hypervector]) -> Result<f32> {
        if candidates.is_empty() {
            return Ok(0.0);
        }

        let mut total_similarity = 0.0f32;
        for candidate in candidates {
            let sim = candidate.jaccard_similarity(&self.query_vector)?;
            total_similarity += sim;
        }

        Ok(total_similarity / candidates.len() as f32)
    }

    fn compute_cluster_similarity(&self, query: &Hypervector, candidates: &[Hypervector]) -> Result<f32> {
        if candidates.len() < 2 {
            return Ok(1.0);
        }

        let mut max_similarity = 0.0f32;
        for i in 0..candidates.len() {
            for j in i + 1..candidates.len() {
                let sim = candidates[i].jaccard_similarity(&candidates[j])?;
                max_similarity = max_similarity.max(sim);
            }
        }

        let query_sim = self.compute_initial_recall(candidates)?;
        Ok((query_sim + max_similarity) / 2.0)
    }

    fn compute_recall_for_query(&self, query: &Hypervector, candidates: &[Hypervector]) -> Result<f32> {
        if candidates.is_empty() {
            return Ok(0.0);
        }

        let mut total_similarity = 0.0f32;
        for candidate in candidates {
            let sim = candidate.jaccard_similarity(query)?;
            total_similarity += sim;
        }

        Ok(total_similarity / candidates.len() as f32)
    }

    pub fn history(&self) -> &[RefinementMetrics] {
        &self.refinement_history
    }

    pub fn set_cluster_boundaries(&mut self, boundaries: Vec<f32>) -> Result<()> {
        for &b in &boundaries {
            if !(0.0..=1.0).contains(&b) || b.is_nan() {
                return Err(KohakuError::InvalidDimensions(
                    format!("Cluster boundary must be in [0, 1], got {}", b),
                ));
            }
        }
        self.cluster_boundaries = boundaries;
        Ok(())
    }

    pub fn clear_history(&mut self) {
        self.refinement_history.clear();
        self.similarity_cache.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_refinement() -> Result<()> {
        let hv = Hypervector::new(128)?;
        let mr = MultilevelRefinement::new(hv, 10, 0.01, 0.1)?;
        assert_eq!(mr.max_iterations, 10);
        Ok(())
    }

    #[test]
    fn test_invalid_convergence_threshold() {
        let hv = Hypervector::new(128).unwrap();
        let result = MultilevelRefinement::new(hv, 10, 1.5, 0.1);
        assert!(result.is_err());
    }

    #[test]
    fn test_compute_boundary_proximity() -> Result<()> {
        let hv1 = Hypervector::new(128)?;
        let hv2 = Hypervector::new(128)?;
        let mr = MultilevelRefinement::new(hv1, 10, 0.01, 0.1)?;
        let proximity = mr.compute_boundary_proximity(&hv2)?;
        assert!((0.0..=1.0).contains(&proximity));
        Ok(())
    }

    #[test]
    fn test_refine_query() -> Result<()> {
        let query = Hypervector::new(128)?;
        let mut mr = MultilevelRefinement::new(query, 5, 0.01, 0.1)?;
        let candidates = vec![Hypervector::new(128)?, Hypervector::new(128)?];
        let stats = mr.refine_query(candidates)?;
        assert!(stats.initial_recall >= 0.0);
        assert!(stats.final_recall >= 0.0);
        Ok(())
    }

    #[test]
    fn test_refine_empty_candidates() -> Result<()> {
        let query = Hypervector::new(128)?;
        let mut mr = MultilevelRefinement::new(query, 5, 0.01, 0.1)?;
        let result = mr.refine_query(vec![]);
        assert!(result.is_err());
        Ok(())
    }

    #[test]
    fn test_set_cluster_boundaries() -> Result<()> {
        let query = Hypervector::new(128)?;
        let mut mr = MultilevelRefinement::new(query, 10, 0.01, 0.1)?;
        mr.set_cluster_boundaries(vec![0.2, 0.4, 0.6, 0.8])?;
        Ok(())
    }

    #[test]
    fn test_clear_history() -> Result<()> {
        let query = Hypervector::new(128)?;
        let mut mr = MultilevelRefinement::new(query, 5, 0.01, 0.1)?;
        mr.clear_history();
        assert!(mr.refinement_history.is_empty());
        Ok(())
    }
}
