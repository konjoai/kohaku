use crate::hypervector::{Hypervector, Result};
use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct RefinementStep {
    pub iteration: u64,
    pub query_vector: Hypervector,
    pub recall_rate: f32,
    pub adjustment_magnitude: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct RefinementStats {
    pub total_refinements: u64,
    pub total_iterations: u64,
    pub avg_recall_improvement: f32,
    pub convergence_rate: f32,
}

pub struct QueryRefinement {
    max_iterations: u64,
    refinement_history: VecDeque<RefinementStep>,
    convergence_threshold: f32,
}

impl QueryRefinement {
    pub fn new(max_iterations: u64, _learning_rate: f32) -> Self {
        QueryRefinement {
            max_iterations,
            refinement_history: VecDeque::new(),
            convergence_threshold: 0.01,
        }
    }

    pub fn refine_query(&mut self, mut query: Hypervector, failed_results: &[Hypervector]) -> Result<Hypervector> {
        if failed_results.is_empty() {
            return Ok(query);
        }

        let mut iteration = 0u64;
        let mut prev_recall = 0.0f32;

        while iteration < self.max_iterations {
            iteration += 1;

            let adjustment = self.compute_adjustment(failed_results)?;
            let magnitude = query.hamming_distance(&adjustment)? as f32 / query.dimensions as f32;

            let refined = query.bind(&adjustment)?;

            let recall_rate = self.estimate_recall(&refined, failed_results)?;

            self.refinement_history.push_back(RefinementStep {
                iteration,
                query_vector: refined.clone(),
                recall_rate,
                adjustment_magnitude: magnitude,
            });

            if (recall_rate - prev_recall).abs() < self.convergence_threshold {
                return Ok(refined);
            }

            query = refined;
            prev_recall = recall_rate;
        }

        Ok(query)
    }

    fn compute_adjustment(&self, failed_results: &[Hypervector]) -> Result<Hypervector> {
        if failed_results.is_empty() {
            return Hypervector::new(128);
        }

        let dims = failed_results[0].dimensions;
        let mut adjustment = Hypervector::new(dims)?;

        let first_bits = failed_results[0].data.clone();
        for chunk_idx in 0..first_bits.len() {
            let mut bit_sum = 0u32;
            for result in failed_results {
                if result.data.len() > chunk_idx {
                    bit_sum += result.data[chunk_idx].count_ones();
                }
            }

            let majority = bit_sum * 2 > failed_results.len() as u32 * 64;
            if majority {
                adjustment.data[chunk_idx] = u64::MAX;
            }
        }

        Ok(adjustment)
    }

    fn estimate_recall(&self, query: &Hypervector, failed_results: &[Hypervector]) -> Result<f32> {
        if failed_results.is_empty() {
            return Ok(0.0);
        }

        let mut matches = 0usize;
        for result in failed_results {
            let similarity = query.jaccard_similarity(result).unwrap_or(0.0);
            if similarity > 0.5 {
                matches += 1;
            }
        }

        Ok(matches as f32 / failed_results.len() as f32)
    }

    pub fn refinement_steps(&self) -> Vec<RefinementStep> {
        self.refinement_history.iter().cloned().collect()
    }

    pub fn stats(&self) -> RefinementStats {
        if self.refinement_history.is_empty() {
            return RefinementStats {
                total_refinements: 0,
                total_iterations: 0,
                avg_recall_improvement: 0.0,
                convergence_rate: 0.0,
            };
        }

        let steps: Vec<_> = self.refinement_history.iter().collect();
        let total_iterations = if steps.is_empty() { 0 } else { steps.len() as u64 };

        let avg_recall = if steps.is_empty() {
            0.0
        } else {
            steps.iter().map(|s| s.recall_rate).sum::<f32>() / steps.len() as f32
        };

        let improvement = if steps.len() > 1 {
            (steps.last().unwrap().recall_rate - steps.first().unwrap().recall_rate).max(0.0)
        } else {
            0.0
        };

        RefinementStats {
            total_refinements: 1,
            total_iterations,
            avg_recall_improvement: improvement,
            convergence_rate: avg_recall,
        }
    }

    pub fn set_convergence_threshold(&mut self, threshold: f32) {
        self.convergence_threshold = threshold;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new() {
        let qr = QueryRefinement::new(10, 0.1);
        assert_eq!(qr.max_iterations, 10);
    }

    #[test]
    fn test_refine_query_empty_results() -> Result<()> {
        let mut qr = QueryRefinement::new(10, 0.1);
        let query = Hypervector::new(128)?;

        let result = qr.refine_query(query.clone(), &[])?;
        assert_eq!(result.hamming_distance(&query)?, 0);
        Ok(())
    }

    #[test]
    fn test_refine_query_with_results() -> Result<()> {
        let mut qr = QueryRefinement::new(10, 0.1);
        let query = Hypervector::new(128)?;
        let failed_result = Hypervector::new(128)?;

        let result = qr.refine_query(query, &[failed_result])?;
        assert_eq!(result.dimensions, 128);
        Ok(())
    }

    #[test]
    fn test_refinement_history() -> Result<()> {
        let mut qr = QueryRefinement::new(10, 0.1);
        let query = Hypervector::new(128)?;
        let failed = Hypervector::new(128)?;

        qr.refine_query(query, &[failed])?;

        let steps = qr.refinement_steps();
        assert!(!steps.is_empty());
        Ok(())
    }

    #[test]
    fn test_stats() -> Result<()> {
        let mut qr = QueryRefinement::new(10, 0.1);
        let query = Hypervector::new(128)?;
        let failed = Hypervector::new(128)?;

        qr.refine_query(query, &[failed])?;

        let stats = qr.stats();
        assert!(stats.total_iterations > 0);
        assert!(stats.avg_recall_improvement >= 0.0);
        Ok(())
    }

    #[test]
    fn test_compute_adjustment() -> Result<()> {
        let qr = QueryRefinement::new(10, 0.1);
        let hv1 = Hypervector::new(128)?;
        let hv2 = Hypervector::new(128)?;

        let adjustment = qr.compute_adjustment(&[hv1, hv2])?;
        assert_eq!(adjustment.dimensions, 128);
        Ok(())
    }

    #[test]
    fn test_estimate_recall() -> Result<()> {
        let qr = QueryRefinement::new(10, 0.1);
        let query = Hypervector::new(128)?;
        let results = vec![Hypervector::new(128)?; 5];

        let recall = qr.estimate_recall(&query, &results)?;
        assert!(recall >= 0.0 && recall <= 1.0);
        Ok(())
    }

    #[test]
    fn test_empty_stats() {
        let qr = QueryRefinement::new(10, 0.1);
        let stats = qr.stats();

        assert_eq!(stats.total_refinements, 0);
        assert_eq!(stats.total_iterations, 0);
    }

    #[test]
    fn test_set_convergence_threshold() {
        let mut qr = QueryRefinement::new(10, 0.1);
        qr.set_convergence_threshold(0.05);
        assert_eq!(qr.convergence_threshold, 0.05);
    }

    #[test]
    fn test_multiple_refinements() -> Result<()> {
        let mut qr = QueryRefinement::new(10, 0.1);
        let query1 = Hypervector::new(128)?;
        let query2 = Hypervector::new(128)?;
        let failed = Hypervector::new(128)?;

        qr.refine_query(query1, &[failed.clone()])?;
        qr.refine_query(query2, &[failed])?;

        let stats = qr.stats();
        assert!(stats.total_refinements >= 1);
        Ok(())
    }

    #[test]
    fn test_recall_rate_in_steps() -> Result<()> {
        let mut qr = QueryRefinement::new(10, 0.1);
        let query = Hypervector::new(128)?;
        let failed = Hypervector::new(128)?;

        qr.refine_query(query, &[failed])?;

        let steps = qr.refinement_steps();
        for step in steps {
            assert!(step.recall_rate >= 0.0 && step.recall_rate <= 1.0);
        }
        Ok(())
    }

    #[test]
    fn test_refine_query_convergence_metrics_finite() -> Result<()> {
        let mut qr = QueryRefinement::new(10, 0.1);
        let query = Hypervector::new(128)?;
        let failed = Hypervector::new(128)?;

        qr.refine_query(query, &[failed])?;

        let steps = qr.refinement_steps();
        for step in steps {
            assert!(step.adjustment_magnitude.is_finite(), "adjustment_magnitude is not finite");
            assert!(step.recall_rate.is_finite(), "recall_rate is not finite");
        }
        Ok(())
    }

    #[test]
    fn test_iteration_count_never_exceeds_maximum() -> Result<()> {
        let max_iterations = 5;
        let mut qr = QueryRefinement::new(max_iterations, 0.1);
        let query = Hypervector::new(128)?;
        let failed = Hypervector::new(128)?;

        qr.refine_query(query, &[failed])?;

        let steps = qr.refinement_steps();
        assert!(steps.len() <= max_iterations as usize, "exceeded max iterations");
        for step in steps {
            assert!(step.iteration <= max_iterations, "iteration exceeds max");
        }
        Ok(())
    }

    #[test]
    fn test_final_query_similarity_bounded() -> Result<()> {
        let mut qr = QueryRefinement::new(10, 0.1);
        let query = Hypervector::new(128)?;
        let failed = Hypervector::new(128)?;

        let refined = qr.refine_query(query.clone(), &[failed.clone()])?;
        let similarity = refined.jaccard_similarity(&failed)?;

        assert!(similarity.is_finite(), "similarity is not finite");
        assert!(similarity >= 0.0 && similarity <= 1.0, "similarity out of bounds");
        Ok(())
    }

    #[test]
    fn test_stats_convergence_rate_finite() -> Result<()> {
        let mut qr = QueryRefinement::new(10, 0.1);
        let query = Hypervector::new(128)?;
        let failed = Hypervector::new(128)?;

        qr.refine_query(query, &[failed])?;

        let stats = qr.stats();
        assert!(stats.convergence_rate.is_finite(), "convergence_rate is not finite");
        assert!(stats.avg_recall_improvement.is_finite(), "avg_recall_improvement is not finite");
        assert!(stats.convergence_rate >= 0.0 && stats.convergence_rate <= 1.0);
        assert!(stats.avg_recall_improvement >= 0.0);
        Ok(())
    }
}
