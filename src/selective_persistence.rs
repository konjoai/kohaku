use crate::hypervector::{Hypervector, Result};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PersistenceStrategy {
    StoreAll,
    CompressAll,
    ThresholdBased(f32),
}

#[derive(Debug, Clone, Copy)]
pub struct StorageMetrics {
    pub total_stored: u64,
    pub total_skipped: u64,
    pub storage_efficiency: f32,
    pub avg_novelty_score: f32,
}

pub struct SelectivePersistence {
    strategy: PersistenceStrategy,
    stored_memories: HashMap<u64, Hypervector>,
    novelty_scores: Vec<f32>,
    access_counts: HashMap<u64, u64>,
}

impl SelectivePersistence {
    pub fn new(strategy: PersistenceStrategy) -> Self {
        SelectivePersistence {
            strategy,
            stored_memories: HashMap::new(),
            novelty_scores: Vec::new(),
            access_counts: HashMap::new(),
        }
    }

    pub fn compute_novelty(&self, hv: &Hypervector) -> Result<f32> {
        if self.stored_memories.is_empty() {
            return Ok(1.0);
        }

        let mut min_similarity = 1.0f32;
        for stored in self.stored_memories.values() {
            let sim = hv.jaccard_similarity(stored)?;
            min_similarity = min_similarity.min(sim);
        }

        Ok(1.0 - min_similarity)
    }

    pub fn should_persist(&self, hv: &Hypervector) -> Result<bool> {
        match self.strategy {
            PersistenceStrategy::StoreAll => Ok(true),
            PersistenceStrategy::CompressAll => Ok(false),
            PersistenceStrategy::ThresholdBased(threshold) => {
                let novelty = self.compute_novelty(hv)?;
                Ok(novelty > threshold)
            }
        }
    }

    pub fn persist(&mut self, id: u64, hv: Hypervector) -> Result<bool> {
        let novelty = self.compute_novelty(&hv)?;
        self.novelty_scores.push(novelty);

        let persisted = self.should_persist(&hv)?;

        if persisted {
            self.stored_memories.insert(id, hv);
            self.access_counts.insert(id, 0);
        }

        Ok(persisted)
    }

    pub fn record_access(&mut self, id: u64) -> Result<()> {
        if let Some(count) = self.access_counts.get_mut(&id) {
            *count += 1;
        }
        Ok(())
    }

    pub fn metrics(&self) -> StorageMetrics {
        let total = self.novelty_scores.len() as u64;
        let stored = self.stored_memories.len() as u64;
        let skipped = total - stored;

        let storage_efficiency = if total > 0 {
            stored as f32 / total as f32
        } else {
            0.0
        };

        let avg_novelty = if self.novelty_scores.is_empty() {
            0.0
        } else {
            self.novelty_scores.iter().sum::<f32>() / self.novelty_scores.len() as f32
        };

        StorageMetrics {
            total_stored: stored,
            total_skipped: skipped,
            storage_efficiency,
            avg_novelty_score: avg_novelty,
        }
    }

    pub fn stored_memory_count(&self) -> u64 {
        self.stored_memories.len() as u64
    }

    pub fn set_strategy(&mut self, strategy: PersistenceStrategy) {
        self.strategy = strategy;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_store_all_strategy() -> Result<()> {
        let mut sp = SelectivePersistence::new(PersistenceStrategy::StoreAll);
        let hv = Hypervector::new(128)?;

        assert!(sp.persist(1, hv)?);
        assert_eq!(sp.stored_memory_count(), 1);
        Ok(())
    }

    #[test]
    fn test_compress_all_strategy() -> Result<()> {
        let mut sp = SelectivePersistence::new(PersistenceStrategy::CompressAll);
        let hv = Hypervector::new(128)?;

        assert!(!sp.persist(1, hv)?);
        assert_eq!(sp.stored_memory_count(), 0);
        Ok(())
    }

    #[test]
    fn test_threshold_based_strategy() -> Result<()> {
        let mut sp = SelectivePersistence::new(PersistenceStrategy::ThresholdBased(0.5));
        let hv1 = Hypervector::new(128)?;
        let hv2 = Hypervector::new(128)?;

        sp.persist(1, hv1)?;
        sp.persist(2, hv2)?;

        assert!(sp.stored_memory_count() > 0);
        Ok(())
    }

    #[test]
    fn test_novelty_computation() -> Result<()> {
        let mut sp = SelectivePersistence::new(PersistenceStrategy::StoreAll);
        let hv1 = Hypervector::new(128)?;

        sp.persist(1, hv1.clone())?;

        let novelty = sp.compute_novelty(&hv1)?;
        assert!(novelty >= 0.0 && novelty <= 1.0);
        Ok(())
    }

    #[test]
    fn test_novelty_high_for_new_memory() -> Result<()> {
        let sp = SelectivePersistence::new(PersistenceStrategy::StoreAll);
        let hv = Hypervector::new(128)?;

        let novelty = sp.compute_novelty(&hv)?;
        assert_eq!(novelty, 1.0);
        Ok(())
    }

    #[test]
    fn test_metrics() -> Result<()> {
        let mut sp = SelectivePersistence::new(PersistenceStrategy::StoreAll);

        for i in 0..10 {
            let hv = Hypervector::new(128)?;
            sp.persist(i, hv)?;
        }

        let metrics = sp.metrics();
        assert_eq!(metrics.total_stored, 10);
        assert_eq!(metrics.total_skipped, 0);
        assert_eq!(metrics.storage_efficiency, 1.0);
        Ok(())
    }

    #[test]
    fn test_record_access() -> Result<()> {
        let mut sp = SelectivePersistence::new(PersistenceStrategy::StoreAll);
        let hv = Hypervector::new(128)?;

        sp.persist(1, hv)?;
        assert!(sp.record_access(1).is_ok());
        Ok(())
    }

    #[test]
    fn test_set_strategy() -> Result<()> {
        let mut sp = SelectivePersistence::new(PersistenceStrategy::StoreAll);
        sp.set_strategy(PersistenceStrategy::CompressAll);

        let hv = Hypervector::new(128)?;
        assert!(!sp.persist(1, hv)?);
        Ok(())
    }

    #[test]
    fn test_strategy_comparison() -> Result<()> {
        let hv = Hypervector::new(128)?;

        let mut sp1 = SelectivePersistence::new(PersistenceStrategy::StoreAll);
        let mut sp2 = SelectivePersistence::new(PersistenceStrategy::CompressAll);

        let r1 = sp1.persist(1, hv.clone())?;
        let r2 = sp2.persist(1, hv)?;

        assert!(r1);
        assert!(!r2);
        Ok(())
    }

    #[test]
    fn test_avg_novelty_score() -> Result<()> {
        let mut sp = SelectivePersistence::new(PersistenceStrategy::StoreAll);

        for i in 0..5 {
            let hv = Hypervector::new(128)?;
            sp.persist(i, hv)?;
        }

        let metrics = sp.metrics();
        assert!(metrics.avg_novelty_score >= 0.0 && metrics.avg_novelty_score <= 1.0);
        Ok(())
    }

    #[test]
    fn test_novelty_score_is_finite() -> Result<()> {
        let mut sp = SelectivePersistence::new(PersistenceStrategy::StoreAll);
        let hv = Hypervector::new(128)?;

        sp.persist(1, hv)?;
        let novelty = sp.compute_novelty(&Hypervector::new(128)?)?;

        assert!(novelty.is_finite(), "novelty score is not finite");
        assert!(novelty >= 0.0 && novelty <= 1.0, "novelty score out of bounds");
        Ok(())
    }

    #[test]
    fn test_metrics_all_finite() -> Result<()> {
        let mut sp = SelectivePersistence::new(PersistenceStrategy::StoreAll);

        for i in 0..10 {
            let hv = Hypervector::new(128)?;
            sp.persist(i, hv)?;
        }

        let metrics = sp.metrics();
        assert!(metrics.storage_efficiency.is_finite(), "storage_efficiency is not finite");
        assert!(metrics.avg_novelty_score.is_finite(), "avg_novelty_score is not finite");
        assert!(metrics.storage_efficiency >= 0.0 && metrics.storage_efficiency <= 1.0, "storage_efficiency out of bounds");
        assert!(metrics.avg_novelty_score >= 0.0 && metrics.avg_novelty_score <= 1.0, "avg_novelty_score out of bounds");
        Ok(())
    }

    #[test]
    fn test_metrics_after_threshold_strategy() -> Result<()> {
        let mut sp = SelectivePersistence::new(PersistenceStrategy::ThresholdBased(0.3));

        for i in 0..20 {
            let hv = Hypervector::new(128)?;
            sp.persist(i, hv)?;
        }

        let metrics = sp.metrics();
        assert!(metrics.storage_efficiency.is_finite());
        assert!(metrics.avg_novelty_score.is_finite());
        assert!(metrics.storage_efficiency >= 0.0 && metrics.storage_efficiency <= 1.0);
        Ok(())
    }
}
