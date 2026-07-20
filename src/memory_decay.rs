use crate::hypervector::{Hypervector, KohakuError, Result};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct TimestampedMemory {
    pub id: usize,
    pub hypervector: Hypervector,
    pub content: String,
    pub timestamp: u64,
    pub access_count: u64,
}

impl TimestampedMemory {
    pub fn new(id: usize, hypervector: Hypervector, content: String) -> Self {
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        TimestampedMemory {
            id,
            hypervector,
            content,
            timestamp,
            access_count: 0,
        }
    }

    pub fn age_seconds(&self) -> u64 {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        now.saturating_sub(self.timestamp)
    }

    pub fn decay_factor(&self, half_life_seconds: u64) -> f32 {
        if half_life_seconds == 0 {
            return 1.0;
        }
        let age = self.age_seconds() as f32;
        let half_life = half_life_seconds as f32;
        2.0_f32.powf(-age / half_life)
    }
}

pub struct MemoryConsolidator {
    min_priority: f32,
    half_life: u64,
}

impl MemoryConsolidator {
    pub fn new(half_life_seconds: u64) -> Self {
        MemoryConsolidator {
            min_priority: 0.5,
            half_life: half_life_seconds,
        }
    }

    pub fn should_consolidate(&self, memory: &TimestampedMemory) -> bool {
        let priority = (memory.access_count as f32 * 0.4) + (memory.decay_factor(self.half_life) * 0.6);
        priority >= self.min_priority
    }

    pub fn consolidate_vector(
        &self,
        memory: &TimestampedMemory,
        reference: &Hypervector,
    ) -> Result<Hypervector> {
        if reference.dimensions() != memory.hypervector.dimensions() {
            return Err(KohakuError::DimensionMismatch("Dimension mismatch".to_string()));
        }
        Ok(memory.hypervector.clone())
    }

    pub fn rank_by_importance(&self, memories: &[TimestampedMemory]) -> Vec<(usize, f32)> {
        let mut ranked: Vec<(usize, f32)> = memories
            .iter()
            .map(|m| {
                let priority = (m.access_count as f32 * 0.4) + (m.decay_factor(self.half_life) * 0.6);
                (m.id, priority)
            })
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_consolidator_new() {
        let _c = MemoryConsolidator::new(3600);
    }

    #[test]
    fn test_decay_factor() {
        let hv = Hypervector::new(64).unwrap();
        let mem = TimestampedMemory::new(1, hv, "test".to_string());
        let decay = mem.decay_factor(3600);
        assert!(decay > 0.0 && decay <= 1.0);
    }
}
