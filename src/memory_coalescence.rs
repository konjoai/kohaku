use crate::hypervector::{Hypervector, Result};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct CoalescenceEvent {
    pub source_ids: Vec<usize>,
    pub merged_id: usize,
    pub semantic_preservation: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct CoalescenceStats {
    pub total_events: usize,
    pub total_memories_merged: usize,
    pub avg_semantic_preservation: f32,
}

pub struct MemoryCoalescence {
    memories: HashMap<usize, Hypervector>,
    threshold: f32,
    events: Vec<CoalescenceEvent>,
    total_merged: usize,
    preservation_sum: f32,
}

impl MemoryCoalescence {
    pub fn new(threshold: f32) -> Self {
        MemoryCoalescence {
            memories: HashMap::new(),
            threshold: threshold.clamp(0.0, 1.0),
            events: Vec::new(),
            total_merged: 0,
            preservation_sum: 0.0,
        }
    }

    pub fn add_memory(&mut self, id: usize, hv: Hypervector) {
        self.memories.insert(id, hv);
    }

    pub fn auto_coalescence(&mut self) -> Result<Vec<CoalescenceEvent>> {
        let mut merged_pairs = Vec::new();
        let mut processed = std::collections::HashSet::new();

        let mut memory_ids: Vec<usize> = self.memories.keys().cloned().collect();
        memory_ids.sort_unstable();

        for i in 0..memory_ids.len() {
            let id_a = memory_ids[i];
            if processed.contains(&id_a) {
                continue;
            }

            for id_b in memory_ids.iter().skip(i + 1) {
                let id_b = *id_b;
                if processed.contains(&id_b) {
                    continue;
                }

                let hv_a_opt = self.memories.get(&id_a).cloned();
                let hv_b_opt = self.memories.get(&id_b).cloned();
                if let (Some(hv_a), Some(hv_b)) = (hv_a_opt, hv_b_opt) {
                    if hv_a.dimensions() != hv_b.dimensions() {
                        continue;
                    }
                    let sim_opt = hv_a.jaccard_similarity(&hv_b).ok();
                    let Some(similarity) = sim_opt else { continue; };
                    if !similarity.is_finite() {
                        continue;
                    }
                    if similarity >= self.threshold {
                        let centroid = hv_a.bundle(&hv_b)?;
                        let sim_a = hv_a.cosine_similarity(&centroid).unwrap_or(0.0);
                        let sim_b = hv_b.cosine_similarity(&centroid).unwrap_or(0.0);
                        let preservation = if sim_a.is_finite() && sim_b.is_finite() {
                            ((sim_a + sim_b) / 2.0).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };

                        self.memories.insert(id_a, centroid);
                        self.memories.remove(&id_b);

                        merged_pairs.push((id_a, id_b, preservation));
                        processed.insert(id_b);

                        self.total_merged += 1;
                        self.preservation_sum += preservation;
                    }
                }
            }
        }

        for (source_a, source_b, preservation) in merged_pairs {
            let event = CoalescenceEvent {
                source_ids: vec![source_a, source_b],
                merged_id: source_a,
                semantic_preservation: preservation,
            };
            self.events.push(event);
        }

        Ok(self.events.clone())
    }

    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    pub fn active_memory_count(&self) -> usize {
        self.memories.len()
    }

    pub fn coalescence_statistics(&self) -> CoalescenceStats {
        let avg_preservation = if self.total_merged > 0 {
            self.preservation_sum / self.total_merged as f32
        } else {
            0.0
        };

        CoalescenceStats {
            total_events: self.events.len(),
            total_memories_merged: self.total_merged,
            avg_semantic_preservation: avg_preservation,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_coalescence_new() {
        let coalescence = MemoryCoalescence::new(0.7);
        let stats = coalescence.coalescence_statistics();
        assert_eq!(stats.total_events, 0);
    }

    #[test]
    fn test_add_memory() {
        let mut coalescence = MemoryCoalescence::new(0.7);
        let hv = Hypervector::new(64).unwrap();
        coalescence.add_memory(1, hv);
        assert_eq!(coalescence.memories.len(), 1);
    }

    #[test]
    fn test_auto_coalescence() {
        let mut coalescence = MemoryCoalescence::new(0.0);

        for i in 0..10 {
            let hv = Hypervector::new(64).unwrap();
            coalescence.add_memory(i, hv);
        }

        let events = coalescence.auto_coalescence().unwrap();
        assert!(!events.is_empty());
    }
}
