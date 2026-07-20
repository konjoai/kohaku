use crate::hypervector::Hypervector;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy)]
pub struct MemoryInterference {
    pub memory_id: u64,
    pub false_positive_count: u32,
    pub query_count: u32,
    pub false_positive_rate: f32,
    pub overlap_score: f32,
}

pub struct InterferenceDetector {
    memories: HashMap<u64, Hypervector>,
    false_positives: HashMap<u64, u32>,
    total_queries: u32,
}

impl InterferenceDetector {
    pub fn new() -> Self {
        InterferenceDetector {
            memories: HashMap::new(),
            false_positives: HashMap::new(),
            total_queries: 0,
        }
    }

    pub fn add_memory(&mut self, id: u64, hv: Hypervector) {
        self.memories.insert(id, hv);
    }

    pub fn record_query(&mut self) {
        self.total_queries += 1;
    }

    pub fn record_false_positive(&mut self, memory_id: u64) {
        *self.false_positives.entry(memory_id).or_insert(0) += 1;
    }

    pub fn detect_interference(&self) -> Vec<MemoryInterference> {
        let mut results = Vec::new();

        for memory_id in self.memories.keys() {
            let fp_count = *self.false_positives.get(memory_id).unwrap_or(&0);
            let fp_rate = if self.total_queries > 0 {
                fp_count as f32 / self.total_queries as f32
            } else {
                0.0
            };

            let overlap_score = self.compute_overlap_score(*memory_id);

            results.push(MemoryInterference {
                memory_id: *memory_id,
                false_positive_count: fp_count,
                query_count: self.total_queries,
                false_positive_rate: fp_rate,
                overlap_score,
            });
        }

        results.sort_by(|a, b| {
            b.false_positive_rate
                .partial_cmp(&a.false_positive_rate)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        results
    }

    pub fn identify_problematic_memories(&self, threshold: f32) -> Vec<u64> {
        if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
            return Vec::new();
        }
        if self.total_queries == 0 {
            return Vec::new();
        }
        let interferences = self.detect_interference();
        let mut result: Vec<u64> = interferences
            .iter()
            .filter(|i| {
                i.false_positive_rate.is_finite()
                    && i.query_count > 0
                    && i.false_positive_count > 0
                    && i.false_positive_rate >= threshold
            })
            .map(|i| i.memory_id)
            .collect();
        result.sort_unstable();
        result
    }

    pub fn total_queries(&self) -> u32 {
        self.total_queries
    }

    fn compute_overlap_score(&self, target_id: u64) -> f32 {
        if self.memories.len() < 2 {
            return 0.0;
        }

        let target_hv = match self.memories.get(&target_id) {
            Some(hv) => hv,
            None => return 0.0,
        };

        let mut total_overlap = 0.0;
        let mut count = 0;

        for (other_id, other_hv) in &self.memories {
            if *other_id != target_id {
                if let Ok(similarity) = target_hv.jaccard_similarity(other_hv) {
                    total_overlap += similarity;
                    count += 1;
                }
            }
        }

        if count > 0 {
            total_overlap / count as f32
        } else {
            0.0
        }
    }
}

impl Default for InterferenceDetector {
    fn default() -> Self {
        Self::new()
    }
}
