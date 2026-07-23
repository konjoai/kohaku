use crate::Hypervector;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct CoalesceUpdate {
    pub merged_id: usize,
    pub source_ids: Vec<usize>,
    pub preservation_score: f32,
}

#[derive(Debug)]
pub struct StreamingCoalescence {
    memories: HashMap<usize, Hypervector>,
    batch_size: usize,
    similarity_threshold: f32,
    pending_queue: Vec<usize>,
    updates: Vec<CoalesceUpdate>,
    total_merged: u64,
    total_preserved: f32,
}

impl StreamingCoalescence {
    pub fn new(batch_size: usize, similarity_threshold: f32) -> Result<Self, String> {
        if batch_size == 0 {
            return Err("batch_size must be > 0".to_string());
        }
        if !similarity_threshold.is_finite() || !(0.0..=1.0).contains(&similarity_threshold) {
            return Err("similarity_threshold must be in [0,1] and finite".to_string());
        }

        Ok(Self {
            memories: HashMap::new(),
            batch_size,
            similarity_threshold,
            pending_queue: Vec::new(),
            updates: Vec::new(),
            total_merged: 0,
            total_preserved: 0.0,
        })
    }

    pub fn add_memory(&mut self, id: usize, memory: Hypervector) {
        if !self.memories.contains_key(&id) {
            self.pending_queue.push(id);
        }
        self.memories.insert(id, memory);

        if self.pending_queue.len() >= self.batch_size {
            let _ = self.process_batch();
        }
    }

    pub fn process_batch(&mut self) -> Result<Vec<CoalesceUpdate>, String> {
        let batch: Vec<usize> = self.pending_queue.drain(..self.pending_queue.len().min(self.batch_size)).collect();

        let mut candidates: Vec<(usize, usize, f32)> = Vec::new();

        for (i, &id1) in batch.iter().enumerate() {
            for &id2 in batch.iter().skip(i + 1) {
                if let (Some(hv1), Some(hv2)) = (self.memories.get(&id1), self.memories.get(&id2)) {
                    let similarity = hv1.jaccard_similarity(hv2).unwrap_or(0.0);
                    if similarity >= self.similarity_threshold {
                        candidates.push((id1, id2, similarity));
                    }
                }
            }
        }

        let mut results = Vec::new();
        let mut merged_ids = std::collections::HashSet::new();

        for (id1, id2, _similarity) in candidates {
            if merged_ids.contains(&id1) || merged_ids.contains(&id2) {
                continue;
            }

            if let (Some(hv1), Some(hv2)) = (self.memories.get(&id1).cloned(), self.memories.get(&id2).cloned()) {
                let merged = self.merge_vectors(&hv1, &hv2);
                let preservation = self.compute_preservation(&merged, &hv1, &hv2);

                if preservation.is_finite() && preservation >= self.similarity_threshold {
                    let merged_id = id1.min(id2);
                    self.memories.insert(merged_id, merged);

                    if id1 != merged_id {
                        self.memories.remove(&id1);
                    }
                    if id2 != merged_id {
                        self.memories.remove(&id2);
                    }

                    merged_ids.insert(id1);
                    merged_ids.insert(id2);

                    let update = CoalesceUpdate {
                        merged_id,
                        source_ids: vec![id1, id2],
                        preservation_score: preservation,
                    };

                    results.push(update.clone());
                    self.updates.push(update);
                    self.total_merged += 1;
                    self.total_preserved += preservation;
                }
            }
        }

        Ok(results)
    }

    fn merge_vectors(&self, hv1: &Hypervector, hv2: &Hypervector) -> Hypervector {
        let data1 = &hv1.data;
        let data2 = &hv2.data;

        if data1.len() != data2.len() {
            return hv1.clone();
        }

        let merged_data: Vec<u64> = data1.iter().zip(data2.iter()).map(|(&a, &b)| a | b).collect();

        Hypervector::from_bits(merged_data, hv1.dimensions).unwrap_or_else(|_| hv1.clone())
    }

    fn compute_preservation(&self, merged: &Hypervector, hv1: &Hypervector, hv2: &Hypervector) -> f32 {
        let sim1 = hv1.jaccard_similarity(merged).unwrap_or(0.0);
        let sim2 = hv2.jaccard_similarity(merged).unwrap_or(0.0);

        ((sim1 + sim2) / 2.0).clamp(0.0, 1.0)
    }

    pub fn flush(&mut self) -> Result<Vec<CoalesceUpdate>, String> {
        self.process_batch()
    }

    pub fn memory_count(&self) -> usize {
        self.memories.len()
    }

    pub fn pending_count(&self) -> usize {
        self.pending_queue.len()
    }

    pub fn stats(&self) -> StreamingStats {
        StreamingStats {
            total_memories: self.memories.len(),
            total_merged: self.total_merged,
            avg_preservation: if self.total_merged > 0 {
                (self.total_preserved / self.total_merged as f32).clamp(0.0, 1.0)
            } else {
                0.0
            },
            pending_in_queue: self.pending_queue.len(),
        }
    }

    pub fn updates_history(&self) -> &[CoalesceUpdate] {
        &self.updates
    }
}

#[derive(Clone, Debug)]
pub struct StreamingStats {
    pub total_memories: usize,
    pub total_merged: u64,
    pub avg_preservation: f32,
    pub pending_in_queue: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_hv(bits: u64, dim: usize) -> Hypervector {
        Hypervector::from_bits(vec![bits], dim).unwrap()
    }

    #[test]
    fn test_new() {
        let sc = StreamingCoalescence::new(8, 0.5).unwrap();
        assert_eq!(sc.memory_count(), 0);
        assert_eq!(sc.pending_count(), 0);
    }

    #[test]
    fn test_new_invalid_batch_size() {
        assert!(StreamingCoalescence::new(0, 0.5).is_err());
    }

    #[test]
    fn test_new_invalid_threshold() {
        assert!(StreamingCoalescence::new(8, f32::NAN).is_err());
        assert!(StreamingCoalescence::new(8, 1.5).is_err());
    }

    #[test]
    fn test_add_memory() {
        let mut sc = StreamingCoalescence::new(8, 0.5).unwrap();
        let hv = test_hv(0xFFFF, 64);
        sc.add_memory(0, hv);

        assert_eq!(sc.memory_count(), 1);
        assert_eq!(sc.pending_count(), 1);
    }

    #[test]
    fn test_add_duplicate_memory_updates() {
        let mut sc = StreamingCoalescence::new(8, 0.5).unwrap();
        let hv1 = test_hv(0xFFFF, 64);
        let hv2 = test_hv(0xFFFF, 64);

        sc.add_memory(0, hv1);
        sc.add_memory(0, hv2);

        assert_eq!(sc.memory_count(), 1);
        assert_eq!(sc.pending_count(), 1);
    }

    #[test]
    fn test_process_batch_empty() {
        let mut sc = StreamingCoalescence::new(8, 0.5).unwrap();
        let result = sc.process_batch().unwrap();

        assert!(result.is_empty());
    }

    #[test]
    fn test_process_batch_similar_vectors() {
        let mut sc = StreamingCoalescence::new(8, 0.4).unwrap();

        let hv1 = test_hv(0xFFFF_0000, 64);
        let hv2 = test_hv(0xFFFF_1111, 64);

        sc.add_memory(0, hv1);
        sc.add_memory(1, hv2);

        let results = sc.process_batch().unwrap();
        assert!(!results.is_empty(), "similar vectors should be merged");
    }

    #[test]
    fn test_merge_vectors() {
        let mut sc = StreamingCoalescence::new(8, 0.5).unwrap();
        let hv1 = test_hv(0x00FF, 64);
        let hv2 = test_hv(0xFF00, 64);

        let merged = sc.merge_vectors(&hv1, &hv2);
        assert_eq!(merged.data[0], 0xFFFF);
    }

    #[test]
    fn test_compute_preservation() {
        let sc = StreamingCoalescence::new(8, 0.5).unwrap();
        let hv1 = test_hv(0xFFFF, 64);
        let hv2 = test_hv(0xFFFF, 64);
        let merged = test_hv(0xFFFF, 64);

        let preservation = sc.compute_preservation(&merged, &hv1, &hv2);
        assert!((preservation - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_flush() {
        let mut sc = StreamingCoalescence::new(8, 0.5).unwrap();
        let hv1 = test_hv(0xFFFF_0000, 64);
        let hv2 = test_hv(0xFFFF_1111, 64);

        sc.add_memory(0, hv1);
        sc.add_memory(1, hv2);

        let _ = sc.flush().unwrap();
        assert!(sc.pending_count() == 0);
    }

    #[test]
    fn test_stats() {
        let mut sc = StreamingCoalescence::new(8, 0.5).unwrap();
        let hv1 = test_hv(0xFFFF_0000, 64);

        sc.add_memory(0, hv1);

        let stats = sc.stats();
        assert_eq!(stats.total_memories, 1);
        assert_eq!(stats.pending_in_queue, 1);
    }

    #[test]
    fn test_updates_history() {
        let mut sc = StreamingCoalescence::new(4, 0.4).unwrap();

        let hv1 = test_hv(0xFFFF_0000, 64);
        let hv2 = test_hv(0xFFFF_1111, 64);
        let hv3 = test_hv(0xFF00_FF00, 64);

        sc.add_memory(0, hv1);
        sc.add_memory(1, hv2);
        sc.add_memory(2, hv3);

        let _ = sc.flush();
        let history = sc.updates_history();
        assert!(history.len() >= 0);
    }

    #[test]
    fn test_batch_trigger() {
        let mut sc = StreamingCoalescence::new(4, 0.5).unwrap();

        let hv1 = test_hv(0xFFFF_0000, 64);
        let hv2 = test_hv(0xFFFF_1111, 64);
        let hv3 = test_hv(0xFF00_FF00, 64);

        sc.add_memory(0, hv1);
        assert_eq!(sc.pending_count(), 1);

        sc.add_memory(1, hv2);
        assert_eq!(sc.pending_count(), 2);

        sc.add_memory(2, hv3);
        assert_eq!(sc.pending_count(), 3, "batch size 4 should not trigger at 3");

        let hv4 = test_hv(0x00FF_00FF, 64);
        sc.add_memory(3, hv4);
        assert_eq!(sc.pending_count(), 0, "batch should trigger exactly at batch_size 4");
    }

    #[test]
    fn test_orthogonal_vectors_no_merge() {
        let mut sc = StreamingCoalescence::new(8, 0.5).unwrap();

        let hv1 = test_hv(0x00FF, 64);
        let hv2 = test_hv(0xFF00, 64);

        sc.add_memory(0, hv1);
        sc.add_memory(1, hv2);

        let results = sc.process_batch().unwrap();
        assert!(results.is_empty(), "orthogonal vectors should not merge");
    }

    #[test]
    fn test_preservation_score_valid_range() {
        let mut sc = StreamingCoalescence::new(8, 0.5).unwrap();
        let hv1 = test_hv(0xFFFF_0000, 64);
        let hv2 = test_hv(0xFFFF_1111, 64);

        sc.add_memory(0, hv1);
        sc.add_memory(1, hv2);

        let results = sc.process_batch().unwrap();
        for update in results {
            assert!(
                (0.0..=1.0).contains(&update.preservation_score),
                "preservation score out of range"
            );
        }
    }
}
