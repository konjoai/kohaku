//! Associative memory engine for storing and retrieving episodic experiences.
//!
//! The Memory struct implements a store/retrieve interface for hypervector-based
//! associative memory, enabling efficient retrieval of similar experiences.

use crate::hdc::HyperVector;
use std::collections::HashMap;

/// An episodic memory entry associating a hypervector with stored content.
#[derive(Clone, Debug)]
pub struct MemoryEntry {
    /// The hypervector representation of this memory
    pub vector: HyperVector,
    /// The actual content/context stored in this memory
    pub content: String,
    /// Timestamp when this memory was stored (unix seconds)
    pub timestamp: u64,
}

/// Associative memory store backed by hypervector retrieval.
#[derive(Debug)]
pub struct Memory {
    /// Map from memory ID to entry
    entries: HashMap<usize, MemoryEntry>,
    /// Next available memory ID
    next_id: usize,
    /// Dimensions of all stored hypervectors
    dimensions: usize,
    /// Similarity threshold for retrieval (0.0 to 1.0)
    threshold: f32,
}

impl Memory {
    /// Create a new Memory store with specified hypervector dimensions.
    pub fn new(dimensions: usize) -> Self {
        Memory {
            entries: HashMap::new(),
            next_id: 0,
            dimensions,
            threshold: 0.75,
        }
    }

    /// Store a new episodic memory.
    /// Returns the unique ID assigned to this memory.
    pub fn store(&mut self, vector: HyperVector, content: String) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();

        self.entries.insert(
            id,
            MemoryEntry {
                vector,
                content,
                timestamp,
            },
        );
        id
    }

    /// Retrieve memories similar to the given query vector.
    /// Returns pairs of (memory_id, similarity_score) sorted by score (descending).
    pub fn retrieve(&self, query: &HyperVector) -> Vec<(usize, f32)> {
        let mut results: Vec<(usize, f32)> = self
            .entries
            .iter()
            .map(|(id, entry)| {
                let sim = crate::Hypervector::similarity(&query.data, &entry.vector.data);
                (*id, sim)
            })
            .filter(|(_, sim)| *sim >= self.threshold)
            .collect();

        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        results
    }

    /// Get a memory entry by ID.
    pub fn get(&self, id: usize) -> Option<&MemoryEntry> {
        self.entries.get(&id)
    }

    /// Total number of memories stored.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Check if memory store is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Set the similarity threshold for retrieval.
    pub fn set_threshold(&mut self, threshold: f32) {
        self.threshold = threshold.max(0.0).min(1.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memory_store_and_retrieve() {
        let mut mem = Memory::new(1024);
        let vec = HyperVector::new(1024);
        let id = mem.store(vec, "test memory".to_string());

        assert_eq!(mem.len(), 1);
        assert!(mem.get(id).is_some());
        assert_eq!(mem.get(id).unwrap().content, "test memory");
    }

    #[test]
    fn test_memory_retrieve_similar() {
        let mut mem = Memory::new(1024);
        mem.set_threshold(0.5);

        let vec1 = HyperVector::new(1024);
        let _id1 = mem.store(vec1.clone(), "memory 1".to_string());

        let results = mem.retrieve(&vec1);
        assert!(!results.is_empty());
    }
}
