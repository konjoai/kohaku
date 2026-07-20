use crate::error::{KohakuError, Result};
use crate::hypervector::Hypervector;
use crate::quantization::QuantizationScheme;
use std::collections::BTreeMap;

/// Retrieved memory with metadata
#[derive(Clone, Debug)]
pub struct RetrievedMemory {
    pub id: u64,
    pub content: String,
    pub similarity: f32,
    pub timestamp: u64,
}

/// Configuration for memory store
#[derive(Debug, Clone)]
pub struct MemoryStoreConfig {
    /// Max number of memories to store
    pub max_memories: usize,
    /// Quantization scheme for storage
    pub quantization: QuantizationScheme,
    /// Similarity threshold for retrieval (0.0-1.0)
    pub similarity_threshold: f32,
    /// Max batch size for operations
    pub max_batch_size: usize,
}

impl Default for MemoryStoreConfig {
    fn default() -> Self {
        Self {
            max_memories: 100_000,
            quantization: QuantizationScheme::Int8,
            similarity_threshold: 0.5,
            max_batch_size: 1000,
        }
    }
}

/// Episodic memory store with associative retrieval
#[derive(Debug, Clone)]
pub struct MemoryStore {
    config: MemoryStoreConfig,
    // Map of memory_id -> (hypervector, metadata)
    memories: BTreeMap<u64, StoredMemory>,
    // Next available memory ID
    next_id: u64,
}

#[derive(Clone, Debug)]
struct StoredMemory {
    vector: Hypervector,
    content: String,
    timestamp: u64,
}

impl MemoryStore {
    /// Create new memory store
    pub fn new(config: MemoryStoreConfig) -> Result<Self> {
        if config.max_memories == 0 {
            return Err(KohakuError::InvalidInput(
                "max_memories must be > 0".to_string(),
            ));
        }
        if config.max_batch_size == 0 {
            return Err(KohakuError::InvalidInput(
                "max_batch_size must be > 0".to_string(),
            ));
        }
        Ok(Self {
            config,
            memories: BTreeMap::new(),
            next_id: 1,
        })
    }

    /// Store episodic memory with associated hypervector
    pub fn store(&mut self, vector: Hypervector, content: String) -> Result<u64> {
        if self.memories.len() >= self.config.max_memories {
            return Err(KohakuError::MemoryStoreError(
                "Memory store is full".to_string(),
            ));
        }

        // Validate content length (prompt injection protection)
        if content.len() > 100_000 {
            return Err(KohakuError::InvalidInput(
                "Content exceeds maximum length (100KB)".to_string(),
            ));
        }

        let id = self.next_id;
        self.memories.insert(
            id,
            StoredMemory {
                vector,
                content,
                timestamp: Self::current_timestamp(),
            },
        );
        self.next_id += 1;

        Ok(id)
    }

    /// Query memories by similarity
    pub fn query(
        &self,
        query_vector: &Hypervector,
        top_k: usize,
    ) -> Result<Vec<RetrievedMemory>> {
        if top_k == 0 {
            return Err(KohakuError::InvalidInput("top_k must be > 0".to_string()));
        }

        if top_k > self.config.max_batch_size {
            return Err(KohakuError::BatchSizeExceeded {
                max: self.config.max_batch_size,
                requested: top_k,
            });
        }

        let mut results: Vec<(u64, f32)> = Vec::new();

        for (id, memory) in &self.memories {
            match query_vector.cosine_similarity(&memory.vector) {
                Ok(sim) if sim >= self.config.similarity_threshold => {
                    results.push((*id, sim));
                }
                _ => {}
            }
        }

        // Sort by similarity (descending) and take top_k
        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(top_k);

        let retrieved = results
            .into_iter()
            .filter_map(|(id, sim)| {
                self.memories.get(&id).map(|mem| RetrievedMemory {
                    id,
                    content: mem.content.clone(),
                    similarity: sim,
                    timestamp: mem.timestamp,
                })
            })
            .collect();

        Ok(retrieved)
    }

    /// Delete memory by ID
    pub fn delete(&mut self, id: u64) -> Result<()> {
        if self.memories.remove(&id).is_none() {
            return Err(KohakuError::MemoryStoreError(format!(
                "Memory with id {} not found",
                id
            )));
        }
        Ok(())
    }

    /// Get memory count
    pub fn len(&self) -> usize {
        self.memories.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.memories.is_empty()
    }

    /// Get memory info
    pub fn get_memory(&self, id: u64) -> Result<RetrievedMemory> {
        self.memories
            .get(&id)
            .map(|mem| RetrievedMemory {
                id,
                content: mem.content.clone(),
                similarity: 1.0,
                timestamp: mem.timestamp,
            })
            .ok_or_else(|| {
                KohakuError::MemoryStoreError(format!("Memory with id {} not found", id))
            })
    }

    /// Batch query operation
    pub fn batch_query(
        &self,
        queries: &[Hypervector],
        top_k: usize,
    ) -> Result<Vec<Vec<RetrievedMemory>>> {
        if queries.len() > self.config.max_batch_size {
            return Err(KohakuError::BatchSizeExceeded {
                max: self.config.max_batch_size,
                requested: queries.len(),
            });
        }

        queries.iter().map(|q| self.query(q, top_k)).collect()
    }

    /// Get total memory footprint in bytes (approximate)
    pub fn memory_footprint(&self) -> usize {
        let vector_size = 10_240 / 64 * 8; // bytes per hypervector (u64s)
        self.memories.len() * (vector_size + 200) // + ~200 bytes per content ptr/timestamp
    }

    /// Get config
    pub fn config(&self) -> &MemoryStoreConfig {
        &self.config
    }

    fn current_timestamp() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memory_store_creation() {
        let store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();
        assert!(store.is_empty());
        assert_eq!(store.len(), 0);
    }

    #[test]
    fn test_store_and_retrieve() {
        let mut store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();
        let vector = Hypervector::new(64).unwrap();
        let id = store.store(vector, "test memory".to_string()).unwrap();
        assert_eq!(store.len(), 1);
        let memory = store.get_memory(id).unwrap();
        assert_eq!(memory.content, "test memory");
    }

    #[test]
    fn test_query_similarity() {
        let mut store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();
        let vector = Hypervector::new(64).unwrap();
        store.store(vector.clone(), "memory1".to_string()).unwrap();
        store.store(vector.clone(), "memory2".to_string()).unwrap();

        let results = store.query(&vector, 2).unwrap();
        assert_eq!(results.len(), 2);
        for result in &results {
            assert!(result.similarity > 0.99);
        }
    }

    #[test]
    fn test_delete_memory() {
        let mut store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();
        let vector = Hypervector::new(64).unwrap();
        let id = store.store(vector, "test".to_string()).unwrap();
        assert_eq!(store.len(), 1);
        store.delete(id).unwrap();
        assert_eq!(store.len(), 0);
    }

    #[test]
    fn test_batch_query() {
        let mut store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();
        let vector = Hypervector::new(64).unwrap();
        store.store(vector.clone(), "mem1".to_string()).unwrap();

        let queries = vec![vector.clone(), vector.clone()];
        let results = store.batch_query(&queries, 1).unwrap();
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_similarity_threshold() {
        let mut config = MemoryStoreConfig::default();
        config.similarity_threshold = 0.9;
        let mut store = MemoryStore::new(config).unwrap();

        let mut v1 = Hypervector::new(64).unwrap();
        v1.bits_mut()[0] = 0xFF00FF00;

        let mut v2 = Hypervector::new(64).unwrap();
        v2.bits_mut()[0] = 0x00FF00FF;

        store.store(v2, "memory".to_string()).unwrap();
        let results = store.query(&v1, 1).unwrap();
        // These vectors have low similarity, should be filtered
        assert!(results.is_empty() || results[0].similarity >= 0.9);
    }

    #[test]
    fn test_content_length_limit() {
        let mut store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();
        let vector = Hypervector::new(64).unwrap();
        let huge_content = "x".repeat(200_000);
        let result = store.store(vector, huge_content);
        assert!(result.is_err());
    }

    #[test]
    fn test_max_batch_size() {
        let mut config = MemoryStoreConfig::default();
        config.max_batch_size = 5;
        let store = MemoryStore::new(config).unwrap();
        let queries = vec![Hypervector::new(64).unwrap(); 10];
        let result = store.batch_query(&queries, 1);
        assert!(result.is_err());
    }
}
