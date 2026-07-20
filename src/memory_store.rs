use crate::hypervector::{Hypervector, KohakuError, Result};
use crate::quantization::QuantizationScheme;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct MemoryStoreConfig {
    pub max_memories: usize,
    pub quantization: QuantizationScheme,
    pub similarity_threshold: f32,
    pub max_batch_size: usize,
}

impl Default for MemoryStoreConfig {
    fn default() -> Self {
        MemoryStoreConfig {
            max_memories: 1000,
            quantization: QuantizationScheme::Int8,
            similarity_threshold: 0.5,
            max_batch_size: 100,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Memory {
    pub id: usize,
    pub hypervector: Hypervector,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct MemoryStore {
    config: MemoryStoreConfig,
    memories: HashMap<usize, Memory>,
    next_id: usize,
}

const MAX_CONTENT_LENGTH: usize = 100_000;

impl MemoryStore {
    pub fn new(config: MemoryStoreConfig) -> Result<Self> {
        if config.max_memories == 0 {
            return Err(KohakuError::OperationFailed(
                "max_memories must be greater than 0".to_string(),
            ));
        }

        if config.max_batch_size == 0 {
            return Err(KohakuError::OperationFailed(
                "max_batch_size must be greater than 0".to_string(),
            ));
        }

        Ok(MemoryStore {
            config,
            memories: HashMap::new(),
            next_id: 1,
        })
    }

    pub fn store(&mut self, hypervector: Hypervector, content: String) -> Result<usize> {
        if content.len() > MAX_CONTENT_LENGTH {
            return Err(KohakuError::OperationFailed(
                format!(
                    "Content length {} exceeds maximum of {}",
                    content.len(),
                    MAX_CONTENT_LENGTH
                ),
            ));
        }

        if self.memories.len() >= self.config.max_memories {
            return Err(KohakuError::OperationFailed(
                format!(
                    "Memory store is full: {} / {}",
                    self.memories.len(),
                    self.config.max_memories
                ),
            ));
        }

        let id = self.next_id;
        self.next_id += 1;

        let memory = Memory {
            id,
            hypervector,
            content,
        };

        self.memories.insert(id, memory);
        Ok(id)
    }

    pub fn query(&self, hypervector: &Hypervector, top_k: usize) -> Result<Vec<Memory>> {
        if top_k == 0 {
            return Err(KohakuError::OperationFailed(
                "top_k must be greater than 0".to_string(),
            ));
        }

        if top_k > self.config.max_batch_size {
            return Err(KohakuError::OperationFailed(
                format!(
                    "top_k {} exceeds max_batch_size {}",
                    top_k, self.config.max_batch_size
                ),
            ));
        }

        let mut results: Vec<(usize, f32)> = self
            .memories
            .values()
            .filter_map(|memory| {
                hypervector
                    .cosine_similarity(&memory.hypervector)
                    .ok()
                    .map(|score| (memory.id, score))
            })
            .collect();

        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        Ok(results
            .into_iter()
            .take(top_k)
            .filter_map(|(id, _)| self.memories.get(&id).cloned())
            .collect())
    }

    pub fn batch_query(
        &self,
        hypervectors: &[Hypervector],
        top_k: usize,
    ) -> Result<Vec<Vec<Memory>>> {
        if hypervectors.len() > self.config.max_batch_size {
            return Err(KohakuError::OperationFailed(
                format!(
                    "Batch size {} exceeds max_batch_size {}",
                    hypervectors.len(),
                    self.config.max_batch_size
                ),
            ));
        }

        Ok(hypervectors
            .iter()
            .map(|hv| self.query(hv, top_k).unwrap_or_default())
            .collect())
    }

    pub fn delete(&mut self, id: usize) -> Result<()> {
        if self.memories.remove(&id).is_none() {
            return Err(KohakuError::OperationFailed(format!(
                "Memory with id {} not found",
                id
            )));
        }
        Ok(())
    }

    pub fn get_memory(&self, id: usize) -> Result<Memory> {
        self.memories.get(&id).cloned().ok_or_else(|| {
            KohakuError::OperationFailed(format!("Memory with id {} not found", id))
        })
    }

    pub fn len(&self) -> usize {
        self.memories.len()
    }

    pub fn is_empty(&self) -> bool {
        self.memories.is_empty()
    }
}
