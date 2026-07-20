use crate::hypervector::Hypervector;
use crate::memory_store::{MemoryStore, MemoryStoreConfig};
use crate::quantization::QuantizationScheme;
use crate::associative_retrieval::HopfieldMemory;
use crate::semantic_memory::SemanticMemory;

pub struct PyHypervector {
    pub inner: Hypervector,
}

impl PyHypervector {
    pub fn new(dimensions: usize) -> Result<Self, String> {
        Hypervector::new(dimensions)
            .map(|inner| PyHypervector { inner })
            .map_err(|e| e.to_string())
    }

    pub fn dimensions(&self) -> usize {
        self.inner.dimensions()
    }

    pub fn cosine_similarity(&self, other: &PyHypervector) -> Result<f32, String> {
        self.inner
            .cosine_similarity(&other.inner)
            .map_err(|e| e.to_string())
    }
}

pub struct PyMemoryStore {
    pub inner: MemoryStore,
}

impl PyMemoryStore {
    pub fn new(max_memories: usize) -> Result<Self, String> {
        let config = MemoryStoreConfig {
            max_memories,
            quantization: QuantizationScheme::Int8,
            similarity_threshold: 0.5,
            max_batch_size: 100,
        };
        MemoryStore::new(config)
            .map(|inner| PyMemoryStore { inner })
            .map_err(|e| e.to_string())
    }

    pub fn store(&mut self, vector: &PyHypervector, content: String) -> Result<usize, String> {
        self.inner
            .store(vector.inner.clone(), content)
            .map_err(|e| e.to_string())
    }

    pub fn query(&self, vector: &PyHypervector, top_k: usize) -> Result<Vec<(usize, String)>, String> {
        self.inner
            .query(&vector.inner, top_k)
            .map(|memories| {
                memories.into_iter().map(|mem| (mem.id, mem.content)).collect()
            })
            .map_err(|e| e.to_string())
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.len() == 0
    }
}

pub struct PyHopfieldMemory {
    pub inner: HopfieldMemory,
}

impl PyHopfieldMemory {
    pub fn new(dimensions: usize) -> Result<Self, String> {
        HopfieldMemory::new(dimensions)
            .map(|inner| PyHopfieldMemory { inner })
            .map_err(|e| e.to_string())
    }

    pub fn store_pattern(&mut self, id: usize, pattern: &PyHypervector) -> Result<(), String> {
        self.inner
            .store_pattern(id, pattern.inner.clone())
            .map_err(|e| e.to_string())
    }

    pub fn pattern_count(&self) -> usize {
        self.inner.pattern_count()
    }
}

pub struct PySemanticMemory {
    pub inner: SemanticMemory,
}

impl PySemanticMemory {
    pub fn new(dimensions: usize) -> Result<Self, String> {
        SemanticMemory::new(dimensions)
            .map(|inner| PySemanticMemory { inner })
            .map_err(|e| e.to_string())
    }

    pub fn register_concept(
        &mut self,
        name: String,
        vector: &PyHypervector,
        confidence: f32,
    ) -> Result<usize, String> {
        self.inner
            .register_concept(name, vector.inner.clone(), confidence)
            .map_err(|e| e.to_string())
    }

    pub fn concept_count(&self) -> usize {
        self.inner.concept_count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_py_hypervector() {
        let _hv = PyHypervector::new(64).unwrap();
    }
}
