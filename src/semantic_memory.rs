use crate::hypervector::{Hypervector, KohakuError, Result};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct SemanticConcept {
    pub id: usize,
    pub name: String,
    pub vector: Hypervector,
    pub related: Vec<usize>,
}

pub struct SemanticMemory {
    concepts: HashMap<usize, SemanticConcept>,
    next_id: usize,
    dimensions: usize,
}

impl SemanticMemory {
    pub fn new(dimensions: usize) -> Result<Self> {
        if dimensions == 0 || dimensions < 64 || (!dimensions.is_multiple_of(64) && dimensions != 128) {
            return Err(KohakuError::InvalidDimensions("Invalid dimensions".to_string()));
        }
        Ok(SemanticMemory {
            concepts: HashMap::new(),
            next_id: 1,
            dimensions,
        })
    }

    pub fn register_concept(&mut self, name: String, vector: Hypervector, _confidence: f32) -> Result<usize> {
        if vector.dimensions() != self.dimensions {
            return Err(KohakuError::DimensionMismatch("Dimension mismatch".to_string()));
        }
        let id = self.next_id;
        self.next_id += 1;
        let concept = SemanticConcept {
            id,
            name,
            vector,
            related: Vec::new(),
        };
        self.concepts.insert(id, concept);
        Ok(id)
    }

    pub fn link_concepts(&mut self, c1: usize, c2: usize) -> Result<()> {
        if !self.concepts.contains_key(&c1) || !self.concepts.contains_key(&c2) {
            return Err(KohakuError::OperationFailed("Concept not found".to_string()));
        }
        if let Some(concept) = self.concepts.get_mut(&c1) {
            if !concept.related.contains(&c2) {
                concept.related.push(c2);
            }
        }
        if let Some(concept) = self.concepts.get_mut(&c2) {
            if !concept.related.contains(&c1) {
                concept.related.push(c1);
            }
        }
        Ok(())
    }

    pub fn query_concept(&self, query: &Hypervector) -> Result<Vec<(usize, String, f32)>> {
        if query.dimensions() != self.dimensions {
            return Err(KohakuError::DimensionMismatch("Dimension mismatch".to_string()));
        }
        let mut results: Vec<(usize, String, f32)> = self
            .concepts
            .values()
            .filter_map(|c| {
                query.cosine_similarity(&c.vector).ok().map(|sim| (c.id, c.name.clone(), sim))
            })
            .collect();
        results.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        Ok(results)
    }

    pub fn infer_abstract_concept(&self, ids: &[usize]) -> Result<Hypervector> {
        if ids.is_empty() {
            return Err(KohakuError::OperationFailed("Empty concept list".to_string()));
        }
        let vectors: Vec<_> = ids
            .iter()
            .filter_map(|id| self.concepts.get(id).map(|c| c.vector.clone()))
            .collect();
        if vectors.is_empty() {
            return Err(KohakuError::OperationFailed("No valid concepts".to_string()));
        }
        let mut result = vectors[0].clone();
        for v in &vectors[1..] {
            result = result.bundle(v)?;
        }
        Ok(result)
    }

    pub fn get_concept_neighbors(&self, id: usize, _depth: usize) -> Result<Vec<usize>> {
        if !self.concepts.contains_key(&id) {
            return Err(KohakuError::OperationFailed("Concept not found".to_string()));
        }
        if let Some(c) = self.concepts.get(&id) {
            let mut neighbors = vec![id];
            neighbors.extend(&c.related);
            Ok(neighbors)
        } else {
            Err(KohakuError::OperationFailed("Concept not found".to_string()))
        }
    }

    pub fn concept_count(&self) -> usize {
        self.concepts.len()
    }

    pub fn get_concept_name(&self, id: usize) -> Option<String> {
        self.concepts.get(&id).map(|c| c.name.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_semantic_new() {
        let sm = SemanticMemory::new(64).unwrap();
        assert_eq!(sm.concept_count(), 0);
    }

    #[test]
    fn test_register_concept() {
        let mut sm = SemanticMemory::new(64).unwrap();
        let v = Hypervector::new(64).unwrap();
        let id = sm.register_concept("test".to_string(), v, 0.9).unwrap();
        assert_eq!(sm.concept_count(), 1);
        assert_eq!(sm.get_concept_name(id).unwrap(), "test");
    }
}
