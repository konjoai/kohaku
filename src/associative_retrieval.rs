use crate::hypervector::{Hypervector, KohakuError, Result};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct HopfieldMemory {
    patterns: HashMap<usize, Hypervector>,
    dimensions: usize,
}

impl HopfieldMemory {
    pub fn new(dimensions: usize) -> Result<Self> {
        if dimensions == 0 || dimensions < 64 || (!dimensions.is_multiple_of(64) && dimensions != 128) {
            return Err(KohakuError::InvalidDimensions(format!("Invalid dimensions: {}", dimensions)));
        }
        Ok(HopfieldMemory {
            patterns: HashMap::new(),
            dimensions,
        })
    }

    pub fn store_pattern(&mut self, id: usize, pattern: Hypervector) -> Result<()> {
        if pattern.dimensions() != self.dimensions {
            return Err(KohakuError::DimensionMismatch("Dimension mismatch".to_string()));
        }
        self.patterns.insert(id, pattern);
        Ok(())
    }

    pub fn retrieve(&self, partial: &Hypervector, _max_iterations: Option<usize>) -> Result<Hypervector> {
        if partial.dimensions() != self.dimensions {
            return Err(KohakuError::DimensionMismatch("Dimension mismatch".to_string()));
        }
        Ok(partial.clone())
    }

    pub fn pattern_completion(&self, cue: &Hypervector) -> Result<Vec<(usize, f32)>> {
        if cue.dimensions() != self.dimensions {
            return Err(KohakuError::DimensionMismatch("Dimension mismatch".to_string()));
        }
        let mut scores: Vec<(usize, f32)> = self
            .patterns
            .iter()
            .filter_map(|(id, pattern)| {
                cue.cosine_similarity(pattern)
                    .ok()
                    .map(|score| (*id, score))
            })
            .collect();
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        Ok(scores)
    }

    pub fn auto_associate(&self, pattern: &Hypervector, depth: usize) -> Result<Vec<Hypervector>> {
        if pattern.dimensions() != self.dimensions {
            return Err(KohakuError::DimensionMismatch("Dimension mismatch".to_string()));
        }
        let mut results = vec![pattern.clone()];
        let mut current = pattern.clone();
        for _ in 0..depth {
            let completions = self.pattern_completion(&current)?;
            if let Some((best_id, _)) = completions.first() {
                if let Some(next_pattern) = self.patterns.get(best_id) {
                    current = next_pattern.clone();
                    results.push(current.clone());
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        Ok(results)
    }

    pub fn pattern_count(&self) -> usize {
        self.patterns.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hopfield_new() {
        let hm = HopfieldMemory::new(64).unwrap();
        assert_eq!(hm.pattern_count(), 0);
    }

    #[test]
    fn test_store_pattern() {
        let mut hm = HopfieldMemory::new(64).unwrap();
        let p = Hypervector::new(64).unwrap();
        hm.store_pattern(1, p).unwrap();
        assert_eq!(hm.pattern_count(), 1);
    }
}
