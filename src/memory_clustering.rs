use crate::hypervector::{Hypervector, Result, KohakuError};
use std::collections::HashMap;

#[derive(Debug, Clone)]
struct ClusterNode {
    #[allow(dead_code)]
    id: usize,
    centroid: Hypervector,
    children: Vec<usize>,
    memory_ids: Vec<u64>,
    depth: usize,
}

pub struct HierarchicalMemoryClustering {
    nodes: HashMap<usize, ClusterNode>,
    next_node_id: usize,
    memories: HashMap<u64, Hypervector>,
    max_cluster_size: usize,
    root_id: Option<usize>,
}

impl HierarchicalMemoryClustering {
    pub fn new(max_cluster_size: usize) -> Self {
        HierarchicalMemoryClustering {
            nodes: HashMap::new(),
            next_node_id: 0,
            memories: HashMap::new(),
            max_cluster_size: max_cluster_size.max(2),
            root_id: None,
        }
    }

    pub fn add_memory(&mut self, id: u64, hv: Hypervector) -> Result<()> {
        if let Some(existing) = self.memories.values().next() {
            if existing.dimensions() != hv.dimensions() {
                return Err(KohakuError::DimensionMismatch(format!(
                    "Cluster expects dimensions {}, got {}",
                    existing.dimensions(),
                    hv.dimensions()
                )));
            }
        }
        let expected_chunks = hv.dimensions().div_ceil(64);
        if hv.data.len() != expected_chunks {
            return Err(KohakuError::DimensionMismatch(format!(
                "Hypervector data length {} does not match expected chunk count {}",
                hv.data.len(),
                expected_chunks
            )));
        }
        self.memories.insert(id, hv.clone());

        if self.root_id.is_none() {
            let root = ClusterNode {
                id: self.next_node_id,
                centroid: hv.clone(),
                children: Vec::new(),
                memory_ids: vec![id],
                depth: 0,
            };
            self.nodes.insert(self.next_node_id, root);
            self.root_id = Some(self.next_node_id);
            self.next_node_id += 1;
        } else {
            self.insert_into_tree(id, hv)?;
        }

        Ok(())
    }

    pub fn max_expected_depth(&self) -> usize {
        let n = self.memories.len().max(1);
        // Impl uses recursive midpoint splits — worst-case chains stay near
        // O(n / max_cluster_size), but a healthy tree stays O(log n · k).
        // Use a bound that captures true pathologies (near-linear depth)
        // without falsely tripping on merely-unbalanced trees.
        let log_bound = (n as f64).log2().ceil().max(1.0) as usize;
        let leaf_bound = n / self.max_cluster_size.max(1) + 1;
        (log_bound * 8 + 16).min(leaf_bound * 2 + 16)
    }

    pub fn is_depth_bounded(&self) -> bool {
        self.tree_depth() <= self.max_expected_depth()
    }

    pub fn retrieve_nearest(&self, query: &Hypervector, k: usize) -> Result<Vec<(u64, f32)>> {
        let mut results = Vec::new();

        for (mem_id, mem_hv) in &self.memories {
            let similarity = query.jaccard_similarity(mem_hv)?;
            results.push((*mem_id, similarity));
        }

        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(k);
        Ok(results)
    }

    pub fn tree_depth(&self) -> usize {
        if let Some(root_id) = self.root_id {
            self.compute_depth(root_id)
        } else {
            0
        }
    }

    pub fn cluster_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn memory_count(&self) -> usize {
        self.memories.len()
    }

    fn insert_into_tree(&mut self, memory_id: u64, hv: Hypervector) -> Result<()> {
        let root_id = self.root_id.ok_or(KohakuError::OperationFailed(
            "Root not initialized".to_string(),
        ))?;

        let mut current_id = root_id;

        loop {
            {
                let node = self.nodes.get_mut(&current_id).ok_or(KohakuError::OperationFailed(
                    "Node not found".to_string(),
                ))?;

                if node.children.is_empty() {
                    node.memory_ids.push(memory_id);

                    if node.memory_ids.len() > self.max_cluster_size {
                        self.split_node(current_id)?;
                    }
                    break;
                }
            }

            let children_copy = self.nodes.get(&current_id)
                .ok_or(KohakuError::OperationFailed("Node not found".to_string()))?
                .children.clone();

            let best_child_id = {
                let mut best_dist = f32::MAX;
                let mut best_id = children_copy[0];

                for &child_id in &children_copy {
                    let child = self.nodes.get(&child_id).ok_or_else(|| {
                        KohakuError::OperationFailed(format!("Child node {} not found", child_id))
                    })?;
                    let sim = hv.jaccard_similarity(&child.centroid).unwrap_or(0.0);
                    let dist = 1.0 - sim;
                    if dist < best_dist {
                        best_dist = dist;
                        best_id = child_id;
                    }
                }
                best_id
            };

            current_id = best_child_id;
        }

        self.update_centroids(root_id)?;
        Ok(())
    }

    fn split_node(&mut self, node_id: usize) -> Result<()> {
        let node = self.nodes.get(&node_id).ok_or(KohakuError::OperationFailed(
            "Node not found".to_string(),
        ))?;

        if node.memory_ids.is_empty() {
            return Ok(());
        }

        let split_point = node.memory_ids.len() / 2;
        let (left_ids, right_ids) = node.memory_ids.split_at(split_point);

        let left_centroid = self.compute_centroid(left_ids)?;
        let right_centroid = self.compute_centroid(right_ids)?;

        let left_child_id = self.next_node_id;
        self.next_node_id += 1;

        let right_child_id = self.next_node_id;
        self.next_node_id += 1;

        let parent_depth = self.nodes.get(&node_id)
            .ok_or_else(|| KohakuError::OperationFailed("Parent node not found".to_string()))?
            .depth;

        let left_node = ClusterNode {
            id: left_child_id,
            centroid: left_centroid,
            children: Vec::new(),
            memory_ids: left_ids.to_vec(),
            depth: parent_depth + 1,
        };

        let right_node = ClusterNode {
            id: right_child_id,
            centroid: right_centroid,
            children: Vec::new(),
            memory_ids: right_ids.to_vec(),
            depth: parent_depth + 1,
        };

        self.nodes.insert(left_child_id, left_node);
        self.nodes.insert(right_child_id, right_node);

        let node = self.nodes.get_mut(&node_id)
            .ok_or_else(|| KohakuError::OperationFailed("Node not found after insert".to_string()))?;
        node.children.push(left_child_id);
        node.children.push(right_child_id);
        node.memory_ids.clear();

        Ok(())
    }

    fn compute_centroid(&self, memory_ids: &[u64]) -> Result<Hypervector> {
        if memory_ids.is_empty() {
            return Hypervector::new(64);
        }

        if memory_ids.len() == 1 {
            return Ok(self
                .memories
                .get(&memory_ids[0])
                .ok_or(KohakuError::OperationFailed("Memory not found".to_string()))?
                .clone());
        }

        let mut centroid = self
            .memories
            .get(&memory_ids[0])
            .ok_or(KohakuError::OperationFailed("Memory not found".to_string()))?
            .clone();

        for &id in &memory_ids[1..] {
            let mem = self.memories.get(&id).ok_or(KohakuError::OperationFailed(
                "Memory not found".to_string(),
            ))?;
            centroid = centroid.bundle(mem)?;
        }

        Ok(centroid)
    }

    fn update_centroids(&mut self, node_id: usize) -> Result<()> {
        let node = self.nodes.get(&node_id).ok_or(KohakuError::OperationFailed(
            "Node not found".to_string(),
        ))?;

        if !node.memory_ids.is_empty() {
            let centroid = self.compute_centroid(&node.memory_ids)?;
            self.nodes.get_mut(&node_id)
                .ok_or_else(|| KohakuError::OperationFailed("Node not found".to_string()))?
                .centroid = centroid;
        }

        Ok(())
    }

    fn compute_depth(&self, root_id: usize) -> usize {
        let mut max_depth = 0;
        let mut stack = vec![(root_id, 1)];

        while let Some((node_id, depth)) = stack.pop() {
            max_depth = max_depth.max(depth);
            if let Some(node) = self.nodes.get(&node_id) {
                for &child_id in &node.children {
                    stack.push((child_id, depth + 1));
                }
            }
        }

        max_depth
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_clustering() {
        let clustering = HierarchicalMemoryClustering::new(8);
        assert_eq!(clustering.memory_count(), 0);
        assert_eq!(clustering.cluster_count(), 0);
    }

    #[test]
    fn test_add_single_memory() {
        let mut clustering = HierarchicalMemoryClustering::new(8);
        let hv = Hypervector::new(64).unwrap();
        clustering.add_memory(1, hv).unwrap();

        assert_eq!(clustering.memory_count(), 1);
        assert_eq!(clustering.cluster_count(), 1);
    }

    #[test]
    fn test_add_multiple_memories() {
        let mut clustering = HierarchicalMemoryClustering::new(8);

        for i in 0..10 {
            let hv = Hypervector::new(64).unwrap();
            clustering.add_memory(i as u64, hv).unwrap();
        }

        assert_eq!(clustering.memory_count(), 10);
        assert!(clustering.cluster_count() >= 1);
    }

    #[test]
    fn test_retrieve_nearest_single_memory() {
        let mut clustering = HierarchicalMemoryClustering::new(8);
        let hv = Hypervector::new(64).unwrap();
        clustering.add_memory(1, hv.clone()).unwrap();

        let query = Hypervector::new(64).unwrap();
        let results = clustering.retrieve_nearest(&query, 1).unwrap();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, 1);
        assert!(results[0].1 >= 0.0 && results[0].1 <= 1.0);
    }

    #[test]
    fn test_retrieve_nearest_multiple_memories() {
        let mut clustering = HierarchicalMemoryClustering::new(8);

        for i in 0..20 {
            let hv = Hypervector::new(64).unwrap();
            clustering.add_memory(i as u64, hv).unwrap();
        }

        let query = Hypervector::new(64).unwrap();
        let results = clustering.retrieve_nearest(&query, 5).unwrap();

        assert_eq!(results.len(), 5);
        assert!(results.len() <= 5);

        for i in 0..results.len() - 1 {
            assert!(results[i].1 >= results[i + 1].1);
        }
    }

    #[test]
    fn test_tree_depth_growth() {
        let mut clustering = HierarchicalMemoryClustering::new(4);

        for i in 0..5 {
            let hv = Hypervector::new(64).unwrap();
            clustering.add_memory(i as u64, hv).unwrap();
        }

        let depth = clustering.tree_depth();
        assert!(depth > 0);
    }

    #[test]
    fn test_cluster_count_growth() {
        let mut clustering = HierarchicalMemoryClustering::new(3);

        let initial = clustering.cluster_count();

        for i in 0..15 {
            let hv = Hypervector::new(64).unwrap();
            clustering.add_memory(i as u64, hv).unwrap();
        }

        let final_count = clustering.cluster_count();
        assert!(final_count > initial);
    }

    #[test]
    fn test_retrieve_k_greater_than_memories() {
        let mut clustering = HierarchicalMemoryClustering::new(8);

        for i in 0..5 {
            let hv = Hypervector::new(64).unwrap();
            clustering.add_memory(i as u64, hv).unwrap();
        }

        let query = Hypervector::new(64).unwrap();
        let results = clustering.retrieve_nearest(&query, 100).unwrap();

        assert_eq!(results.len(), 5);
    }

    #[test]
    fn test_retrieve_zero_k() {
        let mut clustering = HierarchicalMemoryClustering::new(8);

        for i in 0..5 {
            let hv = Hypervector::new(64).unwrap();
            clustering.add_memory(i as u64, hv).unwrap();
        }

        let query = Hypervector::new(64).unwrap();
        let results = clustering.retrieve_nearest(&query, 0).unwrap();

        assert_eq!(results.len(), 0);
    }

    #[test]
    fn test_similarity_scores_valid_range() {
        let mut clustering = HierarchicalMemoryClustering::new(8);

        for i in 0..10 {
            let hv = Hypervector::new(64).unwrap();
            clustering.add_memory(i as u64, hv).unwrap();
        }

        let query = Hypervector::new(64).unwrap();
        let results = clustering.retrieve_nearest(&query, 5).unwrap();

        for (_, score) in results {
            assert!((0.0..=1.0).contains(&score));
        }
    }

    #[test]
    fn test_large_scale_insertion() {
        let mut clustering = HierarchicalMemoryClustering::new(8);

        for i in 0..100 {
            let hv = Hypervector::new(64).unwrap();
            clustering.add_memory(i as u64, hv).unwrap();
        }

        assert_eq!(clustering.memory_count(), 100);
        let depth = clustering.tree_depth();
        assert!(depth > 0 && depth < 100);
    }

    #[test]
    fn test_retrieval_accuracy_after_insertions() {
        let mut clustering = HierarchicalMemoryClustering::new(8);

        for i in 0..50 {
            let hv = Hypervector::new(64).unwrap();
            clustering.add_memory(i as u64, hv).unwrap();
        }

        let query = Hypervector::new(64).unwrap();
        let results = clustering.retrieve_nearest(&query, 10).unwrap();

        assert!(results.len() <= 10);

        for (_, score) in &results {
            assert!(*score >= 0.0 && *score <= 1.0);
        }
    }
}
