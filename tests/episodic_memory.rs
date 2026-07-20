use kohaku::{
    Hypervector, MemoryStore, MemoryStoreConfig,
    QuantizationScheme
};

#[test]
fn test_complete_episodic_memory_workflow() {
    let mut store = MemoryStore::new(MemoryStoreConfig {
        max_memories: 1000,
        quantization: QuantizationScheme::Int8,
        similarity_threshold: 0.5,
        max_batch_size: 100,
    }).unwrap();

    let mut events = Vec::new();
    for i in 0..10 {
        let event_vector = Hypervector::new(64).unwrap();
        let id = store.store(
            event_vector.clone(),
            format!("Event: User performed action {}", i)
        ).unwrap();
        events.push((id, event_vector));
    }

    assert_eq!(store.len(), 10);

    let query = Hypervector::new(64).unwrap();
    let retrieved = store.query(&query, 3).unwrap();
    assert!(retrieved.len() <= 3);

    for (id, _) in events.iter().take(3) {
        store.delete(*id).unwrap();
    }

    assert_eq!(store.len(), 7);
}

#[test]
fn test_batch_episodic_processing() {
    let mut store = MemoryStore::new(MemoryStoreConfig {
        max_memories: 500,
        quantization: QuantizationScheme::Int8,
        similarity_threshold: 0.5,
        max_batch_size: 100,
    }).unwrap();

    for i in 0..50 {
        let vector = Hypervector::new(64).unwrap();
        store.store(vector, format!("Episode {}", i)).unwrap();
    }

    let batch_queries: Vec<_> = (0..30)
        .map(|_| Hypervector::new(64).unwrap())
        .collect();

    let batch_results = store.batch_query(&batch_queries, 5).unwrap();
    assert_eq!(batch_results.len(), 30);
}

#[test]
fn test_memory_store_store_and_retrieve() {
    let mut store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();
    let hv = Hypervector::new(64).unwrap();

    let id = store.store(hv.clone(), "test memory".to_string()).unwrap();
    assert_eq!(id, 1);

    let retrieved = store.get_memory(id).unwrap();
    assert_eq!(retrieved.content, "test memory");
    assert_eq!(retrieved.id, 1);
}

#[test]
fn test_memory_store_multiple_store_and_retrieve() {
    let mut store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();

    for i in 0..5 {
        let hv = Hypervector::new(64).unwrap();
        let id = store.store(hv, format!("Memory {}", i)).unwrap();
        assert_eq!(id, (i + 1) as usize);
    }

    assert_eq!(store.len(), 5);

    for i in 0..5 {
        let mem = store.get_memory((i + 1) as usize).unwrap();
        assert_eq!(mem.content, format!("Memory {}", i));
    }
}

#[test]
fn test_memory_store_delete_and_len() {
    let mut store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();

    for i in 0..3 {
        let hv = Hypervector::new(64).unwrap();
        store.store(hv, format!("Memory {}", i)).unwrap();
    }

    assert_eq!(store.len(), 3);

    store.delete(1).unwrap();
    assert_eq!(store.len(), 2);

    store.delete(2).unwrap();
    assert_eq!(store.len(), 1);
}

#[test]
fn test_memory_store_query_top_k() {
    let mut store = MemoryStore::new(MemoryStoreConfig {
        max_memories: 100,
        quantization: QuantizationScheme::Int8,
        similarity_threshold: 0.5,
        max_batch_size: 50,
    }).unwrap();

    let query_vec = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();

    for i in 0..10 {
        let hv = Hypervector::new(64).unwrap();
        store.store(hv, format!("Memory {}", i)).unwrap();
    }

    let results = store.query(&query_vec, 3).unwrap();
    assert!(results.len() <= 3);
}

#[test]
fn test_memory_store_is_empty() {
    let store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();
    assert!(store.is_empty());
}

#[test]
fn test_memory_store_batch_query_consistency() {
    let mut store = MemoryStore::new(MemoryStoreConfig {
        max_memories: 100,
        quantization: QuantizationScheme::Int8,
        similarity_threshold: 0.5,
        max_batch_size: 50,
    }).unwrap();

    for i in 0..20 {
        let hv = Hypervector::new(64).unwrap();
        store.store(hv, format!("Memory {}", i)).unwrap();
    }

    let query_vecs: Vec<_> = (0..10)
        .map(|_| Hypervector::new(64).unwrap())
        .collect();

    let batch_results = store.batch_query(&query_vecs, 5).unwrap();
    assert_eq!(batch_results.len(), 10);

    for results in batch_results {
        assert!(results.len() <= 5);
    }
}

#[test]
fn test_memory_store_query_return_type() {
    let mut store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();

    let hv1 = Hypervector::new(64).unwrap();
    let id1 = store.store(hv1.clone(), "Content 1".to_string()).unwrap();

    let hv2 = Hypervector::new(64).unwrap();
    let id2 = store.store(hv2.clone(), "Content 2".to_string()).unwrap();

    let query = hv1.clone();
    let results = store.query(&query, 5).unwrap();

    for result in results {
        assert!(result.id == id1 || result.id == id2);
        assert!(result.content.contains("Content"));
    }
}

#[test]
fn test_memory_store_delete_nonexistent() {
    let mut store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();
    let result = store.delete(999);
    assert!(result.is_err());
}

#[test]
fn test_memory_store_get_nonexistent() {
    let store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();
    let result = store.get_memory(999);
    assert!(result.is_err());
}

#[test]
fn test_memory_store_sequential_operations() {
    let mut store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();

    let hv1 = Hypervector::new(64).unwrap();
    let id1 = store.store(hv1, "First".to_string()).unwrap();

    let hv2 = Hypervector::new(64).unwrap();
    let id2 = store.store(hv2, "Second".to_string()).unwrap();

    assert_eq!(store.len(), 2);

    let mem1 = store.get_memory(id1).unwrap();
    assert_eq!(mem1.content, "First");

    store.delete(id1).unwrap();
    assert_eq!(store.len(), 1);

    let result = store.get_memory(id1);
    assert!(result.is_err());

    let mem2 = store.get_memory(id2).unwrap();
    assert_eq!(mem2.content, "Second");
}

#[test]
fn test_memory_store_config_default() {
    let config = MemoryStoreConfig::default();
    assert_eq!(config.max_memories, 1000);
    assert_eq!(config.max_batch_size, 100);
    assert_eq!(config.similarity_threshold, 0.5);
    assert_eq!(config.quantization, QuantizationScheme::Int8);
}

