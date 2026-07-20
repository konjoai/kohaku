use kohaku::prelude::*;
use kohaku::memory_store::{MemoryStore, MemoryStoreConfig};
use kohaku::{
    AdaptiveDecayScheduler, HierarchicalMemoryClustering, InterferenceDetector,
    MemoryCoalescence, RecallEvent,
};

// === Error Type Coverage ===

#[test]
fn test_invalid_dimensions_error() {
    let result = Hypervector::new(0);
    assert!(result.is_err());

    let result = Hypervector::new(63);
    assert!(result.is_err());

    let result = Hypervector::new(65);
    assert!(result.is_err());
}

#[test]
fn test_invalid_dimensions_from_bits() {
    let bits = vec![0xFFFF];
    let result = Hypervector::from_bits(bits, 63);
    assert!(result.is_err());

    let result = Hypervector::from_bits(vec![0xFFFF], 128);
    assert!(result.is_err());
}

#[test]
fn test_dimension_mismatch_bind() {
    let v1 = Hypervector::new(64).unwrap();
    let v2 = Hypervector::new(128).unwrap();
    let result = v1.bind(&v2);
    assert!(result.is_err());
}

#[test]
fn test_dimension_mismatch_bundle() {
    let v1 = Hypervector::new(64).unwrap();
    let v2 = Hypervector::new(128).unwrap();
    let result = v1.bundle(&v2);
    assert!(result.is_err());
}

#[test]
fn test_dimension_mismatch_dot_product() {
    let v1 = Hypervector::new(64).unwrap();
    let v2 = Hypervector::new(256).unwrap();
    let result = v1.dot_product(&v2);
    assert!(result.is_err());
}

#[test]
fn test_dimension_mismatch_cosine_similarity() {
    let v1 = Hypervector::new(64).unwrap();
    let v2 = Hypervector::new(512).unwrap();
    let result = v1.cosine_similarity(&v2);
    assert!(result.is_err());
}

#[test]
fn test_dimension_mismatch_jaccard_similarity() {
    let v1 = Hypervector::new(128).unwrap();
    let v2 = Hypervector::new(64).unwrap();
    let result = v1.jaccard_similarity(&v2);
    assert!(result.is_err());
}

// === MemoryStore Configuration Errors ===

#[test]
fn test_memory_store_zero_max_memories() {
    let config = MemoryStoreConfig {
        max_memories: 0,
        quantization: QuantizationScheme::Int8,
        similarity_threshold: 0.5,
        max_batch_size: 100,
    };
    let result = MemoryStore::new(config);
    assert!(result.is_err());
}

#[test]
fn test_memory_store_zero_max_batch_size() {
    let config = MemoryStoreConfig {
        max_memories: 100,
        quantization: QuantizationScheme::Int8,
        similarity_threshold: 0.5,
        max_batch_size: 0,
    };
    let result = MemoryStore::new(config);
    assert!(result.is_err());
}

// === MemoryStore Operation Errors ===

#[test]
fn test_store_exceeds_max_content_length() {
    let mut store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();
    let hv = Hypervector::new(64).unwrap();
    let huge_content = "x".repeat(200_000);

    let result = store.store(hv, huge_content);
    assert!(result.is_err());
}

#[test]
fn test_store_exceeds_capacity() {
    let config = MemoryStoreConfig { max_memories: 5, ..Default::default() };
    let mut store = MemoryStore::new(config).unwrap();

    for i in 0..5 {
        let hv = Hypervector::new(64).unwrap();
        store.store(hv, format!("Mem {}", i)).unwrap();
    }

    let hv = Hypervector::new(64).unwrap();
    let result = store.store(hv, "overflow".to_string());
    assert!(result.is_err());
}

#[test]
fn test_query_zero_top_k() {
    let store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();
    let hv = Hypervector::new(64).unwrap();
    let result = store.query(&hv, 0);
    assert!(result.is_err());
}

#[test]
fn test_query_exceeds_max_batch_size() {
    let config = MemoryStoreConfig { max_batch_size: 5, ..Default::default() };
    let store = MemoryStore::new(config).unwrap();

    let hv = Hypervector::new(64).unwrap();
    let result = store.query(&hv, 10);
    assert!(result.is_err());
}

#[test]
fn test_batch_query_exceeds_max_batch_size() {
    let config = MemoryStoreConfig { max_batch_size: 3, ..Default::default() };
    let store = MemoryStore::new(config).unwrap();

    let queries = vec![Hypervector::new(64).unwrap(); 5];
    let result = store.batch_query(&queries, 1);
    assert!(result.is_err());
}

#[test]
fn test_delete_nonexistent_id() {
    let mut store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();
    let result = store.delete(999);
    assert!(result.is_err());
}

#[test]
fn test_get_nonexistent_memory() {
    let store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();
    let result = store.get_memory(999);
    assert!(result.is_err());
}

// === Quantization Errors ===

#[test]
fn test_quantization_empty_data() {
    let data: Vec<f32> = vec![];
    let result = QuantizedVector::quantize(&data, QuantizationScheme::Int8);
    assert!(result.is_err());
}

#[test]
fn test_quantization_nan_values() {
    let data = vec![0.1, f32::NAN, 0.9];
    let result = QuantizedVector::quantize(&data, QuantizationScheme::Int8);
    assert!(result.is_err());

    let result = QuantizedVector::quantize(&data, QuantizationScheme::Int4);
    assert!(result.is_err());
}

#[test]
fn test_quantization_positive_infinity() {
    let data = vec![0.1, f32::INFINITY, 0.9];
    let result = QuantizedVector::quantize(&data, QuantizationScheme::Int8);
    assert!(result.is_err());
}

#[test]
fn test_quantization_negative_infinity() {
    let data = vec![0.1, f32::NEG_INFINITY, 0.9];
    let result = QuantizedVector::quantize(&data, QuantizationScheme::Int8);
    assert!(result.is_err());
}

#[test]
fn test_quantization_int4_valid() {
    let data: Vec<f32> = (0..100).map(|i| (i as f32) / 100.0).collect();
    let qv = QuantizedVector::quantize(&data, QuantizationScheme::Int4).unwrap();

    assert_eq!(qv.element_count(), 100);
    let recovered = qv.dequantize().unwrap();
    assert_eq!(recovered.len(), 100);
}

#[test]
fn test_quantization_float32_valid() {
    let data: Vec<f32> = vec![0.1, 0.5, 0.9];
    let qv = QuantizedVector::quantize(&data, QuantizationScheme::Float32).unwrap();

    assert_eq!(qv.element_count(), 3);
    let recovered = qv.dequantize().unwrap();
    assert_eq!(recovered.len(), 3);
}

// === Error Message Clarity ===

#[test]
fn test_error_display_invalid_dimensions() {
    let err = Hypervector::new(0).err().unwrap();
    let msg = format!("{}", err);
    assert!(msg.contains("dimension") || msg.contains("Dimension"));
}

#[test]
fn test_error_display_dimension_mismatch() {
    let v1 = Hypervector::new(64).unwrap();
    let v2 = Hypervector::new(128).unwrap();
    let err = v1.bind(&v2).err().unwrap();
    let msg = format!("{}", err);
    assert!(msg.contains("mismatch") || msg.contains("Mismatch"));
}

#[test]
fn test_error_display_batch_size_exceeded() {
    let config = MemoryStoreConfig { max_batch_size: 5, ..Default::default() };
    let store = MemoryStore::new(config).unwrap();

    let err = store.query(&Hypervector::new(64).unwrap(), 10).err().unwrap();
    let msg = format!("{}", err);
    assert!(msg.contains("Batch") || msg.contains("batch"));
}

#[test]
fn test_error_display_memory_not_found() {
    let store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();
    let err = store.get_memory(999).err().unwrap();
    let msg = format!("{}", err);
    assert!(msg.contains("not found") || msg.contains("not found"));
}

#[test]
fn test_error_display_invalid_quantization() {
    let err = QuantizedVector::quantize(&[], QuantizationScheme::Int8)
        .err()
        .unwrap();
    let msg = format!("{}", err);
    assert!(!msg.is_empty());
}

// === Recovery Patterns ===

#[test]
fn test_recover_from_store_error() {
    let mut store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();
    let hv = Hypervector::new(64).unwrap();
    let huge_content = "x".repeat(200_000);

    let result = store.store(hv.clone(), huge_content);
    assert!(result.is_err());

    let valid_result = store.store(hv, "valid content".to_string());
    assert!(valid_result.is_ok());
    assert_eq!(store.len(), 1);
}

#[test]
fn test_recover_from_query_error() {
    let config = MemoryStoreConfig { max_batch_size: 3, ..Default::default() };
    let store = MemoryStore::new(config).unwrap();

    let hv = Hypervector::new(64).unwrap();
    let result = store.query(&hv, 10);
    assert!(result.is_err());

    let valid_result = store.query(&hv, 1);
    assert!(valid_result.is_ok());
}

#[test]
fn test_recover_from_delete_error() {
    let mut store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();

    let result = store.delete(999);
    assert!(result.is_err());

    let hv = Hypervector::new(64).unwrap();
    let id = store.store(hv, "test".to_string()).unwrap();

    let valid_result = store.delete(id);
    assert!(valid_result.is_ok());
}

// === Boundary Condition Error Handling ===

#[test]
fn test_exact_max_content_length() {
    let mut store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();
    let hv = Hypervector::new(64).unwrap();
    let max_content = "x".repeat(100_000);

    let result = store.store(hv, max_content);
    assert!(result.is_ok());
}

#[test]
fn test_exceed_max_content_length_by_one() {
    let mut store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();
    let hv = Hypervector::new(64).unwrap();
    let over_content = "x".repeat(100_001);

    let result = store.store(hv, over_content);
    assert!(result.is_err());
}

#[test]
fn test_query_at_batch_limit() {
    let config = MemoryStoreConfig { max_batch_size: 5, ..Default::default() };
    let store = MemoryStore::new(config).unwrap();

    let hv = Hypervector::new(64).unwrap();
    let result = store.query(&hv, 5);
    assert!(result.is_ok());
}

#[test]
fn test_query_exceeds_batch_limit_by_one() {
    let config = MemoryStoreConfig { max_batch_size: 5, ..Default::default() };
    let store = MemoryStore::new(config).unwrap();

    let hv = Hypervector::new(64).unwrap();
    let result = store.query(&hv, 6);
    assert!(result.is_err());
}

// === Consistency After Errors ===

#[test]
fn test_store_size_unchanged_after_error() {
    let mut store = MemoryStore::new(MemoryStoreConfig::default()).unwrap();

    let hv = Hypervector::new(64).unwrap();
    store.store(hv.clone(), "initial".to_string()).unwrap();
    let initial_size = store.len();

    let huge_content = "x".repeat(200_000);
    let _ = store.store(hv, huge_content);

    assert_eq!(store.len(), initial_size);
}

// ============================================================================
// NaN/Inf propagation boundary checks — kill-test findings for research modules
// ============================================================================

#[test]
fn test_adaptive_decay_rejects_nan_similarity() {
    let mut s = AdaptiveDecayScheduler::new(3600);
    s.record_recall(RecallEvent {
        age_seconds: 10,
        success: true,
        similarity_score: f32::NAN,
    });
    assert_eq!(s.stats().total_events, 0, "NaN event must not be recorded");
    let err = s.try_record_recall(RecallEvent {
        age_seconds: 10,
        success: true,
        similarity_score: f32::NAN,
    });
    assert!(err.is_err());
}

#[test]
fn test_adaptive_decay_rejects_infinite_similarity() {
    let mut s = AdaptiveDecayScheduler::new(3600);
    s.record_recall(RecallEvent {
        age_seconds: 10,
        success: true,
        similarity_score: f32::INFINITY,
    });
    s.record_recall(RecallEvent {
        age_seconds: 10,
        success: true,
        similarity_score: f32::NEG_INFINITY,
    });
    assert_eq!(s.stats().total_events, 0);
}

#[test]
fn test_adaptive_decay_update_half_life_never_produces_nan() {
    let mut s = AdaptiveDecayScheduler::new(3600);
    for i in 0..200 {
        s.record_recall(RecallEvent {
            age_seconds: i as u64,
            success: i % 2 == 0,
            similarity_score: 0.75,
        });
    }
    s.update_half_life().unwrap();
    let hl = s.half_life_seconds();
    assert!(hl >= 1);
    let df = s.decay_factor(3600);
    assert!(df.is_finite());
    assert!((0.0..=1.0).contains(&df));
}

#[test]
fn test_interference_detection_rejects_nan_threshold() {
    let mut d = InterferenceDetector::new();
    let hv = Hypervector::new(64).unwrap();
    d.add_memory(1, hv);
    d.record_query();
    d.record_false_positive(1);

    assert!(d.identify_problematic_memories(f32::NAN).is_empty());
    assert!(d.identify_problematic_memories(f32::INFINITY).is_empty());
    assert!(d.identify_problematic_memories(f32::NEG_INFINITY).is_empty());
    assert!(d.identify_problematic_memories(-0.5).is_empty());
    assert!(d.identify_problematic_memories(1.5).is_empty());
}

#[test]
fn test_interference_detection_finite_rates_only() {
    let mut d = InterferenceDetector::new();
    let hv = Hypervector::from_bits(vec![0xF0F0_F0F0_F0F0_F0F0], 64).unwrap();
    d.add_memory(1, hv);
    d.record_query();
    d.record_false_positive(1);

    for iface in d.detect_interference() {
        assert!(iface.false_positive_rate.is_finite());
        assert!(iface.overlap_score.is_finite());
    }
}

#[test]
fn test_memory_clustering_rejects_mismatched_dimensions() {
    let mut c = HierarchicalMemoryClustering::new(4);
    let a = Hypervector::new(64).unwrap();
    let b = Hypervector::new(128).unwrap();
    c.add_memory(1, a).unwrap();
    let err = c.add_memory(2, b);
    assert!(err.is_err(), "mixed dimensions must be rejected");
}

#[test]
fn test_memory_clustering_similarity_scores_are_finite() {
    let mut c = HierarchicalMemoryClustering::new(4);
    for i in 0..20u64 {
        let bits = 0xAAAA_AAAA_AAAA_AAAAu64 ^ (1u64 << (i % 64));
        c.add_memory(i, Hypervector::from_bits(vec![bits], 64).unwrap())
            .unwrap();
    }
    let query = Hypervector::from_bits(vec![0xAAAA_AAAA_AAAA_AAAA], 64).unwrap();
    for (_, score) in c.retrieve_nearest(&query, 10).unwrap() {
        assert!(score.is_finite());
        assert!((0.0..=1.0).contains(&score));
    }
}

#[test]
fn test_memory_coalescence_preservation_bounded_and_finite() {
    let mut co = MemoryCoalescence::new(0.5);
    for i in 0..10usize {
        let bits = 0x5555_5555_5555_5555u64 ^ ((i as u64) << (i % 8));
        co.add_memory(i, Hypervector::from_bits(vec![bits], 64).unwrap());
    }
    let events = co.auto_coalescence().unwrap();
    for ev in &events {
        assert!(ev.semantic_preservation.is_finite());
        assert!((0.0..=1.0).contains(&ev.semantic_preservation));
    }
    let stats = co.coalescence_statistics();
    assert!(stats.avg_semantic_preservation.is_finite());
}

#[test]
fn test_memory_coalescence_empty_stats_are_zero() {
    let co = MemoryCoalescence::new(0.9);
    let stats = co.coalescence_statistics();
    assert_eq!(stats.total_events, 0);
    assert_eq!(stats.total_memories_merged, 0);
    assert_eq!(stats.avg_semantic_preservation, 0.0);
}

#[test]
fn test_store_contents_unchanged_after_failed_query() {
    let config = MemoryStoreConfig { max_batch_size: 3, ..Default::default() };
    let mut store = MemoryStore::new(config).unwrap();

    let hv = Hypervector::new(64).unwrap();
    store.store(hv.clone(), "test".to_string()).unwrap();

    let _ = store.query(&hv, 100);

    let memory = store.get_memory(1).unwrap();
    assert_eq!(memory.content, "test");
}
