use kohaku::{
    Hypervector, CrossModalEncoder, SelectivePersistence, StorageStrategy,
    QueryRefinement, MemoryCoalescence,
};
use std::time::Instant;

#[test]
fn test_cross_modal_encoding_workload() {
    let mut encoder = CrossModalEncoder::new(64).unwrap();

    let text_vectors = (0..100)
        .map(|_| Hypervector::new(64).unwrap())
        .collect::<Vec<_>>();

    let metadata_vectors = (0..100)
        .map(|_| Hypervector::new(64).unwrap())
        .collect::<Vec<_>>();

    let encode_start = Instant::now();
    for (text, metadata) in text_vectors.iter().zip(&metadata_vectors) {
        let _ = encoder.encode_joint(text, metadata).unwrap();
    }
    let encode_duration = encode_start.elapsed();

    let alignment_score = encoder.alignment_score();
    let (text_w, meta_w) = encoder.modality_balance();

    println!(
        "Cross-modal encoding (100 pairs): {:?}, alignment: {:.3}, text_weight: {:.3}, meta_weight: {:.3}",
        encode_duration, alignment_score, text_w, meta_w
    );

    assert!(encode_duration.as_millis() < 5000);
    assert!(alignment_score >= 0.0 && alignment_score <= 1.0);
}

#[test]
fn test_selective_persistence_store_all() {
    let mut persistence = SelectivePersistence::new(StorageStrategy::StoreAll);

    for i in 0..100 {
        let hv = Hypervector::new(64).unwrap();
        persistence.add_memory(i, hv).unwrap();
    }

    let (total, stored, compressed, efficiency) = persistence.stats();

    println!(
        "Store-all strategy - Total: {}, Stored: {}, Compressed: {}, Efficiency: {:.3}",
        total, stored, compressed, efficiency
    );

    assert_eq!(stored, 100);
    assert_eq!(compressed, 0);
    assert!(efficiency > 0.5);
}

#[test]
fn test_selective_persistence_compress_all() {
    let mut persistence = SelectivePersistence::new(StorageStrategy::CompressAll);

    for i in 0..100 {
        let hv = Hypervector::new(64).unwrap();
        persistence.add_memory(i, hv).unwrap();
    }

    let (total, stored, compressed, efficiency) = persistence.stats();

    println!(
        "Compress-all strategy - Total: {}, Stored: {}, Compressed: {}, Efficiency: {:.3}",
        total, stored, compressed, efficiency
    );

    assert_eq!(stored, 0);
    assert_eq!(compressed, 100);
    assert!(efficiency < 0.2);
}

#[test]
fn test_selective_persistence_threshold() {
    let mut persistence = SelectivePersistence::new(StorageStrategy::ThresholdBased(0.5));

    for i in 0..100 {
        let hv = Hypervector::new(64).unwrap();
        persistence.add_memory(i, hv).unwrap();
    }

    let (total, stored, compressed, efficiency) = persistence.stats();
    let stored_frac = persistence.stored_fraction();

    println!(
        "Threshold strategy - Total: {}, Stored: {}, Compressed: {}, Stored fraction: {:.3}, Efficiency: {:.3}",
        total, stored, compressed, stored_frac, efficiency
    );

    assert_eq!(total, 100);
    assert!(stored > 0 && stored < 100);
    assert!(compressed > 0 && compressed < 100);
    assert!(stored_frac > 0.0 && stored_frac < 1.0);
}

#[test]
fn test_query_refinement_convergence() {
    let mut refinement = QueryRefinement::new();
    let query = Hypervector::new(64).unwrap();

    for i in 0..5 {
        refinement
            .record_iteration(i, query.clone(), vec![i as u64], 0.90)
            .unwrap();
    }

    assert!(refinement.is_converged());

    let stats = refinement.stats();
    println!(
        "Query refinement convergence - Iterations: {}, Avg recall: {:.3}, Max recall: {:.3}, Converged: {}",
        stats.total_iterations, stats.avg_recall, stats.max_recall, stats.convergence_reached
    );

    assert!(stats.convergence_reached);
}

#[test]
fn test_query_refinement_failed_retrieval() {
    let mut refinement = QueryRefinement::new();
    let query = Hypervector::new(64).unwrap();
    let feedback = vec![Hypervector::new(64).unwrap()];

    let retrieved = vec![1, 2];
    let expected = vec![1, 2, 3, 4, 5];

    assert!(refinement.detect_failed_retrieval(&retrieved, &expected));

    refinement.refine_query(&query, &feedback).unwrap();
    let rate = refinement.correction_rate();

    println!(
        "Query refinement correction - Retrieved: {}, Expected: {}, Correction rate: {:.3}",
        retrieved.len(),
        expected.len(),
        rate
    );

    assert!(rate > 0.0);
}

#[test]
fn test_memory_coalescence_scale() {
    let mut coalescence = MemoryCoalescence::new(0.6).unwrap();

    for i in 0..500u64 {
        let hv = Hypervector::new(64).unwrap();
        coalescence.add_memory(i, hv);
    }

    let coalesce_start = Instant::now();
    coalescence.coalesce().unwrap();
    let coalesce_duration = coalesce_start.elapsed();

    let stats = coalescence.stats();
    let compression = coalescence.total_compression_ratio();

    println!(
        "Memory coalescence (500 memories) - Duration: {:?}, Merged groups: {}, Avg preservation: {:.3}, Compression: {:.3}x",
        coalesce_duration, stats.merged_groups, stats.avg_preservation, compression
    );

    assert!(coalesce_duration.as_millis() < 10000);
    assert!(stats.avg_preservation > 0.0);
}

#[test]
fn test_phase_2_integration() {
    let mut encoder = CrossModalEncoder::new(64).unwrap();
    let mut persistence = SelectivePersistence::new(StorageStrategy::ThresholdBased(0.5));
    let mut refinement = QueryRefinement::new();
    let mut coalescence = MemoryCoalescence::new(0.6).unwrap();

    let integration_start = Instant::now();

    for i in 0..200 {
        let text_vec = Hypervector::new(64).unwrap();
        let meta_vec = Hypervector::new(64).unwrap();

        encoder.encode_joint(&text_vec, &meta_vec).unwrap();
        persistence.add_memory(i, text_vec.clone()).unwrap();

        refinement
            .record_iteration(i, text_vec.clone(), vec![i as u64], 0.8)
            .unwrap();
        coalescence.add_memory(i as u64, meta_vec);
    }

    coalescence.coalesce().unwrap();

    let integration_duration = integration_start.elapsed();

    println!(
        "Phase 2 integration (200 memories) - Duration: {:?}",
        integration_duration
    );

    assert!(integration_duration.as_millis() < 20000);
}

#[test]
fn test_cross_modal_different_dimensions() {
    let mut encoder = CrossModalEncoder::new(128).unwrap();

    let text_vec = Hypervector::new(128).unwrap();
    let meta_vec = Hypervector::new(128).unwrap();

    let result = encoder.encode_joint(&text_vec, &meta_vec);
    assert!(result.is_ok());
}

#[test]
fn test_selective_persistence_retrieval() {
    let mut persistence = SelectivePersistence::new(StorageStrategy::StoreAll);
    let hv = Hypervector::new(64).unwrap();

    persistence.add_memory(42, hv.clone()).unwrap();

    let retrieved = persistence.retrieve(42);
    assert!(retrieved.is_ok());
}

#[test]
fn test_query_refinement_improvement() {
    let mut refinement = QueryRefinement::new();
    let query = Hypervector::new(64).unwrap();

    refinement.record_iteration(0, query.clone(), vec![], 0.5).unwrap();
    refinement.record_iteration(1, query.clone(), vec![], 0.8).unwrap();

    let improvement = refinement.recall_improvement();
    assert!(improvement > 0.0 && improvement <= 0.3);
}

#[test]
fn test_memory_coalescence_pruning() {
    let mut coalescence = MemoryCoalescence::new(0.5).unwrap();

    for i in 0..50u64 {
        let hv = Hypervector::new(64).unwrap();
        coalescence.add_memory(i, hv);
    }

    coalescence.coalesce().unwrap();
    let initial_count = coalescence.merged_count();

    coalescence.prune_by_drift_threshold(0.2).unwrap();
    let final_count = coalescence.merged_count();

    println!(
        "Coalescence pruning - Initial: {}, Final: {}",
        initial_count, final_count
    );

    assert!(final_count <= initial_count);
}

#[test]
fn test_phase_2_latency_distributions() {
    let mut encoder = CrossModalEncoder::new(64).unwrap();
    let mut persistence = SelectivePersistence::new(StorageStrategy::ThresholdBased(0.6));

    let mut encode_latencies = Vec::new();
    let mut persist_latencies = Vec::new();

    for _ in 0..50 {
        let text_vec = Hypervector::new(64).unwrap();
        let meta_vec = Hypervector::new(64).unwrap();

        let start = Instant::now();
        encoder.encode_joint(&text_vec, &meta_vec).unwrap();
        encode_latencies.push(start.elapsed().as_micros() as u32);

        let start = Instant::now();
        persistence.add_memory(0, text_vec).unwrap();
        persist_latencies.push(start.elapsed().as_micros() as u32);
    }

    encode_latencies.sort();
    persist_latencies.sort();

    println!(
        "Phase 2 latency - Encode p99: {}µs, Persist p99: {}µs",
        encode_latencies[49], persist_latencies[49]
    );

    assert!(encode_latencies[49] < 10000);
    assert!(persist_latencies[49] < 5000);
}
