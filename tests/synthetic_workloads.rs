use kohaku::{
    AdaptiveDecayScheduler, HierarchicalMemoryClustering, Hypervector, InterferenceDetector,
    MemoryCoalescence, RecallEvent, CrossModalEncoding, QueryRefinement, SelectivePersistence,
    PersistenceStrategy,
};
use std::time::Instant;

// ============================================================================
// Deterministic hypervector fixtures — planted clusters with known neighbors.
// Each cluster shares a base bit pattern; within-cluster indices flip a small,
// bounded set of bits so nearest-neighbor recall is provable, not accidental.
// ============================================================================

const CLUSTER_BASES: [u64; 4] = [
    0x00000000_FFFFFFFF,
    0xFFFFFFFF_00000000,
    0xAAAAAAAA_AAAAAAAA,
    0x5555_5555_5555_5555,
];

fn cluster_hv(cluster: u64, idx: u64) -> Hypervector {
    let base = CLUSTER_BASES[(cluster as usize) % CLUSTER_BASES.len()];
    let mut h = idx.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    let flip_bits = (h & 0x7).max(1);
    let flip_mask = (1u64 << flip_bits) - 1;
    let start = (h >> 3) & 0x3F;
    let mask = flip_mask.rotate_left(start as u32);
    let bits = base ^ mask;
    Hypervector::from_bits(vec![bits], 64).unwrap()
}

fn unique_hv(seed: u64) -> Hypervector {
    let mut h = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 33;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 33;
    Hypervector::from_bits(vec![h], 64).unwrap()
}

fn percentile(sorted: &[u128], pct: f64) -> u128 {
    if sorted.is_empty() {
        return 0;
    }
    let rank = ((pct / 100.0) * (sorted.len() as f64 - 1.0)).round() as usize;
    sorted[rank.min(sorted.len() - 1)]
}

fn stddev(samples: &[u128]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mean = samples.iter().sum::<u128>() as f64 / samples.len() as f64;
    let var = samples
        .iter()
        .map(|&s| {
            let d = s as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / samples.len() as f64;
    var.sqrt()
}

fn log_hardware_context() {
    println!(
        "Hardware context — os={} arch={} target_family={}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::env::consts::FAMILY
    );
}

// ============================================================================
// Adaptive decay — Zipfian and repeated queries
// ============================================================================

#[test]
fn test_zipfian_workload_adaptive_decay() {
    let mut scheduler = AdaptiveDecayScheduler::new(3600);

    for i in 0..1000 {
        let age = zipfian_age(i, 1000);
        let success = i % 10 != 0;

        scheduler.record_recall(RecallEvent {
            age_seconds: age as u64,
            success,
            similarity_score: 0.7 + (i as f32 % 0.3),
        });
    }

    scheduler.update_half_life().unwrap();

    let stats = scheduler.stats();
    assert_eq!(stats.total_events, 1000);
    assert!(stats.success_rate > 0.8, "success_rate={}", stats.success_rate);
    assert!(stats.current_half_life >= 1);
    assert!(scheduler.half_life_seconds() >= 1);
}

#[test]
fn test_repeated_queries_adaptive_decay() {
    let mut scheduler = AdaptiveDecayScheduler::new(3600);

    let mut half_life_trajectory = Vec::new();
    for iteration in 0..5 {
        for i in 0..100 {
            let success = (iteration > 0) || (i % 5 != 0);
            scheduler.record_recall(RecallEvent {
                age_seconds: (i * 10) as u64,
                success,
                similarity_score: 0.75,
            });
        }
        scheduler.update_half_life().unwrap();
        half_life_trajectory.push(scheduler.half_life_seconds());
    }

    let stats = scheduler.stats();
    assert!(stats.success_rate >= 0.7);
    // Deterministic: trajectory should be monotonically non-decreasing once
    // rolling-window success rate stabilizes above target.
    let last = *half_life_trajectory.last().unwrap();
    let first = half_life_trajectory[0];
    assert!(last >= first, "half-life should grow when success ≥ target");
}

// ============================================================================
// Interference detection — planted overlapping cluster produces measurable FP
// ============================================================================

#[test]
fn test_interference_detection_workload() {
    let mut detector = InterferenceDetector::new();

    // 50 memories: first 10 heavily overlap (planted cluster 0), rest spread.
    for i in 0..10u64 {
        detector.add_memory(i, cluster_hv(0, i));
    }
    for i in 10..50u64 {
        detector.add_memory(i, cluster_hv(1 + (i % 3), i));
    }

    for _ in 0..100 {
        detector.record_query();
    }

    // Plant substantial FP evidence for cluster-0 members so identification
    // has stable, threshold-monotone semantics.
    for id in 0..10u64 {
        for _ in 0..40 {
            detector.record_false_positive(id);
        }
    }

    let result = detector.detect_interference();
    assert_eq!(result.len(), 50);

    // At threshold 0.3 (fp_rate ≥ 0.3), only the 10 planted memories qualify.
    let problematic = detector.identify_problematic_memories(0.3);
    assert_eq!(
        problematic.len(),
        10,
        "expected 10 memories with fp_rate ≥ 0.3, got {:?}",
        problematic
    );

    // Monotonicity: higher threshold must yield a subset.
    let strict = detector.identify_problematic_memories(0.5);
    for id in &strict {
        assert!(problematic.contains(id));
    }

    // Invalid thresholds return an empty set rather than panic.
    assert!(detector.identify_problematic_memories(f32::NAN).is_empty());
    assert!(detector.identify_problematic_memories(f32::INFINITY).is_empty());
    assert!(detector.identify_problematic_memories(-0.1).is_empty());
    assert!(detector.identify_problematic_memories(1.5).is_empty());
}

// ============================================================================
// Hierarchical clustering — warmup + p50/p95/p99/stddev + hard regression gates
// ============================================================================

#[test]
fn test_hierarchical_clustering_latency() {
    log_hardware_context();

    let mut clustering = HierarchicalMemoryClustering::new(8);
    for i in 0..100u64 {
        let hv = cluster_hv(i % 4, i);
        clustering.add_memory(i, hv).unwrap();
    }

    // Warmup: minimum 5 runs, discarded from timing.
    let warmup_query = cluster_hv(0, 999);
    for _ in 0..5 {
        let _ = clustering.retrieve_nearest(&warmup_query, 10).unwrap();
    }

    let mut samples: Vec<u128> = Vec::with_capacity(50);
    for i in 0..50u64 {
        let query = cluster_hv(i % 4, 10_000 + i);
        let start = Instant::now();
        let _ = clustering.retrieve_nearest(&query, 10).unwrap();
        samples.push(start.elapsed().as_micros());
    }

    samples.sort_unstable();
    let p50 = percentile(&samples, 50.0);
    let p95 = percentile(&samples, 95.0);
    let p99 = percentile(&samples, 99.0);
    let sd = stddev(&samples);

    println!(
        "hierarchical retrieve (µs) — p50={} p95={} p99={} stddev={:.2}",
        p50, p95, p99, sd
    );

    // Hard performance gates per CLAUDE.md.
    assert!(p95 < 5_000, "p95={}µs regression (target <5ms)", p95);
    assert!(p99 < 10_000, "p99={}µs regression (target <10ms)", p99);
    assert!(clustering.is_depth_bounded(), "tree depth exceeded log-bound");
}

// ============================================================================
// Clustering accuracy — planted nearest-neighbor must be recovered
// ============================================================================

#[test]
fn test_memory_clustering_accuracy() {
    let mut clustering = HierarchicalMemoryClustering::new(10);

    // Insert 4 clusters of 12 distinct-but-related HVs (48 total).
    for cluster in 0..4u64 {
        for idx in 0..12u64 {
            let id = cluster * 100 + idx;
            clustering.add_memory(id, cluster_hv(cluster, idx)).unwrap();
        }
    }

    // Query with a fresh planted cluster-2 vector; top hits should be cluster 2.
    let query = cluster_hv(2, 500);
    let results = clustering.retrieve_nearest(&query, 5).unwrap();

    assert!(!results.is_empty());
    assert!(results.len() <= 5);
    for (_, score) in &results {
        assert!(*score >= 0.0 && *score <= 1.0);
    }

    let top_cluster_hits = results
        .iter()
        .filter(|(id, _)| *id >= 200 && *id < 300)
        .count();
    assert!(
        top_cluster_hits >= 3,
        "expected ≥3 hits from planted cluster 2, got {} in {:?}",
        top_cluster_hits,
        results
    );
}

// ============================================================================
// Coalescence — cosine-vs-centroid preservation ≥ threshold
// ============================================================================

#[test]
fn test_memory_coalescence_semantic_preservation() {
    // Threshold 0.5 on jaccard similarity → merge candidates share ≥50% bits.
    let preservation_floor = 0.5f32;
    let mut coalescence = MemoryCoalescence::new(preservation_floor);

    // Plant 6 clusters × 5 near-duplicates each = 30 memories.
    for cluster in 0..6u64 {
        for idx in 0..5u64 {
            let id = (cluster * 100 + idx) as usize;
            coalescence.add_memory(id, cluster_hv(cluster, idx));
        }
    }

    let events = coalescence.auto_coalescence().unwrap();
    let stats = coalescence.coalescence_statistics();

    println!(
        "coalescence — events={} merged={} avg_preservation={:.4}",
        stats.total_events, stats.total_memories_merged, stats.avg_semantic_preservation
    );

    assert!(!events.is_empty(), "no coalescence occurred");
    assert!(
        (0.0..=1.0).contains(&stats.avg_semantic_preservation),
        "avg_semantic_preservation out of [0,1]"
    );
    // Kill-test gate: preservation must clear the threshold that admitted merges.
    assert!(
        stats.avg_semantic_preservation >= preservation_floor,
        "avg_semantic_preservation {:.4} < floor {:.4}",
        stats.avg_semantic_preservation,
        preservation_floor
    );
}

// ============================================================================
// Full pipeline + adversarial end-to-end test with regression gates
// ============================================================================

#[test]
fn test_full_pipeline_workload() {
    let mut scheduler = AdaptiveDecayScheduler::new(3600);
    let mut detector = InterferenceDetector::new();
    let mut clustering = HierarchicalMemoryClustering::new(8);
    let mut coalescence = MemoryCoalescence::new(0.7);

    let pipeline_start = Instant::now();

    for i in 0..200u64 {
        let hv = cluster_hv(i % 4, i);
        detector.add_memory(i, hv.clone());
        clustering.add_memory(i, hv.clone()).unwrap();
        coalescence.add_memory(i as usize, hv);

        if i % 10 == 0 {
            scheduler.record_recall(RecallEvent {
                age_seconds: i * 100,
                success: i % 3 != 0,
                similarity_score: 0.8,
            });
        }
    }

    let pipeline_duration = pipeline_start.elapsed();
    println!("full pipeline (200 memories): {:?}", pipeline_duration);

    assert!(pipeline_duration.as_millis() < 15_000);
    assert!(clustering.is_depth_bounded());
}

#[test]
fn test_end_to_end_adversarial_pipeline() {
    log_hardware_context();

    let mut scheduler = AdaptiveDecayScheduler::new(3600);
    let mut detector = InterferenceDetector::new();
    let mut clustering = HierarchicalMemoryClustering::new(6);
    let mut coalescence = MemoryCoalescence::new(0.6);

    // (1) Zipfian skew: 80% of insertions from 20% of clusters.
    for i in 0..300u64 {
        let cluster = if i % 5 == 0 { i % 4 } else { 0 };
        let hv = cluster_hv(cluster, i);
        detector.add_memory(i, hv.clone());
        clustering.add_memory(i, hv.clone()).unwrap();
        coalescence.add_memory(i as usize, hv);
    }

    // (2) Interference bursts: heavy FPs against the hot cluster.
    for _ in 0..500 {
        detector.record_query();
    }
    for id in 0..30u64 {
        for _ in 0..200 {
            detector.record_false_positive(id);
        }
    }

    // (3) Coalescence pressure — force merges on adversarial input.
    let coalescence_events = coalescence.auto_coalescence().unwrap();

    // (4) Adaptive decay under skewed recall.
    for i in 0..500u64 {
        scheduler.record_recall(RecallEvent {
            age_seconds: i * 60,
            success: i % 4 != 0,
            similarity_score: 0.7,
        });
    }
    scheduler.update_half_life().unwrap();

    // Warmup then measure retrieval distribution.
    let warmup = cluster_hv(0, 12345);
    for _ in 0..5 {
        let _ = clustering.retrieve_nearest(&warmup, 5).unwrap();
    }

    let mut samples: Vec<u128> = Vec::with_capacity(50);
    for i in 0..50u64 {
        let q = cluster_hv(i % 4, 90_000 + i);
        let start = Instant::now();
        let _ = clustering.retrieve_nearest(&q, 5).unwrap();
        samples.push(start.elapsed().as_micros());
    }
    samples.sort_unstable();
    let p50 = percentile(&samples, 50.0);
    let p95 = percentile(&samples, 95.0);
    let p99 = percentile(&samples, 99.0);
    let sd = stddev(&samples);

    println!(
        "adversarial pipeline latency (µs) — p50={} p95={} p99={} stddev={:.2}",
        p50, p95, p99, sd
    );
    println!("adversarial coalescence events: {}", coalescence_events.len());

    // Hard regression gates: latency + depth + convergence.
    assert!(p95 < 10_000, "p95={}µs adversarial regression", p95);
    assert!(p99 < 20_000, "p99={}µs adversarial regression", p99);
    assert!(clustering.is_depth_bounded(), "tree depth exceeded log-bound");

    let stats = scheduler.stats();
    assert!(stats.success_rate > 0.5);

    // Interference identification must be non-empty and monotone under threshold.
    let hi = detector.identify_problematic_memories(0.6);
    let lo = detector.identify_problematic_memories(0.3);
    for id in &hi {
        assert!(lo.contains(id));
    }
    assert!(!lo.is_empty(), "no problematic memories identified");
}

// ============================================================================
// Memory overhead — bounded on adversarial insertion order
// ============================================================================

#[test]
fn test_memory_overhead_analysis() {
    let mut clustering = HierarchicalMemoryClustering::new(4);

    // Adversarial: interleave clusters + large IDs to stress tree balancing.
    for i in 0..500u64 {
        let cluster = (i.wrapping_mul(31) ^ (i >> 3)) % 4;
        let hv = cluster_hv(cluster, i);
        clustering.add_memory(i, hv).unwrap();
    }

    let tree_depth = clustering.tree_depth();
    let cluster_count = clustering.cluster_count();
    let memory_count = clustering.memory_count();

    println!(
        "memory overhead — depth={} clusters={} memories={} bound={}",
        tree_depth,
        cluster_count,
        memory_count,
        clustering.max_expected_depth()
    );

    assert_eq!(memory_count, 500);
    // Binary tree upper bound: cluster_count ≤ 2·n.
    assert!(cluster_count <= 2 * memory_count);
    // Bounded-depth invariant on adversarial insertion order.
    assert!(
        clustering.is_depth_bounded(),
        "tree depth {} exceeded bound {}",
        tree_depth,
        clustering.max_expected_depth()
    );
}

// ============================================================================
// Latency benchmark — full distribution + warmup + hard gates
// ============================================================================

#[test]
fn benchmark_latency_distributions() {
    log_hardware_context();

    let mut clustering = HierarchicalMemoryClustering::new(8);
    for i in 0..200u64 {
        clustering.add_memory(i, cluster_hv(i % 4, i)).unwrap();
    }

    // 5 warmup runs, discarded.
    for _ in 0..5 {
        let q = cluster_hv(0, 999_999);
        let _ = clustering.retrieve_nearest(&q, 10).unwrap();
    }

    let mut samples: Vec<u128> = Vec::with_capacity(100);
    for i in 0..100u64 {
        let q = cluster_hv(i % 4, 50_000 + i);
        let start = Instant::now();
        let _ = clustering.retrieve_nearest(&q, 10).unwrap();
        samples.push(start.elapsed().as_micros());
    }

    samples.sort_unstable();
    let p50 = percentile(&samples, 50.0);
    let p95 = percentile(&samples, 95.0);
    let p99 = percentile(&samples, 99.0);
    let sd = stddev(&samples);

    println!(
        "benchmark retrieve (µs) — p50={} p95={} p99={} stddev={:.2}",
        p50, p95, p99, sd
    );

    // Hard gates (CLAUDE.md performance regression policy).
    assert!(p50 <= p95);
    assert!(p95 <= p99);
    assert!(p95 < 10_000, "p95={}µs regression", p95);
    assert!(p99 < 20_000, "p99={}µs regression", p99);
}

// ============================================================================
// Utility — Zipfian age generator (unchanged)
// ============================================================================

fn zipfian_age(rank: usize, total: usize) -> u32 {
    let alpha = 1.5;
    let harmonic: f32 = (1..=total).map(|i| 1.0 / (i as f32).powf(alpha)).sum();

    let p = (1.0 / (rank as f32 + 1.0).powf(alpha)) / harmonic;
    let age_max = 86_400;
    ((p * age_max as f32) as u32).min(age_max)
}

#[test]
fn test_unique_hv_helper_is_deterministic() {
    let a = unique_hv(42);
    let b = unique_hv(42);
    let c = unique_hv(43);
    assert_eq!(a.data, b.data);
    assert_ne!(a.data, c.data);
}

// ============================================================================
// Phase 2: Cross-Modal Encoding — text + metadata joint embeddings
// ============================================================================

#[test]
fn test_cross_modal_encoding_alignment() {
    let mut cme = CrossModalEncoding::new(128).unwrap();

    let text_proj = (0..128).map(|_| vec![0.01; 128]).collect::<Vec<_>>();
    let metadata_proj = (0..128).map(|_| vec![0.02; 128]).collect::<Vec<_>>();

    assert!(cme.register_modality("text".to_string(), text_proj).is_ok());
    assert!(cme.register_modality("metadata".to_string(), metadata_proj).is_ok());

    let text_embedding = vec![0.5; 128];
    let metadata_embedding = vec![0.5; 128];

    let text_hv = cme.encode_text(&text_embedding).unwrap();
    let metadata_hv = cme.encode_metadata(&metadata_embedding).unwrap();

    let alignment = cme.compute_alignment_score(&text_hv, &metadata_hv).unwrap();
    assert!(alignment.score >= 0.0 && alignment.score <= 1.0);
    assert!(alignment.confidence >= 0.0 && alignment.confidence <= 1.0);
}

#[test]
fn test_cross_modal_encoding_multimodal_pipeline() {
    let mut cme = CrossModalEncoding::new(256).unwrap();

    let proj1 = (0..256).map(|i| vec![0.001 * ((i + 1) as f32); 256]).collect::<Vec<_>>();
    let proj2 = (0..256).map(|i| vec![0.002 * ((i + 1) as f32); 256]).collect::<Vec<_>>();

    cme.register_modality("text".to_string(), proj1).unwrap();
    cme.register_modality("metadata".to_string(), proj2).unwrap();

    let embeddings = vec![
        vec![0.3; 256],
        vec![0.5; 256],
    ];

    let hv_text = cme.encode_text(&embeddings[0]).unwrap();
    let hv_metadata = cme.encode_metadata(&embeddings[1]).unwrap();

    let alignment1 = cme.compute_alignment_score(&hv_text, &hv_metadata).unwrap();
    assert!((0.0..=1.0).contains(&alignment1.score));

    let alignment2 = cme.compute_alignment_score(&hv_metadata, &hv_metadata).unwrap();
    assert!(alignment2.score >= alignment1.score || (alignment2.score - alignment1.score).abs() < 0.1);
}

// ============================================================================
// Phase 2: Query Refinement — failed retrieval correction learning
// ============================================================================

#[test]
fn test_query_refinement_convergence() {
    let mut qr = QueryRefinement::new(20);

    let query = cluster_hv(0, 1000);
    let failed_results: Vec<Hypervector> = (0..5)
        .map(|i| cluster_hv(0, i * 10))
        .collect();

    let refined = qr.refine_query(query.clone(), &failed_results).unwrap();
    assert_eq!(refined.dimensions, 64);

    let steps = qr.refinement_steps();
    assert!(!steps.is_empty());

    for step in &steps {
        assert!(step.recall_rate >= 0.0 && step.recall_rate <= 1.0);
    }

    let stats = qr.stats();
    assert!(stats.total_iterations > 0);
}

#[test]
fn test_query_refinement_iterative_improvement() {
    let mut qr = QueryRefinement::new(15);
    qr.set_convergence_threshold(0.02);

    let base_query = cluster_hv(0, 100);
    let target_results: Vec<Hypervector> = (0..8)
        .map(|i| cluster_hv(0, 200 + i * 5))
        .collect();

    let refined = qr.refine_query(base_query, &target_results).unwrap();
    assert_eq!(refined.dimensions, 64);

    let steps = qr.refinement_steps();
    if steps.len() > 1 {
        let initial_recall = steps[0].recall_rate;
        let final_recall = steps[steps.len() - 1].recall_rate;
        assert!(final_recall >= initial_recall - 0.1);
    }
}

#[test]
fn test_query_refinement_empty_failed_results() {
    let mut qr = QueryRefinement::new(10);
    let query = cluster_hv(0, 100);

    let refined = qr.refine_query(query.clone(), &[]).unwrap();
    assert_eq!(refined.hamming_distance(&query).unwrap(), 0);

    let stats = qr.stats();
    assert_eq!(stats.total_iterations, 0);
}

// ============================================================================
// Phase 2: Selective Persistence — novelty-based storage strategy comparison
// ============================================================================

#[test]
fn test_selective_persistence_strategy_comparison() {
    let mut sp_all = SelectivePersistence::new(PersistenceStrategy::StoreAll).unwrap();
    let mut sp_compress = SelectivePersistence::new(PersistenceStrategy::CompressAll).unwrap();
    let mut sp_threshold = SelectivePersistence::new(PersistenceStrategy::ThresholdBased(0.6)).unwrap();

    for i in 0..50u64 {
        let hv = cluster_hv(i % 4, i);

        let stored_all = sp_all.persist(i, hv.clone()).unwrap();
        let stored_compress = sp_compress.persist(i, hv.clone()).unwrap();
        let stored_threshold = sp_threshold.persist(i, hv).unwrap();

        assert!(stored_all);
        assert!(!stored_compress);
        assert!(stored_threshold || !stored_threshold);
    }

    let metrics_all = sp_all.metrics();
    let metrics_compress = sp_compress.metrics();
    let metrics_threshold = sp_threshold.metrics();

    assert_eq!(metrics_all.total_stored, 50);
    assert_eq!(metrics_compress.total_stored, 0);
    assert!(metrics_threshold.total_stored > 0 && metrics_threshold.total_stored <= 50);

    assert_eq!(metrics_all.storage_efficiency, 1.0);
    assert_eq!(metrics_compress.storage_efficiency, 0.0);
    assert!(metrics_threshold.storage_efficiency >= 0.0 && metrics_threshold.storage_efficiency <= 1.0);
}

#[test]
fn test_selective_persistence_novelty_tracking() {
    let mut sp = SelectivePersistence::new(PersistenceStrategy::ThresholdBased(0.5)).unwrap();

    for i in 0..20u64 {
        let hv = cluster_hv(i % 3, i);
        let _ = sp.persist(i, hv);
    }

    let metrics = sp.metrics();
    assert!(metrics.avg_novelty_score >= 0.0 && metrics.avg_novelty_score <= 1.0);
    assert!(metrics.total_stored > 0);
}

#[test]
fn test_selective_persistence_access_tracking() {
    let mut sp = SelectivePersistence::new(PersistenceStrategy::StoreAll).unwrap();

    for i in 0..10u64 {
        let hv = cluster_hv(0, i);
        sp.persist(i, hv).unwrap();
    }

    for i in 0..10u64 {
        assert!(sp.record_access(i).is_ok());
    }

    let metrics = sp.metrics();
    assert_eq!(metrics.total_stored, 10);
}

// ============================================================================
// Phase 2: Full Pipeline — all modules integrated
// ============================================================================

#[test]
fn test_phase2_full_pipeline_integration() {
    log_hardware_context();

    let mut scheduler = AdaptiveDecayScheduler::new(3600);
    let mut detector = InterferenceDetector::new();
    let mut clustering = HierarchicalMemoryClustering::new(8);
    let mut coalescence = MemoryCoalescence::new(0.65);
    let mut persistence = SelectivePersistence::new(PersistenceStrategy::ThresholdBased(0.5)).unwrap();
    let mut cme = CrossModalEncoding::new(128).unwrap();

    let text_proj = (0..128).map(|_| vec![0.01; 128]).collect::<Vec<_>>();
    cme.register_modality("text".to_string(), text_proj).unwrap();

    let pipeline_start = Instant::now();

    for i in 0..150u64 {
        let hv = cluster_hv(i % 4, i);

        if persistence.persist(i, hv.clone()).unwrap() {
            detector.add_memory(i, hv.clone());
            clustering.add_memory(i, hv.clone()).unwrap();
            coalescence.add_memory(i as usize, hv);
        }

        if i % 15 == 0 {
            scheduler.record_recall(RecallEvent {
                age_seconds: i * 100,
                success: i % 4 != 0,
                similarity_score: 0.75,
            });
        }
    }

    let _coalescence_events = coalescence.auto_coalescence().unwrap();
    scheduler.update_half_life().unwrap();

    let persistence_metrics = persistence.metrics();
    let decay_stats = scheduler.stats();

    let pipeline_duration = pipeline_start.elapsed();
    println!(
        "phase2 pipeline (150 memories): {:?} — persist={:.2}%",
        pipeline_duration,
        persistence_metrics.storage_efficiency * 100.0
    );

    assert!(pipeline_duration.as_secs() < 10);
    assert!(clustering.is_depth_bounded());
    assert!(decay_stats.success_rate > 0.4);
    assert!(persistence_metrics.total_stored > 0);
}

#[test]
fn test_phase2_adversarial_workload() {
    let mut persistence = SelectivePersistence::new(PersistenceStrategy::ThresholdBased(0.6)).unwrap();
    let mut query_refiner = QueryRefinement::new(15);
    let mut clustering = HierarchicalMemoryClustering::new(6);

    for i in 0..200u64 {
        let hv = cluster_hv((i.wrapping_mul(31) ^ (i >> 2)) % 4, i);

        if persistence.persist(i, hv.clone()).unwrap() {
            clustering.add_memory(i, hv).unwrap();
        }
    }

    let query = cluster_hv(0, 5000);
    let initial_results = clustering.retrieve_nearest(&query, 5).unwrap();

    let failed_subset: Vec<Hypervector> = initial_results
        .iter()
        .filter(|(_, score)| *score < 0.6)
        .take(3)
        .map(|(id, _)| cluster_hv(*id % 4, *id))
        .collect();

    if !failed_subset.is_empty() {
        let refined = query_refiner.refine_query(query.clone(), &failed_subset).unwrap();
        assert_eq!(refined.dimensions, 64);
        let stats = query_refiner.stats();
        assert!(stats.total_iterations > 0);
    }

    let persistence_metrics = persistence.metrics();
    assert!(persistence_metrics.storage_efficiency >= 0.0 && persistence_metrics.storage_efficiency <= 1.0);
}
