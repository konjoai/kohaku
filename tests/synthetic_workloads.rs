use kohaku::{
    AdaptiveDecayScheduler, HierarchicalMemoryClustering, Hypervector, InterferenceDetector,
    MemoryCoalescence, RecallEvent, CrossModalEncoding, SelectivePersistence, PersistenceStrategy,
    QueryRefinement,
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
// Phase 2 Research Integration Tests — Cross-Modal Encoding
// ============================================================================

#[test]
fn test_cross_modal_encoding_stress() {
    let mut cme = CrossModalEncoding::new(128);

    let mut projection = vec![vec![0.1; 128]; 128];
    for i in 0..128 {
        projection[i][i] = 0.5;
    }

    assert!(cme.register_modality("text".to_string(), projection.clone()).is_ok());
    assert!(cme.register_modality("metadata".to_string(), projection).is_ok());

    for i in 0..100 {
        let embedding = vec![((i as f32) / 100.0); 128];
        let result = cme.encode_text(&embedding);
        assert!(result.is_ok(), "encode_text failed at iteration {}", i);
    }

    for i in 0..100 {
        let hv1 = cluster_hv(i % 4, i as u64);
        let hv2 = cluster_hv((i + 1) % 4, (i + 1) as u64);

        let score_result = cme.compute_alignment_score(&hv1, &hv2);
        assert!(score_result.is_ok(), "compute_alignment_score failed at iteration {}", i);

        if let Ok(score) = score_result {
            assert!(score.score.is_finite());
            assert!(score.confidence.is_finite());
            assert!(score.score >= 0.0 && score.score <= 1.0);
            assert!(score.confidence >= 0.0 && score.confidence <= 1.0);
        }
    }

    assert_eq!(cme.alignment_history().len(), 100);
}

#[test]
fn test_cross_modal_encoding_multiple_modalities() {
    let mut cme = CrossModalEncoding::new(64);

    let proj1 = vec![vec![0.1; 64]; 64];
    let proj2 = vec![vec![0.2; 64]; 64];
    let proj3 = vec![vec![0.3; 64]; 64];

    assert!(cme.register_modality("text".to_string(), proj1).is_ok());
    assert!(cme.register_modality("audio".to_string(), proj2).is_ok());
    assert!(cme.register_modality("visual".to_string(), proj3).is_ok());

    let embeddings = vec![vec![0.5; 64]; 50];
    for embedding in embeddings {
        assert!(cme.encode_text(&embedding).is_ok());
    }
}

// ============================================================================
// Phase 2 Research Integration Tests — Selective Persistence
// ============================================================================

#[test]
fn test_selective_persistence_edge_cases() {
    let mut sp = SelectivePersistence::new(PersistenceStrategy::ThresholdBased(0.4));

    for i in 0..100 {
        let hv = cluster_hv(i % 4, i as u64);
        let persisted = sp.persist(i, hv);
        assert!(persisted.is_ok(), "persist failed at iteration {}", i);
    }

    let metrics = sp.metrics();
    assert!(metrics.storage_efficiency.is_finite());
    assert!(metrics.avg_novelty_score.is_finite());
    assert!(metrics.storage_efficiency >= 0.0 && metrics.storage_efficiency <= 1.0);
    assert!(metrics.avg_novelty_score >= 0.0 && metrics.avg_novelty_score <= 1.0);
    assert_eq!(metrics.total_stored + metrics.total_skipped, 100);
}

#[test]
fn test_selective_persistence_strategy_switching() {
    let mut sp = SelectivePersistence::new(PersistenceStrategy::StoreAll);

    for i in 0..30 {
        let hv = cluster_hv(0, i as u64);
        assert!(sp.persist(i, hv).is_ok());
    }

    assert_eq!(sp.stored_memory_count(), 30);

    sp.set_strategy(PersistenceStrategy::CompressAll);

    for i in 30..60 {
        let hv = cluster_hv(0, i as u64);
        let persisted = sp.persist(i, hv);
        assert!(persisted.is_ok());
        assert!(!persisted.unwrap());
    }

    assert_eq!(sp.stored_memory_count(), 30);

    let metrics = sp.metrics();
    assert!(metrics.storage_efficiency.is_finite());
}

#[test]
fn test_selective_persistence_novelty_under_stress() {
    let mut sp = SelectivePersistence::new(PersistenceStrategy::ThresholdBased(0.3));

    for i in 0..200 {
        let hv = cluster_hv(i % 4, i as u64);
        let _ = sp.persist(i, hv.clone());

        let novelty = sp.compute_novelty(&hv);
        assert!(novelty.is_ok());
        if let Ok(nov) = novelty {
            assert!(nov.is_finite());
            assert!(nov >= 0.0 && nov <= 1.0);
        }
    }

    let metrics = sp.metrics();
    assert!(metrics.total_stored > 0, "no memories stored");
    assert_eq!(metrics.total_stored + metrics.total_skipped, 200);
}

// ============================================================================
// Phase 2 Research Integration Tests — Query Refinement
// ============================================================================

#[test]
fn test_query_refinement_convergence_stress() {
    let mut qr = QueryRefinement::new(15, 0.1);

    let base_query = cluster_hv(0, 42);

    let mut failed_results = Vec::new();
    for i in 0..20 {
        failed_results.push(cluster_hv(1, i as u64));
    }

    let refined = qr.refine_query(base_query.clone(), &failed_results);
    assert!(refined.is_ok(), "refine_query failed");

    let steps = qr.refinement_steps();
    assert!(!steps.is_empty(), "no refinement steps recorded");
    assert!(steps.len() <= 15, "exceeded max iterations");

    for step in &steps {
        assert!(step.recall_rate.is_finite());
        assert!(step.adjustment_magnitude.is_finite());
        assert!(step.recall_rate >= 0.0 && step.recall_rate <= 1.0);
        assert!(step.adjustment_magnitude >= 0.0);
    }

    let stats = qr.stats();
    assert!(stats.convergence_rate.is_finite());
    assert!(stats.avg_recall_improvement.is_finite());
}

#[test]
fn test_query_refinement_multiple_runs() {
    let mut qr = QueryRefinement::new(10, 0.1);

    for run in 0..5 {
        let query = cluster_hv(run, 100 + run as u64);
        let mut failed = Vec::new();
        for i in 0..15 {
            failed.push(cluster_hv((run + 1) % 4, (run as u64 * 100) + i as u64));
        }

        let refined = qr.refine_query(query, &failed);
        assert!(refined.is_ok(), "refine_query failed in run {}", run);

        if let Ok(ref_hv) = refined {
            for failed_hv in &failed {
                let sim = ref_hv.jaccard_similarity(failed_hv);
                assert!(sim.is_ok());
                if let Ok(s) = sim {
                    assert!(s.is_finite());
                    assert!(s >= 0.0 && s <= 1.0);
                }
            }
        }
    }

    let stats = qr.stats();
    assert!(stats.total_iterations > 0);
    assert!(stats.convergence_rate.is_finite());
}

#[test]
fn test_query_refinement_iteration_bounds() {
    let max_iters = 7;
    let mut qr = QueryRefinement::new(max_iters, 0.15);

    let query = cluster_hv(0, 999);
    let failed: Vec<_> = (0..30)
        .map(|i| cluster_hv(1 + (i % 3), i as u64))
        .collect();

    qr.refine_query(query, &failed).unwrap();

    let steps = qr.refinement_steps();
    assert!(steps.len() <= max_iters as usize,
            "refinement took {} steps, max is {}",
            steps.len(),
            max_iters);

    for (idx, step) in steps.iter().enumerate() {
        assert!(step.iteration <= max_iters,
                "step {} has iteration {}, exceeds max {}",
                idx, step.iteration, max_iters);
    }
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
