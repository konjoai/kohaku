use kohaku::{
    Hypervector, AdaptiveDecayScheduler, RecallEvent, InterferenceDetector,
    HierarchicalMemoryClustering, MemoryCoalescence,
};
use std::time::Instant;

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

    let stats = scheduler.stats();
    assert!(stats.total_events == 1000);
    assert!(stats.success_rate > 0.8);
}

#[test]
fn test_repeated_queries_adaptive_decay() {
    let mut scheduler = AdaptiveDecayScheduler::new(3600);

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
    }

    let stats = scheduler.stats();
    assert!(stats.success_rate >= 0.7);
}

#[test]
fn test_interference_detection_workload() {
    let mut detector = InterferenceDetector::new();

    for i in 0..50 {
        let hv = Hypervector::new(64).unwrap();
        detector.add_memory(i, hv);
    }

    for i in 0..10 {
        detector.record_false_positive(i);
    }

    for _ in 0..50 {
        detector.record_query();
    }

    let result = detector.detect_interference();
    assert_eq!(result.len(), 50);

    let problematic = detector.identify_problematic_memories(0.3);
    assert!(!problematic.is_empty());
}

#[test]
fn test_hierarchical_clustering_latency() {
    let mut clustering = HierarchicalMemoryClustering::new(8);

    let insert_start = Instant::now();
    for i in 0..100 {
        let hv = Hypervector::new(64).unwrap();
        clustering.add_memory(i, hv).unwrap();
    }
    let insert_duration = insert_start.elapsed();

    let query = Hypervector::new(64).unwrap();
    let retrieval_start = Instant::now();
    let _results = clustering.retrieve_nearest(&query, 10).unwrap();
    let retrieval_duration = retrieval_start.elapsed();

    println!("Insert 100 memories: {:?}", insert_duration);
    println!("Retrieve top 10: {:?}", retrieval_duration);

    assert!(insert_duration.as_millis() < 2000);
    assert!(retrieval_duration.as_millis() < 500);
}

#[test]
fn test_memory_clustering_accuracy() {
    let mut clustering = HierarchicalMemoryClustering::new(10);

    for i in 0..50 {
        let hv = Hypervector::new(64).unwrap();
        clustering.add_memory(i, hv).unwrap();
    }

    let query = Hypervector::new(64).unwrap();
    let results = clustering.retrieve_nearest(&query, 5).unwrap();

    assert!(results.len() <= 5);
    for (_, score) in &results {
        assert!(*score >= 0.0 && *score <= 1.0);
    }
}

#[test]
fn test_memory_coalescence_semantic_preservation() {
    let mut coalescence = MemoryCoalescence::new(0.5);

    for i in 0..30 {
        let hv = Hypervector::new(64).unwrap();
        coalescence.add_memory(i, hv);
    }

    let events = coalescence.auto_coalescence().unwrap();
    let stats = coalescence.coalescence_statistics();

    println!("Coalescence - Events: {}, Total merged: {}, Avg semantic preservation: {:.2}",
        stats.total_events, stats.total_memories_merged, stats.avg_semantic_preservation);

    assert!(!events.is_empty());
    assert!(stats.avg_semantic_preservation >= 0.0 && stats.avg_semantic_preservation <= 1.0);
}

#[test]
fn test_full_pipeline_workload() {
    let mut scheduler = AdaptiveDecayScheduler::new(3600);
    let mut detector = InterferenceDetector::new();
    let mut clustering = HierarchicalMemoryClustering::new(8);
    let mut coalescence = MemoryCoalescence::new(0.7);

    let pipeline_start = Instant::now();

    for i in 0..200u64 {
        let hv = Hypervector::new(64).unwrap();
        detector.add_memory(i, hv.clone());
        clustering.add_memory(i, hv.clone()).unwrap();
        coalescence.add_memory(i as usize, hv);

        if i % 10 == 0 {
            scheduler.record_recall(RecallEvent {
                age_seconds: (i * 100) as u64,
                success: i % 3 != 0,
                similarity_score: 0.8,
            });
        }
    }

    let pipeline_duration = pipeline_start.elapsed();
    println!("Full pipeline (200 memories): {:?}", pipeline_duration);

    assert!(pipeline_duration.as_millis() < 15000);
}

#[test]
fn test_memory_overhead_analysis() {
    let mut clustering = HierarchicalMemoryClustering::new(4);

    for i in 0..500 {
        let hv = Hypervector::new(64).unwrap();
        clustering.add_memory(i, hv).unwrap();
    }

    let tree_depth = clustering.tree_depth();
    let cluster_count = clustering.cluster_count();
    let memory_count = clustering.memory_count();

    let overhead = (cluster_count as f32 - memory_count as f32) / memory_count as f32;

    println!("Memory overhead - Depth: {}, Clusters: {}, Memories: {}, Overhead: {:.2}%",
        tree_depth, cluster_count, memory_count, overhead * 100.0);

    assert!(overhead < 0.5);
}

#[test]
fn benchmark_latency_distributions() {
    let mut clustering = HierarchicalMemoryClustering::new(8);

    for i in 0..200 {
        let hv = Hypervector::new(64).unwrap();
        clustering.add_memory(i, hv).unwrap();
    }

    let mut latencies = Vec::new();

    for _ in 0..100 {
        let query = Hypervector::new(64).unwrap();
        let start = Instant::now();
        let _ = clustering.retrieve_nearest(&query, 10).unwrap();
        latencies.push(start.elapsed().as_micros() as u32);
    }

    latencies.sort();

    let p50 = latencies[50];
    let p95 = latencies[95];
    let p99 = latencies[99];

    println!("Latency distribution (µs) - p50: {}, p95: {}, p99: {}", p50, p95, p99);

    assert!(p99 > 0);
}

fn zipfian_age(rank: usize, total: usize) -> u32 {
    let alpha = 1.5;
    let harmonic: f32 = (1..=total).map(|i| 1.0 / (i as f32).powf(alpha)).sum();

    let p = (1.0 / (rank as f32 + 1.0).powf(alpha)) / harmonic;
    let age_max = 86400;
    ((p * age_max as f32) as u32).min(age_max)
}
