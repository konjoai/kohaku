use kohaku::{
    Hypervector, CrossModalEncoding, SelectivePersistence, PersistenceStrategy,
    QueryRefinement, MemoryCoalescence,
};

#[test]
fn test_cross_modal_encoding_full_pipeline() -> Result<(), Box<dyn std::error::Error>> {
    let mut cme = CrossModalEncoding::new(768);

    let text_projection = vec![vec![0.1; 768]; 768];
    let metadata_projection = vec![vec![0.2; 768]; 768];

    cme.register_modality("text".to_string(), text_projection)?;
    cme.register_modality("metadata".to_string(), metadata_projection)?;

    let text_embedding = vec![0.5; 768];
    let metadata_embedding = vec![0.3; 768];

    let text_hv = cme.encode_text(&text_embedding)?;
    let metadata_hv = cme.encode_metadata(&metadata_embedding)?;

    let score = cme.compute_alignment_score(&text_hv, &metadata_hv)?;

    assert!(score.score >= 0.0 && score.score <= 1.0);
    assert!(score.confidence >= 0.0 && score.confidence <= 1.0);
    assert_eq!(cme.alignment_history().len(), 1);

    Ok(())
}

#[test]
fn test_selective_persistence_strategy_comparison() -> Result<(), Box<dyn std::error::Error>> {
    let mut sp_store_all = SelectivePersistence::new(PersistenceStrategy::StoreAll);
    let mut sp_compress_all = SelectivePersistence::new(PersistenceStrategy::CompressAll);
    let mut sp_threshold = SelectivePersistence::new(PersistenceStrategy::ThresholdBased(0.5));

    for i in 0..20 {
        let hv = Hypervector::new(128)?;

        sp_store_all.persist(i, hv.clone())?;
        sp_compress_all.persist(i, hv.clone())?;
        sp_threshold.persist(i, hv)?;
    }

    let metrics_all = sp_store_all.metrics();
    let metrics_compress = sp_compress_all.metrics();
    let metrics_threshold = sp_threshold.metrics();

    assert_eq!(metrics_all.total_stored, 20);
    assert_eq!(metrics_compress.total_stored, 0);
    assert!(metrics_threshold.total_stored > 0 && metrics_threshold.total_stored <= 20);

    assert_eq!(metrics_all.storage_efficiency, 1.0);
    assert_eq!(metrics_compress.storage_efficiency, 0.0);
    assert!(metrics_threshold.storage_efficiency >= 0.0 && metrics_threshold.storage_efficiency <= 1.0);

    Ok(())
}

#[test]
fn test_query_refinement_convergence() -> Result<(), Box<dyn std::error::Error>> {
    let mut qr = QueryRefinement::new(20, 0.05);

    let query = Hypervector::new(128)?;
    let failed_results: Vec<_> = (0..5)
        .map(|_| Hypervector::new(128).unwrap())
        .collect();

    let refined = qr.refine_query(query, &failed_results)?;

    let stats = qr.stats();
    assert!(stats.total_iterations > 0);
    assert!(stats.avg_recall_improvement >= 0.0);
    assert_eq!(refined.dimensions, 128);

    let steps = qr.refinement_steps();
    for step in steps {
        assert!(step.recall_rate >= 0.0 && step.recall_rate <= 1.0);
        assert!(step.adjustment_magnitude >= 0.0 && step.adjustment_magnitude <= 1.0);
    }

    Ok(())
}

#[test]
fn test_memory_coalescence_statistics() -> Result<(), Box<dyn std::error::Error>> {
    let mut coalescence = MemoryCoalescence::new(0.3);

    for i in 0..15 {
        let hv = Hypervector::new(128)?;
        coalescence.add_memory(i, hv);
    }

    let initial_count = coalescence.active_memory_count();
    let events = coalescence.auto_coalescence()?;
    let final_count = coalescence.active_memory_count();

    let stats = coalescence.coalescence_statistics();

    assert!(final_count <= initial_count);
    assert_eq!(stats.total_events, events.len());
    assert!(stats.avg_semantic_preservation >= 0.0 && stats.avg_semantic_preservation <= 1.0);

    for event in events {
        assert!(!event.source_ids.is_empty());
        assert!(event.semantic_preservation >= 0.0 && event.semantic_preservation <= 1.0);
    }

    Ok(())
}

#[test]
fn test_phase2_integrated_workflow() -> Result<(), Box<dyn std::error::Error>> {
    // Step 1: Cross-modal encoding
    let mut cme = CrossModalEncoding::new(512);
    let text_projection = vec![vec![0.1; 512]; 512];
    cme.register_modality("text".to_string(), text_projection)?;

    let text_embedding = vec![0.5; 512];
    let text_hv = cme.encode_text(&text_embedding)?;

    // Step 2: Selective persistence
    let mut sp = SelectivePersistence::new(PersistenceStrategy::ThresholdBased(0.4));

    let mut stored_count = 0;
    for i in 0..10 {
        let hv = Hypervector::new(128)?;
        if sp.persist(i, hv)? {
            stored_count += 1;
            sp.record_access(i)?;
        }
    }

    let persistence_metrics = sp.metrics();
    assert!(persistence_metrics.total_stored > 0);

    // Step 3: Query refinement
    let mut qr = QueryRefinement::new(10, 0.1);
    let query = Hypervector::new(128)?;
    let failed_results = vec![Hypervector::new(128)?; 3];

    let refined_query = qr.refine_query(query, &failed_results)?;
    let refinement_stats = qr.stats();

    assert!(refinement_stats.total_iterations > 0);

    // Step 4: Memory coalescence
    let mut coalescence = MemoryCoalescence::new(0.2);

    for i in 0..12 {
        let hv = Hypervector::new(128)?;
        coalescence.add_memory(i, hv);
    }

    coalescence.auto_coalescence()?;
    let coalescence_stats = coalescence.coalescence_statistics();

    assert!(coalescence_stats.total_events >= 0);

    // Verify all modules worked together
    assert!(stored_count > 0);
    assert!(refinement_stats.total_iterations > 0);
    assert_eq!(text_hv.dimensions, 128);

    Ok(())
}

#[test]
fn test_cross_modal_to_persistence_pipeline() -> Result<(), Box<dyn std::error::Error>> {
    // Encode text and metadata in cross-modal space
    let mut cme = CrossModalEncoding::new(256);
    let text_proj = vec![vec![0.15; 256]; 256];
    let meta_proj = vec![vec![0.25; 256]; 256];

    cme.register_modality("text".to_string(), text_proj)?;
    cme.register_modality("metadata".to_string(), meta_proj)?;

    let text_embedding = vec![0.4; 256];
    let meta_embedding = vec![0.6; 256];

    let text_hv = cme.encode_text(&text_embedding)?;
    let meta_hv = cme.encode_metadata(&meta_embedding)?;

    // Now decide whether to persist based on novelty
    let mut sp = SelectivePersistence::new(PersistenceStrategy::ThresholdBased(0.5));

    let persisted1 = sp.persist(1, text_hv)?;
    let persisted2 = sp.persist(2, meta_hv)?;

    // Both should have been persisted (high novelty for empty store)
    assert!(persisted1 || persisted2);

    let metrics = sp.metrics();
    assert!(metrics.total_stored > 0);

    Ok(())
}

#[test]
fn test_query_refinement_with_coalescence() -> Result<(), Box<dyn std::error::Error>> {
    // Create initial set of hypervectors to coalesce
    let mut coalescence = MemoryCoalescence::new(0.25);

    for i in 0..8 {
        let hv = Hypervector::new(128)?;
        coalescence.add_memory(i, hv);
    }

    coalescence.auto_coalescence()?;
    let initial_stats = coalescence.coalescence_statistics();

    // Use query refinement on failed retrieval scenarios
    let mut qr = QueryRefinement::new(15, 0.08);

    let query = Hypervector::new(128)?;
    let failed_results = vec![
        Hypervector::new(128)?,
        Hypervector::new(128)?,
        Hypervector::new(128)?,
    ];

    let refined = qr.refine_query(query, &failed_results)?;
    let refinement_stats = qr.stats();

    // Verify workflow succeeded
    assert!(initial_stats.total_events >= 0);
    assert!(refinement_stats.total_iterations > 0);
    assert_eq!(refined.dimensions, 128);

    Ok(())
}

#[test]
fn test_persistence_strategy_affects_storage() -> Result<(), Box<dyn std::error::Error>> {
    // Store all: should keep everything
    let mut sp_all = SelectivePersistence::new(PersistenceStrategy::StoreAll);

    // Compress all: should keep nothing
    let mut sp_compress = SelectivePersistence::new(PersistenceStrategy::CompressAll);

    // Threshold: should keep based on novelty
    let mut sp_threshold = SelectivePersistence::new(PersistenceStrategy::ThresholdBased(0.6));

    let test_vectors = vec![Hypervector::new(128)?; 10];

    for (i, hv) in test_vectors.iter().enumerate() {
        sp_all.persist(i as u64, hv.clone())?;
        sp_compress.persist(i as u64, hv.clone())?;
        sp_threshold.persist(i as u64, hv.clone())?;
    }

    let metrics_all = sp_all.metrics();
    let metrics_compress = sp_compress.metrics();
    let metrics_threshold = sp_threshold.metrics();

    assert_eq!(metrics_all.total_stored, 10);
    assert_eq!(metrics_compress.total_stored, 0);
    assert!(metrics_threshold.total_stored >= 0 && metrics_threshold.total_stored <= 10);
    assert!(metrics_threshold.avg_novelty_score >= 0.0 && metrics_threshold.avg_novelty_score <= 1.0);

    Ok(())
}

#[test]
fn test_alignment_score_distribution() -> Result<(), Box<dyn std::error::Error>> {
    let mut cme = CrossModalEncoding::new(512);
    let projection = vec![vec![0.1; 512]; 512];
    cme.register_modality("test".to_string(), projection)?;

    let mut alignment_scores = Vec::new();

    for _ in 0..20 {
        let hv1 = Hypervector::new(128)?;
        let hv2 = Hypervector::new(128)?;

        let score = cme.compute_alignment_score(&hv1, &hv2)?;
        alignment_scores.push(score.score);
    }

    assert_eq!(alignment_scores.len(), 20);

    let avg_score: f32 = alignment_scores.iter().sum::<f32>() / alignment_scores.len() as f32;
    assert!(avg_score >= 0.0 && avg_score <= 1.0);

    let max_score = alignment_scores.iter().cloned().fold(0.0f32, f32::max);
    let min_score = alignment_scores.iter().cloned().fold(1.0f32, f32::min);

    assert!(max_score >= min_score);

    Ok(())
}

#[test]
fn test_coalescence_memory_reduction() -> Result<(), Box<dyn std::error::Error>> {
    let mut coalescence = MemoryCoalescence::new(0.1);

    let initial_size = 20;
    for i in 0..initial_size {
        let hv = Hypervector::new(128)?;
        coalescence.add_memory(i, hv);
    }

    let before_merge = coalescence.active_memory_count();
    coalescence.auto_coalescence()?;
    let after_merge = coalescence.active_memory_count();

    assert!(after_merge <= before_merge);

    let stats = coalescence.coalescence_statistics();
    if stats.total_events > 0 {
        assert!(stats.avg_semantic_preservation >= 0.0 && stats.avg_semantic_preservation <= 1.0);
    }

    Ok(())
}

#[test]
fn test_refinement_iterations_bounded() -> Result<(), Box<dyn std::error::Error>> {
    let max_iterations = 5;
    let mut qr = QueryRefinement::new(max_iterations, 0.1);

    let query = Hypervector::new(128)?;
    let failed_results = vec![Hypervector::new(128)?; 10];

    qr.refine_query(query, &failed_results)?;

    let steps = qr.refinement_steps();
    assert!(steps.len() <= max_iterations as usize);

    for (idx, step) in steps.iter().enumerate() {
        assert_eq!(step.iteration, (idx + 1) as u64);
    }

    Ok(())
}
