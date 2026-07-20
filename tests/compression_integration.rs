use kohaku::{Hypervector, QuantizationScheme};
use kohaku::compression::SemanticCompression;

#[test]
fn test_compression_single_vector() {
    let v = Hypervector::from_bits(vec![0xDEAD_BEEF], 64).unwrap();
    let compression = SemanticCompression::compress(std::slice::from_ref(&v), QuantizationScheme::Int8, 0.95)
        .unwrap();
    assert_eq!(compression.original_count, 1);
    assert!((compression.fidelity_score - 1.0).abs() < 1e-5);
}

#[test]
fn test_compression_multiple_identical_vectors() {
    let v = Hypervector::from_bits(vec![0xAAAA_AAAA_AAAA_AAAA], 64).unwrap();
    let vectors = vec![v.clone(), v.clone(), v.clone()];

    let compression = SemanticCompression::compress(&vectors, QuantizationScheme::Int8, 0.95)
        .unwrap();

    assert_eq!(compression.original_count, 3);
    assert!((compression.fidelity_score - 1.0).abs() < 1e-5);
}

#[test]
fn test_compression_similar_vectors() {
    let v1 = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
    let v2 = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFF0], 64).unwrap();
    let v3 = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FF00], 64).unwrap();

    let compression = SemanticCompression::compress(
        &[v1, v2, v3],
        QuantizationScheme::Int8,
        0.90
    ).unwrap();

    assert_eq!(compression.original_count, 3);
    assert!(compression.fidelity_score >= 0.90);
}

#[test]
fn test_compression_below_threshold() {
    let v1 = Hypervector::from_bits(vec![0xFFFF_0000_0000_0000], 64).unwrap();
    let v2 = Hypervector::from_bits(vec![0x0000_FFFF_FFFF_FFFF], 64).unwrap();

    let result = SemanticCompression::compress(&[v1, v2], QuantizationScheme::Int8, 0.9);
    assert!(result.is_err());
}

#[test]
fn test_compression_low_threshold() {
    let v1 = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
    let v2 = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();

    let compression = SemanticCompression::compress(&[v1, v2], QuantizationScheme::Int8, 0.5)
        .unwrap();

    assert!(compression.fidelity_score >= 0.5);
}

#[test]
fn test_compression_empty_vectors() {
    let result = SemanticCompression::compress(&[], QuantizationScheme::Int8, 0.85);
    assert!(result.is_err());
}

#[test]
fn test_compression_invalid_threshold_low() {
    let v = Hypervector::from_bits(vec![0xDEAD_BEEF], 64).unwrap();
    let result = SemanticCompression::compress(&[v], QuantizationScheme::Int8, -0.1);
    assert!(result.is_err());
}

#[test]
fn test_compression_invalid_threshold_high() {
    let v = Hypervector::from_bits(vec![0xDEAD_BEEF], 64).unwrap();
    let result = SemanticCompression::compress(&[v], QuantizationScheme::Int8, 1.5);
    assert!(result.is_err());
}

#[test]
fn test_compression_majority_bundle_all_ones() {
    let v = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
    let result = SemanticCompression::majority_bundle(std::slice::from_ref(&v)).unwrap();
    let similarity = v.cosine_similarity(&result).unwrap();
    assert!((similarity - 1.0).abs() < 1e-5);
}

#[test]
fn test_compression_majority_bundle_all_zeros() {
    let v = Hypervector::from_bits(vec![0x0000_0000_0000_0000], 64).unwrap();
    let result = SemanticCompression::majority_bundle(std::slice::from_ref(&v)).unwrap();
    let similarity = v.cosine_similarity(&result).unwrap();
    assert!((similarity - 0.0).abs() < 1e-5);
}

#[test]
fn test_compression_majority_bundle_majority_rule() {
    let v1 = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
    let v2 = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
    let v3 = Hypervector::from_bits(vec![0x0000_0000_0000_0000], 64).unwrap();

    let result = SemanticCompression::majority_bundle(&[v1, v2, v3]).unwrap();
    assert_eq!(result.data[0], 0xFFFF_FFFF_FFFF_FFFF);
}

#[test]
fn test_compression_majority_bundle_empty() {
    let result = SemanticCompression::majority_bundle(&[]);
    assert!(result.is_err());
}

#[test]
fn test_compression_fidelity_perfect() {
    let v = Hypervector::from_bits(vec![0xDEAD_BEEF], 64).unwrap();
    let fidelity = SemanticCompression::compute_fidelity(std::slice::from_ref(&v), &v).unwrap();
    assert!((fidelity - 1.0).abs() < 1e-5);
}

#[test]
fn test_compression_fidelity_orthogonal() {
    let v1 = Hypervector::from_bits(vec![0xFFFF_0000_0000_0000], 64).unwrap();
    let v2 = Hypervector::from_bits(vec![0x0000_FFFF_FFFF_FFFF], 64).unwrap();
    let fidelity = SemanticCompression::compute_fidelity(&[v1], &v2).unwrap();
    assert!((fidelity - 0.0).abs() < 1e-5);
}

#[test]
fn test_compression_fidelity_empty() {
    let v = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
    let fidelity = SemanticCompression::compute_fidelity(&[], &v).unwrap();
    assert!((fidelity - 1.0).abs() < 1e-5);
}

#[test]
fn test_compression_bundled_vector_properties() {
    let v1 = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
    let v2 = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFF0], 64).unwrap();

    let compression = SemanticCompression::compress(&[v1, v2], QuantizationScheme::Int8, 0.5)
        .unwrap();

    assert_eq!(compression.bundled.dimensions(), 64);
}

#[test]
fn test_compression_scheme_preservation() {
    let v = Hypervector::from_bits(vec![0xDEAD_BEEF], 64).unwrap();
    let compression = SemanticCompression::compress(&[v], QuantizationScheme::Int4, 0.9)
        .unwrap();

    assert_eq!(compression.scheme, QuantizationScheme::Int4);
}

#[test]
fn test_compression_threshold_boundary_exactly_at() {
    let v1 = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
    let v2 = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();

    let fidelity = SemanticCompression::compute_fidelity(&[v1.clone(), v2], &v1).unwrap();

    let compression = SemanticCompression::compress(
        &[v1],
        QuantizationScheme::Int8,
        fidelity
    ).unwrap();

    assert!((compression.fidelity_score - fidelity).abs() < 1e-5);
}

#[test]
fn test_compression_multiple_vectors_large_set() {
    let base = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
    let mut vectors = Vec::new();

    for _ in 0..10 {
        vectors.push(base.clone());
    }

    let compression = SemanticCompression::compress(&vectors, QuantizationScheme::Int8, 0.95)
        .unwrap();

    assert_eq!(compression.original_count, 10);
    assert!(compression.fidelity_score >= 0.95);
}

#[test]
fn test_compression_output_consistency() {
    let v1 = Hypervector::from_bits(vec![0xAAAA_AAAA_AAAA_AAAA], 64).unwrap();
    let v2 = Hypervector::from_bits(vec![0xAAAA_AAAA_AAAA_AAAA], 64).unwrap();

    let compression1 = SemanticCompression::compress(std::slice::from_ref(&v1), QuantizationScheme::Int8, 0.5)
        .unwrap();
    let compression2 = SemanticCompression::compress(&[v2], QuantizationScheme::Int8, 0.5)
        .unwrap();

    assert_eq!(compression1.bundled.data, compression2.bundled.data);
}

#[test]
fn test_compression_fidelity_range() {
    let v1 = Hypervector::from_bits(vec![0xFFFF_FFFF_FFFF_FFFF], 64).unwrap();
    let v2 = Hypervector::from_bits(vec![0xFFFF_FFFF_0000_0000], 64).unwrap();
    let v3 = Hypervector::from_bits(vec![0x0000_0000_0000_0000], 64).unwrap();

    let fidelity = SemanticCompression::compute_fidelity(&[v1, v2], &v3).unwrap();

    assert!((0.0..=1.0).contains(&fidelity));
}
