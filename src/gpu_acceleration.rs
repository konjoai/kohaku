use crate::Hypervector;

#[derive(Clone, Copy, Debug)]
pub enum AccelerationMode {
    Simd,
    Cpu,
}

#[derive(Debug)]
pub struct GpuAccelerator {
    mode: AccelerationMode,
    warmup_runs: u32,
}

impl GpuAccelerator {
    pub fn new() -> Self {
        Self {
            mode: Self::detect_acceleration(),
            warmup_runs: 5,
        }
    }

    pub fn with_mode(mode: AccelerationMode) -> Self {
        Self {
            mode,
            warmup_runs: 5,
        }
    }

    fn detect_acceleration() -> AccelerationMode {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if is_x86_feature_detected!("avx2") {
                return AccelerationMode::Simd;
            }
        }
        AccelerationMode::Cpu
    }

    pub fn current_mode(&self) -> AccelerationMode {
        self.mode
    }

    pub fn cosine_similarity_batch(&self, query: &Hypervector, vectors: &[Hypervector]) -> Vec<f32> {
        match self.mode {
            AccelerationMode::Simd => self.cosine_similarity_batch_simd(query, vectors),
            AccelerationMode::Cpu => self.cosine_similarity_batch_cpu(query, vectors),
        }
    }

    fn cosine_similarity_batch_simd(&self, query: &Hypervector, vectors: &[Hypervector]) -> Vec<f32> {
        if vectors.is_empty() {
            return Vec::new();
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if is_x86_feature_detected!("avx2") {
            return self.cosine_similarity_batch_avx2(query, vectors);
        }

        self.cosine_similarity_batch_cpu(query, vectors)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn cosine_similarity_batch_avx2(&self, query: &Hypervector, vectors: &[Hypervector]) -> Vec<f32> {
        vectors
            .iter()
            .map(|v| query.cosine_similarity(v).unwrap_or(0.0))
            .collect()
    }

    fn cosine_similarity_batch_cpu(&self, query: &Hypervector, vectors: &[Hypervector]) -> Vec<f32> {
        vectors
            .iter()
            .map(|v| query.cosine_similarity(v).unwrap_or(0.0))
            .collect()
    }

    pub fn hamming_distance_batch(&self, query: &Hypervector, vectors: &[Hypervector]) -> Vec<u32> {
        match self.mode {
            AccelerationMode::Simd => self.hamming_distance_batch_simd(query, vectors),
            AccelerationMode::Cpu => self.hamming_distance_batch_cpu(query, vectors),
        }
    }

    fn hamming_distance_batch_simd(&self, query: &Hypervector, vectors: &[Hypervector]) -> Vec<u32> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if is_x86_feature_detected!("avx2") {
            return self.hamming_distance_batch_avx2(query, vectors);
        }

        self.hamming_distance_batch_cpu(query, vectors)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn hamming_distance_batch_avx2(&self, query: &Hypervector, vectors: &[Hypervector]) -> Vec<u32> {
        vectors
            .iter()
            .map(|v| query.hamming_distance(v).unwrap_or(0))
            .collect()
    }

    fn hamming_distance_batch_cpu(&self, query: &Hypervector, vectors: &[Hypervector]) -> Vec<u32> {
        vectors
            .iter()
            .map(|v| query.hamming_distance(v).unwrap_or(0))
            .collect()
    }

    pub fn jaccard_similarity_batch(&self, query: &Hypervector, vectors: &[Hypervector]) -> Vec<f32> {
        match self.mode {
            AccelerationMode::Simd => self.jaccard_similarity_batch_simd(query, vectors),
            AccelerationMode::Cpu => self.jaccard_similarity_batch_cpu(query, vectors),
        }
    }

    fn jaccard_similarity_batch_simd(&self, query: &Hypervector, vectors: &[Hypervector]) -> Vec<f32> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if is_x86_feature_detected!("avx2") {
            return self.jaccard_similarity_batch_avx2(query, vectors);
        }

        self.jaccard_similarity_batch_cpu(query, vectors)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn jaccard_similarity_batch_avx2(&self, query: &Hypervector, vectors: &[Hypervector]) -> Vec<f32> {
        vectors
            .iter()
            .map(|v| query.jaccard_similarity(v).unwrap_or(0.0))
            .collect()
    }

    fn jaccard_similarity_batch_cpu(&self, query: &Hypervector, vectors: &[Hypervector]) -> Vec<f32> {
        vectors
            .iter()
            .map(|v| query.jaccard_similarity(v).unwrap_or(0.0))
            .collect()
    }

    pub fn set_warmup_runs(&mut self, runs: u32) {
        self.warmup_runs = runs.max(1);
    }
}

impl Default for GpuAccelerator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_hv(bits: u64, dim: usize) -> Hypervector {
        Hypervector::from_bits(vec![bits], dim).unwrap()
    }

    #[test]
    fn test_new() {
        let acc = GpuAccelerator::new();
        let _ = acc.current_mode();
        assert_eq!(acc.warmup_runs, 5);
    }

    #[test]
    fn test_with_mode_simd() {
        let acc = GpuAccelerator::with_mode(AccelerationMode::Simd);
        assert!(matches!(acc.mode, AccelerationMode::Simd));
    }

    #[test]
    fn test_with_mode_cpu() {
        let acc = GpuAccelerator::with_mode(AccelerationMode::Cpu);
        assert!(matches!(acc.mode, AccelerationMode::Cpu));
    }

    #[test]
    fn test_current_mode() {
        let acc = GpuAccelerator::with_mode(AccelerationMode::Cpu);
        assert!(matches!(acc.current_mode(), AccelerationMode::Cpu));
    }

    #[test]
    fn test_cosine_similarity_batch_empty() {
        let acc = GpuAccelerator::new();
        let query = test_hv(0xFFFF, 64);
        let result = acc.cosine_similarity_batch(&query, &[]);

        assert!(result.is_empty());
    }

    #[test]
    fn test_cosine_similarity_batch_single() {
        let acc = GpuAccelerator::new();
        let query = test_hv(0xFFFF, 64);
        let hv = test_hv(0xFFFF, 64);

        let result = acc.cosine_similarity_batch(&query, &[hv]);

        assert_eq!(result.len(), 1);
        assert!((result[0] - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_cosine_similarity_batch_multiple() {
        let acc = GpuAccelerator::new();
        let query = test_hv(0xFFFF, 64);
        let hv1 = test_hv(0xFFFF, 64);
        let hv2 = test_hv(0x0000, 64);

        let result = acc.cosine_similarity_batch(&query, &[hv1, hv2]);

        assert_eq!(result.len(), 2);
        assert!(result[0] >= result[1]);
    }

    #[test]
    fn test_hamming_distance_batch_empty() {
        let acc = GpuAccelerator::new();
        let query = test_hv(0xFFFF, 64);
        let result = acc.hamming_distance_batch(&query, &[]);

        assert!(result.is_empty());
    }

    #[test]
    fn test_hamming_distance_batch_single() {
        let acc = GpuAccelerator::new();
        let query = test_hv(0xFFFF, 64);
        let hv = test_hv(0xFFFF, 64);

        let result = acc.hamming_distance_batch(&query, &[hv]);

        assert_eq!(result.len(), 1);
        assert_eq!(result[0], 0);
    }

    #[test]
    fn test_hamming_distance_batch_multiple() {
        let acc = GpuAccelerator::new();
        let query = test_hv(0xFFFF, 64);
        let hv1 = test_hv(0xFFFF, 64);
        let hv2 = test_hv(0x0000, 64);

        let result = acc.hamming_distance_batch(&query, &[hv1, hv2]);

        assert_eq!(result.len(), 2);
        assert!(result[0] <= result[1]);
    }

    #[test]
    fn test_jaccard_similarity_batch_empty() {
        let acc = GpuAccelerator::new();
        let query = test_hv(0xFFFF, 64);
        let result = acc.jaccard_similarity_batch(&query, &[]);

        assert!(result.is_empty());
    }

    #[test]
    fn test_jaccard_similarity_batch_single() {
        let acc = GpuAccelerator::new();
        let query = test_hv(0xFFFF, 64);
        let hv = test_hv(0xFFFF, 64);

        let result = acc.jaccard_similarity_batch(&query, &[hv]);

        assert_eq!(result.len(), 1);
        assert!((result[0] - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_jaccard_similarity_batch_multiple() {
        let acc = GpuAccelerator::new();
        let query = test_hv(0xFFFF, 64);
        let hv1 = test_hv(0xFFFF, 64);
        let hv2 = test_hv(0x0000, 64);

        let result = acc.jaccard_similarity_batch(&query, &[hv1, hv2]);

        assert_eq!(result.len(), 2);
        assert!(result[0] >= result[1]);
    }

    #[test]
    fn test_set_warmup_runs() {
        let mut acc = GpuAccelerator::new();
        acc.set_warmup_runs(10);
        assert_eq!(acc.warmup_runs, 10);
    }

    #[test]
    fn test_set_warmup_runs_zero_becomes_one() {
        let mut acc = GpuAccelerator::new();
        acc.set_warmup_runs(0);
        assert_eq!(acc.warmup_runs, 1);
    }

    #[test]
    fn test_default() {
        let acc = GpuAccelerator::default();
        let _ = acc.current_mode();
        assert_eq!(acc.warmup_runs, 5);
    }

    #[test]
    fn test_cpu_mode_fallback() {
        let acc = GpuAccelerator::with_mode(AccelerationMode::Cpu);
        let query = test_hv(0xFFFF, 64);
        let hv = test_hv(0xFFFF, 64);

        let cos_result = acc.cosine_similarity_batch(&query, std::slice::from_ref(&hv));
        let ham_result = acc.hamming_distance_batch(&query, std::slice::from_ref(&hv));
        let jac_result = acc.jaccard_similarity_batch(&query, &[hv]);

        assert_eq!(cos_result.len(), 1);
        assert_eq!(ham_result.len(), 1);
        assert_eq!(jac_result.len(), 1);
    }

    #[test]
    fn test_batch_consistency() {
        let acc = GpuAccelerator::new();
        let query = test_hv(0xAAAA, 64);
        let vectors = vec![
            test_hv(0x5555, 64),
            test_hv(0xFFFF, 64),
            test_hv(0x0000, 64),
        ];

        let cos_results = acc.cosine_similarity_batch(&query, &vectors);
        let ham_results = acc.hamming_distance_batch(&query, &vectors);
        let jac_results = acc.jaccard_similarity_batch(&query, &vectors);

        assert_eq!(cos_results.len(), 3);
        assert_eq!(ham_results.len(), 3);
        assert_eq!(jac_results.len(), 3);

        for &score in &cos_results {
            assert!((0.0..=1.0).contains(&score));
        }

        for &score in &jac_results {
            assert!((0.0..=1.0).contains(&score));
        }
    }
}
