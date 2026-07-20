# Kōhaku Implementation Plan

## Objective
Optimize and harden Kōhaku: build a production-grade episodic memory engine for LLMs using Hyperdimensional Computing with Rust core and Python bindings.

## Phases

### Phase 1: Core HDC Operations (steps 1–3)
- [x] Set up project structure (lib.rs, modules)
- [ ] Implement base hypervector type and SIMD dot product
- [ ] Implement Hamming distance with SIMD
- [ ] Implement quantization (INT8/INT4) with precision tracking
- [ ] Build numerical correctness tests with dtype and NaN/Inf assertions

### Phase 2: Associative Memory Engine (step 2 + integration)
- [ ] Implement memory store structure
- [ ] Implement associative retrieval with similarity search
- [ ] Benchmark memory footprint vs recall accuracy
- [ ] Integration tests for store/retrieve cycles

### Phase 3: Python FFI & Security (steps 4–5)
- [ ] Design Python API contract
- [ ] Implement FFI bindings (PyO3 or cffi)
- [ ] Add input validation (max dims, batch size, type enforcement)
- [ ] Implement rate-limiting scaffolding
- [ ] Add prompt injection safeguards for episodic content
- [ ] Implement constant-time comparison for sensitive ops

### Phase 4: Benchmarking & Performance (step 6)
- [ ] Build benchmarking suite with warmup, p50/p95/p99
- [ ] Memory profiling for quantized storage
- [ ] Establish regression gates (p95 latency, peak memory)
- [ ] Profile hardware context (chip, RAM, OS, driver)

### Phase 5: Testing & Reproducibility (steps 7–8)
- [ ] Achieve 100% test coverage (unit + integration + E2E)
- [ ] Implement deterministic seeding for all stochastic ops
- [ ] Add reproducibility logging (seed, config, timestamp)

### Phase 6: Advanced Optimization (step 9)
- [ ] Implement learned bloom filters or ANN structures
- [ ] Optimize associative retrieval
- [ ] Profile and document optimizations

### Phase 7: Documentation & Production Readiness (step 10)
- [ ] Document API contract and failure modes
- [ ] Implement production-grade error handling
- [ ] Security assumptions documentation
- [ ] Update README with quickstart and examples

## Status
Starting Phase 1 implementation.
