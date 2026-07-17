# Kōhaku Development Roadmap

> **Status:** Early-stage setup. Rust core and Python bindings planned.
>
> **Last Updated:** 2026-07-17
> **Next Review:** After Phase 1 (Core HDC Engine) completion

---

## 📍 Current State

| Component | Status | Notes |
|-----------|--------|-------|
| **Cargo.toml** | ✅ Configured | Package manifest ready, no deps yet |
| **src/** | 🔴 Empty | `lib.rs` and core modules pending |
| **tests/** | 🔴 Empty | Full test suite TBD |
| **README.md** | ✅ Complete | Vision and quick-start documented |
| **CLAUDE.md** | ✅ Complete | Konjo standards in place |
| **AGENTS.md** | ✅ Complete | Development philosophy documented |

---

## 🎯 Roadmap Overview

### Phase 1: Core HDC Engine (Rust)
**Goal:** Build the foundation — hypervector creation, binding, bundling, and similarity search.

**Deliverables:**
- `src/lib.rs` — module organization and public API
- `src/memory.rs` — HDC core: hypervectors, operations, associative memory
- `src/store.rs` — persistent storage (file-based, simple KV for MVP)
- `src/error.rs` — error types
- **Unit tests** in `tests/unit_hdc.rs` — hypervector ops, numerical correctness
- **Integration tests** in `tests/integration_store.rs` — store/retrieve lifecycle
- **Benchmarks** in `benches/hdc_ops.rs` — latency baseline (p50, p95, p99)

**Key Decisions:**
- **Hypervector dimension:** 10,000 (balanced density/memory for LLM use)
- **Element type:** `i8` (signed byte) — fits in L1 cache, supports integer ops
- **Binding operation:** Element-wise multiplication (fast, reversible)
- **Bundling operation:** Element-wise addition with saturation (preserves similarity)
- **Similarity metric:** Cosine distance (normalized, fast with i8)

**Estimation:** 1–2 weeks (HDC core is algorithmic; store is straightforward)

---

### Phase 2: Python Bindings via PyO3
**Goal:** Expose Rust HDC engine to Python with clean, Pythonic API.

**Deliverables:**
- `pyproject.toml` — PyO3 build config, Python package metadata
- `src/lib.rs` — Update with PyO3 exports (Memory, Store, Query classes)
- `src/py_bindings.rs` — PyO3 wrapper module (trait impls, error conversion)
- **Python tests** in `tests/python/test_memory.py` — quick-start flow, edge cases
- **Type stubs** in `kohaku.pyi` — IDE autocomplete and type hints

**Public Python API:**
```python
from kohaku import Memory

mem = Memory(dimension=10000)
mem.store(episode="User prefers Italian wine", metadata={"user": "alice"})
results = mem.query("What does the user like?", top_k=5)
# results: List[{"episode": str, "similarity": float, "metadata": dict}]
```

**Estimation:** 1 week (PyO3 is straightforward for simple type wrapping)

---

### Phase 3: Test Suite Completion
**Goal:** Achieve 100% test coverage with unit, integration, and E2E tests.

**Deliverables:**
- **Unit tests:**
  - HDC correctness: hypervector creation, binding, bundling
  - Edge cases: zero vectors, max/min saturation, dimension mismatch
  - Similarity: ordering invariance, commutativity
- **Integration tests:**
  - Store lifecycle: write → read → update → delete
  - Concurrent access safety
  - Persistence correctness (serialize/deserialize)
- **E2E tests:**
  - Full Python API flow: Memory → store → query → results
  - Large-scale (1000+ episodes)
  - Memory growth under load

**Test Coverage Target:** ≥95% (hard stops on <95%)

**Estimation:** 1 week

---

### Phase 4: Documentation & Release
**Goal:** Polish, document, and release v0.1.0.

**Deliverables:**
- **docs/:**
  - `ARCHITECTURE.md` — HDC design, data structures, algorithms
  - `API.md` — Rust and Python API reference
  - `BENCHMARKS.md` — Performance baselines (p50, p95, p99 latency/memory)
- **README updates:** Supported platforms, installation from PyPI
- **CHANGELOG.md** — v0.1.0 release notes
- **CI/CD:** GitHub Actions for test + benchmark on every commit

**Estimation:** 3–5 days

---

## 🔄 Parallel & Sequential Dependencies

```
Phase 1 (Core HDC)
    ↓ (blocks)
Phase 2 (Python Bindings)
    ↓ (depends on Py)
Phase 3 (Test Suite) — can start in parallel with Phase 2 (Rust tests first, Py tests after)
    ↓ (blocks)
Phase 4 (Docs & Release)
```

---

## 📋 Detailed Phase 1 Breakdown

### Step 1.1: Project Structure & lib.rs
**Deliverable:** `src/lib.rs` with module organization

```rust
// src/lib.rs
mod memory;
mod store;
mod error;

pub use memory::{Hypervector, Memory};
pub use store::Store;
pub use error::{Error, Result};
```

**Tests:** None yet (structure only)

---

### Step 1.2: Hypervector & Core HDC Ops
**Deliverable:** `src/memory.rs` with:
- `Hypervector` struct (dimension, elements: Vec<i8>)
- `bind(a: &Hypervector, b: &Hypervector) -> Hypervector` — element-wise multiply
- `bundle(vectors: &[Hypervector]) -> Hypervector` — element-wise add with saturation
- `similarity(a: &Hypervector, b: &Hypervector) -> f32` — cosine distance

**Tests in `tests/unit_hdc.rs`:**
- ✅ `test_hypervector_creation` — dimension check, zero-init
- ✅ `test_bind_commutativity` — bind(a, b) == bind(b, a)
- ✅ `test_bundle_commutativity` — bundle([a, b]) == bundle([b, a])
- ✅ `test_similarity_normalization` — cosine distance in [0, 1]
- ✅ `test_similarity_identity` — similarity(v, v) ≈ 1.0
- ✅ `test_similarity_orthogonal` — orthogonal vectors ≈ 0

**Numerical Precision:** All ops use i8; accumulation in i16/i32 (assert no overflow)

---

### Step 1.3: Associative Memory & Query
**Deliverable:** Update `src/memory.rs`:
- `Memory` struct (episodes: Vec<(Hypervector, String)>, metadata: HashMap)
- `store(episode: &str, metadata: Option<HashMap>) -> Result<()>`
- `query(query_vector: &Hypervector, top_k: usize) -> Vec<(String, f32)>` — returns top-k episodes sorted by similarity

**Tests in `tests/unit_hdc.rs`:**
- ✅ `test_memory_store_retrieve` — store → query returns same episode
- ✅ `test_query_top_k_ordering` — top_k results sorted by similarity descending
- ✅ `test_query_empty_memory` — empty memory returns empty results

---

### Step 1.4: Persistent Storage
**Deliverable:** `src/store.rs`:
- `Store` struct (path: PathBuf, memory: Memory)
- `Store::new(path: impl AsRef<Path>) -> Result<Self>` — loads existing or creates new
- `Store::save(&self) -> Result<()>` — serializes to disk (JSON or bincode)
- `Store::load(path: impl AsRef<Path>) -> Result<Self>` — deserializes from disk

**Format Decision:** Bincode (compact binary) for MVP, with JSON fallback for inspection

**Tests in `tests/integration_store.rs`:**
- ✅ `test_store_new_create` — creates file if missing
- ✅ `test_store_persist_and_load` — write → reload → same data
- ✅ `test_store_concurrent_read` — multiple readers don't corrupt

---

### Step 1.5: Benchmarks & Baselines
**Deliverable:** `benches/hdc_ops.rs`:
- Benchmark: hypervector creation (1M vectors)
- Benchmark: bind operation (1M pairs)
- Benchmark: bundle operation (100 vectors)
- Benchmark: similarity search (10k episodes, top-100)
- Benchmark: store persist (1k episodes)

**Report Format:** Save results to `benchmarks/results/2026-07-17_baseline.json`

```json
{
  "timestamp": "2026-07-17T00:00:00Z",
  "hardware": {
    "cpu": "Apple M1",
    "ram_gb": 16,
    "os": "macOS 14.5"
  },
  "benchmarks": {
    "hypervector_creation": {
      "p50_us": 0.5,
      "p95_us": 1.2,
      "p99_us": 2.1,
      "stddev_us": 0.3
    }
  }
}
```

---

## 📋 Detailed Phase 2 Breakdown

### Step 2.1: PyO3 Setup
**Deliverable:** Update `Cargo.toml`:
```toml
[dependencies]
pyo3 = { version = "0.20", features = ["extension-module", "abi3"] }
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"

[lib]
name = "kohaku"
crate-type = ["cdylib"]
```

**Deliverable:** Add `pyproject.toml`

---

### Step 2.2: Python Wrapper & Type Hints
**Deliverable:** `src/lib.rs` PyO3 exports:
```rust
#[pyclass]
pub struct Memory {
    inner: memory::Memory,
}

#[pymethods]
impl Memory {
    #[new]
    fn new(dimension: usize) -> Self { /* ... */ }
    
    fn store(&mut self, episode: &str, metadata: Option<PyDict>) -> PyResult<()> { /* ... */ }
    
    fn query(&self, query_text: &str, top_k: usize) -> PyResult<Vec<PyDict>> { /* ... */ }
}

#[pymodule]
fn kohaku(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<Memory>()?;
    Ok(())
}
```

**Deliverable:** Type stubs `kohaku.pyi`

---

### Step 2.3: Python Integration Tests
**Deliverable:** `tests/python/test_memory.py`

```python
from kohaku import Memory

def test_quick_start():
    mem = Memory(dimension=10000)
    mem.store("User prefers Italian wine")
    results = mem.query("What does the user like?", top_k=5)
    assert len(results) > 0
    assert results[0]["similarity"] > 0.7  # high similarity expected
```

---

## ✅ Success Criteria

| Phase | Done When |
|-------|-----------|
| **1** | All unit + integration tests pass, benchmarks established, 100% coverage |
| **2** | Python quick-start works, type hints complete, Python tests pass |
| **3** | E2E tests pass, coverage ≥95%, no performance regressions |
| **4** | Release tagged, PyPI package published, docs complete |

---

## 🚨 Hard Stops

- **No commits** with failing tests
- **No merges** without ≥95% test coverage
- **No Phase 2** until Phase 1 tests pass
- **No Phase 3** without Phase 2 integration
- **No release** without full benchmarks + documentation

---

## 🔮 Future (Post-v0.1.0)

- **Persistence improvements:** SQLite backend, cloud sync
- **Advanced ops:** Bundled hypervector algebra, hierarchical memory
- **Performance:** SIMD optimization, GPU acceleration
- **Ecosystem:** LangChain integration, LLM agent frameworks
- **Research:** Novel binding operations, multi-resolution memory
