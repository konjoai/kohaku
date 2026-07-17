# Kōhaku Repository Overview

**Generated:** 2026-07-17

---

## 📊 Current State Summary

| Item | Status | Details |
|------|--------|---------|
| **Project** | 🟢 Ready to build | Vision clear, standards documented, no code yet |
| **Rust Setup** | 🟢 Complete | Cargo.toml configured, empty src/ and tests/ |
| **Python Setup** | 🟡 Pending | PyO3 integration planned for Phase 2 |
| **Documentation** | 🟢 Complete | README, CLAUDE.md, AGENTS.md, now ROADMAP.md |
| **Governance** | 🟢 Locked | Konjo philosophy (beauty, fighting spirit, efficiency) in place |

---

## 🎯 Project Summary

**Kōhaku** is a neural episodic memory system for LLMs built on hyperdimensional computing (HDC).

- **Core:** Rust HDC engine (hypervector ops, associative memory, similarity search)
- **Interface:** Python bindings via PyO3 (drop-in memory layer for any LLM)
- **Philosophy:** Extremely efficient, production-grade, novel architecture
- **Vision:** Give models true memory — not RAG, not summaries, but learned, retrievable episodic recall

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                  Python API Layer                        │
│              (PyO3 bindings, Memory class)               │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                  Rust Core Engine                        │
│  ┌──────────────────┐  ┌──────────────────┐             │
│  │  memory.rs       │  │  store.rs        │             │
│  │ ─────────────    │  │ ─────────────    │             │
│  │ • Hypervector   │  │ • Persistence   │             │
│  │ • bind()        │  │ • Serialize     │             │
│  │ • bundle()      │  │ • Load/Save     │             │
│  │ • similarity()  │  │ • Concurrent    │             │
│  │ • Memory (assoc)│  │   access        │             │
│  └──────────────────┘  └──────────────────┘             │
└─────────────────────────────────────────────────────────┘
```

---

## 📋 Repository Structure

```
kohaku/
├── src/
│   ├── lib.rs              [TODO] Module organization, public API
│   ├── memory.rs           [TODO] HDC core (hypervectors, ops, query)
│   ├── store.rs            [TODO] Persistent storage
│   └── error.rs            [TODO] Error types
├── tests/
│   ├── unit_hdc.rs         [TODO] HDC correctness tests
│   ├── integration_store.rs [TODO] Store lifecycle tests
│   └── python/
│       └── test_memory.py  [TODO] Python API tests (Phase 2)
├── benches/
│   └── hdc_ops.rs          [TODO] Performance baselines (Phase 1)
├── docs/
│   └── planning/
│       └── ROADMAP.md      [✅] Implementation roadmap (detailed phases)
├── Cargo.toml              [✅] Package manifest, ready for deps
├── pyproject.toml          [TODO] Python package config (Phase 2)
├── README.md               [✅] Vision, quick-start, pitch
├── CLAUDE.md               [✅] Development standards (Konjo mode)
├── AGENTS.md               [✅] Development philosophy
├── .gitignore              [✅] Git config
└── OVERVIEW.md             [✅] This file (high-level summary)
```

---

## 🚀 Implementation Phases

### Phase 1: Core HDC Engine (1–2 weeks)
**What:** Build the Rust heart of Kōhaku
- Hypervector creation, binding, bundling
- Associative memory and similarity search
- Persistent storage (file-based KV)
- Full unit + integration test coverage
- Performance baselines (p50, p95, p99)

**Key Files to Create:**
- `src/memory.rs` — HDC operations and Memory struct
- `src/store.rs` — Persistence layer
- `src/error.rs` — Error handling
- `tests/unit_hdc.rs` — Test suite
- `tests/integration_store.rs` — Store tests
- `benches/hdc_ops.rs` — Benchmarks

**Success Criteria:**
- ✅ 100% test coverage (hard stop <95%)
- ✅ All tests passing
- ✅ Performance baselines recorded

---

### Phase 2: Python Bindings (1 week)
**What:** Expose Rust core to Python cleanly
- PyO3 integration
- `Memory` class (Python-friendly API)
- Type hints and stubs
- Python tests

**Key Files to Create/Modify:**
- `Cargo.toml` — Add PyO3 dependency
- `pyproject.toml` — New Python package config
- `src/lib.rs` — PyO3 exports
- `tests/python/test_memory.py` — Python tests
- `kohaku.pyi` — Type stubs

**Success Criteria:**
- ✅ Python quick-start works: `from kohaku import Memory; mem = Memory(); mem.store(...); mem.query(...)`
- ✅ Type hints complete
- ✅ Python tests passing

---

### Phase 3: Test Suite Completion (1 week)
**What:** Comprehensive testing (unit + integration + E2E)
- Edge cases, concurrent access, large-scale
- Full lifecycle tests
- Memory growth under load

**Success Criteria:**
- ✅ ≥95% coverage (hard stop)
- ✅ No performance regressions
- ✅ E2E tests passing

---

### Phase 4: Documentation & Release (3–5 days)
**What:** Polish and ship v0.1.0
- Architecture docs
- API reference
- Benchmark results
- CI/CD pipeline
- PyPI publish

**Deliverables:**
- `docs/ARCHITECTURE.md` — HDC design deep dive
- `docs/API.md` — Rust and Python API reference
- `docs/BENCHMARKS.md` — Performance baselines
- `CHANGELOG.md` — v0.1.0 release notes
- GitHub Actions workflow
- PyPI package published

---

## 🎯 Next Steps (Immediate)

### 1. Review Roadmap
**Action:** Read `/Users/wscholl/kohaku/docs/planning/ROADMAP.md`
- **Why:** Detailed breakdown of every phase, step, and decision
- **Output:** Confirm Phase 1 strategy (HDC ops, dimension=10k, element=i8, bincode persistence)

### 2. Approve Phase 1 Architecture
**Decisions to Confirm:**
- Hypervector dimension: **10,000** (balanced for LLM use)
- Element type: **i8** (signed byte, L1-cache friendly)
- Binding: **Element-wise multiply** (reversible, fast)
- Bundling: **Element-wise add with saturation** (preserves similarity)
- Similarity: **Cosine distance** (normalized, fast)
- Storage: **Bincode** (compact) with JSON fallback
- Test framework: **Rust's built-in `#[test]`** + `criterion` for benchmarks

### 3. Kick Off Phase 1 Step 1.1
**Task:** Create `src/lib.rs` with module organization
```rust
mod memory;
mod store;
mod error;

pub use memory::{Hypervector, Memory};
pub use store::Store;
pub use error::{Error, Result};
```

**Then:** Move to Step 1.2 (Hypervector & HDC ops)

### 4. Establish Git Workflow
**Standard:** Follow Conventional Commits format
```
type(scope): description

Example:
  feat(memory): add hypervector binding operation
  test(hdc): add numerical correctness tests
  refactor(store): optimize serialization
```

---

## 🔐 Hard Stops (Do Not Bypass)

1. **No commits** with failing tests
2. **No merges** without ≥95% coverage
3. **No Phase 2** until Phase 1 passing
4. **No release** without benchmarks + docs
5. **No apologies** — analyze and fix root causes

---

## 📚 Standards & Philosophy

**Konjo Mode** governs all work:
- **根性 (Drive):** Relentless, bold, never settle for "standard way"
- **ቆንጆ (Beauty):** Elegant, graceful, well-crafted code
- **康宙 (Health):** Efficient, lean, no waste

**Key Rules:**
- Extreme efficiency mandatory (CPU, RAM, latency)
- All code production-grade at all times
- 100% test coverage is the floor
- Novel architectures encouraged — no hallucinated APIs
- Push back boldly if something is suboptimal

See `CLAUDE.md` and `AGENTS.md` for full details.

---

## ✅ Decision Checkpoints

- [ ] **Review** `docs/planning/ROADMAP.md` — Detailed phases and decisions
- [ ] **Confirm** Phase 1 architecture (dimension, element type, ops, storage)
- [ ] **Approve** test strategy and coverage target (≥95%)
- [ ] **Go** — Begin Phase 1 Step 1.1 (lib.rs skeleton)

---

## 📞 Questions?

- **Architecture questions:** See `ROADMAP.md` (Phase 1 breakdown)
- **Development standards:** See `CLAUDE.md` + `AGENTS.md`
- **Quick-start:** See `README.md`
- **Current work:** See `docs/planning/ROADMAP.md` (detailed phasing)
