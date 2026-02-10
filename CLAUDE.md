# CLAUDE.md - DSRs Project Guide

## Project Overview

DSRs (DSPy Rust) is a ground-up rewrite of the Python DSPy framework in Rust for building high-performance LM-powered applications. It is NOT a port; it leverages Rust's type system, memory safety, and async concurrency.

## Repository Structure

```
DSRs/
├── Cargo.toml              # Workspace root (resolver = "3")
├── crates/
│   ├── dspy-rs/            # Main library crate (pub as dspy-rs on crates.io)
│   │   ├── src/
│   │   │   ├── lib.rs      # Re-exports, macros (example!, prediction!, field!, sign!)
│   │   │   ├── adapter/    # LM adapters (ChatAdapter)
│   │   │   ├── core/       # Core abstractions (LM, Module, Signature, errors)
│   │   │   ├── data/       # Data structures (Example, Prediction, DataLoader)
│   │   │   ├── evaluate/   # Evaluation framework (Evaluator trait, metrics, feedback)
│   │   │   ├── optimizer/  # Optimizers (LabeledFewShot, BootstrapFewShot, BootstrapRS, COPRO, MIPROv2, GEPA, Pareto)
│   │   │   ├── predictors/ # Predict, ChainOfThought, ReAct, BestOfN, Refine, Ensemble, Retrieve
│   │   │   ├── trace/      # DAG tracing system (context, dag, executor, value)
│   │   │   └── utils/      # Utilities (init_tracing)
│   │   └── examples/       # Runnable examples (01-simple through 12-tracing)
│   ├── dsrs-macros/        # Proc macro crate (#[derive(Signature)], #[derive(Optimizable)])
│   ├── bamltype/           # BAML type system bridge (BamlType trait, jsonish parser)
│   └── bamltype-derive/    # Derive macro for BamlType
├── vendor/baml/            # Vendored BAML crates (jsonish parser, type IR, jinja)
├── docs/                   # Documentation site (Mintlify format)
└── CURRENT_SPEC.md         # Active specification for BAML integration
```

## Build & Test Commands

```bash
# Build everything
cargo build

# Run all tests
cargo test

# Run tests for a specific crate
cargo test -p dspy-rs

# Run a specific test
cargo test test_name

# Run examples (require API keys)
cargo run -p dspy-rs --example 01-simple

# Check formatting
cargo fmt -- --check

# Run clippy
cargo clippy -- -D warnings

# Build docs
cargo doc --no-deps
```

## Key Architectural Patterns

### Typed Signature System
- `#[derive(Signature)]` generates `Input` and `Output` types plus the `Signature` trait impl
- `Predict<S>` is generic over the signature type
- `call(input) -> Result<S, PredictError>` for typed usage
- `call_with_meta(input) -> Result<CallResult<S>, PredictError>` for metadata access

### BAML Integration
- `BamlType` trait for type-safe serialization/deserialization with LLMs
- `#[derive(BamlType)]` for custom structs and enums
- jsonish parser handles malformed JSON, markdown fences, type coercion
- `OutputFormatContent` renders schema in prompts

### Module System
- `Module` trait: `forward(Example) -> Result<Prediction>` (untyped)
- `Module::forward_untyped(BamlValue) -> Result<BamlValue>` (for optimizers)
- `Optimizable` trait: exposes parameters for optimizer manipulation
- `Evaluator` trait: `metric(example, prediction) -> f32` with batched evaluation
- Module trait is NOT dyn-compatible (uses async fn in trait)
- `BoxModule` closure type in ensemble for dynamic dispatch

### Predictors / Modules
- `Predict<S>`: Core typed predictor with `call()` and `call_with_meta()`
- `ChainOfThought<S>`: Wraps Predict with step-by-step reasoning instruction
- `BestOfN<S>`: Generates N candidates, selects highest-scoring via metric
- `Refine<S>`: Iterative refinement with reward function and threshold
- `ReAct`: Reasoning+Acting agent loop with tool calling
- `Ensemble`: Multi-module voting/selection (MajorityVote, BestScore, Custom)
- `Retrieve`: Retrieval-augmented generation with pluggable backends
- `RuntimeAssert<S>`: Hard constraints with backtracking retry
- `RuntimeSuggest<S>`: Soft constraints with warning logging
- `Saveable`: Module state persistence (save/load to JSON)

### Optimizers
- `LabeledFewShot`: Direct labeled demo selection (no LM calls)
- `BootstrapFewShot`: Trace-based demo bootstrapping
- `BootstrapRS`: Random search over bootstrapped demo sets
- `COPRO`: Iterative prompt refinement
- `MIPROv2`: LLM-guided multi-prompt instruction proposal
- `GEPA`: Genetic evolutionary prompt algorithm with LLM-as-judge
- `Pareto`: Multi-objective optimization utilities

### Global Configuration
- `configure(lm, adapter)` sets `GLOBAL_SETTINGS` (RwLock)
- `LM` is the language model client (OpenAI-compatible API)
- `ChatAdapter` formats prompts using `[[ ## field ## ]]` protocol

### Tracing
- `trace::trace(|| async { ... })` captures execution DAG
- `Executor` replays captured graphs with new inputs
- Tracked values preserve data lineage across pipeline steps

## Dependencies of Note

- `bamltype` / `vendor/baml`: BAML type system and jsonish parser
- `rig-core`: LLM client abstraction (from git)
- `foyer`: Hybrid disk/memory cache
- `facet`: Schema/type introspection
- `tokio`: Async runtime
- `rayon`: CPU parallelism
- `bon`: Builder pattern derive

## Edition & MSRV

- Rust edition 2024
- Requires Rust 1.70+

## Testing Notes

- Many examples and integration tests require API keys (OPENAI_API_KEY, etc.)
- Unit tests that don't call external APIs can be run without keys
- Use `cargo test` for the safe subset
- The `parquet` feature is needed for some optimizer examples

## Code Style

- Idiomatic Rust: Result types, trait-based polymorphism, derive macros
- Async-first with tokio
- Structured logging via `tracing` crate
- Builder patterns via `bon` crate
- Error types via `thiserror`
