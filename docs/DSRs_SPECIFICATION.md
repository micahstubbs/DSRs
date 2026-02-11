# DSRs (DSPy Rust) - Formal Specification

**Version:** 0.7.3
**Date:** 2026-02-10
**Status:** Living Document

---

## 1. Introduction

### 1.1 Purpose

DSRs is a ground-up rewrite of the Python DSPy framework in Rust. It provides a programming model for building applications powered by Language Models (LMs) where the system programmatically optimizes prompts and weights, rather than relying on hand-crafted prompt engineering.

### 1.2 Design Philosophy

1. **Type Safety First**: Rust's type system enforces correct-by-construction LM pipelines. Signatures are defined as Rust structs with `#[input]` and `#[output]` field markers.
2. **Zero-Cost Abstractions**: Trait-based polymorphism and monomorphization eliminate runtime dispatch overhead for the typed path.
3. **Async Concurrency**: All LM interactions are async via `tokio`, enabling efficient concurrent batch processing and pipeline execution.
4. **Robust Parsing**: BAML's jsonish parser replaces `serde_json::from_str`, handling malformed JSON, markdown fences, and type coercion from LLM outputs.
5. **Optimizer Compatibility**: An internal `BamlValue` interchange layer allows optimizers to work generically across all signature types.

### 1.3 Scope

This document specifies the complete API surface, architecture, and behavior of DSRs version 0.7.3, including the typed signature system, predictor mechanics, evaluation framework, optimization algorithms, tracing DAG, and data handling.

---

## 2. Architecture

### 2.1 Workspace Structure

DSRs is organized as a Cargo workspace with the following crates:

| Crate | Purpose |
|-------|---------|
| `dspy-rs` | Main library crate; re-exports all public APIs |
| `dsrs-macros` | Procedural macros (`#[derive(Signature)]`, `#[derive(Optimizable)]`) |
| `bamltype` | BAML type system bridge (`BamlType` trait, type IR, conversion) |
| `bamltype-derive` | Derive macro for `#[derive(BamlType)]` |
| `vendor/baml/*` | Vendored BAML crates (jsonish parser, Jinja templates, type IR definitions) |

### 2.2 Module Organization (dspy-rs)

```
dspy-rs/src/
├── lib.rs          # Re-exports, legacy macros (example!, prediction!, field!, sign!)
├── adapter/        # LM communication adapters
│   ├── mod.rs      # Adapter trait definition
│   └── chat.rs     # ChatAdapter implementation
├── core/           # Core abstractions
│   ├── mod.rs      # Module re-exports
│   ├── call_result.rs  # CallResult<O>, FieldMeta, ConstraintResult
│   ├── errors.rs       # PredictError, ParseError, ConversionError, LmError
│   ├── lm/             # Language model client
│   │   ├── mod.rs      # LM struct, LMResponse, DummyLM
│   │   ├── chat.rs     # Message, Chat types
│   │   ├── client_registry.rs  # LMClient enum (OpenAI, Anthropic, etc.)
│   │   └── usage.rs    # LmUsage tracking
│   ├── module.rs       # Module and Optimizable traits
│   ├── settings.rs     # Global settings (GLOBAL_SETTINGS)
│   ├── signature.rs    # Signature, MetaSignature traits; FieldSpec, ConstraintSpec
│   └── specials.rs     # Special types (History, ToolCall, NoTool)
├── data/           # Data structures
│   ├── mod.rs
│   ├── example.rs      # Example (HashMap-based input/output container)
│   ├── prediction.rs   # Prediction (HashMap-based output container)
│   ├── dataloader.rs   # DataLoader (JSON, CSV, Parquet, HuggingFace)
│   ├── serialize.rs    # JSONL serialization
│   └── utils.rs        # Utility functions
├── evaluate/       # Evaluation framework
│   ├── mod.rs
│   ├── evaluator.rs    # Evaluator trait
│   ├── feedback.rs     # FeedbackMetric, FeedbackEvaluator, ExecutionTrace
│   ├── feedback_helpers.rs  # Helper functions for common evaluation patterns
│   └── metrics.rs      # Metric utilities
├── optimizer/      # Optimization algorithms
│   ├── mod.rs          # Optimizer trait
│   ├── copro.rs        # COPRO optimizer
│   ├── mipro.rs        # MIPROv2 optimizer
│   ├── gepa.rs         # GEPA optimizer
│   └── pareto.rs       # Pareto frontier utilities
├── predictors/     # Predictor implementations
│   ├── mod.rs          # Predictor trait, DummyPredict
│   └── predict.rs      # Predict<S>, PredictBuilder, LegacyPredict
├── trace/          # Execution tracing and DAG
│   ├── mod.rs
│   ├── context.rs      # Task-local tracing context
│   ├── dag.rs          # Graph, Node, NodeType
│   ├── executor.rs     # Executor (replays traced graphs)
│   └── value.rs        # TrackedValue (lineage-preserving values)
└── utils/          # Utility modules
    ├── mod.rs
    ├── cache.rs        # ResponseCache (foyer-based hybrid cache)
    ├── serde_utils.rs  # JSON iteration helpers
    └── telemetry.rs    # Tracing subscriber initialization
```

---

## 3. Type System

### 3.1 BamlType Trait

The `BamlType` trait is the foundation of DSRs' type-safe LM interaction. It provides bidirectional conversion between Rust types and the internal `BamlValue` representation.

```rust
pub trait BamlType: Sized + Send + Sync {
    fn type_ir() -> TypeIR;
    fn to_baml_value(&self) -> BamlValue;
    fn try_from_baml_value(value: BamlValue) -> Result<Self, BamlConvertError>;
    fn type_name() -> &'static str;
}
```

**Built-in implementations**: `String`, `i8`..`i128`, `u8`..`u128`, `f32`, `f64`, `bool`, `Option<T>`, `Vec<T>`, `HashMap<String, T>`.

**Custom types**: Derive with `#[derive(BamlType)]` on structs (named fields only) and enums (unit or struct variants).

### 3.2 Signature Trait

The `Signature` trait defines a complete LM interaction contract:

```rust
pub trait Signature: Send + Sync + 'static {
    type Input: BamlType + Send + Sync;
    type Output: BamlType + Send + Sync;

    fn instruction() -> &'static str;
    fn input_fields() -> &'static [FieldSpec];
    fn output_fields() -> &'static [FieldSpec];
    fn output_format_content() -> &'static OutputFormatContent;
    fn from_parts(input: Self::Input, output: Self::Output) -> Self;
    fn into_parts(self) -> (Self::Input, Self::Output);
}
```

**Derive macro**: `#[derive(Signature)]` on a struct with `#[input]` and `#[output]` field markers generates:
- An `{Name}Input` struct containing only `#[input]` fields
- An `{Name}Output` struct (implicit) containing only `#[output]` fields
- Full `Signature` trait implementation
- `BamlType` implementations for all generated types

### 3.3 FieldSpec

Static metadata for each field in a signature:

```rust
pub struct FieldSpec {
    pub name: &'static str,        // LLM-facing name (or alias)
    pub rust_name: &'static str,   // Rust field name
    pub description: &'static str, // From docstring
    pub type_ir: fn() -> TypeIR,   // Type representation
    pub constraints: &'static [ConstraintSpec],
    pub format: Option<&'static str>,
}
```

### 3.4 Constraints

Two types of constraints can be applied to output fields:

1. **`#[check("expr", label = "name")]`**: Soft constraint. Failure produces metadata (flags) but not an error.
2. **`#[assert("expr")]`**: Hard constraint. Failure produces `ParseError::AssertFailed`.

Expressions use a Jinja subset with `this` referring to the field value.

---

## 4. Predictor System

### 4.1 Predict<S>

The primary predictor, generic over a `Signature` type `S`:

```rust
pub struct Predict<S: Signature> {
    tools: Vec<Arc<dyn ToolDyn>>,
    demos: Vec<S>,
    instruction_override: Option<String>,
}
```

**Key methods**:
- `new()` / `builder()`: Construction
- `call(input: S::Input) -> Result<S, PredictError>`: Typed prediction
- `call_with_meta(input: S::Input) -> Result<CallResult<S>, PredictError>`: Prediction with metadata

### 4.2 CallResult<O>

Rich result type providing access to output, raw response, usage, and per-field metadata:

```rust
pub struct CallResult<O> {
    pub output: O,
    pub raw_response: String,
    pub lm_usage: LmUsage,
    pub tool_calls: Vec<ToolCall>,
    pub tool_executions: Vec<String>,
    pub node_id: Option<usize>,
    fields: IndexMap<String, FieldMeta>,
}
```

### 4.3 PredictBuilder<S>

Builder pattern for configuring predictors with demos, tools, and instruction overrides.

### 4.4 LegacyPredict

Untyped predictor using `MetaSignature` trait objects for backward compatibility with the legacy API.

### 4.5 Prediction Flow

1. Format system message with BAML-rendered output schema
2. Format user message with typed input values
3. Include any demo examples as user/assistant message pairs
4. Call LM with formatted chat
5. Parse response using `[[ ## field ## ]]` marker protocol
6. Parse each field through BAML jsonish parser
7. Evaluate constraints (checks and asserts)
8. Construct typed output via `Signature::from_parts`

---

## 5. Language Model Client

### 5.1 LM Struct

```rust
pub struct LM {
    pub model: String,
    // Internal: client, temperature, max_tokens, cache, etc.
}
```

**Construction** via builder pattern with:
- `model(String)`: Model identifier (e.g., "gpt-4o-mini", "claude-3-sonnet")
- `base_url(String)`: Custom API endpoint for local/compatible models
- `temperature(f64)`, `max_tokens(u64)`: Generation parameters
- `build() -> Result<LM>`: Async construction (resolves provider)

### 5.2 Supported Providers

Via `LMClient` enum dispatch:
- **OpenAI**: GPT-4, GPT-4o, GPT-4o-mini, o1, etc.
- **Anthropic**: Claude 3 family
- **Cohere**: Command family
- **Google (Gemini)**: Gemini Pro, Flash
- **Groq**: LLaMA, Mixtral via Groq
- **Perplexity**: Perplexity models
- **xAI**: Grok models
- **DeepSeek**: DeepSeek models
- **OpenAI-compatible**: Any endpoint matching OpenAI API format
- **Local**: vLLM, Ollama, etc. via compatible endpoints

### 5.3 Response Caching

`ResponseCache` uses foyer for hybrid disk/memory caching of LM responses, keyed by model + prompt hash.

### 5.4 Global Configuration

```rust
pub fn configure(lm: LM, adapter: impl Adapter + 'static);
```

Sets the global `GLOBAL_SETTINGS` (RwLock-protected) used by all `Predict` instances.

---

## 6. Adapter System

### 6.1 Adapter Trait

```rust
pub trait Adapter: Send + Sync + 'static {
    async fn call(
        &self, lm: Arc<LM>, signature: &dyn MetaSignature,
        inputs: Example, tools: Vec<Arc<dyn ToolDyn>>
    ) -> Result<Prediction>;
}
```

### 6.2 ChatAdapter

The primary adapter implementing the `[[ ## field ## ]]` prompt protocol:

**Prompt format**:
```
[system message with field descriptions, output schema, instruction]
[demo user/assistant pairs]
[user message with input values]
```

**Typed methods**:
- `format_system_message_typed::<S>()`: Generates system prompt with BAML schema
- `format_user_message_typed::<S>(input)`: Formats typed input
- `format_demo_typed::<S>(demo)`: Formats demo as user/assistant pair
- `parse_response_typed::<S>(message)`: Parses response into typed output with metadata

**Response parsing**: Extracts fields using `[[ ## field_name ## ]]` markers, then passes each raw text through BAML's jsonish parser for type-safe deserialization.

---

## 7. Module System

### 7.1 Module Trait

```rust
pub trait Module: Send + Sync {
    async fn forward(&self, inputs: Example) -> Result<Prediction>;
    async fn forward_untyped(&self, input: BamlValue) -> Result<BamlValue, PredictError>;
    async fn batch(
        &self, inputs: Vec<Example>, max_concurrency: usize, display_progress: bool
    ) -> Result<Vec<Prediction>>;
}
```

- `forward`: Untyped forward pass (HashMap-based)
- `forward_untyped`: BamlValue-based for optimizer interchange
- `batch`: Concurrent execution with progress bar (via kdam)

### 7.2 Optimizable Trait

```rust
pub trait Optimizable {
    fn get_signature(&self) -> &dyn MetaSignature;
    fn parameters(&mut self) -> IndexMap<String, &mut dyn Optimizable>;
    fn update_signature_instruction(&mut self, instruction: String) -> Result<()>;
}
```

Exposes module parameters for optimizer manipulation. Derived via `#[derive(Optimizable)]` with `#[parameter]` field markers.

---

## 8. Evaluation Framework

### 8.1 Evaluator Trait

```rust
pub trait Evaluator: Module {
    const MAX_CONCURRENCY: usize = 32;
    const DISPLAY_PROGRESS: bool = true;

    async fn metric(&self, example: &Example, prediction: &Prediction) -> f32;
    async fn evaluate(&self, examples: Vec<Example>) -> f32;
}
```

`evaluate` runs batched predictions then computes average metric score with concurrent evaluation.

### 8.2 FeedbackMetric

Rich evaluation results with score, textual feedback, and structured metadata:

```rust
pub struct FeedbackMetric {
    pub score: f32,
    pub feedback: String,
    pub metadata: HashMap<String, Value>,
}
```

### 8.3 ExecutionTrace

Captures full execution context for reflection-based optimization:

```rust
pub struct ExecutionTrace {
    pub inputs: Example,
    pub outputs: Option<Prediction>,
    pub intermediate_steps: Vec<(String, Value)>,
    pub errors: Vec<String>,
    pub feedback: Option<FeedbackMetric>,
    pub metadata: HashMap<String, Value>,
}
```

### 8.4 Feedback Helpers

Pre-built evaluation functions:
- `retrieval_feedback`: Measures retrieval quality (precision, recall, F1, MRR)
- `code_pipeline_feedback`: Multi-stage code evaluation (parse, compile, test)
- `multi_objective_feedback`: Weighted multi-objective scoring
- `string_similarity_feedback`: Levenshtein, Jaccard, longest common subsequence
- `classification_feedback`: Precision, recall, F1 for classification tasks

---

## 9. Optimizers

### 9.1 Optimizer Trait

```rust
pub trait Optimizer {
    async fn compile<M>(&self, module: &mut M, trainset: Vec<Example>) -> Result<()>
    where
        M: Module + Optimizable + Evaluator;
}
```

### 9.2 COPRO (Collaborative Prompt Optimization)

Iterative prompt refinement using LLM-generated candidates:

**Configuration**:
- `breadth`: Number of candidate prompts per iteration
- `depth`: Number of refinement iterations

**Algorithm**:
1. Generate initial prompt candidates from task description
2. Evaluate each candidate on training set
3. Select best candidates and refine with LLM feedback
4. Repeat for `depth` iterations
5. Apply best-found instruction to module

### 9.3 MIPROv2 (Multi-prompt Instruction Proposal Optimizer v2)

Advanced LLM-guided optimization:

**Configuration**:
- `num_candidates`: Number of candidate prompts
- `num_trials`: Evaluation trials
- `minibatch_size`: Examples per evaluation
- `temperature`: Generation temperature

**Algorithm**:
1. Generate execution traces from training data
2. Select best traces by score
3. LLM generates candidate prompts using traces + prompting tips (15+ best practices)
4. LLM generates program descriptions for context
5. Evaluate candidates with minibatch sampling
6. Select and apply best prompt

**Key structures**:
- `Trace`: Input/output/score record
- `PromptCandidate`: Instruction + demo examples + score
- `PromptingTips`: Collection of prompt engineering best practices

### 9.4 GEPA (Genetic Evolutionary Prompt Algorithm)

Evolutionary optimization with LLM-as-judge evaluation:

**Configuration**:
- `population_size`, `num_generations`, `mutation_rate`, `crossover_rate`
- `num_objectives`: Multi-objective support
- `tournament_size`: Selection pressure
- Judge LM configuration

**Key structures**:
- `GEPACandidate`: Instruction + demos + scores + generation tracking
- `GEPAResult`: Final optimization results with Pareto frontier
- `ParetoFrontier`: Multi-objective dominance tracking

### 9.5 Pareto Frontier

Multi-objective optimization utilities:
- Dominance testing and frontier maintenance
- Coverage-proportional sampling
- Best-by-average selection
- Statistical summaries (hypervolume approximation, spread, crowding distance)

---

## 10. Tracing System

### 10.1 Overview

The tracing system captures execution flow as a Directed Acyclic Graph (DAG) for introspection, replay, and optimization.

### 10.2 Node Types

```rust
pub enum NodeType {
    Root,
    Predict { signature_name: String },
    Map { mapping: Vec<(String, (usize, String))> },
    Operator { name: String },
}
```

### 10.3 Graph

```rust
pub struct Graph {
    pub nodes: Vec<Node>,
}
```

Supports: add node, set output, get node, and full graph modification (split, remove, fuse, insert).

### 10.4 Executor

Replays captured graphs with new inputs:

```rust
pub struct Executor { graph: Graph }
impl Executor {
    pub fn new(graph: Graph) -> Self;
    pub async fn execute(&self, input: Example) -> Result<Vec<Prediction>>;
}
```

### 10.5 TrackedValue

Preserves data lineage across pipeline steps:

```rust
pub struct TrackedValue {
    pub value: Value,
    pub source: Option<(usize, String)>,  // (node_id, field_name)
}
```

### 10.6 Context

Task-local tracing context using `tokio::task_local`:
- `is_tracing()`: Check if tracing is active
- `record_node(...)`: Record a new node
- `record_output(...)`: Attach output to a node

---

## 11. Data Handling

### 11.1 Example

```rust
pub struct Example {
    pub data: HashMap<String, Value>,
    pub input_keys: Vec<String>,
    pub output_keys: Vec<String>,
    pub node_id: Option<usize>,
}
```

### 11.2 Prediction

```rust
pub struct Prediction {
    pub data: HashMap<String, Value>,
    pub lm_usage: LmUsage,
    pub node_id: Option<usize>,
}
```

### 11.3 DataLoader

Static methods for loading data from multiple formats:
- `load_json(path, input_keys, output_keys)`: JSON/JSONL files and URLs
- `load_csv(path, input_keys, output_keys, delimiter)`: CSV/TSV files
- `load_parquet(path, input_keys, output_keys)`: Parquet files
- `load_hf(repo, filename, split, input_keys, output_keys)`: HuggingFace Hub datasets
- `save_json(path, examples, lines)`: JSON/JSONL export
- `save_csv(path, examples, delimiter)`: CSV export

---

## 12. Error Handling

### 12.1 Error Hierarchy

```
PredictError
├── Lm { source: LmError }
├── Parse { source: ParseError, raw_response, lm_usage }
└── Conversion { source: ConversionError, parsed: BamlValue }
```

### 12.2 Error Classification

```rust
pub enum ErrorClass {
    BadRequest, NotFound, Forbidden, Temporary, BadResponse, Internal,
}
```

### 12.3 Retryability

- `LmError::Network`, `RateLimit`, `Timeout`, `InvalidResponse(5xx)`: Retryable
- `ParseError`: Retryable (different response might parse)
- `ConversionError`: Not retryable (type mismatch)

---

## 13. Macros

### 13.1 Derive Macros (dsrs-macros)

- `#[derive(Signature)]`: Generates typed signature from struct with `#[input]`/`#[output]` markers
- `#[derive(Optimizable)]`: Generates `Optimizable` impl with `#[parameter]` field markers
- `#[derive(BamlType)]` (bamltype-derive): Generates `BamlType` impl for custom structs/enums

### 13.2 Declarative Macros

- `example!`: Creates `Example` from key-value pairs (deprecated in favor of typed inputs)
- `prediction!`: Creates `Prediction` from key-value pairs (deprecated)
- `field!`: Creates field definitions for legacy signatures
- `sign!`: Creates inline signatures and returns `Predict` instance
- `hashmap!`: Convenience macro for `HashMap` creation

---

## 14. Dependencies

### 14.1 Runtime Dependencies

| Dependency | Purpose |
|-----------|---------|
| `tokio` | Async runtime |
| `reqwest` | HTTP client for LM APIs |
| `serde` / `serde_json` | Serialization |
| `indexmap` | Ordered maps |
| `rig-core` | LLM client abstraction |
| `foyer` | Hybrid disk/memory cache |
| `rayon` | CPU parallelism |
| `futures` | Async stream utilities |
| `thiserror` | Error type derivation |
| `anyhow` | Error propagation |
| `tracing` | Structured logging |
| `bon` | Builder pattern derivation |
| `facet` | Type introspection |
| `regex` | Response parsing |
| `rand` | Random sampling in optimizers |
| `kdam` | Progress bars |

### 14.2 Data Format Dependencies

| Dependency | Purpose |
|-----------|---------|
| `csv` | CSV loading/saving |
| `parquet` / `arrow` | Parquet file support |
| `hf-hub` | HuggingFace Hub dataset access |

---

## 15. Configuration & Environment

### 15.1 Environment Variables

- `OPENAI_API_KEY`: OpenAI API authentication
- `ANTHROPIC_API_KEY`: Anthropic API authentication
- `COHERE_API_KEY`: Cohere API authentication
- `GOOGLE_API_KEY`: Google/Gemini API authentication
- Provider-specific keys follow the pattern `{PROVIDER}_API_KEY`

### 15.2 Rust Edition & Toolchain

- **Edition**: 2024
- **Minimum Rust Version**: 1.70+
- **Workspace Resolver**: 3

---

*End of specification.*
