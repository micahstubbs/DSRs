# Feature Gap Analysis: Python DSPy vs DSRs (Rust)

**Date:** 2026-02-10
**Purpose:** Identify all features present in Python DSPy that have not yet been rewritten into DSRs

---

## 1. Summary

DSRs has successfully implemented the core architecture and several key features of Python DSPy. However, significant gaps remain in modules, optimizers, retrieval integrations, assertions/refinement, adapters, streaming/async patterns, multimodal support, and several utility features. This document catalogs every identified gap.

---

## 2. Module Gaps

### 2.1 Missing Modules

| Python DSPy Module | Status in DSRs | Priority |
|---|---|---|
| `dspy.ChainOfThought` | **IMPLEMENTED** - `ChainOfThought<S>` wraps Predict with CoT instruction | ~~High~~ Done |
| `dspy.ProgramOfThought` | **MISSING** - No code-execution-based reasoning module | Medium |
| `dspy.ReAct` | **IMPLEMENTED** - `ReAct` module with tool calling and thought/action/observation loop | ~~High~~ Done |
| `dspy.MultiChainComparison` | **MISSING** - No multi-chain comparison module | Medium |
| `dspy.RLM` (Recursive Language Model) | **MISSING** - No recursive context exploration | Low |
| `dspy.CodeAct` | **MISSING** - No code action module | Medium |
| `dspy.Reasoning` | **MISSING** - No native reasoning model support | Low |
| `dspy.Parallel` | **PARTIAL** - `Module::batch()` provides concurrent execution but no `Parallel` module for composing different modules concurrently | Medium |
| `dspy.BestOfN` | **IMPLEMENTED** - `BestOfN<S>` with metric scoring and builder pattern | ~~High~~ Done |
| `dspy.Refine` | **IMPLEMENTED** - `Refine<S>` with reward function, threshold, and feedback | ~~High~~ Done |
| `dspy.Ensemble` | **IMPLEMENTED** - `Ensemble` with MajorityVote, BestScore, Custom reduce strategies | ~~Medium~~ Done |
| `dspy.Retrieve` | **IMPLEMENTED** - `Retrieve` module with `RetrieverBackend` trait and `InMemoryRetriever` | ~~Medium~~ Done |

### 2.2 Existing Modules (Implemented)

| Feature | DSRs Status |
|---|---|
| `Predict` (basic predictor) | Fully implemented as `Predict<S>` |
| Module trait (forward, batch) | Fully implemented |
| Typed signatures | Fully implemented via `#[derive(Signature)]` |
| Demo/few-shot management | Implemented on `Predict<S>` and `PredictBuilder` |
| Tool integration | Implemented via `ToolDyn` on Predict |
| Legacy untyped path | Implemented via `LegacyPredict` |

---

## 3. Optimizer Gaps

### 3.1 Missing Optimizers

| Python DSPy Optimizer | Status in DSRs | Priority |
|---|---|---|
| `LabeledFewShot` | **IMPLEMENTED** - `LabeledFewShot` optimizer with configurable k | ~~High~~ Done |
| `BootstrapFewShot` | **IMPLEMENTED** - `BootstrapFewShot` with trace-based bootstrapping | ~~High~~ Done |
| `BootstrapFewShotWithRandomSearch` | **IMPLEMENTED** - `BootstrapRS` with random search over bootstrapped sets | ~~High~~ Done |
| `BootstrapFewShotWithOptuna` | **MISSING** - No Bayesian optimization for demo selection | Medium |
| `KNNFewShot` | **MISSING** - No nearest-neighbor demo selection | Low |
| `SIMBA` | **MISSING** - No stochastic introspective mini-batch optimizer | Medium |
| `BootstrapFinetune` | **MISSING** - No fine-tuning optimizer | Low |
| `BetterTogether` | **MISSING** - No optimizer composition | Low |

### 3.2 Existing Optimizers (Implemented)

| Optimizer | DSRs Status |
|---|---|
| `COPRO` | Implemented |
| `MIPROv2` | Implemented |
| `GEPA` | Implemented with Pareto frontier |
| Pareto utilities | Implemented |
| Optimizer trait | Implemented |

---

## 4. Evaluation Gaps

### 4.1 Missing Evaluation Features

| Python DSPy Feature | Status in DSRs | Priority |
|---|---|---|
| `SemanticF1` built-in metric | **MISSING** | Medium |
| LLM-as-judge metrics | **MISSING** - No built-in LLM judge metric (GEPA has judge but not as reusable metric) | Medium |
| `dspy.Evaluate` class with display_table | **PARTIAL** - `Evaluator` trait exists but no display_table or detailed reporting | Low |
| Trace-aware metrics (`trace` parameter) | **MISSING** - Metrics don't receive trace context | Medium |

### 4.2 Existing Evaluation (Implemented)

| Feature | DSRs Status |
|---|---|
| Evaluator trait | Implemented |
| Metric function (f32 scoring) | Implemented |
| Batched evaluation | Implemented with concurrency |
| FeedbackMetric | Implemented |
| ExecutionTrace | Implemented |
| Feedback helpers (retrieval, classification, similarity, code pipeline, multi-objective) | Implemented |

---

## 5. Assertion / Constraint Gaps

### 5.1 ~~Missing~~ Assertion Features (Now Implemented)

| Python DSPy Feature | Status in DSRs | Priority |
|---|---|---|
| `dspy.Assert` (runtime hard constraint with backtracking) | **IMPLEMENTED** - `RuntimeAssert<S>` with constraint checking and retry | ~~High~~ Done |
| `dspy.Suggest` (runtime soft constraint with feedback) | **IMPLEMENTED** - `RuntimeSuggest<S>` with soft constraint logging | ~~Medium~~ Done |
| Backtracking handler | **IMPLEMENTED** - Built into `RuntimeAssert` with configurable max_retries | ~~High~~ Done |

### 5.2 Existing Constraint Support

| Feature | DSRs Status |
|---|---|
| `#[check("expr", label="name")]` (parse-time soft) | Implemented |
| `#[assert("expr")]` (parse-time hard) | Implemented |
| Constraint expression evaluation (Jinja subset) | Implemented via BAML |

---

## 6. Adapter Gaps

### 6.1 Missing Adapters

| Python DSPy Adapter | Status in DSRs | Priority |
|---|---|---|
| `JSONAdapter` | **MISSING** | Medium |
| `XMLAdapter` | **MISSING** | Low |
| Custom adapter interface | **PARTIAL** - `Adapter` trait exists but only `ChatAdapter` implements it | Low |

### 6.2 Existing Adapters

| Feature | DSRs Status |
|---|---|
| ChatAdapter (default) | Fully implemented with typed and legacy paths |
| Adapter trait | Implemented |

---

## 7. Streaming & Async Gaps

| Python DSPy Feature | Status in DSRs | Priority |
|---|---|---|
| `dspy.streamify()` | **MISSING** - No streaming response support | Medium |
| `dspy.asyncify()` | **N/A** - DSRs is async-first; all calls are already async | N/A |
| Streaming token-by-token output | **MISSING** | Medium |

---

## 8. Retrieval Model Gaps

| Python DSPy RM | Status in DSRs | Priority |
|---|---|---|
| ColBERTv2 | **MISSING** | Medium |
| Pinecone | **MISSING** | Low |
| Weaviate | **MISSING** | Low |
| Chroma | **MISSING** | Low |
| Qdrant | **MISSING** | Low |
| Milvus | **MISSING** | Low |
| Faiss | **MISSING** | Low |
| Snowflake Cortex | **MISSING** | Low |
| Generic Retrieve module | **MISSING** | Medium |
| Custom retriever interface | **MISSING** | Medium |

---

## 9. Data Handling Gaps

| Python DSPy Feature | Status in DSRs | Priority |
|---|---|---|
| `Example.with_inputs()` | **IMPLEMENTED** via `set_input_keys` | N/A |
| HuggingFace dataset loading | **IMPLEMENTED** via `DataLoader::load_hf` | N/A |
| Dataset splitting (train/dev/test) | **MISSING** - No built-in dataset splitting utility | Low |

---

## 10. Save/Load Gaps

| Python DSPy Feature | Status in DSRs | Priority |
|---|---|---|
| `module.save(path)` (JSON) | **IMPLEMENTED** - `Saveable` trait with JSON serialization | ~~High~~ Done |
| `module.load(path)` (JSON) | **IMPLEMENTED** - `Saveable` trait with JSON deserialization | ~~High~~ Done |
| Pickle-based save/load | **N/A** - Not applicable to Rust | N/A |
| Save/restore optimized state | **IMPLEMENTED** - `ModuleState` / `PredictorState` / `DemoState` | ~~High~~ Done |

---

## 11. Multimodal Gaps

| Python DSPy Feature | Status in DSRs | Priority |
|---|---|---|
| `dspy.Image` type | **MISSING** | Low |
| Image input in signatures | **MISSING** | Low |
| Multimodal LM support | **MISSING** | Low |

---

## 12. Utility & Configuration Gaps

| Python DSPy Feature | Status in DSRs | Priority |
|---|---|---|
| `dspy.configure()` | **IMPLEMENTED** as `configure(lm, adapter)` | N/A |
| `dspy.context()` context manager | **MISSING** - No scoped LM override | Medium |
| `dspy.inspect_history(n)` | **MISSING** - No LM call history inspection | Low |
| Token usage tracking (`track_usage`) | **PARTIAL** - LmUsage tracked per-call but no global aggregation | Medium |
| Inline signature strings (`"question -> answer"`) | **PARTIAL** - `sign!` macro exists but limited | Low |
| `dspy.settings` global state | **IMPLEMENTED** as `GLOBAL_SETTINGS` | N/A |

---

## 13. LM Provider Gaps

| Provider | Python DSPy | DSRs | Gap |
|---|---|---|---|
| OpenAI | Yes | Yes | None |
| Anthropic | Yes | Yes | None |
| Cohere | Yes | Yes | None |
| Google/Gemini | Yes | Yes | None |
| Groq | Yes | Yes | None |
| Together AI | Yes | Partial (OpenAI-compat) | Minor |
| Anyscale | Yes | Partial (OpenAI-compat) | Minor |
| Ollama | Yes | Yes (local) | None |
| vLLM | Yes | Yes (local) | None |
| Databricks | Yes | Missing | Low |
| NVIDIA NIM | Yes | Missing | Low |
| AWS Bedrock | Yes | Missing | Low |
| Azure OpenAI | Yes | Missing | Low |
| HuggingFace TGI | Yes | Missing | Low |
| xAI (Grok) | Yes | Yes | None |
| DeepSeek | Yes | Yes | None |
| Perplexity | Yes | Yes | None |

---

## 14. Priority Summary

### Critical (Must implement for feature parity) - ALL DONE

1. ~~**ChainOfThought module**~~ - DONE: `ChainOfThought<S>`
2. ~~**ReAct module**~~ - DONE: `ReAct`
3. ~~**BestOfN module**~~ - DONE: `BestOfN<S>`
4. ~~**Refine module**~~ - DONE: `Refine<S>`
5. ~~**LabeledFewShot optimizer**~~ - DONE: `LabeledFewShot`
6. ~~**BootstrapFewShot optimizer**~~ - DONE: `BootstrapFewShot`
7. ~~**BootstrapFewShotWithRandomSearch optimizer**~~ - DONE: `BootstrapRS`
8. ~~**Module save/load**~~ - DONE: `Saveable` trait
9. ~~**Runtime assertions with backtracking**~~ - DONE: `RuntimeAssert<S>` / `RuntimeSuggest<S>`

### Important (Should implement) - PARTIALLY DONE

10. **ProgramOfThought module** - Code-based reasoning
11. **MultiChainComparison module** - Multi-chain selection
12. **CodeAct module** - Code action execution
13. ~~**Ensemble module**~~ - DONE: `Ensemble` with reduce strategies
14. ~~**Retrieve module**~~ - DONE: `Retrieve` with `RetrieverBackend` trait
15. **SIMBA optimizer** - Stochastic introspective optimization
16. **BootstrapFewShotWithOptuna optimizer** - Bayesian demo selection
17. **Parallel module** - Multi-module concurrent execution
18. **Scoped LM context** - Per-call LM override
19. **Streaming support** - Token-by-token output
20. **JSONAdapter / XMLAdapter** - Alternative prompt formats
21. **SemanticF1 metric** - Built-in RAG metric
22. **LLM-as-judge reusable metric** - General judge metric
23. **Global token usage tracking** - Aggregate usage monitoring
24. **Trace-aware metrics** - Metrics with trace context
25. **Dataset splitting** - Train/dev/test splits

### Nice to Have (Lower priority)

26. **RLM module** - Recursive language model
27. **Reasoning module** - Native reasoning model support
28. **KNNFewShot optimizer** - KNN demo selection
29. **BootstrapFinetune optimizer** - Fine-tuning
30. **BetterTogether optimizer** - Optimizer composition
31. **Multimodal/Image support** - Image inputs
32. **Inspect history** - LM call history
33. **Additional retrieval backends** - Pinecone, Weaviate, etc.

---

*End of gap analysis.*
