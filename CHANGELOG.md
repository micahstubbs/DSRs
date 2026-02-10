# Changelog

All notable changes to DSRs (DSPy Rust) are documented in this file.

## [Unreleased] - Feature Parity Branch

Branch: `claude/dspy-rust-feature-parity-G4hUn`

### New Modules

- **ChainOfThought\<S\>** - Step-by-step reasoning predictor that wraps `Predict<S>` with a CoT instruction prefix. Automatically generates "Think step by step..." guidance before the signature's declared outputs. Supports builder pattern with custom instruction, demos, and tools.

- **BestOfN\<S\>** - Generates N candidate outputs and selects the highest-scoring one via a user-supplied metric function. Defaults to N=3. Both the typed `call()` path and untyped `Module::forward()` path correctly run all N candidates with scoring.

- **Refine\<S\>** - Iterative refinement predictor that re-runs the module with accumulated feedback until a quality threshold is met or the retry budget is exhausted. Supports custom reward functions, feedback functions, and configurable thresholds.

- **ReAct** - Reasoning+Acting agent module implementing the ReAct loop: Think → Act (tool call) → Observe → Repeat. Tracks full trajectory of thought/action/observation steps. Parses `[[ ## field ## ]]` output protocol for structured responses.

- **Ensemble** - Multi-module voting/selection. Uses `BoxModule` closure type (since Module trait is not dyn-compatible). Supports three reduce strategies: `MajorityVote`, `BestScore`, and `Custom`. Runs programs concurrently with configurable max concurrency.

- **Retrieve** - Retrieval-augmented generation module with pluggable `RetrieverBackend` trait. Ships with `InMemoryRetriever` for testing (word-overlap scoring). Returns passages, passages_text, and context fields.

### New Utilities

- **RuntimeAssert\<S\>** - Hard runtime constraints with backtracking retry. When constraints fail, creates a new predictor with constraint failure feedback injected into the instruction, giving the LM context to correct its output. Configurable max retries.

- **RuntimeSuggest\<S\>** - Soft runtime constraints that log warnings but don't trigger backtracking. Non-blocking constraint checking for advisory feedback.

- **Saveable trait** - Module state persistence via `ModuleState`, `PredictorState`, and `DemoState`. Serialize/deserialize optimized module state to/from JSON files. Supports save/load to file paths and to/from JSON strings.

### New Optimizers

- **LabeledFewShot** - The simplest optimizer: selects k random examples from the trainset and sets them as few-shot demonstrations. No LM calls required. Supports deterministic sampling via optional seed.

- **BootstrapFewShot** - Trace-based demo bootstrapping. Runs the module on training examples, scores each prediction with the metric, and keeps the highest-scoring input/output pairs as demonstrations. Supports multiple bootstrapping rounds and configurable score thresholds.

- **BootstrapRS (BootstrapFewShotWithRandomSearch)** - Random search over bootstrapped demo sets. Runs `BootstrapFewShot` multiple times with different random seeds, evaluates each candidate program, and selects the best-performing one. Configurable number of candidate programs.

### Test Coverage

- **62 lib tests** - Unit tests for all new modules (ChainOfThought, BestOfN, Refine, ReAct, Ensemble, Retrieve, RuntimeAssert, Saveable) and all new optimizers (LabeledFewShot, BootstrapFewShot, BootstrapRS).

- **106 core integration tests** (`core_tests.rs`) - Comprehensive coverage of PredictError, ParseError, ConversionError, LmError, Message, Chat, LmUsage, ConstraintKind, Example, and Prediction.

- **104 evaluate/data integration tests** (`evaluate_data_tests.rs`) - Coverage of FeedbackMetric, ExecutionTrace, string_similarity, classification feedback, retrieval feedback, multi_objective helpers, Graph, TrackedValue, DataLoader, and serialization roundtrips.

- **Total: 272 tests**, all passing.

### Performance Optimizations

- **Example/Prediction `get()`**: Eliminated temporary `String` allocation by using `match` instead of `unwrap_or` with `.into()`.

- **Example/Prediction `get_ref()`**: Added zero-copy accessor returning `Option<&Value>` to avoid cloning when only a reference is needed.

- **Example key exclusion**: `new()`, `set_input_keys()`, `with_input_keys()`, and `without()` now use `HashSet` for O(1) key membership testing instead of `Vec::contains` which was O(n).

- **Cache history**: Changed `history_window` from `Vec<CacheEntry>` to `VecDeque<CacheEntry>`. `push_front()` + `pop_back()` is O(1) vs the previous `insert(0)` + `pop()` which was O(n) due to element shifting.

- **ChatAdapter string building**: Replaced `format!().as_str()` pattern with `std::fmt::Write` trait for `get_field_attribute_list()` and `get_field_structure()`. Added capacity hints for string builders using `String::with_capacity()`.

- **Evaluator**: Removed unnecessary `prediction.clone()` in the metric evaluation loop. Added early return for empty example lists.

- **Prediction `set_lm_usage()`**: Returns `&mut Self` instead of cloning, enabling chained mutation without allocation.

### Bug Fixes

- **BestOfN `Module::forward` bypassed N-candidate selection**: The untyped `Module::forward()` implementation was delegating directly to the inner `Predict::forward()`, running only 1 candidate instead of N. Fixed to convert Example → typed input and route through `call_with_meta()` which properly runs all N candidates with metric scoring.

- **Refine `Module::forward` bypassed refinement loop**: Same issue as BestOfN. The untyped path was delegating to the inner Predict without iterating. Fixed to route through the typed `call_with_meta()` which runs the full refinement loop with reward scoring and feedback injection.

- **RuntimeAssert didn't inject feedback on retry**: Retries were calling the same `Predict` with the same input, producing identical results (especially with caching). Fixed to create a new `Predict<S>` on each retry with constraint failure feedback appended to the instruction.

- **Retrieve `forward()` never errored on missing fields**: `Example::get("query", None)` returns `Value::String("")` when the key is missing, so `.as_str()` returned `Some("")` instead of `None`. The fallback to "question" and the error case were unreachable. Fixed to use `get_ref()` which returns `Option<&Value>`.

- **ChainOfThought builder had redundant `Arc::from`**: Applied `Arc::from()` to values already of type `Arc<dyn ToolDyn>`. While this compiled (identity conversion via `From<T> for T`), it was misleading. Removed the unnecessary wrapping.

- **`input_from_example` / `prediction_from_output` were private**: Made `pub(crate)` so BestOfN and Refine can properly bridge the typed/untyped gap in their `Module::forward` implementations.

- **Refine feedback function received wrong output on non-best attempts**: When the current attempt scored lower than the previous best, the feedback function received the _previous best's_ output paired with the _current attempt's_ score. Fixed by generating feedback before updating best_result.

- **`BootstrapRS` type alias didn't exist**: All documentation referenced `BootstrapRS` but only `BootstrapFewShotWithRandomSearch` was defined. Added `pub type BootstrapRS = BootstrapFewShotWithRandomSearch;`.

- **ChainOfThought docstring incorrectly claimed it adds a `reasoning` output field**: The implementation only prepends a CoT instruction; it does not modify the signature's output fields. Corrected the docstring.

### Code Quality

- Added type aliases (`ConstraintFn`, `MetricFn`, `RewardFn`, `FeedbackFn`) to satisfy clippy `type_complexity` lint for complex function pointer types in assertions.rs, best_of_n.rs, and refine.rs.

- Collapsed nested `if let` + `if` patterns into single let-chain conditions in react.rs (Rust edition 2024 feature).

- All code passes `cargo clippy -- -D warnings` with zero warnings.

- All code passes `cargo fmt -- --check` with no formatting issues.

### Documentation

- **CLAUDE.md**: Project guide for Claude Code sessions with build commands, architecture overview, module inventory, and crate structure.

- **docs/DSRs_SPECIFICATION.md**: Formal 15-section specification covering the type system, signatures, predictors, LM client, adapters, modules, evaluation, optimizers, tracing, data handling, errors, macros, dependencies, and configuration.

- **docs/PYTHON_DSPY_SPECIFICATION.md**: Formal specification for Python DSPy covering all modules, optimizers, evaluation, assertions, adapters, streaming, and multimodal support.

- **docs/FEATURE_GAP_ANALYSIS.md**: Gap analysis identifying 33 features, with all 9 critical items and 2 important items now marked as DONE. Remaining gaps documented with priority levels.

- **docs/TEST_COVERAGE_EPIC.md**: Test coverage tracking epic with issue breakdown across all modules.

- **README.md**: Updated with all new modules, optimizers, usage examples, and expanded optimizer comparison table (6 optimizers).
