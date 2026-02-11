# Test Coverage Epic

**Goal:** Increase test coverage toward 100% for the DSRs project.
**Constraint:** No tests that rely on external APIs (OPENAI_API_KEY, etc.)

---

## Epic: Core Module Test Coverage

### Issue 1: `core/errors.rs` - Error type tests
- [ ] Test PredictError variant construction
- [ ] Test error classification (ErrorClass mapping)
- [ ] Test retryability logic
- [ ] Test ParseError field extraction
- [ ] Test ConversionError variants
- [ ] Test LmError classification

### Issue 2: `core/signature.rs` - Signature and FieldSpec tests
- [ ] Test FieldSpec construction
- [ ] Test ConstraintSpec variants
- [ ] Test ConstraintKind equality

### Issue 3: `core/settings.rs` - Global settings tests
- [ ] Test configure() and get_lm()
- [ ] Test Settings construction

### Issue 4: `core/lm/chat.rs` - Chat and Message tests
- [ ] Test Message construction (user, assistant, system)
- [ ] Test Chat operations (push, pop, len, is_empty)
- [ ] Test Chat JSON serialization/deserialization
- [ ] Test RigMessage conversion

### Issue 5: `core/lm/usage.rs` - LmUsage tests
- [ ] Test LmUsage default
- [ ] Test LmUsage fields

### Issue 6: `core/lm/client_registry.rs` - Client construction tests
- [ ] Test from_model_string parsing
- [ ] Test from_openai_compatible construction
- [ ] Test from_local construction
- [ ] Test TestCompletionModel

### Issue 7: `core/call_result.rs` - CallResult tests
- [ ] Test CallResult construction
- [ ] Test field_flags, field_checks, field_raw
- [ ] Test has_failed_checks

---

## Epic: Data Module Test Coverage

### Issue 8: `data/example.rs` - Example tests
- [ ] Test Example construction
- [ ] Test get with default
- [ ] Test keys/values
- [ ] Test set_input_keys / with_input_keys
- [ ] Test without

### Issue 9: `data/prediction.rs` - Prediction tests
- [ ] Test Prediction construction
- [ ] Test get with default
- [ ] Test keys/values
- [ ] Test set_lm_usage
- [ ] Test get_tracked

### Issue 10: `data/dataloader.rs` - DataLoader tests
- [ ] Test load_json with file
- [ ] Test save_json roundtrip
- [ ] Test load_csv with delimiter
- [ ] Test save_csv roundtrip

### Issue 11: `data/serialize.rs` - Serialization tests
- [ ] Test load_jsonl
- [ ] Test save_examples_as_jsonl

---

## Epic: Adapter Test Coverage

### Issue 12: `adapter/chat.rs` - ChatAdapter tests
- [ ] Test format_system_message
- [ ] Test format_user_message
- [ ] Test format_assistant_message
- [ ] Test parse_sections
- [ ] Test format_demos

---

## Epic: Evaluate Module Test Coverage

### Issue 13: `evaluate/feedback.rs` - Feedback tests
- [ ] Test FeedbackMetric construction
- [ ] Test ExecutionTrace construction and format_for_reflection
- [ ] Test ExecutionTraceBuilder

### Issue 14: `evaluate/feedback_helpers.rs` - Feedback helper tests
- [ ] Test string_similarity_feedback
- [ ] Test classification_feedback
- [ ] Test retrieval_feedback
- [ ] Test multi_objective_feedback
- [ ] Test code_pipeline_feedback

---

## Epic: Optimizer Test Coverage

### Issue 15: `optimizer/pareto.rs` - Pareto frontier tests
- [ ] Test ParetoFrontier construction
- [ ] Test add_candidate (dominated/non-dominated)
- [ ] Test sample_proportional_to_coverage
- [ ] Test best_by_average
- [ ] Test statistics

### Issue 16: New optimizer tests
- [ ] Test LabeledFewShot configuration
- [ ] Test BootstrapFewShot configuration
- [ ] Test BootstrapRS configuration

---

## Epic: Trace Module Test Coverage

### Issue 17: `trace/dag.rs` - Graph tests
- [ ] Test Graph construction
- [ ] Test add_node
- [ ] Test set_output
- [ ] Test get_node

### Issue 18: `trace/value.rs` - TrackedValue tests
- [ ] Test TrackedValue construction
- [ ] Test IntoTracked trait

---

## Epic: New Module Test Coverage

### Issue 19: Predictor module tests (already covered above)
- [x] ChainOfThought tests
- [x] BestOfN tests
- [x] Refine tests
- [x] Ensemble tests
- [x] Retrieve tests
- [x] ReAct tests
- [x] Save/Load tests
- [x] Assertions tests

---

*Total estimated test additions: ~200 test cases*
