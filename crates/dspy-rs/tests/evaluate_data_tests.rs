//! Comprehensive unit tests for the DSRs evaluate and data modules.
//!
//! Covers:
//! - FeedbackMetric construction and metadata
//! - ExecutionTrace simple construction, builder pattern, and query methods
//! - string_similarity_feedback (exact, case, partial, empty)
//! - classification_feedback (correct, incorrect, with/without confidence)
//! - multi_objective_feedback (weighted and unweighted)
//! - retrieval_feedback and code_pipeline_feedback helpers
//! - Graph (construction, add_node, set_output, get_node)
//! - TrackedValue (construction, source tracking, IntoTracked trait)
//! - DataLoader (load_json, load_csv with temp files)
//! - Serialization (load_jsonl, save_examples_as_jsonl with temp files)

use dspy_rs::{
    DataLoader, Example, FeedbackMetric, LmUsage, Prediction,
    evaluate::feedback::ExecutionTrace,
    evaluate::feedback_helpers::{
        CodeStage, StageResult, classification_feedback, code_pipeline_feedback,
        multi_objective_feedback, retrieval_feedback, string_similarity_feedback,
    },
    data::serialize::{load_jsonl, save_examples_as_jsonl},
    trace::dag::{Graph, NodeType},
    trace::value::{IntoTracked, TrackedValue},
};
use serde_json::json;
use std::collections::HashMap;
use std::io::Write;
use tempfile::NamedTempFile;

// ============================================================================
// Helper: build an Example from key-value pairs
// ============================================================================

fn make_example(fields: Vec<(&str, serde_json::Value)>, input_keys: Vec<&str>, output_keys: Vec<&str>) -> Example {
    let data: HashMap<String, serde_json::Value> = fields
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    Example::new(
        data,
        input_keys.into_iter().map(String::from).collect(),
        output_keys.into_iter().map(String::from).collect(),
    )
}

fn make_prediction(fields: Vec<(&str, serde_json::Value)>) -> Prediction {
    let data: HashMap<String, serde_json::Value> = fields
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    Prediction::new(data, LmUsage::default())
}

// ============================================================================
// 1. FeedbackMetric tests
// ============================================================================

#[test]
fn feedback_metric_new_stores_score_and_feedback() {
    let fm = FeedbackMetric::new(0.75, "Mostly correct");
    assert_eq!(fm.score, 0.75);
    assert_eq!(fm.feedback, "Mostly correct");
    assert!(fm.metadata.is_empty());
}

#[test]
fn feedback_metric_new_with_zero_score() {
    let fm = FeedbackMetric::new(0.0, "Completely wrong");
    assert_eq!(fm.score, 0.0);
    assert_eq!(fm.feedback, "Completely wrong");
}

#[test]
fn feedback_metric_new_with_perfect_score() {
    let fm = FeedbackMetric::new(1.0, "Perfect");
    assert_eq!(fm.score, 1.0);
    assert_eq!(fm.feedback, "Perfect");
}

#[test]
fn feedback_metric_new_accepts_string_owned() {
    let owned = String::from("Feedback text");
    let fm = FeedbackMetric::new(0.5, owned);
    assert_eq!(fm.feedback, "Feedback text");
}

#[test]
fn feedback_metric_with_metadata_stores_all_fields() {
    let mut meta = HashMap::new();
    meta.insert("latency_ms".to_string(), json!(200));
    meta.insert("tokens".to_string(), json!(150));

    let fm = FeedbackMetric::with_metadata(0.85, "Good result", meta);
    assert_eq!(fm.score, 0.85);
    assert_eq!(fm.feedback, "Good result");
    assert_eq!(fm.metadata.len(), 2);
    assert_eq!(fm.metadata["latency_ms"], json!(200));
    assert_eq!(fm.metadata["tokens"], json!(150));
}

#[test]
fn feedback_metric_with_metadata_empty_map() {
    let meta = HashMap::new();
    let fm = FeedbackMetric::with_metadata(0.5, "Neutral", meta);
    assert!(fm.metadata.is_empty());
}

#[test]
fn feedback_metric_add_metadata_chains() {
    let fm = FeedbackMetric::new(0.9, "Great")
        .add_metadata("key1", json!("value1"))
        .add_metadata("key2", json!(42))
        .add_metadata("key3", json!(true));

    assert_eq!(fm.metadata.len(), 3);
    assert_eq!(fm.metadata["key1"], json!("value1"));
    assert_eq!(fm.metadata["key2"], json!(42));
    assert_eq!(fm.metadata["key3"], json!(true));
    // Original score and feedback preserved
    assert_eq!(fm.score, 0.9);
    assert_eq!(fm.feedback, "Great");
}

#[test]
fn feedback_metric_add_metadata_overwrites_same_key() {
    let fm = FeedbackMetric::new(0.5, "ok")
        .add_metadata("x", json!(1))
        .add_metadata("x", json!(2));
    assert_eq!(fm.metadata.len(), 1);
    assert_eq!(fm.metadata["x"], json!(2));
}

#[test]
fn feedback_metric_default_is_zero() {
    let fm = FeedbackMetric::default();
    assert_eq!(fm.score, 0.0);
    assert_eq!(fm.feedback, "");
    assert!(fm.metadata.is_empty());
}

#[test]
fn feedback_metric_clone() {
    let fm = FeedbackMetric::new(0.7, "good").add_metadata("a", json!(1));
    let fm2 = fm.clone();
    assert_eq!(fm2.score, 0.7);
    assert_eq!(fm2.feedback, "good");
    assert_eq!(fm2.metadata["a"], json!(1));
}

#[test]
fn feedback_metric_debug_format() {
    let fm = FeedbackMetric::new(0.5, "test");
    let debug = format!("{:?}", fm);
    assert!(debug.contains("FeedbackMetric"));
    assert!(debug.contains("0.5"));
}

// ============================================================================
// 2. ExecutionTrace tests
// ============================================================================

#[test]
fn execution_trace_simple_construction() {
    let inputs = make_example(
        vec![("question", json!("What is 2+2?"))],
        vec!["question"],
        vec![],
    );
    let outputs = make_prediction(vec![("answer", json!("4"))]);

    let trace = ExecutionTrace::simple(inputs.clone(), outputs);
    assert!(trace.outputs.is_some());
    assert!(trace.feedback.is_none());
    assert!(trace.intermediate_steps.is_empty());
    assert!(trace.errors.is_empty());
    assert!(trace.metadata.is_empty());
}

#[test]
fn execution_trace_simple_is_successful() {
    let inputs = make_example(vec![("q", json!("test"))], vec!["q"], vec![]);
    let outputs = make_prediction(vec![("a", json!("answer"))]);
    let trace = ExecutionTrace::simple(inputs, outputs);
    assert!(trace.is_successful());
}

#[test]
fn execution_trace_simple_score_is_none_without_feedback() {
    let inputs = make_example(vec![("q", json!("test"))], vec!["q"], vec![]);
    let outputs = make_prediction(vec![("a", json!("answer"))]);
    let trace = ExecutionTrace::simple(inputs, outputs);
    assert_eq!(trace.score(), None);
}

#[test]
fn execution_trace_with_feedback() {
    let inputs = make_example(vec![("q", json!("x"))], vec!["q"], vec![]);
    let outputs = make_prediction(vec![("a", json!("y"))]);
    let feedback = FeedbackMetric::new(0.8, "Good");

    let trace = ExecutionTrace::simple(inputs, outputs).with_feedback(feedback);
    assert_eq!(trace.score(), Some(0.8));
    assert!(trace.feedback.is_some());
    assert_eq!(trace.feedback.as_ref().unwrap().feedback, "Good");
}

#[test]
fn execution_trace_builder_minimal() {
    let inputs = make_example(vec![("q", json!("hello"))], vec!["q"], vec![]);
    let trace = ExecutionTrace::builder(inputs).build();

    assert!(trace.outputs.is_none());
    assert!(trace.feedback.is_none());
    assert!(trace.intermediate_steps.is_empty());
    assert!(trace.errors.is_empty());
    assert!(!trace.is_successful()); // no outputs
}

#[test]
fn execution_trace_builder_full() {
    let inputs = make_example(vec![("q", json!("What is AI?"))], vec!["q"], vec![]);
    let outputs = make_prediction(vec![("answer", json!("Artificial Intelligence"))]);
    let feedback = FeedbackMetric::new(1.0, "Perfect answer");

    let trace = ExecutionTrace::builder(inputs)
        .add_step("retrieve", json!({"docs": ["doc1", "doc2"]}))
        .add_step("generate", json!("draft response"))
        .outputs(outputs)
        .feedback(feedback)
        .add_metadata("latency_ms", json!(250))
        .build();

    assert!(trace.is_successful());
    assert_eq!(trace.score(), Some(1.0));
    assert_eq!(trace.intermediate_steps.len(), 2);
    assert_eq!(trace.intermediate_steps[0].0, "retrieve");
    assert_eq!(trace.intermediate_steps[1].0, "generate");
    assert_eq!(trace.metadata["latency_ms"], json!(250));
}

#[test]
fn execution_trace_builder_with_errors_not_successful() {
    let inputs = make_example(vec![("q", json!("bad"))], vec!["q"], vec![]);
    let trace = ExecutionTrace::builder(inputs)
        .add_error("Parse error on line 1")
        .add_error("Timeout after 30s")
        .build();

    assert!(!trace.is_successful());
    assert_eq!(trace.errors.len(), 2);
    assert_eq!(trace.errors[0], "Parse error on line 1");
    assert_eq!(trace.errors[1], "Timeout after 30s");
}

#[test]
fn execution_trace_with_outputs_and_errors_not_successful() {
    // Even with outputs, if there are errors, it is not successful.
    let inputs = make_example(vec![("q", json!("q"))], vec!["q"], vec![]);
    let outputs = make_prediction(vec![("a", json!("a"))]);
    let trace = ExecutionTrace::builder(inputs)
        .outputs(outputs)
        .add_error("Warning: partial failure")
        .build();

    assert!(!trace.is_successful());
}

#[test]
fn execution_trace_format_for_reflection_basic() {
    let inputs = make_example(vec![("q", json!("question"))], vec!["q"], vec![]);
    let outputs = make_prediction(vec![("a", json!("answer"))]);
    let trace = ExecutionTrace::simple(inputs, outputs);

    let formatted = trace.format_for_reflection();
    assert!(formatted.contains("Input:"));
    assert!(formatted.contains("Output:"));
    // No errors or feedback sections
    assert!(!formatted.contains("Errors:"));
    assert!(!formatted.contains("Evaluation:"));
}

#[test]
fn execution_trace_format_for_reflection_with_steps_and_feedback() {
    let inputs = make_example(vec![("q", json!("test"))], vec!["q"], vec![]);
    let outputs = make_prediction(vec![("a", json!("result"))]);

    let trace = ExecutionTrace::builder(inputs)
        .add_step("step_one", json!("intermediate"))
        .outputs(outputs)
        .feedback(FeedbackMetric::new(0.75, "Decent result"))
        .build();

    let formatted = trace.format_for_reflection();
    assert!(formatted.contains("Input:"));
    assert!(formatted.contains("Execution Steps:"));
    assert!(formatted.contains("1. step_one"));
    assert!(formatted.contains("Output:"));
    assert!(formatted.contains("Evaluation:"));
    assert!(formatted.contains("Score: 0.750"));
    assert!(formatted.contains("Feedback: Decent result"));
}

#[test]
fn execution_trace_format_for_reflection_with_errors() {
    let inputs = make_example(vec![("q", json!("fail"))], vec!["q"], vec![]);
    let trace = ExecutionTrace::builder(inputs)
        .add_error("Something went wrong")
        .build();

    let formatted = trace.format_for_reflection();
    assert!(formatted.contains("Errors:"));
    assert!(formatted.contains("- Something went wrong"));
}

#[test]
fn execution_trace_builder_metadata_multiple_entries() {
    let inputs = make_example(vec![("q", json!("x"))], vec!["q"], vec![]);
    let trace = ExecutionTrace::builder(inputs)
        .add_metadata("cost", json!(0.002))
        .add_metadata("model", json!("gpt-4"))
        .build();

    assert_eq!(trace.metadata.len(), 2);
    assert_eq!(trace.metadata["cost"], json!(0.002));
    assert_eq!(trace.metadata["model"], json!("gpt-4"));
}

// ============================================================================
// 3. string_similarity_feedback tests
// ============================================================================

#[test]
fn string_similarity_exact_match() {
    let fm = string_similarity_feedback("hello world", "hello world");
    assert_eq!(fm.score, 1.0);
    assert_eq!(fm.feedback, "Exact match");
}

#[test]
fn string_similarity_exact_match_with_whitespace_trim() {
    let fm = string_similarity_feedback("  hello world  ", "hello world");
    assert_eq!(fm.score, 1.0);
    assert_eq!(fm.feedback, "Exact match");
}

#[test]
fn string_similarity_case_insensitive_match() {
    let fm = string_similarity_feedback("Hello World", "hello world");
    assert_eq!(fm.score, 0.95);
    assert!(fm.feedback.contains("case"));
}

#[test]
fn string_similarity_case_insensitive_match_mixed() {
    let fm = string_similarity_feedback("HELLO WORLD", "hello world");
    assert_eq!(fm.score, 0.95);
}

#[test]
fn string_similarity_partial_match() {
    let fm = string_similarity_feedback("hello", "hello world");
    assert!(fm.score > 0.0);
    assert!(fm.score < 1.0);
    assert!(fm.feedback.contains("Partial match"));
    assert!(fm.feedback.contains("Missing words"));
}

#[test]
fn string_similarity_no_overlap() {
    let fm = string_similarity_feedback("foo bar", "baz qux");
    assert_eq!(fm.score, 0.0);
    assert!(fm.feedback.contains("Partial match"));
}

#[test]
fn string_similarity_empty_predicted_nonempty_expected() {
    let fm = string_similarity_feedback("", "hello world");
    // Empty prediction, non-empty expected => score should be 0
    assert_eq!(fm.score, 0.0);
}

#[test]
fn string_similarity_nonempty_predicted_empty_expected() {
    let fm = string_similarity_feedback("hello", "");
    // Empty expected => recall is 1.0, but pred_words non-empty with 0 common => precision 0
    // F1 = 0
    assert_eq!(fm.score, 0.0);
}

#[test]
fn string_similarity_both_empty() {
    let fm = string_similarity_feedback("", "");
    // Both trimmed to empty => exact match
    assert_eq!(fm.score, 1.0);
    assert_eq!(fm.feedback, "Exact match");
}

#[test]
fn string_similarity_extra_words_noted() {
    let fm = string_similarity_feedback("hello world extra", "hello world");
    assert!(fm.score > 0.0);
    assert!(fm.feedback.contains("Extra words"));
}

#[test]
fn string_similarity_word_overlap_f1_calculation() {
    // predicted: "the quick brown", expected: "the quick fox"
    // common: {the, quick} = 2, pred_words = 3, exp_words = 3
    // precision = 2/3, recall = 2/3, F1 = 2/3
    let fm = string_similarity_feedback("the quick brown", "the quick fox");
    let expected_f1 = 2.0 * (2.0 / 3.0) * (2.0 / 3.0) / ((2.0 / 3.0) + (2.0 / 3.0));
    assert!((fm.score - expected_f1).abs() < 0.001);
}

// ============================================================================
// 4. classification_feedback tests
// ============================================================================

#[test]
fn classification_correct_with_confidence() {
    let fm = classification_feedback("positive", "positive", Some(0.95));
    assert_eq!(fm.score, 1.0);
    assert!(fm.feedback.contains("Correct classification"));
    assert!(fm.feedback.contains("\"positive\""));
    assert!(fm.feedback.contains("Confidence:"));
    assert_eq!(fm.metadata["correct"], json!(true));
    assert_eq!(fm.metadata["predicted_class"], json!("positive"));
    assert_eq!(fm.metadata["expected_class"], json!("positive"));
    // f32 confidence: compare approximately due to f32->f64 precision
    let conf_val = fm.metadata["confidence"].as_f64().unwrap();
    assert!((conf_val - 0.95).abs() < 0.001);
}

#[test]
fn classification_correct_without_confidence() {
    let fm = classification_feedback("spam", "spam", None);
    assert_eq!(fm.score, 1.0);
    assert!(fm.feedback.contains("Correct"));
    assert!(!fm.feedback.contains("Confidence"));
    assert!(!fm.metadata.contains_key("confidence"));
}

#[test]
fn classification_incorrect_with_confidence() {
    let fm = classification_feedback("negative", "positive", Some(0.85));
    assert_eq!(fm.score, 0.0);
    assert!(fm.feedback.contains("Incorrect classification"));
    assert!(fm.feedback.contains("Expected: \"positive\""));
    assert!(fm.feedback.contains("Predicted: \"negative\""));
    assert!(fm.feedback.contains("Confidence: 0.850"));
    assert_eq!(fm.metadata["correct"], json!(false));
}

#[test]
fn classification_incorrect_without_confidence() {
    let fm = classification_feedback("cat", "dog", None);
    assert_eq!(fm.score, 0.0);
    assert!(fm.feedback.contains("Incorrect"));
    assert!(!fm.feedback.contains("Confidence"));
}

#[test]
fn classification_empty_strings() {
    let fm = classification_feedback("", "", None);
    assert_eq!(fm.score, 1.0); // empty matches empty
    assert!(fm.feedback.contains("Correct"));
}

#[test]
fn classification_metadata_always_has_classes() {
    let fm = classification_feedback("a", "b", None);
    assert!(fm.metadata.contains_key("predicted_class"));
    assert!(fm.metadata.contains_key("expected_class"));
    assert!(fm.metadata.contains_key("correct"));
}

// ============================================================================
// 5. multi_objective_feedback tests
// ============================================================================

#[test]
fn multi_objective_unweighted_single_objective() {
    let mut objectives = HashMap::new();
    objectives.insert("accuracy".to_string(), (0.9, "High accuracy".to_string()));

    let fm = multi_objective_feedback(&objectives, None);
    assert!((fm.score - 0.9).abs() < 0.001);
    assert!(fm.feedback.contains("[accuracy]"));
    assert!(fm.feedback.contains("0.900"));
    assert!(fm.feedback.contains("Overall:"));
}

#[test]
fn multi_objective_unweighted_multiple_objectives() {
    let mut objectives = HashMap::new();
    objectives.insert("accuracy".to_string(), (0.9, "Good".to_string()));
    objectives.insert("latency".to_string(), (0.7, "Slow".to_string()));

    let fm = multi_objective_feedback(&objectives, None);
    // Unweighted average: (0.9 + 0.7) / 2 = 0.8
    assert!((fm.score - 0.8).abs() < 0.01);
    assert!(fm.feedback.contains("[accuracy]"));
    assert!(fm.feedback.contains("[latency]"));
}

#[test]
fn multi_objective_weighted_scoring() {
    let mut objectives = HashMap::new();
    objectives.insert("accuracy".to_string(), (1.0, "Perfect".to_string()));
    objectives.insert("speed".to_string(), (0.5, "Medium".to_string()));

    let mut weights = HashMap::new();
    weights.insert("accuracy".to_string(), 3.0);
    weights.insert("speed".to_string(), 1.0);

    let fm = multi_objective_feedback(&objectives, Some(&weights));
    // Weighted: (1.0*3.0 + 0.5*1.0) / (3.0 + 1.0) = 3.5 / 4.0 = 0.875
    assert!((fm.score - 0.875).abs() < 0.001);
}

#[test]
fn multi_objective_partial_weights() {
    // Only some objectives have weights; others default to 1.0
    let mut objectives = HashMap::new();
    objectives.insert("a".to_string(), (1.0, "perfect".to_string()));
    objectives.insert("b".to_string(), (0.0, "zero".to_string()));

    let mut weights = HashMap::new();
    weights.insert("a".to_string(), 2.0);
    // "b" has no weight => defaults to 1.0

    let fm = multi_objective_feedback(&objectives, Some(&weights));
    // Weighted: (1.0*2.0 + 0.0*1.0) / (2.0 + 1.0) = 2.0 / 3.0
    assert!((fm.score - (2.0 / 3.0)).abs() < 0.001);
}

#[test]
fn multi_objective_empty_objectives() {
    let objectives: HashMap<String, (f32, String)> = HashMap::new();
    let fm = multi_objective_feedback(&objectives, None);
    assert_eq!(fm.score, 0.0);
    assert_eq!(fm.metadata["num_objectives"], json!(0));
}

#[test]
fn multi_objective_metadata_contains_details() {
    let mut objectives = HashMap::new();
    objectives.insert("quality".to_string(), (0.8, "decent".to_string()));

    let fm = multi_objective_feedback(&objectives, None);
    assert!(fm.metadata.contains_key("objective_quality_score"));
    assert!(fm.metadata.contains_key("objective_quality_weight"));
    assert!(fm.metadata.contains_key("objective_quality_feedback"));
    assert!(fm.metadata.contains_key("aggregate_score"));
    assert_eq!(fm.metadata["num_objectives"], json!(1));
}

// ============================================================================
// Retrieval feedback tests
// ============================================================================

#[test]
fn retrieval_feedback_perfect_retrieval() {
    let retrieved = vec!["doc1", "doc2", "doc3"];
    let expected = vec!["doc1", "doc2", "doc3"];
    let fm = retrieval_feedback(&retrieved, &expected, None::<&[&str]>);
    assert_eq!(fm.score, 1.0);
    assert!(fm.feedback.contains("3/3"));
}

#[test]
fn retrieval_feedback_no_correct() {
    let retrieved = vec!["doc4", "doc5"];
    let expected = vec!["doc1", "doc2"];
    let fm = retrieval_feedback(&retrieved, &expected, None::<&[&str]>);
    assert_eq!(fm.score, 0.0);
}

#[test]
fn retrieval_feedback_partial() {
    let retrieved = vec!["doc1", "doc4"];
    let expected = vec!["doc1", "doc2"];
    let fm = retrieval_feedback(&retrieved, &expected, None::<&[&str]>);
    // precision = 1/2, recall = 1/2, F1 = 0.5
    assert!((fm.score - 0.5).abs() < 0.001);
    assert!(fm.feedback.contains("Missed"));
    assert!(fm.feedback.contains("Incorrectly retrieved"));
}

#[test]
fn retrieval_feedback_empty_retrieved() {
    let retrieved: Vec<&str> = vec![];
    let expected = vec!["doc1"];
    let fm = retrieval_feedback(&retrieved, &expected, None::<&[&str]>);
    assert_eq!(fm.score, 0.0);
}

#[test]
fn retrieval_feedback_empty_expected() {
    let retrieved = vec!["doc1"];
    let expected: Vec<&str> = vec![];
    let fm = retrieval_feedback(&retrieved, &expected, None::<&[&str]>);
    // recall = 1.0 (no expected), precision = 0 (no correct), F1 = 0
    assert_eq!(fm.score, 0.0);
}

#[test]
fn retrieval_feedback_with_context_docs() {
    let retrieved = vec!["doc1"];
    let expected = vec!["doc1"];
    let context = vec!["doc1", "doc2", "doc3", "doc4", "doc5"];
    let fm = retrieval_feedback(&retrieved, &expected, Some(context.as_slice()));
    assert_eq!(fm.score, 1.0);
    assert_eq!(fm.metadata["total_available"], json!(5));
}

// ============================================================================
// Code pipeline feedback tests
// ============================================================================

#[test]
fn code_pipeline_all_success() {
    let stages = vec![
        (CodeStage::Parse, StageResult::Success),
        (CodeStage::Compile, StageResult::Success),
        (CodeStage::Execute, StageResult::Success),
        (CodeStage::Test, StageResult::Success),
    ];
    let fm = code_pipeline_feedback(&stages, 1.0);
    assert_eq!(fm.score, 1.0);
    assert!(fm.feedback.contains("Parse: Success"));
    assert!(fm.feedback.contains("Compile: Success"));
    assert!(fm.feedback.contains("Execute: Success"));
    assert!(fm.feedback.contains("Test: Success"));
    assert!(!fm.metadata.contains_key("failed_at_stage"));
}

#[test]
fn code_pipeline_failure_at_compile() {
    let stages = vec![
        (CodeStage::Parse, StageResult::Success),
        (
            CodeStage::Compile,
            StageResult::Failure {
                error: "missing semicolon".to_string(),
            },
        ),
        (CodeStage::Execute, StageResult::Success), // should not be reached
    ];
    let fm = code_pipeline_feedback(&stages, 0.3);
    assert_eq!(fm.score, 0.3);
    assert!(fm.feedback.contains("Parse: Success"));
    assert!(fm.feedback.contains("Compile: missing semicolon"));
    // Execute should not appear (pipeline stops at first failure)
    assert!(!fm.feedback.contains("Execute"));
    assert_eq!(fm.metadata["failed_at_stage"], json!("Compile"));
    assert_eq!(fm.metadata["last_successful_stage"], json!("Parse"));
}

#[test]
fn code_pipeline_failure_at_first_stage() {
    let stages = vec![(
        CodeStage::Parse,
        StageResult::Failure {
            error: "syntax error".to_string(),
        },
    )];
    let fm = code_pipeline_feedback(&stages, 0.0);
    assert_eq!(fm.score, 0.0);
    assert_eq!(fm.metadata["failed_at_stage"], json!("Parse"));
    assert!(!fm.metadata.contains_key("last_successful_stage"));
}

#[test]
fn code_stage_display() {
    assert_eq!(format!("{}", CodeStage::Parse), "Parse");
    assert_eq!(format!("{}", CodeStage::Compile), "Compile");
    assert_eq!(format!("{}", CodeStage::Execute), "Execute");
    assert_eq!(format!("{}", CodeStage::Test), "Test");
}

// ============================================================================
// 6. Graph tests
// ============================================================================

#[test]
fn graph_new_is_empty() {
    let graph = Graph::new();
    assert!(graph.nodes.is_empty());
}

#[test]
fn graph_default_is_empty() {
    let graph = Graph::default();
    assert!(graph.nodes.is_empty());
}

#[test]
fn graph_add_node_returns_sequential_ids() {
    let mut graph = Graph::new();
    let id0 = graph.add_node(NodeType::Root, vec![], None);
    let id1 = graph.add_node(
        NodeType::Predict {
            signature_name: "QA".to_string(),
        },
        vec![id0],
        None,
    );
    let id2 = graph.add_node(
        NodeType::Operator {
            name: "summarize".to_string(),
        },
        vec![id1],
        None,
    );

    assert_eq!(id0, 0);
    assert_eq!(id1, 1);
    assert_eq!(id2, 2);
    assert_eq!(graph.nodes.len(), 3);
}

#[test]
fn graph_add_node_with_input_data() {
    let mut graph = Graph::new();
    let example = make_example(vec![("q", json!("test"))], vec!["q"], vec![]);
    let id = graph.add_node(NodeType::Root, vec![], Some(example.clone()));

    let node = graph.get_node(id).unwrap();
    assert!(node.input_data.is_some());
    assert_eq!(
        node.input_data.as_ref().unwrap().data["q"],
        json!("test")
    );
}

#[test]
fn graph_get_node_valid_id() {
    let mut graph = Graph::new();
    let id = graph.add_node(NodeType::Root, vec![], None);
    let node = graph.get_node(id);
    assert!(node.is_some());
    assert_eq!(node.unwrap().id, 0);
}

#[test]
fn graph_get_node_invalid_id() {
    let graph = Graph::new();
    assert!(graph.get_node(0).is_none());
    assert!(graph.get_node(999).is_none());
}

#[test]
fn graph_set_output() {
    let mut graph = Graph::new();
    let id = graph.add_node(NodeType::Root, vec![], None);

    // Initially no output
    assert!(graph.get_node(id).unwrap().output.is_none());

    let prediction = make_prediction(vec![("answer", json!("42"))]);
    graph.set_output(id, prediction);

    let node = graph.get_node(id).unwrap();
    assert!(node.output.is_some());
    assert_eq!(node.output.as_ref().unwrap().data["answer"], json!("42"));
}

#[test]
fn graph_set_output_invalid_id_does_not_panic() {
    let mut graph = Graph::new();
    let prediction = make_prediction(vec![("a", json!("b"))]);
    // Setting output on non-existent node should not panic
    graph.set_output(999, prediction);
    assert!(graph.nodes.is_empty());
}

#[test]
fn graph_node_types_stored_correctly() {
    let mut graph = Graph::new();

    let root_id = graph.add_node(NodeType::Root, vec![], None);
    let predict_id = graph.add_node(
        NodeType::Predict {
            signature_name: "TestSig".to_string(),
        },
        vec![root_id],
        None,
    );
    let op_id = graph.add_node(
        NodeType::Operator {
            name: "filter".to_string(),
        },
        vec![predict_id],
        None,
    );
    let map_id = graph.add_node(
        NodeType::Map {
            mapping: vec![("out".to_string(), (predict_id, "answer".to_string()))],
        },
        vec![predict_id],
        None,
    );

    // Verify node types via Debug output
    let root_debug = format!("{:?}", graph.get_node(root_id).unwrap().node_type);
    assert!(root_debug.contains("Root"));

    let predict_debug = format!("{:?}", graph.get_node(predict_id).unwrap().node_type);
    assert!(predict_debug.contains("Predict"));
    assert!(predict_debug.contains("TestSig"));

    let op_debug = format!("{:?}", graph.get_node(op_id).unwrap().node_type);
    assert!(op_debug.contains("Operator"));
    assert!(op_debug.contains("filter"));

    let map_debug = format!("{:?}", graph.get_node(map_id).unwrap().node_type);
    assert!(map_debug.contains("Map"));
}

#[test]
fn graph_node_inputs_stored() {
    let mut graph = Graph::new();
    let id0 = graph.add_node(NodeType::Root, vec![], None);
    let id1 = graph.add_node(NodeType::Root, vec![], None);
    let id2 = graph.add_node(
        NodeType::Operator {
            name: "merge".to_string(),
        },
        vec![id0, id1],
        None,
    );

    let node = graph.get_node(id2).unwrap();
    assert_eq!(node.inputs, vec![0, 1]);
}

#[test]
fn graph_set_output_overwrites_previous() {
    let mut graph = Graph::new();
    let id = graph.add_node(NodeType::Root, vec![], None);

    let pred1 = make_prediction(vec![("x", json!(1))]);
    graph.set_output(id, pred1);
    assert_eq!(graph.get_node(id).unwrap().output.as_ref().unwrap().data["x"], json!(1));

    let pred2 = make_prediction(vec![("x", json!(2))]);
    graph.set_output(id, pred2);
    assert_eq!(graph.get_node(id).unwrap().output.as_ref().unwrap().data["x"], json!(2));
}

// ============================================================================
// 7. TrackedValue tests
// ============================================================================

#[test]
fn tracked_value_new_without_source() {
    let tv = TrackedValue::new(json!("hello"), None);
    assert_eq!(tv.value, json!("hello"));
    assert!(tv.source.is_none());
}

#[test]
fn tracked_value_new_with_source() {
    let tv = TrackedValue::new(json!(42), Some((3, "answer".to_string())));
    assert_eq!(tv.value, json!(42));
    assert!(tv.source.is_some());
    let (node_id, key) = tv.source.unwrap();
    assert_eq!(node_id, 3);
    assert_eq!(key, "answer");
}

#[test]
fn tracked_value_new_with_complex_value() {
    let val = json!({"key": "value", "nested": [1, 2, 3]});
    let tv = TrackedValue::new(val.clone(), Some((0, "data".to_string())));
    assert_eq!(tv.value, val);
}

#[test]
fn tracked_value_clone() {
    let tv = TrackedValue::new(json!("test"), Some((1, "field".to_string())));
    let tv2 = tv.clone();
    assert_eq!(tv2.value, json!("test"));
    assert_eq!(tv2.source, Some((1, "field".to_string())));
}

#[test]
fn tracked_value_debug_format() {
    let tv = TrackedValue::new(json!(99), None);
    let debug = format!("{:?}", tv);
    assert!(debug.contains("TrackedValue"));
    assert!(debug.contains("99"));
}

#[test]
fn into_tracked_from_string() {
    let tv: TrackedValue = "hello".to_string().into_tracked();
    assert_eq!(tv.value, json!("hello"));
    assert!(tv.source.is_none());
}

#[test]
fn into_tracked_from_i64() {
    let tv: TrackedValue = 42i64.into_tracked();
    assert_eq!(tv.value, json!(42));
    assert!(tv.source.is_none());
}

#[test]
fn into_tracked_from_bool() {
    let tv: TrackedValue = true.into_tracked();
    assert_eq!(tv.value, json!(true));
    assert!(tv.source.is_none());
}

#[test]
fn into_tracked_from_tracked_value_preserves_source() {
    let original = TrackedValue::new(json!("data"), Some((5, "key".to_string())));
    let tv = original.into_tracked();
    assert_eq!(tv.value, json!("data"));
    assert_eq!(tv.source, Some((5, "key".to_string())));
}

#[test]
fn into_tracked_from_serde_value() {
    let val = json!({"nested": true});
    let tv: TrackedValue = val.into_tracked();
    assert_eq!(tv.value, json!({"nested": true}));
    assert!(tv.source.is_none());
}

// ============================================================================
// 8. DataLoader tests (using tempfile)
// ============================================================================

#[test]
fn dataloader_load_json_single_object() {
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    let json_content = r#"{"question": "What is Rust?", "answer": "A programming language"}"#;
    write!(tmp, "{}", json_content).expect("Failed to write");

    let path = tmp.path().to_str().unwrap();
    let examples = DataLoader::load_json(
        path,
        false,
        vec!["question".to_string()],
        vec!["answer".to_string()],
    )
    .expect("load_json failed");

    assert_eq!(examples.len(), 1);
    assert_eq!(examples[0].data["question"], json!("What is Rust?"));
    assert_eq!(examples[0].data["answer"], json!("A programming language"));
    assert_eq!(examples[0].input_keys, vec!["question"]);
    assert_eq!(examples[0].output_keys, vec!["answer"]);
}

#[test]
fn dataloader_load_json_lines_mode() {
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    let content = r#"{"q": "Q1", "a": "A1"}
{"q": "Q2", "a": "A2"}
{"q": "Q3", "a": "A3"}"#;
    write!(tmp, "{}", content).expect("Failed to write");

    let path = tmp.path().to_str().unwrap();
    let examples = DataLoader::load_json(
        path,
        true,
        vec!["q".to_string()],
        vec!["a".to_string()],
    )
    .expect("load_json lines failed");

    assert_eq!(examples.len(), 3);
    assert_eq!(examples[0].data["q"], json!("Q1"));
    assert_eq!(examples[1].data["q"], json!("Q2"));
    assert_eq!(examples[2].data["q"], json!("Q3"));
}

#[test]
fn dataloader_load_json_lines_single_line() {
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    let content = r#"{"name": "Alice", "age": 30}"#;
    write!(tmp, "{}", content).expect("Failed to write");

    let path = tmp.path().to_str().unwrap();
    let examples = DataLoader::load_json(
        path,
        true,
        vec!["name".to_string()],
        vec!["age".to_string()],
    )
    .expect("load_json single line failed");

    assert_eq!(examples.len(), 1);
    assert_eq!(examples[0].data["name"], json!("Alice"));
    assert_eq!(examples[0].data["age"], json!(30));
}

#[test]
fn dataloader_load_json_nonexistent_file() {
    let result = DataLoader::load_json(
        "/tmp/nonexistent_file_12345.json",
        false,
        vec!["q".to_string()],
        vec![],
    );
    assert!(result.is_err());
}

#[test]
fn dataloader_load_csv_basic() {
    let mut tmp = NamedTempFile::with_suffix(".csv").expect("Failed to create temp file");
    let content = "question,answer\nWhat is 2+2?,4\nWhat is 3+3?,6\n";
    write!(tmp, "{}", content).expect("Failed to write");

    let path = tmp.path().to_str().unwrap();
    let examples = DataLoader::load_csv(
        path,
        ',',
        vec!["question".to_string()],
        vec!["answer".to_string()],
        true,
    )
    .expect("load_csv failed");

    assert_eq!(examples.len(), 2);
}

#[test]
fn dataloader_load_csv_tab_delimiter() {
    let mut tmp = NamedTempFile::with_suffix(".tsv").expect("Failed to create temp file");
    let content = "col1\tcol2\nval1\tval2\nval3\tval4\n";
    write!(tmp, "{}", content).expect("Failed to write");

    let path = tmp.path().to_str().unwrap();
    let examples = DataLoader::load_csv(
        path,
        '\t',
        vec!["col1".to_string()],
        vec!["col2".to_string()],
        true,
    )
    .expect("load_csv tab failed");

    assert_eq!(examples.len(), 2);
}

#[test]
fn dataloader_load_csv_no_headers() {
    let mut tmp = NamedTempFile::with_suffix(".csv").expect("Failed to create temp file");
    let content = "hello,world\nfoo,bar\n";
    write!(tmp, "{}", content).expect("Failed to write");

    let path = tmp.path().to_str().unwrap();
    let examples = DataLoader::load_csv(
        path,
        ',',
        vec![],
        vec![],
        false,
    )
    .expect("load_csv no headers failed");

    assert_eq!(examples.len(), 2);
}

#[test]
fn dataloader_load_csv_nonexistent_file() {
    let result = DataLoader::load_csv(
        "/tmp/nonexistent_csv_12345.csv",
        ',',
        vec!["q".to_string()],
        vec![],
        true,
    );
    assert!(result.is_err());
}

#[test]
fn dataloader_save_and_load_json_roundtrip() {
    // save_json serializes full Example structs (with data/input_keys/output_keys fields).
    // When load_json reads them back, each line is parsed as a flat HashMap, so the
    // top-level keys are "data", "input_keys", "output_keys".
    let examples = vec![
        make_example(
            vec![("q", json!("Q1")), ("a", json!("A1"))],
            vec!["q"],
            vec!["a"],
        ),
        make_example(
            vec![("q", json!("Q2")), ("a", json!("A2"))],
            vec!["q"],
            vec!["a"],
        ),
    ];

    let tmp = NamedTempFile::new().expect("Failed to create temp file");
    let path = tmp.path().to_str().unwrap().to_string();

    DataLoader::save_json(&path, examples.clone(), true).expect("save_json failed");

    // Verify the saved file contains valid JSONL with 2 lines
    let content = std::fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = content.lines().collect();
    assert_eq!(lines.len(), 2);

    // Each line should be a valid JSON representation of an Example
    for line in &lines {
        let parsed: serde_json::Value = serde_json::from_str(line).unwrap();
        assert!(parsed.get("data").is_some());
        assert!(parsed.get("input_keys").is_some());
        assert!(parsed.get("output_keys").is_some());
    }

    // Verify first line has the right data
    let first: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(first["data"]["q"], json!("Q1"));
    assert_eq!(first["data"]["a"], json!("A1"));

    let second: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
    assert_eq!(second["data"]["q"], json!("Q2"));
    assert_eq!(second["data"]["a"], json!("A2"));
}

#[test]
fn dataloader_save_and_load_json_non_lines_roundtrip() {
    let examples = vec![make_example(
        vec![("x", json!(1)), ("y", json!(2))],
        vec!["x"],
        vec!["y"],
    )];

    let tmp = NamedTempFile::new().expect("Failed to create temp file");
    let path = tmp.path().to_str().unwrap().to_string();

    DataLoader::save_json(&path, examples, false).expect("save_json failed");
    // Non-lines mode saves as a JSON array, which cannot be loaded as a single object
    // with lines=false directly (since it's an array, not a single object).
    // Let's verify the file was written correctly by loading the raw content.
    let content = std::fs::read_to_string(&path).unwrap();
    let parsed: Vec<serde_json::Value> = serde_json::from_str(&content).unwrap();
    assert_eq!(parsed.len(), 1);
}

// ============================================================================
// 9. Serialization tests (load_jsonl / save_examples_as_jsonl)
// ============================================================================

#[test]
fn serialize_save_and_load_jsonl_roundtrip() {
    let examples = vec![
        make_example(
            vec![("question", json!("What is 1+1?")), ("answer", json!("2"))],
            vec!["question"],
            vec!["answer"],
        ),
        make_example(
            vec![
                ("question", json!("Capital of France?")),
                ("answer", json!("Paris")),
            ],
            vec!["question"],
            vec!["answer"],
        ),
        make_example(
            vec![
                ("question", json!("Color of sky?")),
                ("answer", json!("Blue")),
            ],
            vec!["question"],
            vec!["answer"],
        ),
    ];

    let tmp = NamedTempFile::new().expect("Failed to create temp file");
    let path = tmp.path().to_str().unwrap().to_string();

    save_examples_as_jsonl(&path, examples.clone());

    let loaded = load_jsonl(
        &path,
        vec!["question".to_string()],
        vec!["answer".to_string()],
    );

    assert_eq!(loaded.len(), 3);
    assert_eq!(loaded[0].data["question"], json!("What is 1+1?"));
    assert_eq!(loaded[0].data["answer"], json!("2"));
    assert_eq!(loaded[1].data["question"], json!("Capital of France?"));
    assert_eq!(loaded[2].data["answer"], json!("Blue"));

    // Verify keys were set correctly
    assert_eq!(loaded[0].input_keys, vec!["question"]);
    assert_eq!(loaded[0].output_keys, vec!["answer"]);
}

#[test]
fn serialize_save_jsonl_empty_list() {
    let tmp = NamedTempFile::new().expect("Failed to create temp file");
    let path = tmp.path().to_str().unwrap().to_string();

    save_examples_as_jsonl(&path, vec![]);

    let content = std::fs::read_to_string(&path).unwrap();
    assert!(content.is_empty());
}

#[test]
fn serialize_load_jsonl_single_line() {
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    let content = r#"{"data":{"name":"Alice","role":"engineer"},"input_keys":[],"output_keys":[]}"#;
    writeln!(tmp, "{}", content).expect("Failed to write");

    let path = tmp.path().to_str().unwrap();
    let loaded = load_jsonl(
        path,
        vec!["name".to_string()],
        vec!["role".to_string()],
    );

    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].input_keys, vec!["name"]);
    assert_eq!(loaded[0].output_keys, vec!["role"]);
}

#[test]
fn serialize_load_jsonl_preserves_data() {
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    // Write two lines matching the serialized Example format
    writeln!(
        tmp,
        r#"{{"data":{{"x":"1","y":"2"}},"input_keys":["x"],"output_keys":["y"]}}"#
    )
    .unwrap();
    writeln!(
        tmp,
        r#"{{"data":{{"x":"3","y":"4"}},"input_keys":["x"],"output_keys":["y"]}}"#
    )
    .unwrap();

    let path = tmp.path().to_str().unwrap();
    let loaded = load_jsonl(path, vec!["x".to_string()], vec!["y".to_string()]);

    assert_eq!(loaded.len(), 2);
    assert_eq!(loaded[0].data["x"], json!("1"));
    assert_eq!(loaded[0].data["y"], json!("2"));
    assert_eq!(loaded[1].data["x"], json!("3"));
    assert_eq!(loaded[1].data["y"], json!("4"));
}

#[test]
fn serialize_save_jsonl_produces_valid_json_per_line() {
    let examples = vec![
        make_example(vec![("a", json!("alpha"))], vec!["a"], vec![]),
        make_example(vec![("b", json!("beta"))], vec!["b"], vec![]),
    ];

    let tmp = NamedTempFile::new().expect("Failed to create temp file");
    let path = tmp.path().to_str().unwrap().to_string();

    save_examples_as_jsonl(&path, examples);

    let content = std::fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = content.lines().collect();
    assert_eq!(lines.len(), 2);

    // Each line must be valid JSON
    for line in &lines {
        let parsed: Result<serde_json::Value, _> = serde_json::from_str(line);
        assert!(parsed.is_ok(), "Line is not valid JSON: {}", line);
    }
}

#[test]
fn serialize_roundtrip_preserves_complex_values() {
    let examples = vec![make_example(
        vec![
            ("text", json!("Hello \"world\" with \n newlines")),
            ("count", json!(42)),
            ("flag", json!(true)),
            ("nested", json!({"inner": [1, 2, 3]})),
        ],
        vec!["text"],
        vec!["count", "flag", "nested"],
    )];

    let tmp = NamedTempFile::new().expect("Failed to create temp file");
    let path = tmp.path().to_str().unwrap().to_string();

    save_examples_as_jsonl(&path, examples.clone());

    let loaded = load_jsonl(
        &path,
        vec!["text".to_string()],
        vec!["count".to_string(), "flag".to_string(), "nested".to_string()],
    );

    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].data["text"], json!("Hello \"world\" with \n newlines"));
    assert_eq!(loaded[0].data["count"], json!(42));
    assert_eq!(loaded[0].data["flag"], json!(true));
    assert_eq!(loaded[0].data["nested"], json!({"inner": [1, 2, 3]}));
}

// ============================================================================
// Additional edge case tests
// ============================================================================

#[test]
fn feedback_metric_serialization_roundtrip() {
    let fm = FeedbackMetric::new(0.77, "Partial match")
        .add_metadata("detail", json!("some info"));

    let serialized = serde_json::to_string(&fm).unwrap();
    let deserialized: FeedbackMetric = serde_json::from_str(&serialized).unwrap();

    assert_eq!(deserialized.score, 0.77);
    assert_eq!(deserialized.feedback, "Partial match");
    assert_eq!(deserialized.metadata["detail"], json!("some info"));
}

#[test]
fn execution_trace_serialization_roundtrip() {
    let inputs = make_example(vec![("q", json!("test"))], vec!["q"], vec![]);
    let outputs = make_prediction(vec![("a", json!("result"))]);
    let trace = ExecutionTrace::simple(inputs, outputs)
        .with_feedback(FeedbackMetric::new(0.9, "Good"));

    let serialized = serde_json::to_string(&trace).unwrap();
    let deserialized: ExecutionTrace = serde_json::from_str(&serialized).unwrap();

    assert!(deserialized.is_successful());
    assert_eq!(deserialized.score(), Some(0.9));
}

#[test]
fn graph_clone() {
    let mut graph = Graph::new();
    let id = graph.add_node(NodeType::Root, vec![], None);
    graph.set_output(id, make_prediction(vec![("x", json!(1))]));

    let cloned = graph.clone();
    assert_eq!(cloned.nodes.len(), 1);
    assert_eq!(
        cloned.get_node(0).unwrap().output.as_ref().unwrap().data["x"],
        json!(1)
    );
}

#[test]
fn multi_objective_weighted_all_zeros() {
    let mut objectives = HashMap::new();
    objectives.insert("a".to_string(), (0.0, "zero".to_string()));
    objectives.insert("b".to_string(), (0.0, "also zero".to_string()));

    let fm = multi_objective_feedback(&objectives, None);
    assert_eq!(fm.score, 0.0);
}

#[test]
fn multi_objective_weighted_all_perfect() {
    let mut objectives = HashMap::new();
    objectives.insert("a".to_string(), (1.0, "perfect".to_string()));
    objectives.insert("b".to_string(), (1.0, "also perfect".to_string()));

    let fm = multi_objective_feedback(&objectives, None);
    assert!((fm.score - 1.0).abs() < 0.001);
}

#[test]
fn dataloader_load_csv_single_column() {
    let mut tmp = NamedTempFile::with_suffix(".csv").expect("Failed to create temp file");
    let content = "name\nAlice\nBob\nCharlie\n";
    write!(tmp, "{}", content).expect("Failed to write");

    let path = tmp.path().to_str().unwrap();
    let examples = DataLoader::load_csv(
        path,
        ',',
        vec!["name".to_string()],
        vec![],
        true,
    )
    .expect("load_csv single column failed");

    assert_eq!(examples.len(), 3);
}

#[test]
fn dataloader_save_csv_and_load_roundtrip() {
    let examples = vec![
        make_example(
            vec![("city", json!("Paris")), ("country", json!("France"))],
            vec!["city"],
            vec!["country"],
        ),
        make_example(
            vec![("city", json!("Tokyo")), ("country", json!("Japan"))],
            vec!["city"],
            vec!["country"],
        ),
    ];

    let tmp = NamedTempFile::with_suffix(".csv").expect("Failed to create temp file");
    let path = tmp.path().to_str().unwrap().to_string();

    DataLoader::save_csv(&path, examples, ',').expect("save_csv failed");

    let loaded = DataLoader::load_csv(
        &path,
        ',',
        vec![],
        vec![],
        true,
    )
    .expect("load_csv roundtrip failed");

    assert_eq!(loaded.len(), 2);
}

#[test]
fn string_similarity_single_word_exact() {
    let fm = string_similarity_feedback("rust", "rust");
    assert_eq!(fm.score, 1.0);
}

#[test]
fn string_similarity_completely_different_long_strings() {
    let fm = string_similarity_feedback(
        "the quick brown fox jumps",
        "lazy dogs sleep all day long",
    );
    assert_eq!(fm.score, 0.0);
}

#[test]
fn tracked_value_source_none_by_default_for_plain_values() {
    let tv = TrackedValue::new(json!(null), None);
    assert_eq!(tv.value, json!(null));
    assert!(tv.source.is_none());
}

#[test]
fn execution_trace_builder_no_outputs_has_no_score() {
    let inputs = make_example(vec![("q", json!("?"))], vec!["q"], vec![]);
    let trace = ExecutionTrace::builder(inputs).build();
    assert_eq!(trace.score(), None);
    assert!(!trace.is_successful());
}
