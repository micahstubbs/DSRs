//! Comprehensive unit tests for DSRs core modules.
//!
//! Covers: PredictError, ParseError, ConversionError, LmError, Message, Chat,
//! LmUsage, ConstraintKind, Example, and Prediction.

use std::collections::HashMap;
use std::io;
use std::time::Duration;

use serde_json::{Value, json};

use dspy_rs::{
    BamlConvertError, BamlValue, ConversionError, ErrorClass, LmError, LmUsage, ParseError,
    PredictError,
};
use dspy_rs::core::lm::chat::{Chat, Message};
use dspy_rs::core::signature::ConstraintKind;
use dspy_rs::data::example::Example;
use dspy_rs::data::prediction::Prediction;

// ---------------------------------------------------------------------------
// Helper builders
// ---------------------------------------------------------------------------

fn make_lm_usage(prompt: u64, completion: u64) -> LmUsage {
    LmUsage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: prompt + completion,
    }
}

fn make_example(pairs: Vec<(&str, &str)>, input_keys: Vec<&str>) -> Example {
    let data: HashMap<String, Value> = pairs
        .into_iter()
        .map(|(k, v)| (k.to_string(), Value::String(v.to_string())))
        .collect();
    let ik: Vec<String> = input_keys.iter().map(|s| s.to_string()).collect();
    Example::new(data, ik, vec![])
}

// ===========================================================================
// 1. PredictError
// ===========================================================================

mod predict_error_tests {
    use super::*;

    fn lm_error_network() -> LmError {
        LmError::Network {
            endpoint: "https://api.example.com".to_string(),
            source: io::Error::new(io::ErrorKind::ConnectionRefused, "refused"),
        }
    }

    fn lm_error_rate_limit() -> LmError {
        LmError::RateLimit {
            retry_after: Some(Duration::from_secs(30)),
        }
    }

    fn lm_error_provider() -> LmError {
        LmError::Provider {
            provider: "openai".to_string(),
            message: "internal server error".to_string(),
            source: None,
        }
    }

    #[test]
    fn lm_variant_class_and_retryable() {
        let err = PredictError::Lm {
            source: lm_error_network(),
        };
        assert_eq!(err.class(), ErrorClass::Temporary);
        assert!(err.is_retryable());
    }

    #[test]
    fn lm_variant_rate_limit() {
        let err = PredictError::Lm {
            source: lm_error_rate_limit(),
        };
        assert_eq!(err.class(), ErrorClass::Temporary);
        assert!(err.is_retryable());
    }

    #[test]
    fn lm_variant_provider_not_retryable() {
        let err = PredictError::Lm {
            source: lm_error_provider(),
        };
        assert_eq!(err.class(), ErrorClass::Internal);
        assert!(!err.is_retryable());
    }

    #[test]
    fn parse_variant_class_and_retryable() {
        let parse_err = ParseError::MissingField {
            field: "answer".to_string(),
            raw_response: "{}".to_string(),
        };
        let err = PredictError::Parse {
            source: parse_err,
            raw_response: "{}".to_string(),
            lm_usage: LmUsage::default(),
        };
        assert_eq!(err.class(), ErrorClass::BadResponse);
        assert!(err.is_retryable());
    }

    #[test]
    fn conversion_variant_class_and_retryable() {
        let conv_err = ConversionError::TypeMismatch {
            expected: "String",
            actual: "Int".to_string(),
        };
        let err = PredictError::Conversion {
            source: conv_err,
            parsed: BamlValue::Int(42),
        };
        assert_eq!(err.class(), ErrorClass::Internal);
        assert!(!err.is_retryable());
    }

    #[test]
    fn display_messages() {
        let err = PredictError::Lm {
            source: lm_error_network(),
        };
        assert_eq!(format!("{err}"), "LLM call failed");

        let parse_err = ParseError::MissingField {
            field: "answer".to_string(),
            raw_response: "{}".to_string(),
        };
        let err = PredictError::Parse {
            source: parse_err,
            raw_response: "{}".to_string(),
            lm_usage: LmUsage::default(),
        };
        assert_eq!(format!("{err}"), "failed to parse LLM response");

        let conv_err = ConversionError::TypeMismatch {
            expected: "String",
            actual: "Int".to_string(),
        };
        let err = PredictError::Conversion {
            source: conv_err,
            parsed: BamlValue::Null,
        };
        assert_eq!(
            format!("{err}"),
            "failed to convert parsed value to output type"
        );
    }
}

// ===========================================================================
// 2. ParseError
// ===========================================================================

mod parse_error_tests {
    use super::*;
    use dspy_rs::JsonishError;

    #[test]
    fn missing_field_field_extraction() {
        let err = ParseError::MissingField {
            field: "answer".to_string(),
            raw_response: "raw".to_string(),
        };
        assert_eq!(err.field(), Some("answer"));
        assert_eq!(err.fields(), vec!["answer"]);
    }

    #[test]
    fn extraction_failed_field_extraction() {
        let err = ParseError::ExtractionFailed {
            field: "summary".to_string(),
            raw_response: "garbage".to_string(),
            reason: "no match".to_string(),
        };
        assert_eq!(err.field(), Some("summary"));
        assert_eq!(err.fields(), vec!["summary"]);
    }

    #[test]
    fn coercion_failed_field_extraction() {
        let err = ParseError::CoercionFailed {
            field: "count".to_string(),
            expected_type: "i64".to_string(),
            raw_text: "abc".to_string(),
            source: JsonishError::from(anyhow::anyhow!("not a number")),
        };
        assert_eq!(err.field(), Some("count"));
        assert_eq!(err.fields(), vec!["count"]);
    }

    #[test]
    fn assert_failed_field_extraction() {
        let err = ParseError::AssertFailed {
            field: "age".to_string(),
            label: "positive".to_string(),
            expression: "this > 0".to_string(),
            value: BamlValue::Int(-1),
        };
        assert_eq!(err.field(), Some("age"));
        assert_eq!(err.fields(), vec!["age"]);
    }

    #[test]
    fn multiple_has_no_single_field() {
        let inner = vec![
            ParseError::MissingField {
                field: "a".to_string(),
                raw_response: "".to_string(),
            },
            ParseError::MissingField {
                field: "b".to_string(),
                raw_response: "".to_string(),
            },
        ];
        let err = ParseError::Multiple {
            errors: inner,
            partial: None,
        };
        assert_eq!(err.field(), None);
        let fields = err.fields();
        assert_eq!(fields.len(), 2);
        assert!(fields.contains(&"a"));
        assert!(fields.contains(&"b"));
    }

    #[test]
    fn multiple_empty_errors() {
        let err = ParseError::Multiple {
            errors: vec![],
            partial: None,
        };
        assert!(err.fields().is_empty());
    }

    #[test]
    fn display_messages() {
        let err = ParseError::MissingField {
            field: "answer".to_string(),
            raw_response: "{}".to_string(),
        };
        assert_eq!(
            format!("{err}"),
            "field `answer` not found in response"
        );

        let err = ParseError::ExtractionFailed {
            field: "summary".to_string(),
            raw_response: "raw".to_string(),
            reason: "regex failed".to_string(),
        };
        assert_eq!(
            format!("{err}"),
            "could not extract field `summary` from response"
        );

        let inner = vec![
            ParseError::MissingField {
                field: "x".to_string(),
                raw_response: "".to_string(),
            },
            ParseError::MissingField {
                field: "y".to_string(),
                raw_response: "".to_string(),
            },
            ParseError::MissingField {
                field: "z".to_string(),
                raw_response: "".to_string(),
            },
        ];
        let err = ParseError::Multiple {
            errors: inner,
            partial: None,
        };
        assert_eq!(format!("{err}"), "3 field(s) failed to parse");
    }
}

// ===========================================================================
// 3. ConversionError
// ===========================================================================

mod conversion_error_tests {
    use super::*;

    #[test]
    fn type_mismatch_display() {
        let err = ConversionError::TypeMismatch {
            expected: "String",
            actual: "Int".to_string(),
        };
        assert_eq!(format!("{err}"), "expected String, got Int");
    }

    #[test]
    fn missing_field_display() {
        let err = ConversionError::MissingField {
            class: "Person".to_string(),
            field: "name".to_string(),
        };
        assert_eq!(
            format!("{err}"),
            "missing required field `name` in class `Person`"
        );
    }

    #[test]
    fn unknown_variant_display() {
        let err = ConversionError::UnknownVariant {
            enum_name: "Color".to_string(),
            got: "purple".to_string(),
            valid_variants: vec!["red".into(), "green".into(), "blue".into()],
        };
        assert_eq!(
            format!("{err}"),
            "enum `Color` has no variant `purple`"
        );
    }

    #[test]
    fn from_baml_convert_error() {
        let baml_err = BamlConvertError::new(vec![], "bool", "String", "type mismatch");
        let err: ConversionError = baml_err.into();
        match err {
            ConversionError::TypeMismatch { expected, actual } => {
                assert_eq!(expected, "bool");
                assert_eq!(actual, "String");
            }
            other => panic!("expected TypeMismatch, got {other:?}"),
        }
    }
}

// ===========================================================================
// 4. LmError
// ===========================================================================

mod lm_error_tests {
    use super::*;

    #[test]
    fn network_class_and_retryable() {
        let err = LmError::Network {
            endpoint: "https://api.example.com".to_string(),
            source: io::Error::new(io::ErrorKind::ConnectionRefused, "refused"),
        };
        assert_eq!(err.class(), ErrorClass::Temporary);
        assert!(err.is_retryable());
    }

    #[test]
    fn rate_limit_class_and_retryable() {
        let err = LmError::RateLimit {
            retry_after: Some(Duration::from_secs(60)),
        };
        assert_eq!(err.class(), ErrorClass::Temporary);
        assert!(err.is_retryable());
    }

    #[test]
    fn rate_limit_without_retry_after() {
        let err = LmError::RateLimit { retry_after: None };
        assert_eq!(err.class(), ErrorClass::Temporary);
        assert!(err.is_retryable());
    }

    #[test]
    fn invalid_response_5xx_temporary_and_retryable() {
        let err = LmError::InvalidResponse {
            status: 502,
            body: "Bad Gateway".to_string(),
        };
        assert_eq!(err.class(), ErrorClass::Temporary);
        assert!(err.is_retryable());
    }

    #[test]
    fn invalid_response_500_boundary() {
        let err = LmError::InvalidResponse {
            status: 500,
            body: "Internal Server Error".to_string(),
        };
        assert_eq!(err.class(), ErrorClass::Temporary);
        assert!(err.is_retryable());
    }

    #[test]
    fn invalid_response_4xx_bad_request_not_retryable() {
        let err = LmError::InvalidResponse {
            status: 400,
            body: "Bad Request".to_string(),
        };
        assert_eq!(err.class(), ErrorClass::BadRequest);
        assert!(!err.is_retryable());
    }

    #[test]
    fn invalid_response_499_not_retryable() {
        let err = LmError::InvalidResponse {
            status: 499,
            body: "Client Closed Request".to_string(),
        };
        assert_eq!(err.class(), ErrorClass::BadRequest);
        assert!(!err.is_retryable());
    }

    #[test]
    fn timeout_class_and_retryable() {
        let err = LmError::Timeout {
            after: Duration::from_secs(30),
        };
        assert_eq!(err.class(), ErrorClass::Temporary);
        assert!(err.is_retryable());
    }

    #[test]
    fn provider_class_and_not_retryable() {
        let err = LmError::Provider {
            provider: "anthropic".to_string(),
            message: "unknown error".to_string(),
            source: None,
        };
        assert_eq!(err.class(), ErrorClass::Internal);
        assert!(!err.is_retryable());
    }

    #[test]
    fn provider_with_boxed_source() {
        let inner = io::Error::new(io::ErrorKind::Other, "inner");
        let err = LmError::Provider {
            provider: "gemini".to_string(),
            message: "wrap".to_string(),
            source: Some(Box::new(inner)),
        };
        assert_eq!(err.class(), ErrorClass::Internal);
        assert!(!err.is_retryable());
    }

    #[test]
    fn display_messages() {
        let err = LmError::Network {
            endpoint: "https://api.example.com".to_string(),
            source: io::Error::new(io::ErrorKind::ConnectionRefused, "refused"),
        };
        assert_eq!(
            format!("{err}"),
            "could not reach https://api.example.com"
        );

        let err = LmError::RateLimit {
            retry_after: None,
        };
        assert_eq!(format!("{err}"), "rate limited by provider");

        let err = LmError::InvalidResponse {
            status: 503,
            body: "Service Unavailable".to_string(),
        };
        assert_eq!(
            format!("{err}"),
            "invalid response from provider: HTTP 503"
        );

        let err = LmError::Timeout {
            after: Duration::from_secs(30),
        };
        assert_eq!(format!("{err}"), "request timed out after 30s");

        let err = LmError::Provider {
            provider: "openai".to_string(),
            message: "quota exceeded".to_string(),
            source: None,
        };
        assert_eq!(
            format!("{err}"),
            "provider error from openai: quota exceeded"
        );
    }
}

// ===========================================================================
// 5. ErrorClass PartialEq
// ===========================================================================

mod error_class_tests {
    use super::*;

    #[test]
    fn equality() {
        assert_eq!(ErrorClass::BadRequest, ErrorClass::BadRequest);
        assert_eq!(ErrorClass::NotFound, ErrorClass::NotFound);
        assert_eq!(ErrorClass::Forbidden, ErrorClass::Forbidden);
        assert_eq!(ErrorClass::Temporary, ErrorClass::Temporary);
        assert_eq!(ErrorClass::BadResponse, ErrorClass::BadResponse);
        assert_eq!(ErrorClass::Internal, ErrorClass::Internal);
    }

    #[test]
    fn inequality() {
        assert_ne!(ErrorClass::BadRequest, ErrorClass::Temporary);
        assert_ne!(ErrorClass::NotFound, ErrorClass::Internal);
        assert_ne!(ErrorClass::Forbidden, ErrorClass::BadResponse);
    }
}

// ===========================================================================
// 6. Message
// ===========================================================================

mod message_tests {
    use super::*;

    #[test]
    fn user_construction() {
        let msg = Message::user("hello");
        assert_eq!(msg.content(), "hello");
        let json = msg.to_json();
        assert_eq!(json["role"], "user");
        assert_eq!(json["content"], "hello");
    }

    #[test]
    fn assistant_construction() {
        let msg = Message::assistant("world");
        assert_eq!(msg.content(), "world");
        let json = msg.to_json();
        assert_eq!(json["role"], "assistant");
        assert_eq!(json["content"], "world");
    }

    #[test]
    fn system_construction() {
        let msg = Message::system("you are helpful");
        assert_eq!(msg.content(), "you are helpful");
        let json = msg.to_json();
        assert_eq!(json["role"], "system");
        assert_eq!(json["content"], "you are helpful");
    }

    #[test]
    fn new_with_roles() {
        let sys = Message::new("system", "sys");
        assert_eq!(sys.content(), "sys");
        let usr = Message::new("user", "usr");
        assert_eq!(usr.content(), "usr");
        let ast = Message::new("assistant", "ast");
        assert_eq!(ast.content(), "ast");
    }

    #[test]
    #[should_panic(expected = "Invalid role")]
    fn new_invalid_role_panics() {
        Message::new("moderator", "nope");
    }

    #[test]
    fn json_roundtrip() {
        let original = Message::user("roundtrip test");
        let json_val = original.to_json();
        // Reconstruct from JSON
        let role = json_val["role"].as_str().unwrap();
        let content = json_val["content"].as_str().unwrap();
        let reconstructed = Message::new(role, content);
        assert_eq!(reconstructed.content(), original.content());
    }

    #[test]
    fn serde_json_roundtrip() {
        let original = Message::assistant("serde test");
        let serialized = serde_json::to_string(&original).unwrap();
        let deserialized: Message = serde_json::from_str(&serialized).unwrap();
        assert_eq!(deserialized.content(), "serde test");
    }

    #[test]
    fn into_string_types() {
        // Verify that `impl Into<String>` works with String and &str.
        let msg1 = Message::user("static str");
        let msg2 = Message::user(String::from("owned string"));
        assert_eq!(msg1.content(), "static str");
        assert_eq!(msg2.content(), "owned string");
    }

    #[test]
    fn content_returns_owned_string() {
        let msg = Message::system("test content");
        let c1 = msg.content();
        let c2 = msg.content();
        assert_eq!(c1, c2);
        assert_eq!(c1, "test content");
    }

    #[test]
    fn clone_preserves_content() {
        let original = Message::user("cloneable");
        let cloned = original.clone();
        assert_eq!(original.content(), cloned.content());
    }

    #[test]
    fn debug_format() {
        let msg = Message::user("debug test");
        let debug_str = format!("{msg:?}");
        assert!(debug_str.contains("User"));
        assert!(debug_str.contains("debug test"));
    }
}

// ===========================================================================
// 7. Chat
// ===========================================================================

mod chat_tests {
    use super::*;

    #[test]
    fn new_empty() {
        let chat = Chat::new(vec![]);
        assert_eq!(chat.len(), 0);
        assert!(chat.is_empty());
    }

    #[test]
    fn new_with_messages() {
        let chat = Chat::new(vec![
            Message::system("sys"),
            Message::user("usr"),
        ]);
        assert_eq!(chat.len(), 2);
        assert!(!chat.is_empty());
    }

    #[test]
    fn push_increments_length() {
        let mut chat = Chat::new(vec![]);
        chat.push("user", "hello");
        assert_eq!(chat.len(), 1);
        chat.push("assistant", "hi");
        assert_eq!(chat.len(), 2);
    }

    #[test]
    fn push_message_direct() {
        let mut chat = Chat::new(vec![]);
        chat.push_message(Message::system("system prompt"));
        assert_eq!(chat.len(), 1);
        assert_eq!(chat.messages[0].content(), "system prompt");
    }

    #[test]
    fn pop_returns_last_and_decrements() {
        let mut chat = Chat::new(vec![
            Message::user("first"),
            Message::user("second"),
        ]);
        let popped = chat.pop();
        assert!(popped.is_some());
        assert_eq!(popped.unwrap().content(), "second");
        assert_eq!(chat.len(), 1);
    }

    #[test]
    fn pop_empty_returns_none() {
        let mut chat = Chat::new(vec![]);
        assert!(chat.pop().is_none());
    }

    #[test]
    fn to_json_structure() {
        let chat = Chat::new(vec![
            Message::system("system"),
            Message::user("user msg"),
            Message::assistant("assistant msg"),
        ]);
        let json = chat.to_json();
        let arr = json.as_array().unwrap();
        assert_eq!(arr.len(), 3);
        assert_eq!(arr[0]["role"], "system");
        assert_eq!(arr[0]["content"], "system");
        assert_eq!(arr[1]["role"], "user");
        assert_eq!(arr[1]["content"], "user msg");
        assert_eq!(arr[2]["role"], "assistant");
        assert_eq!(arr[2]["content"], "assistant msg");
    }

    #[test]
    fn from_json_parses_correctly() {
        let json_input = json!([
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"}
        ]);
        let empty = Chat::new(vec![]);
        let chat = empty.from_json(json_input).unwrap();
        assert_eq!(chat.len(), 3);
        assert_eq!(chat.messages[0].content(), "system prompt");
        assert_eq!(chat.messages[1].content(), "question");
        assert_eq!(chat.messages[2].content(), "answer");
    }

    #[test]
    fn json_roundtrip() {
        let original = Chat::new(vec![
            Message::system("sys"),
            Message::user("user msg"),
            Message::assistant("asst msg"),
        ]);
        let json = original.to_json();
        let empty = Chat::new(vec![]);
        let restored = empty.from_json(json).unwrap();
        assert_eq!(restored.len(), original.len());
        for (a, b) in original.messages.iter().zip(restored.messages.iter()) {
            assert_eq!(a.content(), b.content());
        }
    }

    #[test]
    fn push_all_merges() {
        let mut chat1 = Chat::new(vec![Message::system("sys")]);
        let chat2 = Chat::new(vec![
            Message::user("q1"),
            Message::assistant("a1"),
        ]);
        chat1.push_all(&chat2);
        assert_eq!(chat1.len(), 3);
        assert_eq!(chat1.messages[1].content(), "q1");
        assert_eq!(chat1.messages[2].content(), "a1");
    }

    #[test]
    fn push_all_with_empty_source() {
        let mut chat = Chat::new(vec![Message::system("sys")]);
        let empty = Chat::new(vec![]);
        chat.push_all(&empty);
        assert_eq!(chat.len(), 1);
    }

    #[test]
    fn push_all_into_empty() {
        let mut chat = Chat::new(vec![]);
        let other = Chat::new(vec![Message::user("hello")]);
        chat.push_all(&other);
        assert_eq!(chat.len(), 1);
        assert_eq!(chat.messages[0].content(), "hello");
    }

    #[test]
    fn clone_is_independent() {
        let original = Chat::new(vec![Message::user("original")]);
        let mut cloned = original.clone();
        cloned.push("assistant", "added");
        assert_eq!(original.len(), 1);
        assert_eq!(cloned.len(), 2);
    }

    #[test]
    fn to_json_empty_chat() {
        let chat = Chat::new(vec![]);
        let json = chat.to_json();
        let arr = json.as_array().unwrap();
        assert!(arr.is_empty());
    }
}

// ===========================================================================
// 8. LmUsage
// ===========================================================================

mod lm_usage_tests {
    use super::*;

    #[test]
    fn default_is_zero() {
        let usage = LmUsage::default();
        assert_eq!(usage.prompt_tokens, 0);
        assert_eq!(usage.completion_tokens, 0);
        assert_eq!(usage.total_tokens, 0);
    }

    #[test]
    fn field_values() {
        let usage = make_lm_usage(100, 50);
        assert_eq!(usage.prompt_tokens, 100);
        assert_eq!(usage.completion_tokens, 50);
        assert_eq!(usage.total_tokens, 150);
    }

    #[test]
    fn add_two_usages() {
        let a = make_lm_usage(10, 20);
        let b = make_lm_usage(30, 40);
        let sum = a + b;
        assert_eq!(sum.prompt_tokens, 40);
        assert_eq!(sum.completion_tokens, 60);
        assert_eq!(sum.total_tokens, 100);
    }

    #[test]
    fn add_with_default() {
        let a = make_lm_usage(5, 10);
        let b = LmUsage::default();
        let sum = a + b;
        assert_eq!(sum.prompt_tokens, 5);
        assert_eq!(sum.completion_tokens, 10);
        assert_eq!(sum.total_tokens, 15);
    }

    #[test]
    fn clone_preserves_values() {
        let original = make_lm_usage(42, 58);
        let cloned = original.clone();
        assert_eq!(cloned.prompt_tokens, 42);
        assert_eq!(cloned.completion_tokens, 58);
        assert_eq!(cloned.total_tokens, 100);
    }

    #[test]
    fn serde_json_roundtrip() {
        let original = make_lm_usage(100, 200);
        let serialized = serde_json::to_string(&original).unwrap();
        let deserialized: LmUsage = serde_json::from_str(&serialized).unwrap();
        assert_eq!(deserialized.prompt_tokens, 100);
        assert_eq!(deserialized.completion_tokens, 200);
        assert_eq!(deserialized.total_tokens, 300);
    }

    #[test]
    fn debug_format() {
        let usage = make_lm_usage(1, 2);
        let debug_str = format!("{usage:?}");
        assert!(debug_str.contains("prompt_tokens"));
        assert!(debug_str.contains("completion_tokens"));
        assert!(debug_str.contains("total_tokens"));
    }
}

// ===========================================================================
// 9. ConstraintKind
// ===========================================================================

mod constraint_kind_tests {
    use super::*;

    #[test]
    fn partial_eq_same() {
        assert_eq!(ConstraintKind::Check, ConstraintKind::Check);
        assert_eq!(ConstraintKind::Assert, ConstraintKind::Assert);
    }

    #[test]
    fn partial_eq_different() {
        assert_ne!(ConstraintKind::Check, ConstraintKind::Assert);
        assert_ne!(ConstraintKind::Assert, ConstraintKind::Check);
    }

    #[test]
    fn clone_and_copy() {
        let original = ConstraintKind::Check;
        let copied = original; // Copy
        let cloned = original.clone(); // Clone
        assert_eq!(copied, ConstraintKind::Check);
        assert_eq!(cloned, ConstraintKind::Check);
    }

    #[test]
    fn debug_format() {
        assert_eq!(format!("{:?}", ConstraintKind::Check), "Check");
        assert_eq!(format!("{:?}", ConstraintKind::Assert), "Assert");
    }
}

// ===========================================================================
// 10. Example
// ===========================================================================

mod example_tests {
    use super::*;

    #[test]
    fn construction_with_explicit_output_keys() {
        let data: HashMap<String, Value> = HashMap::from([
            ("question".to_string(), json!("What is Rust?")),
            ("answer".to_string(), json!("A systems language")),
        ]);
        let ex = Example::new(
            data,
            vec!["question".to_string()],
            vec!["answer".to_string()],
        );
        assert_eq!(ex.input_keys, vec!["question"]);
        assert_eq!(ex.output_keys, vec!["answer"]);
    }

    #[test]
    fn construction_infers_output_keys() {
        let data: HashMap<String, Value> = HashMap::from([
            ("question".to_string(), json!("What?")),
            ("answer".to_string(), json!("42")),
            ("context".to_string(), json!("hitchhiker")),
        ]);
        let ex = Example::new(data, vec!["question".to_string()], vec![]);
        assert_eq!(ex.input_keys, vec!["question"]);
        // output_keys should be everything except question
        let mut ok = ex.output_keys.clone();
        ok.sort();
        assert_eq!(ok, vec!["answer", "context"]);
    }

    #[test]
    fn construction_empty_keys() {
        let data: HashMap<String, Value> = HashMap::from([
            ("a".to_string(), json!("1")),
        ]);
        let ex = Example::new(data, vec![], vec![]);
        assert!(ex.input_keys.is_empty());
        assert!(ex.output_keys.is_empty());
    }

    #[test]
    fn get_existing_key() {
        let ex = make_example(vec![("name", "Alice")], vec!["name"]);
        assert_eq!(ex.get("name", None), json!("Alice"));
    }

    #[test]
    fn get_missing_key_no_default() {
        let ex = make_example(vec![("name", "Alice")], vec!["name"]);
        // When key is missing and default is None, get returns empty string
        assert_eq!(ex.get("age", None), json!(""));
    }

    #[test]
    fn get_missing_key_with_default() {
        let ex = make_example(vec![("name", "Alice")], vec!["name"]);
        assert_eq!(ex.get("age", Some("unknown")), json!("unknown"));
    }

    #[test]
    fn keys_returns_all_data_keys() {
        let ex = make_example(
            vec![("a", "1"), ("b", "2"), ("c", "3")],
            vec!["a"],
        );
        let mut keys = ex.keys();
        keys.sort();
        assert_eq!(keys, vec!["a", "b", "c"]);
    }

    #[test]
    fn values_returns_all_data_values() {
        let ex = make_example(vec![("x", "10"), ("y", "20")], vec!["x"]);
        let mut values = ex.values();
        values.sort_by_key(|v| v.to_string());
        assert_eq!(values, vec![json!("10"), json!("20")]);
    }

    #[test]
    fn set_input_keys_recomputes_output_keys() {
        let mut ex = make_example(
            vec![("a", "1"), ("b", "2"), ("c", "3")],
            vec!["a"],
        );
        ex.set_input_keys(vec!["b".to_string()]);
        assert_eq!(ex.input_keys, vec!["b"]);
        let mut ok = ex.output_keys.clone();
        ok.sort();
        assert_eq!(ok, vec!["a", "c"]);
    }

    #[test]
    fn with_input_keys_returns_new_example() {
        let ex = make_example(
            vec![("a", "1"), ("b", "2"), ("c", "3")],
            vec!["a"],
        );
        let new_ex = ex.with_input_keys(vec!["c".to_string()]);
        // Original unchanged
        assert_eq!(ex.input_keys, vec!["a"]);
        // New has updated keys
        assert_eq!(new_ex.input_keys, vec!["c"]);
        let mut ok = new_ex.output_keys.clone();
        ok.sort();
        assert_eq!(ok, vec!["a", "b"]);
    }

    #[test]
    fn with_input_keys_preserves_data() {
        let ex = make_example(vec![("x", "1"), ("y", "2")], vec!["x"]);
        let new_ex = ex.with_input_keys(vec!["y".to_string()]);
        assert_eq!(new_ex.get("x", None), json!("1"));
        assert_eq!(new_ex.get("y", None), json!("2"));
    }

    #[test]
    fn without_removes_keys_from_data() {
        let ex = make_example(
            vec![("a", "1"), ("b", "2"), ("c", "3")],
            vec!["a", "b"],
        );
        let filtered = ex.without(vec!["b".to_string()]);
        let mut keys = filtered.keys();
        keys.sort();
        assert_eq!(keys, vec!["a", "c"]);
        assert_eq!(filtered.input_keys, vec!["a"]);
    }

    #[test]
    fn without_removes_from_output_keys() {
        let data: HashMap<String, Value> = HashMap::from([
            ("q".to_string(), json!("question")),
            ("a".to_string(), json!("answer")),
            ("c".to_string(), json!("context")),
        ]);
        let ex = Example::new(
            data,
            vec!["q".to_string()],
            vec!["a".to_string(), "c".to_string()],
        );
        let filtered = ex.without(vec!["c".to_string()]);
        assert_eq!(filtered.output_keys, vec!["a"]);
        assert_eq!(filtered.input_keys, vec!["q"]);
    }

    #[test]
    fn without_nonexistent_key_is_noop() {
        let ex = make_example(vec![("a", "1")], vec!["a"]);
        let filtered = ex.without(vec!["z".to_string()]);
        assert_eq!(filtered.keys(), ex.keys());
    }

    #[test]
    fn default_example() {
        let ex = Example::default();
        assert!(ex.data.is_empty());
        assert!(ex.input_keys.is_empty());
        assert!(ex.output_keys.is_empty());
        assert!(ex.node_id.is_none());
    }

    #[test]
    fn index_by_str() {
        let ex = make_example(vec![("key", "value")], vec!["key"]);
        assert_eq!(ex["key"], json!("value"));
    }

    #[test]
    fn index_by_string() {
        let ex = make_example(vec![("key", "value")], vec!["key"]);
        assert_eq!(ex[String::from("key")], json!("value"));
    }

    #[test]
    fn into_iter() {
        let ex = make_example(vec![("a", "1"), ("b", "2")], vec!["a"]);
        let collected: HashMap<String, Value> = ex.into_iter().collect();
        assert_eq!(collected.len(), 2);
        assert_eq!(collected["a"], json!("1"));
        assert_eq!(collected["b"], json!("2"));
    }

    #[test]
    fn serde_roundtrip() {
        let ex = make_example(vec![("q", "what"), ("a", "that")], vec!["q"]);
        let serialized = serde_json::to_string(&ex).unwrap();
        let deserialized: Example = serde_json::from_str(&serialized).unwrap();
        assert_eq!(deserialized.get("q", None), json!("what"));
        assert_eq!(deserialized.get("a", None), json!("that"));
        assert_eq!(deserialized.input_keys, vec!["q"]);
    }

    #[test]
    fn node_id_default_is_none() {
        let ex = make_example(vec![("a", "1")], vec!["a"]);
        assert!(ex.node_id.is_none());
    }
}

// ===========================================================================
// 11. Prediction
// ===========================================================================

mod prediction_tests {
    use super::*;

    fn make_prediction(pairs: Vec<(&str, &str)>) -> Prediction {
        let data: HashMap<String, Value> = pairs
            .into_iter()
            .map(|(k, v)| (k.to_string(), json!(v)))
            .collect();
        Prediction::new(data, LmUsage::default())
    }

    #[test]
    fn construction() {
        let pred = make_prediction(vec![("answer", "42")]);
        assert_eq!(pred.get("answer", None), json!("42"));
        assert_eq!(pred.lm_usage.prompt_tokens, 0);
    }

    #[test]
    fn construction_with_usage() {
        let data = HashMap::from([("answer".to_string(), json!("yes"))]);
        let usage = make_lm_usage(10, 20);
        let pred = Prediction::new(data, usage);
        assert_eq!(pred.lm_usage.prompt_tokens, 10);
        assert_eq!(pred.lm_usage.completion_tokens, 20);
        assert_eq!(pred.lm_usage.total_tokens, 30);
    }

    #[test]
    fn get_existing_key() {
        let pred = make_prediction(vec![("name", "Alice")]);
        assert_eq!(pred.get("name", None), json!("Alice"));
    }

    #[test]
    fn get_missing_key_no_default() {
        let pred = make_prediction(vec![("name", "Alice")]);
        assert_eq!(pred.get("age", None), json!(""));
    }

    #[test]
    fn get_missing_key_with_default() {
        let pred = make_prediction(vec![("name", "Alice")]);
        assert_eq!(pred.get("age", Some("unknown")), json!("unknown"));
    }

    #[test]
    fn keys_returns_all_data_keys() {
        let pred = make_prediction(vec![("a", "1"), ("b", "2"), ("c", "3")]);
        let mut keys = pred.keys();
        keys.sort();
        assert_eq!(keys, vec!["a", "b", "c"]);
    }

    #[test]
    fn values_returns_all_data_values() {
        let pred = make_prediction(vec![("x", "10"), ("y", "20")]);
        let mut values = pred.values();
        values.sort_by_key(|v| v.to_string());
        assert_eq!(values, vec![json!("10"), json!("20")]);
    }

    #[test]
    fn set_lm_usage_updates_and_returns_clone() {
        let mut pred = make_prediction(vec![("a", "1")]);
        let usage = make_lm_usage(100, 200);

        // set_lm_usage mutates self and returns a clone
        let returned = pred.set_lm_usage(usage);
        assert_eq!(returned.lm_usage.prompt_tokens, 100);
        assert_eq!(returned.lm_usage.completion_tokens, 200);
        assert_eq!(returned.lm_usage.total_tokens, 300);
    }

    #[test]
    fn set_lm_usage_mutates_in_place() {
        let mut pred = make_prediction(vec![("a", "1")]);
        let usage = make_lm_usage(50, 75);
        let _ = pred.set_lm_usage(usage);

        // The original should also be updated
        assert_eq!(pred.lm_usage.prompt_tokens, 50);
        assert_eq!(pred.lm_usage.completion_tokens, 75);
        assert_eq!(pred.lm_usage.total_tokens, 125);
    }

    #[test]
    fn default_prediction() {
        let pred = Prediction::default();
        assert!(pred.data.is_empty());
        assert_eq!(pred.lm_usage.prompt_tokens, 0);
        assert!(pred.node_id.is_none());
    }

    #[test]
    fn index_by_str() {
        let pred = make_prediction(vec![("key", "value")]);
        assert_eq!(pred["key"], json!("value"));
    }

    #[test]
    fn index_by_string() {
        let pred = make_prediction(vec![("key", "value")]);
        assert_eq!(pred[String::from("key")], json!("value"));
    }

    #[test]
    fn into_iter() {
        let pred = make_prediction(vec![("a", "1"), ("b", "2")]);
        let collected: HashMap<String, Value> = pred.into_iter().collect();
        assert_eq!(collected.len(), 2);
        assert_eq!(collected["a"], json!("1"));
        assert_eq!(collected["b"], json!("2"));
    }

    #[test]
    fn from_vec_of_pairs() {
        let pairs = vec![
            ("answer".to_string(), json!("42")),
            ("confidence".to_string(), json!("high")),
        ];
        let pred: Prediction = pairs.into();
        assert_eq!(pred.get("answer", None), json!("42"));
        assert_eq!(pred.get("confidence", None), json!("high"));
        assert_eq!(pred.lm_usage.prompt_tokens, 0);
        assert!(pred.node_id.is_none());
    }

    #[test]
    fn serde_roundtrip() {
        let mut pred = make_prediction(vec![("q", "what"), ("a", "that")]);
        pred.set_lm_usage(make_lm_usage(5, 10));

        let serialized = serde_json::to_string(&pred).unwrap();
        let deserialized: Prediction = serde_json::from_str(&serialized).unwrap();
        assert_eq!(deserialized.get("q", None), json!("what"));
        assert_eq!(deserialized.get("a", None), json!("that"));
        assert_eq!(deserialized.lm_usage.prompt_tokens, 5);
        assert_eq!(deserialized.lm_usage.completion_tokens, 10);
        assert_eq!(deserialized.lm_usage.total_tokens, 15);
    }

    #[test]
    fn node_id_default_is_none() {
        let pred = make_prediction(vec![("a", "1")]);
        assert!(pred.node_id.is_none());
    }

    #[test]
    fn clone_preserves_data() {
        let pred = make_prediction(vec![("x", "y")]);
        let cloned = pred.clone();
        assert_eq!(cloned.get("x", None), json!("y"));
    }

    #[test]
    fn get_tracked_returns_value_and_source() {
        let pred = make_prediction(vec![("answer", "42")]);
        let tracked = pred.get_tracked("answer");
        assert_eq!(tracked.value, json!("42"));
        // node_id is None, so source should be None
        assert!(tracked.source.is_none());
    }

    #[test]
    fn get_tracked_with_node_id() {
        let data = HashMap::from([("answer".to_string(), json!("42"))]);
        let mut pred = Prediction::new(data, LmUsage::default());
        pred.node_id = Some(7);
        let tracked = pred.get_tracked("answer");
        assert_eq!(tracked.value, json!("42"));
        assert_eq!(tracked.source, Some((7, "answer".to_string())));
    }

    #[test]
    fn empty_prediction_keys_and_values() {
        let pred = Prediction::default();
        assert!(pred.keys().is_empty());
        assert!(pred.values().is_empty());
    }
}
