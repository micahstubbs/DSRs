use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use tracing::debug;

use crate::Example;
use crate::core::MetaSignature;

/// Serializable representation of a module's optimized state.
///
/// This captures the learnable parameters of a DSRs module:
/// instructions and demonstrations. Can be saved to JSON and loaded back.
///
/// Mirrors Python DSPy's `module.save()` / `module.load()` functionality.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModuleState {
    /// Version tag for forward compatibility.
    pub version: String,
    /// Per-predictor state, keyed by predictor path (e.g., "generate", "analyzer.predict").
    pub predictors: HashMap<String, PredictorState>,
    /// Optional metadata (optimizer used, score, timestamp, etc.).
    #[serde(default)]
    pub metadata: HashMap<String, Value>,
}

/// Serializable state of a single predictor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictorState {
    /// The optimized instruction text.
    pub instruction: String,
    /// Demonstration examples (input/output pairs).
    pub demos: Vec<DemoState>,
}

/// Serializable representation of a single demo.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemoState {
    /// Field name -> value mapping for all fields.
    pub fields: HashMap<String, Value>,
    /// Which fields are inputs.
    pub input_keys: Vec<String>,
    /// Which fields are outputs.
    pub output_keys: Vec<String>,
}

impl ModuleState {
    /// Create a new empty state.
    pub fn new() -> Self {
        Self {
            version: "1.0.0".to_string(),
            predictors: HashMap::new(),
            metadata: HashMap::new(),
        }
    }

    /// Add a predictor's state.
    pub fn add_predictor(&mut self, name: impl Into<String>, state: PredictorState) {
        self.predictors.insert(name.into(), state);
    }

    /// Add metadata.
    pub fn with_metadata(mut self, key: impl Into<String>, value: Value) -> Self {
        self.metadata.insert(key.into(), value);
        self
    }

    /// Save state to a JSON file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, json)?;
        debug!(path = %path.display(), "module state saved");
        Ok(())
    }

    /// Load state from a JSON file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let json = std::fs::read_to_string(path)?;
        let state: Self = serde_json::from_str(&json)?;
        debug!(
            path = %path.display(),
            predictor_count = state.predictors.len(),
            "module state loaded"
        );
        Ok(state)
    }

    /// Save state to a JSON string.
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Load state from a JSON string.
    pub fn from_json(json: &str) -> Result<Self> {
        Ok(serde_json::from_str(json)?)
    }
}

impl Default for ModuleState {
    fn default() -> Self {
        Self::new()
    }
}

impl PredictorState {
    /// Create from a MetaSignature.
    pub fn from_signature(sig: &dyn MetaSignature) -> Self {
        let demos = sig
            .demos()
            .into_iter()
            .map(|example| DemoState {
                fields: example
                    .data
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
                input_keys: example.input_keys.clone(),
                output_keys: example.output_keys.clone(),
            })
            .collect();

        Self {
            instruction: sig.instruction(),
            demos,
        }
    }

    /// Convert demos back to Example format.
    pub fn demos_as_examples(&self) -> Vec<Example> {
        self.demos
            .iter()
            .map(|demo| {
                Example::new(
                    demo.fields.clone(),
                    demo.input_keys.clone(),
                    demo.output_keys.clone(),
                )
            })
            .collect()
    }
}

/// Trait for modules that support save/load.
pub trait Saveable {
    /// Extract the current state for serialization.
    fn save_state(&self) -> ModuleState;

    /// Restore state from a deserialized ModuleState.
    fn load_state(&mut self, state: &ModuleState) -> Result<()>;

    /// Save to file.
    fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        self.save_state().save(path)
    }

    /// Load from file.
    fn load(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let state = ModuleState::load(path)?;
        self.load_state(&state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::NamedTempFile;

    #[test]
    fn test_module_state_roundtrip() {
        let mut state = ModuleState::new();
        state.add_predictor(
            "predict",
            PredictorState {
                instruction: "Answer the question accurately.".to_string(),
                demos: vec![DemoState {
                    fields: HashMap::from([
                        ("question".to_string(), serde_json::json!("What is 2+2?")),
                        ("answer".to_string(), serde_json::json!("4")),
                    ]),
                    input_keys: vec!["question".to_string()],
                    output_keys: vec!["answer".to_string()],
                }],
            },
        );

        let json = state.to_json().unwrap();
        let loaded = ModuleState::from_json(&json).unwrap();

        assert_eq!(loaded.predictors.len(), 1);
        let pred = loaded.predictors.get("predict").unwrap();
        assert_eq!(pred.instruction, "Answer the question accurately.");
        assert_eq!(pred.demos.len(), 1);
    }

    #[test]
    fn test_save_load_file() {
        let mut state = ModuleState::new();
        state.add_predictor(
            "test",
            PredictorState {
                instruction: "Test instruction".to_string(),
                demos: vec![],
            },
        );

        let tmpfile = NamedTempFile::new().unwrap();
        state.save(tmpfile.path()).unwrap();

        let loaded = ModuleState::load(tmpfile.path()).unwrap();
        assert_eq!(loaded.predictors.len(), 1);
        assert_eq!(
            loaded.predictors.get("test").unwrap().instruction,
            "Test instruction"
        );
    }

    #[test]
    fn test_predictor_state_demos() {
        let state = PredictorState {
            instruction: "test".to_string(),
            demos: vec![DemoState {
                fields: HashMap::from([
                    ("q".to_string(), serde_json::json!("hello")),
                    ("a".to_string(), serde_json::json!("world")),
                ]),
                input_keys: vec!["q".to_string()],
                output_keys: vec!["a".to_string()],
            }],
        };

        let examples = state.demos_as_examples();
        assert_eq!(examples.len(), 1);
        assert_eq!(examples[0].input_keys, vec!["q".to_string()]);
        assert_eq!(examples[0].output_keys, vec!["a".to_string()]);
    }
}
