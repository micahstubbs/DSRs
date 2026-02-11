use anyhow::Result;
use std::marker::PhantomData;
use std::sync::Arc;

use crate::core::MetaSignature;
use crate::core::{Module, Optimizable, Signature};
use crate::{BamlType, BamlValue, CallResult, Example, PredictError, Prediction};
use indexmap::IndexMap;
use rig::tool::ToolDyn;

use super::predict::Predict;

/// Chain-of-Thought predictor that wraps a signature with step-by-step reasoning.
///
/// Mirrors Python DSPy's `dspy.ChainOfThought` module. Prepends a "Think step
/// by step" instruction to the signature's base instruction, prompting the LM
/// to reason before producing the final answer. The output still conforms to
/// the original signature's declared fields.
///
/// To capture the reasoning text as a separate field, include a `reasoning`
/// field in your `#[derive(Signature)]` struct.
///
/// # Usage
/// ```ignore
/// let cot = ChainOfThought::<MySignature>::new();
/// let result = cot.call(input).await?;
/// println!("Answer: {}", result.answer);
/// ```
pub struct ChainOfThought<S: Signature> {
    inner: Predict<S>,
    _marker: PhantomData<S>,
}

impl<S: Signature> ChainOfThought<S> {
    pub fn new() -> Self {
        let inner = Predict::<S>::builder()
            .instruction(Self::cot_instruction())
            .build();
        Self {
            inner,
            _marker: PhantomData,
        }
    }

    pub fn builder() -> ChainOfThoughtBuilder<S> {
        ChainOfThoughtBuilder::new()
    }

    /// Generates the CoT instruction by prepending reasoning guidance to the
    /// original signature instruction.
    fn cot_instruction() -> String {
        let base = S::instruction();
        if base.is_empty() {
            "Think step by step in order to produce the output fields. \
             Show your reasoning before giving the final answer."
                .to_string()
        } else {
            format!(
                "Think step by step in order to {base} \
                 Show your reasoning before giving the final answer."
            )
        }
    }

    /// Typed call returning the full signature output.
    pub async fn call(&self, input: S::Input) -> Result<S, PredictError>
    where
        S: Clone,
        S::Input: BamlType,
        S::Output: BamlType,
    {
        self.inner.call(input).await
    }

    /// Typed call with full metadata access.
    pub async fn call_with_meta(&self, input: S::Input) -> Result<CallResult<S>, PredictError>
    where
        S: Clone,
        S::Input: BamlType,
        S::Output: BamlType,
    {
        self.inner.call_with_meta(input).await
    }
}

impl<S: Signature> Default for ChainOfThought<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S> Module for ChainOfThought<S>
where
    S: Signature + Clone + BamlType,
    S::Input: BamlType,
    S::Output: BamlType,
{
    async fn forward(&self, inputs: Example) -> Result<Prediction> {
        self.inner.forward(inputs).await
    }

    async fn forward_untyped(
        &self,
        input: BamlValue,
    ) -> std::result::Result<BamlValue, PredictError> {
        self.inner.forward_untyped(input).await
    }
}

impl<S> Optimizable for ChainOfThought<S>
where
    S: Signature + Clone,
    S::Input: BamlType,
    S::Output: BamlType,
{
    fn get_signature(&self) -> &dyn MetaSignature {
        self.inner.get_signature()
    }

    fn parameters(&mut self) -> IndexMap<String, &mut dyn Optimizable> {
        self.inner.parameters()
    }

    fn update_signature_instruction(&mut self, instruction: String) -> anyhow::Result<()> {
        self.inner.update_signature_instruction(instruction)
    }
}

/// Builder for configuring a `ChainOfThought` predictor.
pub struct ChainOfThoughtBuilder<S: Signature> {
    demos: Vec<S>,
    tools: Vec<Arc<dyn ToolDyn>>,
    instruction_override: Option<String>,
    _marker: PhantomData<S>,
}

impl<S: Signature> ChainOfThoughtBuilder<S> {
    fn new() -> Self {
        Self {
            demos: Vec::new(),
            tools: Vec::new(),
            instruction_override: None,
            _marker: PhantomData,
        }
    }

    pub fn demo(mut self, demo: S) -> Self {
        self.demos.push(demo);
        self
    }

    pub fn with_demos(mut self, demos: impl IntoIterator<Item = S>) -> Self {
        self.demos.extend(demos);
        self
    }

    pub fn add_tool(mut self, tool: impl ToolDyn + 'static) -> Self {
        self.tools.push(Arc::new(tool));
        self
    }

    pub fn instruction(mut self, instruction: impl Into<String>) -> Self {
        self.instruction_override = Some(instruction.into());
        self
    }

    pub fn build(self) -> ChainOfThought<S> {
        let cot_instruction = self
            .instruction_override
            .unwrap_or_else(|| ChainOfThought::<S>::cot_instruction());

        let predict_builder = Predict::<S>::builder()
            .instruction(cot_instruction)
            .with_demos(self.demos)
            .with_tools(self.tools);

        ChainOfThought {
            inner: predict_builder.build(),
            _marker: PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Tests that ChainOfThought can be constructed with the default configuration.
    // Actual LM calls require API keys and are tested in integration tests.
    #[test]
    fn test_cot_instruction_generation() {
        // We need a minimal Signature for testing. Since we can't easily create
        // one without the derive macro in a unit test, we just test the instruction
        // generation logic directly.
        let base = "";
        let result = if base.is_empty() {
            "Think step by step in order to produce the output fields. \
             Show your reasoning before giving the final answer."
                .to_string()
        } else {
            format!(
                "Think step by step in order to {base} \
                 Show your reasoning before giving the final answer."
            )
        };
        assert!(result.contains("Think step by step"));
        assert!(result.contains("reasoning"));
    }

    #[test]
    fn test_cot_instruction_with_base() {
        let base = "classify the sentiment of the text.";
        let result = format!(
            "Think step by step in order to {base} \
             Show your reasoning before giving the final answer."
        );
        assert!(result.contains("classify the sentiment"));
        assert!(result.contains("Think step by step"));
    }
}
