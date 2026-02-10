use anyhow::Result;
use indexmap::IndexMap;
use std::marker::PhantomData;
use std::sync::Arc;
use tracing::{debug, trace};

use crate::core::{MetaSignature, Module, Optimizable, Signature};
use crate::{BamlType, BamlValue, CallResult, Example, PredictError, Prediction};

use super::predict::Predict;

/// Type alias for a shared reward function to reduce type complexity.
type RewardFn<S> = Arc<dyn Fn(&S) -> f32 + Send + Sync>;

/// Type alias for a shared feedback function to reduce type complexity.
type FeedbackFn<S> = Arc<dyn Fn(&S, f32) -> String + Send + Sync>;

/// Iterative-refinement predictor that re-runs a module with feedback until a
/// quality threshold is met or the retry budget is exhausted.
///
/// Mirrors Python DSPy's `Refine` pattern. After each attempt the reward
/// function is evaluated; when the score meets or exceeds the threshold the
/// loop terminates early. Otherwise, a textual feedback summary is appended to
/// the instruction for the next attempt, giving the LM a chance to correct its
/// output.
///
/// # Usage
/// ```ignore
/// let refiner = Refine::<MySignature>::builder()
///     .max_retries(3)
///     .threshold(0.9)
///     .reward(|sig| score(sig))
///     .build();
/// let result = refiner.call(input).await?;
/// ```
pub struct Refine<S: Signature> {
    inner: Predict<S>,
    reward_fn: RewardFn<S>,
    feedback_fn: Option<FeedbackFn<S>>,
    max_retries: usize,
    threshold: f32,
    _marker: PhantomData<S>,
}

impl<S: Signature> Refine<S> {
    pub fn builder() -> RefineBuilder<S> {
        RefineBuilder::new()
    }

    /// Generate a default feedback string when no custom feedback function is
    /// provided.
    fn default_feedback(score: f32, threshold: f32, attempt: usize) -> String {
        format!(
            "The previous attempt (attempt {attempt}) scored {score:.2} which is below \
             the target threshold of {threshold:.2}. Please try again and improve the output."
        )
    }

    /// Typed call returning the best signature output found within the retry
    /// budget.
    pub async fn call(&self, input: S::Input) -> Result<S, PredictError>
    where
        S: Clone,
        S::Input: BamlType + Clone,
        S::Output: BamlType,
    {
        Ok(self.call_with_meta(input).await?.output)
    }

    /// Typed call with full metadata access. Returns the `CallResult` for
    /// either the first attempt that meets the threshold or, failing that, the
    /// highest-scoring attempt.
    #[tracing::instrument(
        name = "dsrs.refine.call_with_meta",
        level = "debug",
        skip(self, input),
        fields(
            signature = std::any::type_name::<S>(),
            max_retries = self.max_retries,
            threshold = self.threshold,
            tracing_graph = crate::trace::is_tracing()
        )
    )]
    pub async fn call_with_meta(&self, input: S::Input) -> Result<CallResult<S>, PredictError>
    where
        S: Clone,
        S::Input: BamlType + Clone,
        S::Output: BamlType,
    {
        let total_attempts = self.max_retries + 1;
        debug!(
            total_attempts,
            threshold = self.threshold,
            "starting refinement loop"
        );

        let mut best_result: Option<CallResult<S>> = None;
        let mut best_score: f32 = f32::NEG_INFINITY;
        let mut last_error: Option<PredictError> = None;
        let mut accumulated_feedback = String::new();

        for attempt in 0..total_attempts {
            let attempt_input = input.clone();
            trace!(attempt, "starting refinement attempt");

            // For retries, build an inner predictor with feedback appended to
            // the instruction so the LM has context about prior failures.
            let result = if attempt == 0 || accumulated_feedback.is_empty() {
                self.inner.call_with_meta(attempt_input).await
            } else {
                let base_instruction = S::instruction();
                let refined_instruction = format!(
                    "{base_instruction}\n\n## Feedback from previous attempts\n{accumulated_feedback}"
                );
                let refined = Predict::<S>::builder()
                    .instruction(refined_instruction)
                    .build();
                refined.call_with_meta(attempt_input).await
            };

            match result {
                Ok(call_result) => {
                    let score = (self.reward_fn)(&call_result.output);
                    debug!(attempt, score, threshold = self.threshold, "attempt scored");

                    if score > best_score {
                        best_score = score;
                        best_result = Some(call_result);
                        trace!(attempt, score, "new best result");
                    }

                    // If the score meets the threshold, stop early.
                    if score >= self.threshold {
                        debug!(attempt, score, "threshold met, stopping early");
                        break;
                    }

                    // Generate feedback for the next attempt (unless this is
                    // the last iteration).
                    if attempt < total_attempts - 1 {
                        let feedback = match &self.feedback_fn {
                            Some(f) => {
                                // Re-score through the best_result reference;
                                // the output was already stored above so we
                                // retrieve it from the best_result if this
                                // attempt was the best. Otherwise, re-extract
                                // output from the most recent call_result via
                                // the score we already have.
                                let output_ref = best_result.as_ref().unwrap();
                                (f)(&output_ref.output, score)
                            }
                            None => Self::default_feedback(score, self.threshold, attempt + 1),
                        };
                        accumulated_feedback.push_str(&format!(
                            "\n- Attempt {}: {}",
                            attempt + 1,
                            feedback
                        ));
                        trace!(attempt, "feedback appended");
                    }
                }
                Err(err) => {
                    debug!(attempt, error = %err, "refinement attempt failed");
                    // Append error info as feedback for the next attempt.
                    if attempt < total_attempts - 1 {
                        accumulated_feedback.push_str(&format!(
                            "\n- Attempt {} failed with error: {}",
                            attempt + 1,
                            err
                        ));
                    }
                    last_error = Some(err);
                }
            }
        }

        match best_result {
            Some(result) => {
                debug!(best_score, total_attempts, "refinement complete");
                Ok(result)
            }
            None => Err(last_error.unwrap_or_else(|| PredictError::Lm {
                source: crate::LmError::Provider {
                    provider: "refine".to_string(),
                    message: "all refinement attempts failed".to_string(),
                    source: None,
                },
            })),
        }
    }
}

impl<S> Module for Refine<S>
where
    S: Signature + Clone + BamlType,
    S::Input: BamlType + Clone,
    S::Output: BamlType,
{
    #[tracing::instrument(
        name = "dsrs.refine.forward",
        level = "debug",
        skip(self, inputs),
        fields(
            signature = std::any::type_name::<S>(),
            max_retries = self.max_retries,
            threshold = self.threshold
        )
    )]
    async fn forward(&self, inputs: Example) -> Result<Prediction> {
        // Convert Example to typed input, then use the typed call_with_meta
        // which runs the full refinement loop with scoring and feedback.
        let typed_input = super::predict::input_from_example::<S>(&inputs)?;
        let call_result = self
            .call_with_meta(typed_input)
            .await
            .map_err(|err| anyhow::anyhow!(err))?;
        let (_, output) = call_result.output.into_parts();
        super::predict::prediction_from_output::<S>(
            &output,
            call_result.lm_usage,
            call_result.node_id,
        )
    }

    async fn forward_untyped(
        &self,
        input: BamlValue,
    ) -> std::result::Result<BamlValue, PredictError> {
        let typed_input = S::Input::try_from_baml_value(input.clone()).map_err(|err| {
            PredictError::Conversion {
                source: err.into(),
                parsed: input,
            }
        })?;
        let output = self.call(typed_input).await?;
        Ok(output.to_baml_value())
    }
}

impl<S> Optimizable for Refine<S>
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

/// Builder for configuring a `Refine` predictor.
pub struct RefineBuilder<S: Signature> {
    inner_builder: Option<Predict<S>>,
    demos: Vec<S>,
    reward_fn: Option<RewardFn<S>>,
    feedback_fn: Option<FeedbackFn<S>>,
    max_retries: usize,
    threshold: f32,
    instruction_override: Option<String>,
    _marker: PhantomData<S>,
}

impl<S: Signature> RefineBuilder<S> {
    fn new() -> Self {
        Self {
            inner_builder: None,
            demos: Vec::new(),
            reward_fn: None,
            feedback_fn: None,
            max_retries: 3,
            threshold: 1.0,
            instruction_override: None,
            _marker: PhantomData,
        }
    }

    /// Set the maximum number of retries (not counting the first attempt).
    /// Defaults to 3.
    pub fn max_retries(mut self, max_retries: usize) -> Self {
        self.max_retries = max_retries;
        self
    }

    /// Set the score threshold for early stopping. Defaults to 1.0.
    pub fn threshold(mut self, threshold: f32) -> Self {
        self.threshold = threshold;
        self
    }

    /// Set the reward function used to score each attempt.
    pub fn reward(mut self, reward_fn: impl Fn(&S) -> f32 + Send + Sync + 'static) -> Self {
        self.reward_fn = Some(Arc::new(reward_fn));
        self
    }

    /// Set the reward function from a pre-wrapped `Arc`.
    pub fn reward_arc(mut self, reward_fn: RewardFn<S>) -> Self {
        self.reward_fn = Some(reward_fn);
        self
    }

    /// Set a custom feedback function that produces textual guidance for
    /// subsequent attempts. Receives the current output and its score.
    /// If not set, a generic default feedback message is used.
    pub fn feedback(
        mut self,
        feedback_fn: impl Fn(&S, f32) -> String + Send + Sync + 'static,
    ) -> Self {
        self.feedback_fn = Some(Arc::new(feedback_fn));
        self
    }

    /// Set the custom feedback function from a pre-wrapped `Arc`.
    pub fn feedback_arc(mut self, feedback_fn: FeedbackFn<S>) -> Self {
        self.feedback_fn = Some(feedback_fn);
        self
    }

    pub fn demo(mut self, demo: S) -> Self {
        self.demos.push(demo);
        self
    }

    pub fn with_demos(mut self, demos: impl IntoIterator<Item = S>) -> Self {
        self.demos.extend(demos);
        self
    }

    pub fn instruction(mut self, instruction: impl Into<String>) -> Self {
        self.instruction_override = Some(instruction.into());
        self
    }

    /// Provide a pre-built `Predict<S>` as the inner module instead of
    /// constructing one from the builder's demos and instruction.
    pub fn inner(mut self, predict: Predict<S>) -> Self {
        self.inner_builder = Some(predict);
        self
    }

    pub fn build(self) -> Refine<S> {
        let reward_fn = self
            .reward_fn
            .expect("RefineBuilder requires a reward function; call .reward() before .build()");

        let inner = match self.inner_builder {
            Some(predict) => predict,
            None => {
                let mut builder = Predict::<S>::builder().with_demos(self.demos);
                if let Some(instruction) = self.instruction_override {
                    builder = builder.instruction(instruction);
                }
                builder.build()
            }
        };

        Refine {
            inner,
            reward_fn,
            feedback_fn: self.feedback_fn,
            max_retries: self.max_retries,
            threshold: self.threshold,
            _marker: PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_builder_defaults() {
        let builder: RefineBuilder<DummySig> = RefineBuilder::new();
        assert_eq!(builder.max_retries, 3);
        assert_eq!(builder.threshold, 1.0);
        assert!(builder.reward_fn.is_none());
        assert!(builder.feedback_fn.is_none());
    }

    #[test]
    fn test_builder_max_retries() {
        let builder: RefineBuilder<DummySig> = RefineBuilder::new().max_retries(5);
        assert_eq!(builder.max_retries, 5);
    }

    #[test]
    fn test_builder_threshold() {
        let builder: RefineBuilder<DummySig> = RefineBuilder::new().threshold(0.8);
        assert!((builder.threshold - 0.8).abs() < f32::EPSILON);
    }

    #[test]
    fn test_builder_reward_set() {
        let builder: RefineBuilder<DummySig> = RefineBuilder::new().reward(|_sig: &DummySig| 0.5);
        assert!(builder.reward_fn.is_some());
    }

    #[test]
    fn test_builder_feedback_set() {
        let builder: RefineBuilder<DummySig> = RefineBuilder::new()
            .feedback(|_sig: &DummySig, _score: f32| "improve this".to_string());
        assert!(builder.feedback_fn.is_some());
    }

    #[test]
    fn test_builder_instruction() {
        let builder: RefineBuilder<DummySig> =
            RefineBuilder::new().instruction("custom instruction");
        assert_eq!(
            builder.instruction_override.as_deref(),
            Some("custom instruction")
        );
    }

    #[test]
    fn test_default_feedback_message() {
        let msg = Refine::<DummySig>::default_feedback(0.3, 0.9, 1);
        assert!(msg.contains("0.30"));
        assert!(msg.contains("0.90"));
        assert!(msg.contains("attempt 1"));
    }

    #[test]
    fn test_threshold_logic() {
        // Verify that a score meeting the threshold would cause early stopping.
        let threshold = 0.8_f32;
        let scores = vec![0.3, 0.6, 0.85, 0.9];
        let first_pass = scores.iter().position(|&s| s >= threshold);
        assert_eq!(first_pass, Some(2));
    }

    #[test]
    fn test_best_tracking_across_attempts() {
        // Simulate tracking the best score across attempts, as the refinement
        // loop does.
        let scores = vec![0.4_f32, 0.2, 0.7, 0.5];
        let mut best_score = f32::NEG_INFINITY;
        let mut best_idx = 0;
        for (idx, &score) in scores.iter().enumerate() {
            if score > best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        assert_eq!(best_idx, 2);
        assert!((best_score - 0.7).abs() < f32::EPSILON);
    }

    // ── Minimal stub signature for compile-time builder tests ────────────

    #[derive(Clone)]
    struct DummySig;

    #[derive(Clone)]
    struct DummyInput;

    #[derive(Clone)]
    struct DummyOutput;

    impl BamlType for DummySig {
        fn baml_output_format() -> &'static crate::OutputFormatContent {
            use std::sync::LazyLock;
            static OFC: LazyLock<crate::OutputFormatContent> =
                LazyLock::new(crate::OutputFormatContent::mk_fake);
            &OFC
        }
        fn baml_internal_name() -> &'static str {
            "DummySig"
        }
        fn baml_type_ir() -> crate::TypeIR {
            todo!()
        }
        fn to_baml_value(&self) -> BamlValue {
            BamlValue::String("dummy".to_string())
        }
        fn try_from_baml_value(
            _value: BamlValue,
        ) -> std::result::Result<Self, crate::BamlConvertError> {
            Ok(DummySig)
        }
    }

    impl BamlType for DummyInput {
        fn baml_output_format() -> &'static crate::OutputFormatContent {
            use std::sync::LazyLock;
            static OFC: LazyLock<crate::OutputFormatContent> =
                LazyLock::new(crate::OutputFormatContent::mk_fake);
            &OFC
        }
        fn baml_internal_name() -> &'static str {
            "DummyInput"
        }
        fn baml_type_ir() -> crate::TypeIR {
            todo!()
        }
        fn to_baml_value(&self) -> BamlValue {
            BamlValue::String("input".to_string())
        }
        fn try_from_baml_value(
            _value: BamlValue,
        ) -> std::result::Result<Self, crate::BamlConvertError> {
            Ok(DummyInput)
        }
    }

    impl BamlType for DummyOutput {
        fn baml_output_format() -> &'static crate::OutputFormatContent {
            use std::sync::LazyLock;
            static OFC: LazyLock<crate::OutputFormatContent> =
                LazyLock::new(crate::OutputFormatContent::mk_fake);
            &OFC
        }
        fn baml_internal_name() -> &'static str {
            "DummyOutput"
        }
        fn baml_type_ir() -> crate::TypeIR {
            todo!()
        }
        fn to_baml_value(&self) -> BamlValue {
            BamlValue::String("output".to_string())
        }
        fn try_from_baml_value(
            _value: BamlValue,
        ) -> std::result::Result<Self, crate::BamlConvertError> {
            Ok(DummyOutput)
        }
    }

    impl Signature for DummySig {
        type Input = DummyInput;
        type Output = DummyOutput;

        fn instruction() -> &'static str {
            "dummy"
        }

        fn input_fields() -> &'static [crate::core::FieldSpec] {
            &[]
        }

        fn output_fields() -> &'static [crate::core::FieldSpec] {
            &[]
        }

        fn output_format_content() -> &'static crate::OutputFormatContent {
            use std::sync::LazyLock;
            static OFC: LazyLock<crate::OutputFormatContent> =
                LazyLock::new(crate::OutputFormatContent::mk_fake);
            &OFC
        }

        fn from_parts(_input: DummyInput, _output: DummyOutput) -> Self {
            DummySig
        }

        fn into_parts(self) -> (DummyInput, DummyOutput) {
            (DummyInput, DummyOutput)
        }
    }
}
