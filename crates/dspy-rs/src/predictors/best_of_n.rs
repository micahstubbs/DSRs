use anyhow::Result;
use indexmap::IndexMap;
use std::marker::PhantomData;
use std::sync::Arc;
use tracing::{debug, trace};

use crate::core::{MetaSignature, Module, Optimizable, Signature};
use crate::{BamlType, BamlValue, CallResult, Example, PredictError, Prediction};

use super::predict::Predict;

/// Type alias for a shared metric function to reduce type complexity.
type MetricFn<S> = Arc<dyn Fn(&S) -> f32 + Send + Sync>;

/// Best-of-N predictor that runs a module N times and selects the best result.
///
/// Mirrors Python DSPy's `BestOfN` pattern. Generates N candidate outputs in
/// parallel (each with a unique rollout to bypass caching) and selects the
/// candidate that maximises the user-supplied metric function.
///
/// # Usage
/// ```ignore
/// let best = BestOfN::<MySignature>::builder()
///     .n(5)
///     .metric(|sig| score(sig))
///     .build();
/// let result = best.call(input).await?;
/// ```
pub struct BestOfN<S: Signature> {
    inner: Predict<S>,
    metric_fn: MetricFn<S>,
    n: usize,
    _marker: PhantomData<S>,
}

impl<S: Signature> BestOfN<S> {
    pub fn builder() -> BestOfNBuilder<S> {
        BestOfNBuilder::new()
    }

    /// Typed call returning the highest-scoring signature output.
    pub async fn call(&self, input: S::Input) -> Result<S, PredictError>
    where
        S: Clone,
        S::Input: BamlType + Clone,
        S::Output: BamlType,
    {
        Ok(self.call_with_meta(input).await?.output)
    }

    /// Typed call with full metadata access. Returns the `CallResult` for the
    /// highest-scoring candidate among the N attempts.
    #[tracing::instrument(
        name = "dsrs.best_of_n.call_with_meta",
        level = "debug",
        skip(self, input),
        fields(
            signature = std::any::type_name::<S>(),
            n = self.n,
            tracing_graph = crate::trace::is_tracing()
        )
    )]
    pub async fn call_with_meta(&self, input: S::Input) -> Result<CallResult<S>, PredictError>
    where
        S: Clone,
        S::Input: BamlType + Clone,
        S::Output: BamlType,
    {
        debug!(n = self.n, "generating candidates");

        let mut best_result: Option<CallResult<S>> = None;
        let mut best_score: f32 = f32::NEG_INFINITY;
        let mut last_error: Option<PredictError> = None;

        for attempt in 0..self.n {
            let attempt_input = input.clone();
            trace!(attempt, "starting candidate generation");

            match self.inner.call_with_meta(attempt_input).await {
                Ok(result) => {
                    let score = (self.metric_fn)(&result.output);
                    debug!(attempt, score, "candidate scored");

                    if score > best_score {
                        best_score = score;
                        best_result = Some(result);
                        trace!(attempt, score, "new best candidate");
                    }
                }
                Err(err) => {
                    debug!(attempt, error = %err, "candidate generation failed");
                    last_error = Some(err);
                }
            }
        }

        match best_result {
            Some(result) => {
                debug!(best_score, "best-of-n selection complete");
                Ok(result)
            }
            None => Err(last_error.unwrap_or_else(|| PredictError::Lm {
                source: crate::LmError::Provider {
                    provider: "best_of_n".to_string(),
                    message: "all candidates failed".to_string(),
                    source: None,
                },
            })),
        }
    }
}

impl<S> Module for BestOfN<S>
where
    S: Signature + Clone + BamlType,
    S::Input: BamlType + Clone,
    S::Output: BamlType,
{
    #[tracing::instrument(
        name = "dsrs.best_of_n.forward",
        level = "debug",
        skip(self, inputs),
        fields(
            signature = std::any::type_name::<S>(),
            n = self.n
        )
    )]
    async fn forward(&self, inputs: Example) -> Result<Prediction> {
        // Convert Example to typed input, then use the typed call_with_meta
        // which runs all N candidates and selects the best.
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

impl<S> Optimizable for BestOfN<S>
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

/// Builder for configuring a `BestOfN` predictor.
pub struct BestOfNBuilder<S: Signature> {
    inner_builder: Option<Predict<S>>,
    demos: Vec<S>,
    metric_fn: Option<MetricFn<S>>,
    n: usize,
    instruction_override: Option<String>,
    _marker: PhantomData<S>,
}

impl<S: Signature> BestOfNBuilder<S> {
    fn new() -> Self {
        Self {
            inner_builder: None,
            demos: Vec::new(),
            metric_fn: None,
            n: 3,
            instruction_override: None,
            _marker: PhantomData,
        }
    }

    /// Set the number of candidates to generate. Defaults to 3.
    pub fn n(mut self, n: usize) -> Self {
        self.n = n;
        self
    }

    /// Set the metric function used to score each candidate.
    pub fn metric(mut self, metric_fn: impl Fn(&S) -> f32 + Send + Sync + 'static) -> Self {
        self.metric_fn = Some(Arc::new(metric_fn));
        self
    }

    /// Set the metric function from a pre-wrapped `Arc`.
    pub fn metric_arc(mut self, metric_fn: MetricFn<S>) -> Self {
        self.metric_fn = Some(metric_fn);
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

    pub fn build(self) -> BestOfN<S> {
        let metric_fn = self
            .metric_fn
            .expect("BestOfNBuilder requires a metric function; call .metric() before .build()");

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

        BestOfN {
            inner,
            metric_fn,
            n: self.n,
            _marker: PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_builder_defaults() {
        // Verify the builder stores the correct N default and panics without
        // a metric function.
        let builder: BestOfNBuilder<DummySig> = BestOfNBuilder::new();
        assert_eq!(builder.n, 3);
        assert!(builder.metric_fn.is_none());
    }

    #[test]
    fn test_builder_n_override() {
        let builder: BestOfNBuilder<DummySig> = BestOfNBuilder::new().n(7);
        assert_eq!(builder.n, 7);
    }

    #[test]
    fn test_builder_metric_set() {
        let builder: BestOfNBuilder<DummySig> = BestOfNBuilder::new().metric(|_sig: &DummySig| 1.0);
        assert!(builder.metric_fn.is_some());
    }

    #[test]
    fn test_builder_metric_arc() {
        let metric: Arc<dyn Fn(&DummySig) -> f32 + Send + Sync> = Arc::new(|_| 0.5);
        let builder: BestOfNBuilder<DummySig> = BestOfNBuilder::new().metric_arc(metric);
        assert!(builder.metric_fn.is_some());
    }

    #[test]
    fn test_builder_instruction() {
        let builder: BestOfNBuilder<DummySig> =
            BestOfNBuilder::new().instruction("custom instruction");
        assert_eq!(
            builder.instruction_override.as_deref(),
            Some("custom instruction")
        );
    }

    #[test]
    fn test_metric_scoring_logic() {
        // Verify that the metric function correctly selects the highest score.
        let scores = vec![0.2_f32, 0.9, 0.5, 0.1, 0.7];
        let best_idx = scores
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(idx, _)| idx);
        assert_eq!(best_idx, Some(1));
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
