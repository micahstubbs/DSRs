use anyhow::Result;
use futures::future::BoxFuture;
use futures::stream::{self, StreamExt};
use std::sync::Arc;
use tracing::debug;

use crate::{Example, LmUsage, Prediction};

/// A boxed async function that acts as a module forward pass.
/// Used because the Module trait is not dyn-compatible (async fn in trait).
pub type BoxModule = Arc<dyn Fn(Example) -> BoxFuture<'static, Result<Prediction>> + Send + Sync>;

/// Strategy for combining predictions from multiple programs.
pub enum ReduceStrategy {
    /// Select the prediction that appears most frequently (by field values).
    MajorityVote,
    /// Select the prediction with the highest score from a custom scoring function.
    BestScore(Arc<dyn Fn(&Prediction) -> f32 + Send + Sync>),
    /// Use a custom reduction function.
    Custom(Arc<dyn Fn(Vec<Prediction>) -> Prediction + Send + Sync>),
}

/// Ensembles multiple DSRs modules and combines their predictions.
///
/// Mirrors Python DSPy's `dspy.Ensemble`. Runs multiple programs on the same
/// input and combines results using a configurable reduction strategy.
///
/// Since the `Module` trait is not dyn-compatible, programs are passed as
/// boxed async closures via `BoxModule`.
///
/// # Example
/// ```ignore
/// let ensemble = Ensemble::new(
///     vec![
///         Arc::new(|ex| Box::pin(async move { module1.forward(ex).await })),
///         Arc::new(|ex| Box::pin(async move { module2.forward(ex).await })),
///     ],
///     ReduceStrategy::MajorityVote,
/// );
/// ```
pub struct Ensemble {
    programs: Vec<BoxModule>,
    reduce: ReduceStrategy,
    sample_size: Option<usize>,
    max_concurrency: usize,
}

impl Ensemble {
    pub fn new(programs: Vec<BoxModule>, reduce: ReduceStrategy) -> Self {
        Self {
            programs,
            reduce,
            sample_size: None,
            max_concurrency: 8,
        }
    }

    pub fn with_sample_size(mut self, size: usize) -> Self {
        self.sample_size = Some(size);
        self
    }

    pub fn with_max_concurrency(mut self, max: usize) -> Self {
        self.max_concurrency = max;
        self
    }

    fn select_programs(&self) -> Vec<BoxModule> {
        match self.sample_size {
            Some(size) if size < self.programs.len() => {
                use rand::seq::SliceRandom;
                let mut rng = rand::thread_rng();
                let mut indices: Vec<usize> = (0..self.programs.len()).collect();
                indices.shuffle(&mut rng);
                indices
                    .into_iter()
                    .take(size)
                    .map(|i| Arc::clone(&self.programs[i]))
                    .collect()
            }
            _ => self.programs.iter().map(Arc::clone).collect(),
        }
    }

    fn reduce_predictions(&self, predictions: Vec<Prediction>) -> Prediction {
        match &self.reduce {
            ReduceStrategy::MajorityVote => majority_vote(predictions),
            ReduceStrategy::BestScore(score_fn) => {
                predictions
                    .into_iter()
                    .max_by(|a, b| {
                        score_fn(a)
                            .partial_cmp(&score_fn(b))
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .expect("at least one prediction required")
            }
            ReduceStrategy::Custom(reduce_fn) => reduce_fn(predictions),
        }
    }

    /// Run the ensemble forward pass.
    #[tracing::instrument(
        name = "dsrs.ensemble.forward",
        level = "debug",
        skip(self, inputs),
        fields(
            program_count = self.programs.len(),
            sample_size = ?self.sample_size,
            max_concurrency = self.max_concurrency
        )
    )]
    pub async fn forward(&self, inputs: Example) -> Result<Prediction> {
        let selected = self.select_programs();
        let program_count = selected.len();
        debug!(selected_programs = program_count, "running ensemble");

        let results: Vec<Result<Prediction>> = stream::iter(selected.into_iter())
            .map(|program| {
                let inputs = inputs.clone();
                async move { program(inputs).await }
            })
            .buffer_unordered(self.max_concurrency)
            .collect()
            .await;

        let mut predictions = Vec::with_capacity(program_count);
        for result in results {
            match result {
                Ok(pred) => predictions.push(pred),
                Err(err) => {
                    debug!(error = %err, "ensemble member failed, skipping");
                }
            }
        }

        if predictions.is_empty() {
            return Err(anyhow::anyhow!("all ensemble members failed"));
        }

        debug!(
            successful = predictions.len(),
            total = program_count,
            "ensemble predictions collected"
        );

        Ok(self.reduce_predictions(predictions))
    }
}

/// Majority vote: for each field, pick the most common value.
fn majority_vote(predictions: Vec<Prediction>) -> Prediction {
    use std::collections::HashMap;

    if predictions.is_empty() {
        return Prediction::new(HashMap::new(), LmUsage::default());
    }

    let mut combined_usage = LmUsage::default();
    for pred in &predictions {
        combined_usage.prompt_tokens += pred.lm_usage.prompt_tokens;
        combined_usage.completion_tokens += pred.lm_usage.completion_tokens;
        combined_usage.total_tokens += pred.lm_usage.total_tokens;
    }

    // Collect all keys
    let all_keys: Vec<String> = predictions
        .iter()
        .flat_map(|p| p.data.keys().cloned())
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .collect();

    let mut result = HashMap::new();
    for key in &all_keys {
        let mut counts: HashMap<String, (usize, serde_json::Value)> = HashMap::new();
        for pred in &predictions {
            if let Some(value) = pred.data.get(key) {
                let canonical = value.to_string();
                counts
                    .entry(canonical)
                    .and_modify(|(count, _)| *count += 1)
                    .or_insert((1, value.clone()));
            }
        }
        if let Some((_, (_, value))) = counts.into_iter().max_by_key(|(_, (count, _))| *count) {
            result.insert(key.clone(), value);
        }
    }

    Prediction::new(result, combined_usage)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn test_majority_vote_single() {
        let pred = Prediction::new(
            HashMap::from([("answer".to_string(), serde_json::json!("Paris"))]),
            LmUsage::default(),
        );
        let result = majority_vote(vec![pred]);
        assert_eq!(result.data.get("answer").unwrap(), "Paris");
    }

    #[test]
    fn test_majority_vote_consensus() {
        let preds = vec![
            Prediction::new(
                HashMap::from([("answer".to_string(), serde_json::json!("Paris"))]),
                LmUsage::default(),
            ),
            Prediction::new(
                HashMap::from([("answer".to_string(), serde_json::json!("Paris"))]),
                LmUsage::default(),
            ),
            Prediction::new(
                HashMap::from([("answer".to_string(), serde_json::json!("London"))]),
                LmUsage::default(),
            ),
        ];
        let result = majority_vote(preds);
        assert_eq!(result.data.get("answer").unwrap(), "Paris");
    }

    #[test]
    fn test_majority_vote_empty() {
        let result = majority_vote(vec![]);
        assert!(result.data.is_empty());
    }
}
