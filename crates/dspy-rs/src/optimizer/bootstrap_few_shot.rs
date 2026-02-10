use crate::{Evaluator, Example, Module, Optimizable, Optimizer, Prediction};
use anyhow::Result;
use bon::Builder;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use tracing::{debug, info, warn};

// ============================================================================
// Core Data Structures
// ============================================================================

/// A bootstrapped demonstration: an input/output pair that scored above threshold.
#[derive(Clone, Debug)]
struct BootstrappedDemo {
    /// The original training example (used as input)
    pub example: Example,
    /// The model's prediction for this example
    pub prediction: Prediction,
    /// The metric score achieved
    pub score: f32,
}

// ============================================================================
// BootstrapFewShot Optimizer
// ============================================================================

/// Generates execution traces on the trainset, evaluates them with the metric,
/// and keeps the highest-scoring input/output pairs as few-shot demonstrations.
///
/// This mirrors Python DSPy's `BootstrapFewShot` optimizer. The process:
/// 1. Run the module on each training example
/// 2. Score each prediction with the metric
/// 3. Keep predictions that exceed the score threshold
/// 4. Set the best demonstrations on the module's predictors
///
/// # Example
///
/// ```ignore
/// let optimizer = BootstrapFewShot::builder()
///     .max_bootstrapped_demos(4)
///     .max_labeled_demos(4)
///     .max_rounds(1)
///     .build();
/// optimizer.compile(&mut module, trainset).await?;
/// ```
#[derive(Builder)]
pub struct BootstrapFewShot {
    /// Maximum number of bootstrapped (model-generated) demonstrations to keep
    #[builder(default = 4)]
    pub max_bootstrapped_demos: usize,

    /// Maximum number of labeled demonstrations to include from the trainset
    #[builder(default = 4)]
    pub max_labeled_demos: usize,

    /// Number of bootstrapping rounds over the trainset
    #[builder(default = 1)]
    pub max_rounds: usize,

    /// Minimum metric score for a trace to be considered successful
    #[builder(default = 0.5)]
    pub metric_threshold: f32,

    /// Optional random seed for reproducible labeled-demo sampling
    pub seed: Option<u64>,
}

impl BootstrapFewShot {
    /// Runs the module on each training example and collects scored traces.
    async fn generate_traces<M>(
        &self,
        module: &M,
        trainset: &[Example],
    ) -> Vec<BootstrappedDemo>
    where
        M: Module + Evaluator,
    {
        let mut traces = Vec::with_capacity(trainset.len());

        for (idx, example) in trainset.iter().enumerate() {
            if idx % 10 == 0 {
                debug!(idx, total = trainset.len(), "generating trace");
            }

            let prediction = match module.forward(example.clone()).await {
                Ok(pred) => pred,
                Err(err) => {
                    warn!(idx, error = %err, "failed to generate prediction, skipping");
                    continue;
                }
            };

            let score = module.metric(example, &prediction).await;

            traces.push(BootstrappedDemo {
                example: example.clone(),
                prediction,
                score,
            });
        }

        traces
    }

    /// Selects the top-scoring traces above threshold, limited to `max_bootstrapped_demos`.
    fn select_bootstrapped_demos(&self, traces: &[BootstrappedDemo]) -> Vec<BootstrappedDemo> {
        let mut passing: Vec<_> = traces
            .iter()
            .filter(|t| t.score >= self.metric_threshold)
            .cloned()
            .collect();

        // Sort descending by score
        passing.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        passing.truncate(self.max_bootstrapped_demos);
        passing
    }

    /// Converts bootstrapped demos into Example format by merging input and output data.
    fn demos_to_examples(demos: &[BootstrappedDemo]) -> Vec<Example> {
        demos
            .iter()
            .map(|demo| {
                let mut data = demo.example.data.clone();
                // Merge prediction outputs into the example data
                for (key, value) in &demo.prediction.data {
                    data.insert(key.clone(), value.clone());
                }
                let input_keys = demo.example.input_keys.clone();
                let output_keys: Vec<String> = demo
                    .prediction
                    .data
                    .keys()
                    .cloned()
                    .collect();
                Example::new(data, input_keys, output_keys)
            })
            .collect()
    }

    /// Samples labeled examples from the trainset (without running the model).
    fn sample_labeled_demos(&self, trainset: &[Example]) -> Vec<Example> {
        if self.max_labeled_demos == 0 || trainset.is_empty() {
            return Vec::new();
        }

        let k = self.max_labeled_demos.min(trainset.len());

        let mut rng = match self.seed {
            Some(seed) => rand::rngs::StdRng::seed_from_u64(seed),
            None => rand::rngs::StdRng::from_entropy(),
        };

        let mut indices: Vec<usize> = (0..trainset.len()).collect();
        indices.shuffle(&mut rng);
        indices.truncate(k);

        indices.iter().map(|&i| trainset[i].clone()).collect()
    }
}

impl Optimizer for BootstrapFewShot {
    #[tracing::instrument(
        name = "dsrs.optimizer.bootstrap_few_shot",
        level = "info",
        skip(self, module, trainset),
        fields(
            max_bootstrapped_demos = self.max_bootstrapped_demos,
            max_labeled_demos = self.max_labeled_demos,
            max_rounds = self.max_rounds,
            metric_threshold = self.metric_threshold,
            trainset_size = trainset.len()
        )
    )]
    async fn compile<M>(&self, module: &mut M, trainset: Vec<Example>) -> Result<()>
    where
        M: Module + Optimizable + Evaluator,
    {
        if trainset.is_empty() {
            return Err(anyhow::anyhow!(
                "BootstrapFewShot requires a non-empty trainset"
            ));
        }

        info!(
            rounds = self.max_rounds,
            examples = trainset.len(),
            "starting bootstrap few-shot optimization"
        );

        let mut all_traces: Vec<BootstrappedDemo> = Vec::new();

        // Run multiple rounds of trace generation
        for round in 0..self.max_rounds {
            info!(round = round + 1, total = self.max_rounds, "bootstrap round");

            let round_traces = self.generate_traces(module, &trainset).await;

            let passing = round_traces
                .iter()
                .filter(|t| t.score >= self.metric_threshold)
                .count();

            info!(
                round = round + 1,
                traces = round_traces.len(),
                passing,
                "round complete"
            );

            all_traces.extend(round_traces);

            // Stop early if we already have enough bootstrapped demos
            let current_passing = all_traces
                .iter()
                .filter(|t| t.score >= self.metric_threshold)
                .count();
            if current_passing >= self.max_bootstrapped_demos {
                debug!(
                    current_passing,
                    target = self.max_bootstrapped_demos,
                    "sufficient bootstrapped demos collected, stopping early"
                );
                break;
            }
        }

        // Select the best bootstrapped demos
        let bootstrapped = self.select_bootstrapped_demos(&all_traces);
        let bootstrapped_examples = Self::demos_to_examples(&bootstrapped);

        info!(
            bootstrapped = bootstrapped_examples.len(),
            "selected bootstrapped demonstrations"
        );

        // Sample labeled demos from trainset
        let labeled_demos = self.sample_labeled_demos(&trainset);

        info!(
            labeled = labeled_demos.len(),
            "sampled labeled demonstrations"
        );

        // Combine: bootstrapped demos first, then labeled demos
        let mut final_demos = bootstrapped_examples;
        final_demos.extend(labeled_demos);

        debug!(total_demos = final_demos.len(), "combined demonstration set");

        // Set demos on every predictor in the module
        let predictor_names: Vec<String> = module.parameters().keys().cloned().collect();

        for predictor_name in &predictor_names {
            let mut params = module.parameters();
            if let Some(predictor) = params.get_mut(predictor_name) {
                predictor.set_demos(final_demos.clone())?;
                debug!(predictor = %predictor_name, "demos set successfully");
            }
        }

        info!(
            predictors = predictor_names.len(),
            demos = final_demos.len(),
            "BootstrapFewShot optimization complete"
        );

        Ok(())
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LmUsage;
    use std::collections::HashMap;

    fn make_example(question: &str, answer: &str) -> Example {
        let mut data = HashMap::new();
        data.insert(
            "question".to_string(),
            serde_json::Value::String(question.to_string()),
        );
        data.insert(
            "answer".to_string(),
            serde_json::Value::String(answer.to_string()),
        );
        Example::new(
            data,
            vec!["question".to_string()],
            vec!["answer".to_string()],
        )
    }

    fn make_prediction(answer: &str) -> Prediction {
        let mut data = HashMap::new();
        data.insert(
            "answer".to_string(),
            serde_json::Value::String(answer.to_string()),
        );
        Prediction::new(data, LmUsage::default())
    }

    fn make_trainset(n: usize) -> Vec<Example> {
        (0..n)
            .map(|i| make_example(&format!("q{}", i), &format!("a{}", i)))
            .collect()
    }

    #[test]
    fn test_builder_defaults() {
        let optimizer = BootstrapFewShot::builder().build();
        assert_eq!(optimizer.max_bootstrapped_demos, 4);
        assert_eq!(optimizer.max_labeled_demos, 4);
        assert_eq!(optimizer.max_rounds, 1);
        assert!((optimizer.metric_threshold - 0.5).abs() < f32::EPSILON);
        assert!(optimizer.seed.is_none());
    }

    #[test]
    fn test_select_bootstrapped_demos_filters_by_threshold() {
        let optimizer = BootstrapFewShot::builder()
            .max_bootstrapped_demos(10)
            .metric_threshold(0.7)
            .build();

        let traces = vec![
            BootstrappedDemo {
                example: make_example("q1", "a1"),
                prediction: make_prediction("a1"),
                score: 0.9,
            },
            BootstrappedDemo {
                example: make_example("q2", "a2"),
                prediction: make_prediction("a2"),
                score: 0.3,
            },
            BootstrappedDemo {
                example: make_example("q3", "a3"),
                prediction: make_prediction("a3"),
                score: 0.8,
            },
        ];

        let selected = optimizer.select_bootstrapped_demos(&traces);
        assert_eq!(selected.len(), 2);
        // Should be sorted descending by score
        assert!((selected[0].score - 0.9).abs() < f32::EPSILON);
        assert!((selected[1].score - 0.8).abs() < f32::EPSILON);
    }

    #[test]
    fn test_select_bootstrapped_demos_respects_max() {
        let optimizer = BootstrapFewShot::builder()
            .max_bootstrapped_demos(1)
            .metric_threshold(0.0)
            .build();

        let traces = vec![
            BootstrappedDemo {
                example: make_example("q1", "a1"),
                prediction: make_prediction("a1"),
                score: 0.5,
            },
            BootstrappedDemo {
                example: make_example("q2", "a2"),
                prediction: make_prediction("a2"),
                score: 0.9,
            },
        ];

        let selected = optimizer.select_bootstrapped_demos(&traces);
        assert_eq!(selected.len(), 1);
        assert!((selected[0].score - 0.9).abs() < f32::EPSILON);
    }

    #[test]
    fn test_demos_to_examples_merges_data() {
        let demos = vec![BootstrappedDemo {
            example: make_example("What is 2+2?", "4"),
            prediction: make_prediction("4"),
            score: 1.0,
        }];

        let examples = BootstrapFewShot::demos_to_examples(&demos);
        assert_eq!(examples.len(), 1);

        let ex = &examples[0];
        assert!(ex.data.contains_key("question"));
        assert!(ex.data.contains_key("answer"));
        assert_eq!(
            ex.data.get("question").unwrap().as_str().unwrap(),
            "What is 2+2?"
        );
    }

    #[test]
    fn test_sample_labeled_demos_respects_max() {
        let optimizer = BootstrapFewShot::builder()
            .max_labeled_demos(2)
            .seed(42)
            .build();

        let trainset = make_trainset(10);
        let demos = optimizer.sample_labeled_demos(&trainset);
        assert_eq!(demos.len(), 2);
    }

    #[test]
    fn test_sample_labeled_demos_zero() {
        let optimizer = BootstrapFewShot::builder()
            .max_labeled_demos(0)
            .build();

        let trainset = make_trainset(10);
        let demos = optimizer.sample_labeled_demos(&trainset);
        assert!(demos.is_empty());
    }

    #[test]
    fn test_sample_labeled_demos_exceeds_trainset() {
        let optimizer = BootstrapFewShot::builder()
            .max_labeled_demos(20)
            .seed(42)
            .build();

        let trainset = make_trainset(5);
        let demos = optimizer.sample_labeled_demos(&trainset);
        assert_eq!(demos.len(), 5);
    }

    #[test]
    fn test_sample_labeled_demos_deterministic_with_seed() {
        let optimizer = BootstrapFewShot::builder()
            .max_labeled_demos(3)
            .seed(42)
            .build();

        let trainset = make_trainset(10);
        let demos1 = optimizer.sample_labeled_demos(&trainset);
        let demos2 = optimizer.sample_labeled_demos(&trainset);

        for (d1, d2) in demos1.iter().zip(demos2.iter()) {
            assert_eq!(d1.data, d2.data);
        }
    }

    #[test]
    fn test_select_bootstrapped_demos_empty_traces() {
        let optimizer = BootstrapFewShot::builder().build();
        let traces: Vec<BootstrappedDemo> = vec![];

        let selected = optimizer.select_bootstrapped_demos(&traces);
        assert!(selected.is_empty());
    }
}
