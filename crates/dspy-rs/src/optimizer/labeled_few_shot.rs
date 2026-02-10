use crate::{Evaluator, Example, Module, Optimizable, Optimizer};
use anyhow::Result;
use bon::Builder;
use rand::SeedableRng;
use rand::seq::SliceRandom;
use tracing::{debug, info};

// ============================================================================
// LabeledFewShot Optimizer
// ============================================================================

/// The simplest optimizer: selects k random examples from the trainset
/// and sets them as few-shot demonstrations on the module's predictors.
///
/// This mirrors Python DSPy's `LabeledFewShot` optimizer. It does not run
/// the module or evaluate predictions -- it simply samples labeled examples
/// and attaches them as demos.
///
/// # Example
///
/// ```ignore
/// let optimizer = LabeledFewShot::builder().k(3).build();
/// optimizer.compile(&mut module, trainset).await?;
/// ```
#[derive(Builder)]
pub struct LabeledFewShot {
    /// Number of examples to sample as demonstrations
    #[builder(default = 3)]
    pub k: usize,

    /// Optional random seed for reproducible sampling
    pub seed: Option<u64>,
}

impl LabeledFewShot {
    /// Samples up to `k` examples from the trainset using the configured seed.
    fn sample_demos(&self, trainset: &[Example]) -> Vec<Example> {
        let k = self.k.min(trainset.len());

        let mut rng = match self.seed {
            Some(seed) => rand::rngs::StdRng::seed_from_u64(seed),
            None => rand::rngs::StdRng::from_entropy(),
        };

        let mut indices: Vec<usize> = (0..trainset.len()).collect();
        indices.shuffle(&mut rng);
        indices.truncate(k);

        debug!(k, total = trainset.len(), "sampled demo indices");

        indices.iter().map(|&i| trainset[i].clone()).collect()
    }
}

impl Optimizer for LabeledFewShot {
    #[tracing::instrument(
        name = "dsrs.optimizer.labeled_few_shot",
        level = "info",
        skip(self, module, trainset),
        fields(
            k = self.k,
            trainset_size = trainset.len()
        )
    )]
    async fn compile<M>(&self, module: &mut M, trainset: Vec<Example>) -> Result<()>
    where
        M: Module + Optimizable + Evaluator,
    {
        if trainset.is_empty() {
            return Err(anyhow::anyhow!(
                "LabeledFewShot requires a non-empty trainset"
            ));
        }

        let demos = self.sample_demos(&trainset);
        info!(
            demos = demos.len(),
            "sampled demonstrations from training set"
        );

        // Set demos on every predictor in the module
        let predictor_names: Vec<String> = module.parameters().keys().cloned().collect();

        for predictor_name in &predictor_names {
            let params = module.parameters();
            if let Some(predictor) = params.get(predictor_name) {
                debug!(
                    predictor = %predictor_name,
                    current_demos = predictor.get_signature().demos().len(),
                    "setting demos on predictor"
                );
            }
        }

        // Perform the mutable update in a separate borrow scope
        for predictor_name in &predictor_names {
            let mut params = module.parameters();
            if let Some(predictor) = params.get_mut(predictor_name) {
                predictor.set_demos(demos.clone())?;
                debug!(predictor = %predictor_name, "demos set successfully");
            }
        }

        info!(
            predictors = predictor_names.len(),
            demos = demos.len(),
            "LabeledFewShot optimization complete"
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

    fn make_trainset(n: usize) -> Vec<Example> {
        (0..n)
            .map(|i| make_example(&format!("q{}", i), &format!("a{}", i)))
            .collect()
    }

    #[test]
    fn test_sample_demos_respects_k() {
        let optimizer = LabeledFewShot::builder().k(3).seed(42).build();
        let trainset = make_trainset(10);

        let demos = optimizer.sample_demos(&trainset);
        assert_eq!(demos.len(), 3);
    }

    #[test]
    fn test_sample_demos_k_exceeds_trainset() {
        let optimizer = LabeledFewShot::builder().k(20).seed(42).build();
        let trainset = make_trainset(5);

        let demos = optimizer.sample_demos(&trainset);
        assert_eq!(demos.len(), 5);
    }

    #[test]
    fn test_sample_demos_deterministic_with_seed() {
        let optimizer = LabeledFewShot::builder().k(3).seed(42).build();
        let trainset = make_trainset(10);

        let demos1 = optimizer.sample_demos(&trainset);
        let demos2 = optimizer.sample_demos(&trainset);

        // Same seed should produce identical samples
        for (d1, d2) in demos1.iter().zip(demos2.iter()) {
            assert_eq!(d1.data, d2.data);
        }
    }

    #[test]
    fn test_sample_demos_different_seeds_differ() {
        let trainset = make_trainset(100);

        let optimizer_a = LabeledFewShot::builder().k(5).seed(1).build();
        let optimizer_b = LabeledFewShot::builder().k(5).seed(999).build();

        let demos_a = optimizer_a.sample_demos(&trainset);
        let demos_b = optimizer_b.sample_demos(&trainset);

        // Different seeds should (almost certainly) produce different samples
        let same = demos_a
            .iter()
            .zip(demos_b.iter())
            .all(|(a, b)| a.data == b.data);
        assert!(!same, "different seeds should produce different samples");
    }

    #[test]
    fn test_builder_defaults() {
        let optimizer = LabeledFewShot::builder().build();
        assert_eq!(optimizer.k, 3);
        assert!(optimizer.seed.is_none());
    }

    #[test]
    fn test_sample_demos_empty_trainset_returns_empty() {
        let optimizer = LabeledFewShot::builder().k(3).seed(42).build();
        let trainset: Vec<Example> = vec![];

        let demos = optimizer.sample_demos(&trainset);
        assert!(demos.is_empty());
    }

    #[test]
    fn test_sample_demos_k_zero() {
        let optimizer = LabeledFewShot::builder().k(0).seed(42).build();
        let trainset = make_trainset(10);

        let demos = optimizer.sample_demos(&trainset);
        assert!(demos.is_empty());
    }
}
