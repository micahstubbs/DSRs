use crate::{Evaluator, Example, Module, Optimizable, Optimizer};
use anyhow::Result;
use bon::Builder;
use rand::SeedableRng;
use rand::seq::SliceRandom;
use tracing::{debug, info, warn};

use super::bootstrap_few_shot::BootstrapFewShot;

// ============================================================================
// Core Data Structures
// ============================================================================

/// A candidate program produced by one run of BootstrapFewShot, along with
/// the demonstrations it selected and its evaluation score.
#[derive(Clone, Debug)]
struct CandidateProgram {
    /// The demonstrations this candidate uses
    pub demos: Vec<Example>,
    /// Evaluation score on the trainset
    pub score: f32,
    /// The seed used for this candidate
    pub seed: u64,
}

// ============================================================================
// BootstrapFewShotWithRandomSearch Optimizer
// ============================================================================

/// Runs `BootstrapFewShot` multiple times with different random seeds,
/// evaluates each candidate program, and selects the best-performing one.
///
/// This mirrors Python DSPy's `BootstrapFewShotWithRandomSearch` optimizer.
/// Each candidate is produced by a fresh `BootstrapFewShot` run with a unique
/// seed, then the candidate with the highest evaluation score is kept.
///
/// # Example
///
/// ```ignore
/// let optimizer = BootstrapFewShotWithRandomSearch::builder()
///     .num_candidate_programs(8)
///     .max_bootstrapped_demos(4)
///     .max_labeled_demos(4)
///     .build();
/// optimizer.compile(&mut module, trainset).await?;
/// ```
#[derive(Builder)]
pub struct BootstrapFewShotWithRandomSearch {
    /// Number of candidate programs to generate and evaluate
    #[builder(default = 8)]
    pub num_candidate_programs: usize,

    /// Maximum number of bootstrapped demonstrations per candidate
    #[builder(default = 4)]
    pub max_bootstrapped_demos: usize,

    /// Maximum number of labeled demonstrations per candidate
    #[builder(default = 4)]
    pub max_labeled_demos: usize,

    /// Number of bootstrapping rounds within each candidate
    #[builder(default = 1)]
    pub max_rounds: usize,

    /// Minimum metric score for a trace to count as successful
    #[builder(default = 0.5)]
    pub metric_threshold: f32,

    /// Base random seed (each candidate uses base_seed + candidate_index)
    #[builder(default = 0)]
    pub seed: u64,
}

impl BootstrapFewShotWithRandomSearch {
    /// Creates a `BootstrapFewShot` instance configured for the given seed.
    fn make_bootstrap(&self, seed: u64) -> BootstrapFewShot {
        BootstrapFewShot::builder()
            .max_bootstrapped_demos(self.max_bootstrapped_demos)
            .max_labeled_demos(self.max_labeled_demos)
            .max_rounds(self.max_rounds)
            .metric_threshold(self.metric_threshold)
            .seed(seed)
            .build()
    }

    /// Evaluates the current state of the module on a random subset of the
    /// trainset, returning the average metric score.
    async fn evaluate_candidate<M>(&self, module: &M, trainset: &[Example], seed: u64) -> f32
    where
        M: Module + Evaluator,
    {
        // Use a random subset for faster evaluation when trainset is large
        let eval_examples = if trainset.len() > 50 {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let mut indices: Vec<usize> = (0..trainset.len()).collect();
            indices.shuffle(&mut rng);
            indices.truncate(50);
            indices.iter().map(|&i| trainset[i].clone()).collect()
        } else {
            trainset.to_vec()
        };

        module.evaluate(eval_examples).await
    }

    /// Collects the current demos from the module's first predictor.
    fn collect_demos<M>(module: &mut M) -> Vec<Example>
    where
        M: Optimizable,
    {
        let params = module.parameters();
        if let Some((_, predictor)) = params.into_iter().next() {
            predictor.get_signature().demos()
        } else {
            Vec::new()
        }
    }

    /// Restores demos on all predictors of the module.
    fn restore_demos<M>(module: &mut M, demos: &[Example]) -> Result<()>
    where
        M: Optimizable,
    {
        let predictor_names: Vec<String> = module.parameters().keys().cloned().collect();
        for predictor_name in &predictor_names {
            let mut params = module.parameters();
            if let Some(predictor) = params.get_mut(predictor_name) {
                predictor.set_demos(demos.to_vec())?;
            }
        }
        Ok(())
    }
}

impl Optimizer for BootstrapFewShotWithRandomSearch {
    #[tracing::instrument(
        name = "dsrs.optimizer.bootstrap_rs",
        level = "info",
        skip(self, module, trainset),
        fields(
            num_candidates = self.num_candidate_programs,
            max_bootstrapped_demos = self.max_bootstrapped_demos,
            max_labeled_demos = self.max_labeled_demos,
            trainset_size = trainset.len()
        )
    )]
    async fn compile<M>(&self, module: &mut M, trainset: Vec<Example>) -> Result<()>
    where
        M: Module + Optimizable + Evaluator,
    {
        if trainset.is_empty() {
            return Err(anyhow::anyhow!(
                "BootstrapFewShotWithRandomSearch requires a non-empty trainset"
            ));
        }

        if self.num_candidate_programs == 0 {
            return Err(anyhow::anyhow!(
                "num_candidate_programs must be greater than 0"
            ));
        }

        info!(
            candidates = self.num_candidate_programs,
            examples = trainset.len(),
            "starting bootstrap few-shot with random search"
        );

        // Save original demos so we can restore between candidates
        let original_demos = Self::collect_demos(module);

        let mut best_candidate: Option<CandidateProgram> = None;

        for candidate_idx in 0..self.num_candidate_programs {
            let candidate_seed = self.seed.wrapping_add(candidate_idx as u64);

            info!(
                candidate = candidate_idx + 1,
                total = self.num_candidate_programs,
                seed = candidate_seed,
                "evaluating candidate program"
            );

            // Reset demos to original state before each candidate
            Self::restore_demos(module, &original_demos)?;

            // Run BootstrapFewShot with this seed
            let bootstrap = self.make_bootstrap(candidate_seed);
            match bootstrap.compile(module, trainset.clone()).await {
                Ok(()) => {}
                Err(err) => {
                    warn!(
                        candidate = candidate_idx + 1,
                        error = %err,
                        "candidate program failed, skipping"
                    );
                    continue;
                }
            }

            // Collect the demos that were set by BootstrapFewShot
            let candidate_demos = Self::collect_demos(module);

            // Evaluate the candidate
            let score = self
                .evaluate_candidate(module, &trainset, candidate_seed)
                .await;

            info!(
                candidate = candidate_idx + 1,
                score,
                demos = candidate_demos.len(),
                "candidate evaluation complete"
            );

            let candidate = CandidateProgram {
                demos: candidate_demos,
                score,
                seed: candidate_seed,
            };

            // Track the best candidate
            let is_best = match &best_candidate {
                None => true,
                Some(best) => candidate.score > best.score,
            };

            if is_best {
                debug!(
                    score = candidate.score,
                    seed = candidate.seed,
                    "new best candidate"
                );
                best_candidate = Some(candidate);
            }
        }

        // Apply the best candidate's demos to the module
        match best_candidate {
            Some(best) => {
                info!(
                    score = best.score,
                    seed = best.seed,
                    demos = best.demos.len(),
                    "applying best candidate program"
                );
                Self::restore_demos(module, &best.demos)?;
            }
            None => {
                warn!("no successful candidate programs, restoring original demos");
                Self::restore_demos(module, &original_demos)?;
            }
        }

        info!("BootstrapFewShotWithRandomSearch optimization complete");

        Ok(())
    }
}

/// Short alias for [`BootstrapFewShotWithRandomSearch`].
pub type BootstrapRS = BootstrapFewShotWithRandomSearch;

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

    #[test]
    fn test_builder_defaults() {
        let optimizer = BootstrapFewShotWithRandomSearch::builder().build();
        assert_eq!(optimizer.num_candidate_programs, 8);
        assert_eq!(optimizer.max_bootstrapped_demos, 4);
        assert_eq!(optimizer.max_labeled_demos, 4);
        assert_eq!(optimizer.max_rounds, 1);
        assert!((optimizer.metric_threshold - 0.5).abs() < f32::EPSILON);
        assert_eq!(optimizer.seed, 0);
    }

    #[test]
    fn test_builder_custom_values() {
        let optimizer = BootstrapFewShotWithRandomSearch::builder()
            .num_candidate_programs(16)
            .max_bootstrapped_demos(8)
            .max_labeled_demos(2)
            .max_rounds(3)
            .metric_threshold(0.8)
            .seed(123)
            .build();

        assert_eq!(optimizer.num_candidate_programs, 16);
        assert_eq!(optimizer.max_bootstrapped_demos, 8);
        assert_eq!(optimizer.max_labeled_demos, 2);
        assert_eq!(optimizer.max_rounds, 3);
        assert!((optimizer.metric_threshold - 0.8).abs() < f32::EPSILON);
        assert_eq!(optimizer.seed, 123);
    }

    #[test]
    fn test_make_bootstrap_propagates_config() {
        let optimizer = BootstrapFewShotWithRandomSearch::builder()
            .max_bootstrapped_demos(5)
            .max_labeled_demos(3)
            .max_rounds(2)
            .metric_threshold(0.6)
            .build();

        let bootstrap = optimizer.make_bootstrap(42);
        assert_eq!(bootstrap.max_bootstrapped_demos, 5);
        assert_eq!(bootstrap.max_labeled_demos, 3);
        assert_eq!(bootstrap.max_rounds, 2);
        assert!((bootstrap.metric_threshold - 0.6).abs() < f32::EPSILON);
        assert_eq!(bootstrap.seed, Some(42));
    }

    #[test]
    fn test_candidate_program_ordering() {
        let c1 = CandidateProgram {
            demos: vec![make_example("q1", "a1")],
            score: 0.7,
            seed: 1,
        };
        let c2 = CandidateProgram {
            demos: vec![make_example("q2", "a2")],
            score: 0.9,
            seed: 2,
        };
        let c3 = CandidateProgram {
            demos: vec![make_example("q3", "a3")],
            score: 0.3,
            seed: 3,
        };

        let candidates = vec![c1, c2, c3];
        let best = candidates
            .iter()
            .max_by(|a, b| {
                a.score
                    .partial_cmp(&b.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();

        assert!((best.score - 0.9).abs() < f32::EPSILON);
        assert_eq!(best.seed, 2);
    }

    #[test]
    fn test_seed_produces_different_bootstraps() {
        let optimizer = BootstrapFewShotWithRandomSearch::builder().seed(0).build();

        let b1 = optimizer.make_bootstrap(0);
        let b2 = optimizer.make_bootstrap(1);

        assert_eq!(b1.seed, Some(0));
        assert_eq!(b2.seed, Some(1));
    }
}
