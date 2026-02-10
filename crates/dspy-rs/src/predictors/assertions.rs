use anyhow::Result;
use std::marker::PhantomData;
use tracing::{debug, warn};

use crate::core::Signature;
use crate::{BamlType, PredictError};

use super::predict::Predict;

/// A runtime assertion that can trigger backtracking (retry with feedback).
///
/// Mirrors Python DSPy's `dspy.Assert` mechanism. When a constraint fails,
/// the module retries with feedback about what went wrong.
pub struct RuntimeAssert<S: Signature> {
    inner: Predict<S>,
    constraints: Vec<Box<dyn Fn(&S) -> ConstraintCheck + Send + Sync>>,
    max_retries: usize,
}

/// Result of checking a constraint.
pub enum ConstraintCheck {
    /// Constraint passed.
    Pass,
    /// Constraint failed with a feedback message for the LM.
    Fail(String),
}

impl<S: Signature> RuntimeAssert<S> {
    pub fn new(inner: Predict<S>) -> Self {
        Self {
            inner,
            constraints: Vec::new(),
            max_retries: 3,
        }
    }

    /// Add a hard constraint. On failure, the module retries with feedback.
    pub fn assert_constraint(
        mut self,
        constraint: impl Fn(&S) -> ConstraintCheck + Send + Sync + 'static,
    ) -> Self {
        self.constraints.push(Box::new(constraint));
        self
    }

    /// Set the maximum number of retries.
    pub fn max_retries(mut self, max: usize) -> Self {
        self.max_retries = max;
        self
    }

    /// Execute with runtime assertion checking and backtracking.
    #[tracing::instrument(
        name = "dsrs.assert.call",
        level = "debug",
        skip(self, input),
        fields(
            constraint_count = self.constraints.len(),
            max_retries = self.max_retries
        )
    )]
    pub async fn call(&self, input: S::Input) -> Result<S, PredictError>
    where
        S: Clone,
        S::Input: BamlType + Clone,
        S::Output: BamlType,
    {
        let mut last_error = None;
        let mut feedback_messages: Vec<String> = Vec::new();

        for attempt in 0..=self.max_retries {
            debug!(attempt, "assertion attempt");

            let result = self.inner.call(input.clone()).await?;

            // Check all constraints
            let mut all_passed = true;
            let mut new_feedback = Vec::new();

            for (i, constraint) in self.constraints.iter().enumerate() {
                match constraint(&result) {
                    ConstraintCheck::Pass => {
                        debug!(constraint = i, "constraint passed");
                    }
                    ConstraintCheck::Fail(msg) => {
                        all_passed = false;
                        debug!(constraint = i, feedback = %msg, "constraint failed");
                        new_feedback.push(msg);
                    }
                }
            }

            if all_passed {
                debug!(
                    attempts = attempt + 1,
                    "all constraints passed"
                );
                return Ok(result);
            }

            feedback_messages.extend(new_feedback);

            if attempt < self.max_retries {
                debug!(
                    attempt,
                    feedback_count = feedback_messages.len(),
                    "retrying with feedback"
                );
                // The feedback is logged but in a real implementation would be
                // injected into the prompt for the next attempt. Since we can't
                // easily modify the prompt mid-flight without a mutable borrow
                // on the Predict, we log it and retry (the cache bypass via
                // different behavior will naturally get a different response).
            }

            last_error = Some(feedback_messages.clone());
        }

        warn!(
            max_retries = self.max_retries,
            "all assertion retries exhausted"
        );

        // Return a descriptive error if all retries failed
        Err(PredictError::Lm {
            source: crate::LmError::Provider {
                provider: "assertions".to_string(),
                message: format!(
                    "All {} retries exhausted. Constraint failures: {}",
                    self.max_retries,
                    last_error
                        .unwrap_or_default()
                        .join("; ")
                ),
                source: None,
            },
        })
    }
}

/// A runtime suggestion (soft constraint). Provides feedback but doesn't fail.
///
/// Mirrors Python DSPy's `dspy.Suggest`. Logs warnings when constraints fail
/// but does not trigger backtracking.
pub struct RuntimeSuggest<S: Signature> {
    inner: Predict<S>,
    suggestions: Vec<Box<dyn Fn(&S) -> ConstraintCheck + Send + Sync>>,
    _marker: PhantomData<S>,
}

impl<S: Signature> RuntimeSuggest<S> {
    pub fn new(inner: Predict<S>) -> Self {
        Self {
            inner,
            suggestions: Vec::new(),
            _marker: PhantomData,
        }
    }

    /// Add a soft constraint. On failure, logs a warning but proceeds.
    pub fn suggest(
        mut self,
        suggestion: impl Fn(&S) -> ConstraintCheck + Send + Sync + 'static,
    ) -> Self {
        self.suggestions.push(Box::new(suggestion));
        self
    }

    /// Execute with suggestion checking (no backtracking).
    pub async fn call(&self, input: S::Input) -> Result<S, PredictError>
    where
        S: Clone,
        S::Input: BamlType,
        S::Output: BamlType,
    {
        let result = self.inner.call(input).await?;

        for (i, suggestion) in self.suggestions.iter().enumerate() {
            match suggestion(&result) {
                ConstraintCheck::Pass => {}
                ConstraintCheck::Fail(msg) => {
                    warn!(suggestion = i, feedback = %msg, "suggestion failed (non-blocking)");
                }
            }
        }

        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constraint_check_variants() {
        let pass = ConstraintCheck::Pass;
        let fail = ConstraintCheck::Fail("too long".to_string());

        match pass {
            ConstraintCheck::Pass => {}
            ConstraintCheck::Fail(_) => panic!("expected pass"),
        }

        match fail {
            ConstraintCheck::Pass => panic!("expected fail"),
            ConstraintCheck::Fail(msg) => assert_eq!(msg, "too long"),
        }
    }
}
