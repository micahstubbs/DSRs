use anyhow::Result;
use std::sync::Arc;
use tracing::debug;

use crate::{Example, LmUsage, Prediction};

/// Trait for retrieval backends. Implement this to connect DSRs to a vector
/// database, search engine, or any document retrieval system.
///
/// Mirrors Python DSPy's retrieval model interface.
pub trait RetrieverBackend: Send + Sync {
    /// Retrieve the top-k passages for the given query.
    fn retrieve(
        &self,
        query: &str,
        k: usize,
    ) -> impl std::future::Future<Output = Result<Vec<RetrievedPassage>>> + Send;
}

/// A single retrieved passage with optional metadata.
#[derive(Debug, Clone)]
pub struct RetrievedPassage {
    /// The text content of the passage.
    pub text: String,
    /// Relevance score (higher is more relevant).
    pub score: f64,
    /// Optional source identifier (e.g., document ID, URL).
    pub source: Option<String>,
}

/// Retrieval module for connecting to retrieval models and vector databases.
///
/// Mirrors Python DSPy's `dspy.Retrieve`. Fetches relevant passages for
/// a given query from a configured retrieval backend.
pub struct Retrieve {
    backend: Arc<dyn RetrieverBackendDyn>,
    k: usize,
}

/// Object-safe version of RetrieverBackend for use with Arc<dyn>.
#[async_trait::async_trait]
pub trait RetrieverBackendDyn: Send + Sync {
    async fn retrieve_dyn(&self, query: &str, k: usize) -> Result<Vec<RetrievedPassage>>;
}

#[async_trait::async_trait]
impl<T: RetrieverBackend> RetrieverBackendDyn for T {
    async fn retrieve_dyn(&self, query: &str, k: usize) -> Result<Vec<RetrievedPassage>> {
        self.retrieve(query, k).await
    }
}

impl Retrieve {
    pub fn new(backend: impl RetrieverBackend + 'static, k: usize) -> Self {
        Self {
            backend: Arc::new(backend),
            k,
        }
    }

    pub fn with_k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// Retrieve passages for the given query string.
    #[tracing::instrument(
        name = "dsrs.retrieve",
        level = "debug",
        skip(self),
        fields(k = self.k)
    )]
    pub async fn call(&self, query: &str) -> Result<Vec<RetrievedPassage>> {
        let passages = self.backend.retrieve_dyn(query, self.k).await?;
        debug!(
            retrieved = passages.len(),
            k = self.k,
            "retrieval complete"
        );
        Ok(passages)
    }

    /// Forward pass that reads the query from the Example's "query" or "question" field
    /// and returns passages as a Prediction with a "passages" field.
    #[tracing::instrument(
        name = "dsrs.retrieve.forward",
        level = "debug",
        skip(self, inputs),
        fields(k = self.k)
    )]
    pub async fn forward(&self, inputs: &Example) -> Result<Prediction> {
        let query = inputs
            .get("query", None)
            .as_str()
            .map(|s| s.to_string())
            .or_else(|| {
                inputs
                    .get("question", None)
                    .as_str()
                    .map(|s| s.to_string())
            })
            .ok_or_else(|| {
                anyhow::anyhow!("Retrieve requires a 'query' or 'question' field in inputs")
            })?;

        let passages = self.call(&query).await?;

        let passages_json: Vec<serde_json::Value> = passages
            .iter()
            .map(|p| {
                serde_json::json!({
                    "text": p.text,
                    "score": p.score,
                    "source": p.source,
                })
            })
            .collect();

        let mut data = std::collections::HashMap::new();
        data.insert("passages".to_string(), serde_json::json!(passages_json));
        data.insert(
            "passages_text".to_string(),
            serde_json::json!(passages.iter().map(|p| p.text.as_str()).collect::<Vec<_>>()),
        );
        data.insert(
            "context".to_string(),
            serde_json::json!(passages
                .iter()
                .map(|p| p.text.as_str())
                .collect::<Vec<_>>()
                .join("\n\n")),
        );

        Ok(Prediction::new(data, LmUsage::default()))
    }
}

/// In-memory retriever backend for testing and simple use cases.
/// Stores passages and uses basic string matching for retrieval.
pub struct InMemoryRetriever {
    passages: Vec<(String, String)>, // (text, source)
}

impl InMemoryRetriever {
    pub fn new(passages: Vec<String>) -> Self {
        Self {
            passages: passages
                .into_iter()
                .enumerate()
                .map(|(i, text)| (text, format!("doc_{i}")))
                .collect(),
        }
    }

    pub fn with_sources(passages: Vec<(String, String)>) -> Self {
        Self { passages }
    }

    /// Simple word overlap scoring.
    fn score(&self, query: &str, passage: &str) -> f64 {
        let query_lower = query.to_lowercase();
        let passage_lower = passage.to_lowercase();
        let query_words: std::collections::HashSet<&str> =
            query_lower.split_whitespace().collect();
        let passage_words: std::collections::HashSet<&str> =
            passage_lower.split_whitespace().collect();

        let overlap = query_words.intersection(&passage_words).count();
        if query_words.is_empty() {
            0.0
        } else {
            overlap as f64 / query_words.len() as f64
        }
    }
}

impl RetrieverBackend for InMemoryRetriever {
    async fn retrieve(&self, query: &str, k: usize) -> Result<Vec<RetrievedPassage>> {
        let mut scored: Vec<(f64, &str, &str)> = self
            .passages
            .iter()
            .map(|(text, source)| (self.score(query, text), text.as_str(), source.as_str()))
            .collect();

        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        Ok(scored
            .into_iter()
            .take(k)
            .map(|(score, text, source)| RetrievedPassage {
                text: text.to_string(),
                score,
                source: Some(source.to_string()),
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_in_memory_retriever() {
        let retriever = InMemoryRetriever::new(vec![
            "The capital of France is Paris.".to_string(),
            "The capital of Germany is Berlin.".to_string(),
            "Python is a programming language.".to_string(),
        ]);

        let results = retriever.retrieve("What is the capital of France?", 2).await.unwrap();
        assert_eq!(results.len(), 2);
        assert!(results[0].text.contains("France") || results[0].text.contains("capital"));
    }

    #[tokio::test]
    async fn test_retrieve_module() {
        let backend = InMemoryRetriever::new(vec![
            "The sky is blue due to Rayleigh scattering.".to_string(),
            "Water is H2O.".to_string(),
        ]);
        let retrieve = Retrieve::new(backend, 1);

        let mut data = std::collections::HashMap::new();
        data.insert(
            "query".to_string(),
            serde_json::json!("Why is the sky blue?"),
        );
        let example = Example::new(data, vec!["query".to_string()], vec![]);

        let prediction = retrieve.forward(&example).await.unwrap();
        assert!(prediction.data.contains_key("passages"));
        assert!(prediction.data.contains_key("context"));
    }
}
