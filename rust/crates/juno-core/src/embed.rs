//! EmbeddingGemma 2 with its prompt format, on the servers of crate::runtime: a port of ai.Embedder (text only;
//! picture vectors stay with the Python app until milestone 6).

use std::sync::Arc;

use serde_json::json;

use crate::runtime::{self, Runtime, ServerError, BATCH_TIMEOUT, QUERY_TIMEOUT};
use crate::settings::Settings;

/// Names the vector space (not the engine): llama.cpp's vectors match Ollama's, so stored vectors stay comparable.
pub const SIGNATURE: &str = "ollama:embeddinggemma-2:prompt-v1";
/// Below this cosine similarity a meaning-only match is noise (related passages score about 0.70+, unrelated
/// ones 0.58–0.65).
pub const MIN_SIMILARITY: f64 = 0.66;
/// A meaning match alone is confident enough to show at this similarity (calibrated on the benchmark corpus).
pub const CONFIDENT_SIMILARITY: f64 = 0.67;
/// The same for a picture vector against a text query (measured on the benchmark's medium corpus; a thin margin).
pub const CONFIDENT_PICTURE_SIMILARITY: f64 = 0.7075;
const MAX_DOCUMENT_CHARS: usize = 6000;
const MAX_QUERY_CHARS: usize = 2000;

/// What search needs from a model: its vector space's name and a query's vector. The panel passes one that already
/// holds the vector, so a search never waits for a server.
pub trait QueryVectors {
    fn signature(&self) -> String;
    fn query_vector(&self, query: &str) -> Result<Vec<f32>, String>;
}

pub struct Embedder {
    pub runtime: Arc<Runtime>,
    pub batch: usize,
}

fn take(text: &str, n: usize) -> String {
    text.chars().take(n).collect()
}

pub fn document_prompt(title: &str, text: &str) -> String {
    format!("title: {} | text: {text}", if title.is_empty() { "none" } else { title })
}

pub fn query_prompt(text: &str) -> String {
    format!("task: search result | query: {text}")
}

/// llama-server refuses an input longer than it reads: its error says so in one of these ways.
fn too_long(error: &ServerError) -> bool {
    match error {
        ServerError::Http { status, detail } if matches!(status, 400 | 413 | 500) => {
            let d = detail.to_lowercase();
            ["too large", "context", "exceed", "too long"].iter().any(|w| d.contains(w))
        }
        _ => false,
    }
}

impl Embedder {
    /// The embedder for these settings, or None when search by meaning is turned off.
    pub fn from_settings(settings: &Settings, runtime: Arc<Runtime>) -> Option<Embedder> {
        settings.embed_enabled.then(|| Embedder { runtime, batch: settings.embed_batch.clamp(1, 128) })
    }

    /// Whether the engine and the search model are on this PC (no server is started).
    pub fn available(&self) -> Option<String> {
        runtime::missing(self.runtime.home())
    }

    fn post(&self, role: &str, prompts: &[String], timeout: std::time::Duration) -> Result<Vec<Vec<f64>>, ServerError> {
        let result = self.runtime.call(role, "/v1/embeddings", &json!({"input": prompts}), timeout)?;
        let vectors = runtime::vectors_of(&result)?;
        if vectors.len() != prompts.len() {
            return Err(ServerError::Other("The search engine returned an unexpected embedding response".into()));
        }
        Ok(vectors)
    }

    /// Vectors for (title, text) items: a batch that fails is sent one by one, and an input that is too long is cut to
    /// the first half of its characters until it is accepted.
    fn texts(&self, role: &str, items: &[(Option<&str>, String)], timeout: std::time::Duration) -> Result<Vec<Vec<f64>>, String> {
        let prompts: Vec<String> =
            items.iter().map(|(title, text)| match title { Some(t) => document_prompt(t, text), None => query_prompt(text) }).collect();
        match self.post(role, &prompts, timeout) {
            Ok(v) => Ok(v),
            Err(ServerError::Http { .. }) if items.len() > 1 => {
                let mut all = vec![];
                for item in items {
                    all.extend(self.texts(role, std::slice::from_ref(item), timeout)?);
                }
                Ok(all)
            }
            Err(error) => {
                let (title, text) = &items[0];
                let length = text.chars().count();
                if too_long(&error) && length > 1 {
                    return self.texts(role, &[(*title, take(text, length / 2))], timeout);
                }
                Err(error.to_string())
            }
        }
    }

    /// Vectors for passages (their search text) with their files' names as titles, on ``role``'s server.
    pub fn embed_documents(&self, role: &str, texts: &[String], titles: &[String]) -> Result<Vec<Vec<f64>>, String> {
        let items: Vec<(Option<&str>, String)> =
            titles.iter().zip(texts).map(|(title, text)| (Some(title.as_str()), take(text, MAX_DOCUMENT_CHARS))).collect();
        self.texts(role, &items, BATCH_TIMEOUT)
    }

    pub fn embed_query(&self, text: &str) -> Result<Vec<f64>, String> {
        Ok(self.texts("search", &[(None, take(text, MAX_QUERY_CHARS))], QUERY_TIMEOUT)?.remove(0))
    }
}

impl QueryVectors for Embedder {
    fn signature(&self) -> String {
        SIGNATURE.into()
    }

    fn query_vector(&self, query: &str) -> Result<Vec<f32>, String> {
        Ok(self.embed_query(query)?.into_iter().map(|x| x as f32).collect())
    }
}

/// A query's vector computed beforehand (the panel's meaning thread): search uses it without asking a server.
pub struct Ready {
    pub query: String,
    pub vector: Result<Vec<f32>, String>,
}

impl QueryVectors for Ready {
    fn signature(&self) -> String {
        SIGNATURE.into()
    }

    fn query_vector(&self, query: &str) -> Result<Vec<f32>, String> {
        if query.trim() != self.query.trim() {
            return Err("the query changed".into());
        }
        self.vector.clone()
    }
}
