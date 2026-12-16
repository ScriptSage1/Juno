//! EmbeddingGemma 2 with its prompt format, on the servers of crate::runtime: a port of ai.Embedder. The same model
//! embeds a picture into the space of its text vectors (EmbeddingGemma 2 is multimodal), so a text query finds a
//! picture by what it shows; only the index server loads the picture projector.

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
/// Pictures are embedded at most this size: larger costs the same and finds nothing more.
pub const PICTURE_SIDE: usize = 512;
pub const PICTURE_BATCH: usize = 8;
const PICTURE_QUALITY: u8 = 88;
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

    /// Whether pictures can be embedded: the picture projector is on this PC (no server is started).
    pub fn supports_pictures(&self) -> bool {
        runtime::missing_pictures(self.runtime.home()).is_none()
    }

    /// Vectors for RGB pictures, in batches of PICTURE_BATCH, each sent as a JPEG (quality 88) at most PICTURE_SIDE
    /// pixels on its longest side.
    pub fn embed_pictures(&self, pictures: &[crate::vision::Img]) -> Result<Vec<Vec<f64>>, String> {
        let payloads: Vec<String> = pictures.iter().map(picture_jpeg).collect::<Result<_, _>>()?;
        let mut vectors = vec![];
        for batch in payloads.chunks(PICTURE_BATCH) {
            let make = |marker: &str| json!({"content": batch.iter().map(|data| json!({"prompt_string": marker, "multimodal_data": [data]})).collect::<Vec<_>>()});
            let result = self.runtime.call_pictures("/embeddings", &make, BATCH_TIMEOUT).map_err(|e| e.to_string())?;
            let found = picture_vectors(&result).ok_or("The search engine returned an unexpected picture embedding response")?;
            if found.len() != batch.len() {
                return Err("The search engine returned an unexpected picture embedding response".into());
            }
            vectors.extend(found);
        }
        Ok(vectors)
    }
}

/// /embeddings gives, per picture, one row per token: its vector is the last 768 numbers, at unit length.
fn picture_vectors(result: &serde_json::Value) -> Option<Vec<Vec<f64>>> {
    let mut data: Vec<&serde_json::Value> = result.as_array()?.iter().collect();
    data.sort_by_key(|d| d["index"].as_u64().unwrap_or(0));
    data.iter()
        .map(|d| {
            let rows = d["embedding"].as_array()?;
            let mut numbers: Vec<f64> = vec![];
            for row in rows {
                match row.as_array() {
                    Some(inner) => numbers.extend(inner.iter().filter_map(|x| x.as_f64())),
                    None => numbers.push(row.as_f64()?),
                }
            }
            (numbers.len() >= runtime::EMBED_DIM).then(|| runtime::unit(&numbers[numbers.len() - runtime::EMBED_DIM..]))
        })
        .collect()
}

/// Base64 JPEG (quality 88) of an RGB picture, its longest side at most PICTURE_SIDE (picture_jpeg in Python).
pub fn picture_jpeg(picture: &crate::vision::Img) -> Result<String, String> {
    let small;
    let picture = if picture.w.max(picture.h) > PICTURE_SIDE {
        small = crate::vision::thumbnail(picture, PICTURE_SIDE);
        &small
    } else {
        picture
    };
    // Pillow's defaults: 4:2:0 chroma (the image crate's encoder only writes 4:2:2, which moves the vectors more)
    let mut bytes = vec![];
    let mut encoder = jpeg_encoder::Encoder::new(&mut bytes, PICTURE_QUALITY);
    encoder.set_sampling_factor(jpeg_encoder::SamplingFactor::R_4_2_0);
    encoder.encode(&picture.data, picture.w as u16, picture.h as u16, jpeg_encoder::ColorType::Rgb).map_err(|e| e.to_string())?;
    Ok(base64(&bytes))
}

fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (chunk[0] as u32) << 16 | (*chunk.get(1).unwrap_or(&0) as u32) << 8 | *chunk.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_python() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(&[0xff, 0xfe, 0x00, 0x01]), "//4AAQ==");
    }

    #[test]
    fn picture_vectors_take_the_last_row() {
        // two pictures out of order; the second has one row per token, the first a flat list
        let mut rows = vec![vec![9.0; runtime::EMBED_DIM]];
        rows.push((0..runtime::EMBED_DIM).map(|i| if i == 0 { 3.0 } else { 0.0 }).collect());
        let result = json!([
            {"index": 1, "embedding": rows},
            {"index": 0, "embedding": (0..runtime::EMBED_DIM).map(|i| if i == 1 { 2.0 } else { 0.0 }).collect::<Vec<f64>>()},
        ]);
        let found = picture_vectors(&result).unwrap();
        assert_eq!(found.len(), 2);
        assert_eq!((found[0][1], found[1][0]), (1.0, 1.0));
        assert!(picture_vectors(&json!([{"index": 0, "embedding": [1.0, 2.0]}])).is_none());
    }

    #[test]
    fn pictures_are_sent_at_most_512_pixels() {
        let picture = crate::vision::Img::from_raw(1024, 300, 3, vec![128; 1024 * 300 * 3]);
        let jpeg = picture_jpeg(&picture).unwrap();
        let bytes = jpeg.as_bytes();
        assert!(bytes.starts_with(b"/9j/")); // a JPEG's first bytes
        let decoded = image::load_from_memory(&decode64(bytes)).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (512, 150));
    }

    fn decode64(text: &[u8]) -> Vec<u8> {
        let value = |c: u8| b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".iter().position(|x| *x == c).unwrap() as u32;
        let mut out = vec![];
        for chunk in text.chunks(4) {
            let n = chunk.iter().filter(|c| **c != b'=').enumerate().fold(0, |n, (i, c)| n | value(*c) << (18 - 6 * i));
            let keep = chunk.iter().filter(|c| **c != b'=').count() - 1;
            out.extend(&[(n >> 16) as u8, (n >> 8) as u8, n as u8][..keep]);
        }
        out
    }
}
