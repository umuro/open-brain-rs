//! Text embedding: Google Gemini (remote, the original provider) or a local
//! ONNX model run in-process through fastembed (no network after the model
//! files are in the cache directory).

use anyhow::{Context, Result};
use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};
use lru::LruCache;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{Mutex, Semaphore};

/// What a text is used for. Retrieval models embed a search query and a stored
/// passage with different prefixes; Gemini (as called here) ignores it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbedKind {
    Query,
    Document,
}

impl EmbedKind {
    fn tag(self) -> char {
        match self {
            EmbedKind::Query => 'q',
            EmbedKind::Document => 'd',
        }
    }
}

/// Settings for the local provider.
#[derive(Clone, Debug)]
pub struct LocalSettings {
    pub model: EmbeddingModel,
    pub cache_dir: PathBuf,
    pub threads: Option<usize>,
}

/// Prefixes a model expects in front of queries and passages.
fn prefixes(model: &EmbeddingModel) -> (&'static str, &'static str) {
    match model {
        EmbeddingModel::NomicEmbedTextV1
        | EmbeddingModel::NomicEmbedTextV15
        | EmbeddingModel::NomicEmbedTextV15Q => ("search_query: ", "search_document: "),
        EmbeddingModel::MultilingualE5Small
        | EmbeddingModel::MultilingualE5Base
        | EmbeddingModel::MultilingualE5Large => ("query: ", "passage: "),
        EmbeddingModel::BGESmallENV15
        | EmbeddingModel::BGESmallENV15Q
        | EmbeddingModel::BGEBaseENV15
        | EmbeddingModel::BGEBaseENV15Q
        | EmbeddingModel::BGELargeENV15
        | EmbeddingModel::BGELargeENV15Q => (
            "Represent this sentence for searching relevant passages: ",
            "",
        ),
        _ => ("", ""),
    }
}

/// Text sent to the local model: prefix + content, cut to 8000 chars like Gemini.
pub fn local_input(model: &EmbeddingModel, kind: EmbedKind, text: &str) -> String {
    let (q, d) = prefixes(model);
    let prefix = match kind {
        EmbedKind::Query => q,
        EmbedKind::Document => d,
    };
    prefix.chars().chain(text.chars().take(8000)).collect()
}

/// Cache key: kind + first 200 chars (same text length as before).
fn cache_key(kind: EmbedKind, text: &str) -> String {
    std::iter::once(kind.tag())
        .chain(text.chars().take(200))
        .collect()
}

#[derive(Serialize)]
struct EmbedRequest {
    model: String,
    content: Content,
}

#[derive(Serialize)]
struct Content {
    parts: Vec<Part>,
}

#[derive(Serialize)]
struct Part {
    text: String,
}

#[derive(Deserialize)]
struct EmbedResponse {
    embedding: Embedding,
}

#[derive(Deserialize)]
struct Embedding {
    values: Vec<f32>,
}

struct Gemini {
    client: Client,
    api_key: String,
}

impl Gemini {
    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key={}",
            self.api_key
        );
        let req = EmbedRequest {
            model: "models/gemini-embedding-001".into(),
            content: Content {
                parts: vec![Part {
                    text: text.chars().take(8000).collect(),
                }],
            },
        };
        for attempt in 0..5u32 {
            let res = self.client.post(&url).json(&req).send().await?;
            if res.status().as_u16() == 429 {
                tokio::time::sleep(Duration::from_millis(2u64.pow(attempt) * 1000)).await;
                continue;
            }
            let body: EmbedResponse = res.error_for_status()?.json().await?;
            return Ok(body.embedding.values);
        }
        anyhow::bail!("Gemini 429 after 5 retries")
    }
}

struct Local {
    model_id: EmbeddingModel,
    // fastembed's `embed` takes `&mut self`; inference runs on a blocking thread.
    model: Arc<std::sync::Mutex<TextEmbedding>>,
}

impl Local {
    async fn embed_many(&self, kind: EmbedKind, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let inputs: Vec<String> = texts
            .iter()
            .map(|t| local_input(&self.model_id, kind, t))
            .collect();
        let model = Arc::clone(&self.model); // shared handle for the blocking task
        tokio::task::spawn_blocking(move || {
            model
                .lock()
                .map_err(|_| anyhow::anyhow!("local embedding model lock poisoned"))?
                .embed(inputs, Some(32))
                .context("local embedding failed")
        })
        .await
        .context("local embedding task panicked")?
    }
}

enum Provider {
    Gemini(Gemini),
    Local(Local),
}

pub struct Embedder {
    provider: Provider,
    dim: u64,
    name: String,
    cache: Arc<Mutex<LruCache<String, Vec<f32>>>>,
    semaphore: Arc<Semaphore>,
}

type Cache = Arc<Mutex<LruCache<String, Vec<f32>>>>;

fn new_cache(cache_size: usize) -> Result<Cache> {
    NonZeroUsize::new(cache_size)
        .map(|n| Arc::new(Mutex::new(LruCache::new(n))))
        .context("EMBED_CACHE_SIZE must be > 0")
}

impl Embedder {
    pub fn gemini(api_key: String, cache_size: usize, concurrency: usize) -> Result<Self> {
        let client = Client::builder()
            .pool_max_idle_per_host(32)
            .tcp_keepalive(Duration::from_secs(60))
            .timeout(Duration::from_secs(30))
            .build()
            .context("failed to build reqwest client")?;
        Ok(Self {
            provider: Provider::Gemini(Gemini { client, api_key }),
            dim: 3072,
            name: "gemini-embedding-001".into(),
            cache: new_cache(cache_size)?,
            semaphore: Arc::new(Semaphore::new(concurrency)),
        })
    }

    /// Loads the local model. Downloads it into `cache_dir` only if it is not
    /// there yet; with the files present no network is used.
    pub fn local(settings: &LocalSettings, cache_size: usize, concurrency: usize) -> Result<Self> {
        let info = TextEmbedding::get_model_info(&settings.model)
            .context("unknown local embedding model")?;
        let dim = u64::try_from(info.dim).context("model dimension does not fit u64")?;
        let name = info.model_code.clone();
        let options = settings.threads.into_iter().fold(
            TextInitOptions::new(settings.model.clone())
                .with_cache_dir(settings.cache_dir.clone())
                .with_show_download_progress(false),
            TextInitOptions::with_intra_threads,
        );
        let model = TextEmbedding::try_new(options)
            .with_context(|| format!("loading local embedding model {name}"))?;
        Ok(Self {
            provider: Provider::Local(Local {
                model_id: settings.model.clone(),
                model: Arc::new(std::sync::Mutex::new(model)),
            }),
            dim,
            name,
            cache: new_cache(cache_size)?,
            semaphore: Arc::new(Semaphore::new(concurrency)),
        })
    }

    /// Vector size this embedder produces.
    pub fn dim(&self) -> u64 {
        self.dim
    }

    /// Model name, for logs.
    pub fn model_name(&self) -> &str {
        &self.name
    }

    pub async fn embed(&self, kind: EmbedKind, text: &str) -> Result<Vec<f32>> {
        let key = cache_key(kind, text);
        if let Some(hit) = self.cache.lock().await.get(&key) {
            return Ok(hit.clone()); // the cache keeps its copy
        }
        let vector = match &self.provider {
            Provider::Gemini(g) => g.embed(text).await?,
            Provider::Local(l) => l
                .embed_many(kind, &[text])
                .await?
                .into_iter()
                .next()
                .context("local model returned no vector")?,
        };
        self.cache.lock().await.put(key, vector.clone()); // caller gets the other copy
        Ok(vector)
    }

    pub async fn embed_batch(&self, kind: EmbedKind, texts: &[&str]) -> Vec<Result<Vec<f32>>> {
        match &self.provider {
            // One ONNX call for the whole batch; per-item results keep the old shape.
            Provider::Local(l) => match l.embed_many(kind, texts).await {
                Ok(vectors) => vectors.into_iter().map(Ok).collect(),
                Err(e) => texts
                    .iter()
                    .map(|_| Err(anyhow::anyhow!("{e:#}")))
                    .collect(),
            },
            Provider::Gemini(_) => {
                let futs = texts.iter().map(|&text| async move {
                    let _permit = self
                        .semaphore
                        .acquire()
                        .await
                        .map_err(|e| anyhow::anyhow!("semaphore closed: {}", e))?;
                    self.embed(kind, text).await
                });
                futures::future::join_all(futs).await
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nomic_query_and_document_prefixes_differ() {
        let m = EmbeddingModel::NomicEmbedTextV15;
        assert_eq!(local_input(&m, EmbedKind::Query, "x"), "search_query: x");
        assert_eq!(
            local_input(&m, EmbedKind::Document, "x"),
            "search_document: x"
        );
    }

    #[test]
    fn bge_documents_have_no_prefix() {
        let m = EmbeddingModel::BGEBaseENV15;
        assert_eq!(local_input(&m, EmbedKind::Document, "abc"), "abc");
        assert!(local_input(&m, EmbedKind::Query, "abc").ends_with(": abc"));
    }

    #[test]
    fn input_is_cut_to_8000_chars_after_prefix() {
        let m = EmbeddingModel::MultilingualE5Base;
        let long = "é".repeat(9000);
        let got = local_input(&m, EmbedKind::Document, &long);
        assert_eq!(got.chars().count(), "passage: ".len() + 8000);
    }

    #[test]
    fn cache_key_separates_query_from_document() {
        assert_ne!(
            cache_key(EmbedKind::Query, "same"),
            cache_key(EmbedKind::Document, "same")
        );
        assert_eq!(cache_key(EmbedKind::Query, &"a".repeat(500)).len(), 201);
    }

    /// Needs the model files in FASTEMBED_CACHE_DIR; run by scripts/offline-proof.sh
    /// inside a network namespace with no interfaces.
    #[tokio::test]
    #[ignore]
    async fn local_model_embeds_offline() -> Result<()> {
        let settings = LocalSettings {
            model: std::env::var("LOCAL_EMBED_MODEL")
                .unwrap_or_else(|_| "NomicEmbedTextV15".into())
                .parse()
                .map_err(anyhow::Error::msg)?,
            cache_dir: std::env::var("FASTEMBED_CACHE_DIR")
                .unwrap_or_else(|_| ".fastembed_cache".into())
                .into(),
            threads: None,
        };
        let e = Embedder::local(&settings, 16, 1)?;
        let v = e.embed(EmbedKind::Query, "offline embedding check").await?;
        assert_eq!(v.len() as u64, e.dim());
        Ok(())
    }
}
