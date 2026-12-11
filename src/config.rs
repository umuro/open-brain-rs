use anyhow::{Context, Result};

use crate::embed::LocalSettings;

/// Which embedder the server uses (EMBED_PROVIDER).
#[derive(Clone, Debug)]
pub enum EmbedProvider {
    /// Google gemini-embedding-001 (sends every text to Google).
    Gemini { api_key: String },
    /// fastembed ONNX model on this machine.
    Local(LocalSettings),
}

pub struct Config {
    pub qdrant_url: String,
    pub collection: String,
    pub provider: EmbedProvider,
    pub bind_addr: String,
    pub port: u16,
    pub embed_cache_size: usize,
    pub embed_concurrency: usize,
    pub hnsw_ef: u64,
    pub hnsw_m: u64,
    pub stats_cache_ttl_secs: u64,
}

fn env_or<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn provider_from_env() -> Result<EmbedProvider> {
    match std::env::var("EMBED_PROVIDER")
        .unwrap_or_else(|_| "gemini".into())
        .to_ascii_lowercase()
        .as_str()
    {
        "gemini" => std::env::var("GEMINI_API_KEY")
            .context("GEMINI_API_KEY must be set when EMBED_PROVIDER=gemini")
            .map(|api_key| EmbedProvider::Gemini { api_key }),
        "local" => Ok(EmbedProvider::Local(LocalSettings {
            model: std::env::var("LOCAL_EMBED_MODEL")
                .unwrap_or_else(|_| "NomicEmbedTextV15".into())
                .parse()
                .map_err(anyhow::Error::msg)
                .context("LOCAL_EMBED_MODEL")?,
            cache_dir: std::env::var("FASTEMBED_CACHE_DIR")
                .unwrap_or_else(|_| ".fastembed_cache".into())
                .into(),
            threads: std::env::var("EMBED_THREADS")
                .ok()
                .and_then(|s| s.parse().ok()),
        })),
        other => anyhow::bail!("EMBED_PROVIDER must be gemini or local, got {other}"),
    }
}

impl Config {
    pub fn from_env() -> Result<Self> {
        Ok(Self {
            qdrant_url: std::env::var("QDRANT_URL")
                .unwrap_or_else(|_| "http://localhost:6334".to_string()),
            collection: std::env::var("QDRANT_COLLECTION")
                .unwrap_or_else(|_| "open_brain".to_string()),
            provider: provider_from_env()?,
            bind_addr: std::env::var("BIND_ADDR").unwrap_or_else(|_| "0.0.0.0".to_string()),
            port: std::env::var("PORT")
                .unwrap_or_else(|_| "3737".to_string())
                .parse::<u16>()
                .context("PORT must be a valid u16")?,
            embed_cache_size: env_or("EMBED_CACHE_SIZE", 10_000_usize),
            embed_concurrency: env_or("EMBED_CONCURRENCY", 8_usize),
            hnsw_ef: env_or("HNSW_EF", 256_u64),
            hnsw_m: env_or("HNSW_M", 32_u64),
            stats_cache_ttl_secs: env_or("STATS_CACHE_TTL_SECS", 60_u64),
        })
    }
}
