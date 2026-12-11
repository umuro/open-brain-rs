//! Copies every memory from one collection into a new one, re-embedding the
//! stored `content` with the embedder chosen by EMBED_PROVIDER (normally
//! `local`). Point ids and payloads are kept unchanged. The source is only read.
//!
//! Env: SOURCE_QDRANT_URL, SOURCE_COLLECTION (default open_brain),
//!      QDRANT_URL + QDRANT_COLLECTION (target, must not exist yet),
//!      plus the embedder settings the server uses (LOCAL_EMBED_MODEL, ...).

#[allow(dead_code)]
#[path = "../config.rs"]
mod config;
#[allow(dead_code)]
#[path = "../embed.rs"]
mod embed;
#[allow(dead_code)]
#[path = "../store.rs"]
mod store;

use anyhow::{Context, Result};
use qdrant_client::qdrant::{
    CountPointsBuilder, PointId, PointStruct, RetrievedPoint, ScrollPointsBuilder,
    UpsertPointsBuilder, Value,
};
use qdrant_client::Qdrant;
use std::collections::HashMap;

use embed::{EmbedKind, Embedder};

const PAGE: u32 = 256;

fn content_of(p: &RetrievedPoint) -> String {
    p.payload
        .get("content")
        .and_then(|v| v.as_str())
        .map(String::from)
        .unwrap_or_default()
}

async fn copy_page(
    embedder: &Embedder,
    target: &Qdrant,
    collection: &str,
    page: Vec<RetrievedPoint>,
) -> Result<usize> {
    let texts: Vec<String> = page.iter().map(content_of).collect();
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let vectors = embedder
        .embed_batch(EmbedKind::Document, &refs)
        .await
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let points: Vec<PointStruct> = page
        .into_iter()
        .zip(vectors)
        .filter_map(|(p, v)| {
            p.id.map(|id: PointId| {
                PointStruct::new(
                    id,
                    v,
                    p.payload.into_iter().collect::<HashMap<String, Value>>(),
                )
            })
        })
        .collect();
    let n = points.len();
    target
        .upsert_points(UpsertPointsBuilder::new(collection, points).wait(true))
        .await?;
    Ok(n)
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenvy::dotenv();
    tracing_subscriber::fmt().init();

    let cfg = config::Config::from_env()?;
    let source_url = std::env::var("SOURCE_QDRANT_URL").context("SOURCE_QDRANT_URL")?;
    let source_coll =
        std::env::var("SOURCE_COLLECTION").unwrap_or_else(|_| "open_brain".to_string());

    let source = Qdrant::from_url(&source_url).build()?;
    let target = Qdrant::from_url(&cfg.qdrant_url).build()?;
    anyhow::ensure!(
        !target.collection_exists(&cfg.collection).await?,
        "target collection '{}' already exists; drop it or choose another QDRANT_COLLECTION",
        cfg.collection
    );

    let embedder = match &cfg.provider {
        config::EmbedProvider::Local(s) => Embedder::local(s, 16, 1)?,
        config::EmbedProvider::Gemini { api_key } => Embedder::gemini(api_key.clone(), 16, 8)?, // owned copy for the embedder
    };
    store::ensure_collection(&target, &cfg, embedder.dim()).await?;

    let expected = source
        .count(CountPointsBuilder::new(&source_coll).exact(true))
        .await?
        .result
        .map(|r| r.count)
        .unwrap_or(0);
    tracing::info!(
        "re-embedding {} points {}:{} -> {}:{} with {}",
        expected,
        source_url,
        source_coll,
        cfg.qdrant_url,
        cfg.collection,
        embedder.model_name()
    );

    let mut offset: Option<PointId> = None;
    let mut copied = 0usize;
    loop {
        let req = offset.take().into_iter().fold(
            ScrollPointsBuilder::new(&source_coll)
                .limit(PAGE)
                .with_payload(true)
                .with_vectors(false),
            ScrollPointsBuilder::offset,
        );
        let res = source.scroll(req).await?;
        copied += copy_page(&embedder, &target, &cfg.collection, res.result).await?;
        tracing::info!("{copied}/{expected}");
        match res.next_page_offset {
            Some(next) => offset = Some(next),
            None => break,
        }
    }

    let got = target
        .count(CountPointsBuilder::new(&cfg.collection).exact(true))
        .await?
        .result
        .map(|r| r.count)
        .unwrap_or(0);
    anyhow::ensure!(
        got == expected,
        "count mismatch: source {expected}, target {got}"
    );
    tracing::info!("done: {got} points in '{}'", cfg.collection);
    Ok(())
}
