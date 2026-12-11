use anyhow::Result;
use qdrant_client::qdrant::{
    vectors_config, CreateCollectionBuilder, CreateFieldIndexCollectionBuilder, Distance,
    FieldType, HnswConfigDiffBuilder, PointStruct, UpsertPointsBuilder, VectorParamsBuilder,
    VectorsConfig,
};
use qdrant_client::Qdrant;
use serde_json::json;
use std::collections::HashMap;
use uuid::Uuid;

use crate::config::Config;

/// Vector size of an existing collection, if it has a single unnamed vector.
async fn existing_dim(client: &Qdrant, collection: &str) -> Result<Option<u64>> {
    let info = client.collection_info(collection).await?;
    Ok(info
        .result
        .and_then(|r| r.config)
        .and_then(|c| c.params)
        .and_then(|p| p.vectors_config)
        .and_then(|v| v.config)
        .and_then(|c| match c {
            vectors_config::Config::Params(p) => Some(p.size),
            vectors_config::Config::ParamsMap(_) => None,
        }))
}

/// Creates the collection for vectors of size `dim`, or checks that an
/// existing one has that size (a different embedder must not write into it).
pub async fn ensure_collection(client: &Qdrant, cfg: &Config, dim: u64) -> Result<()> {
    let collection = cfg.collection.as_str();
    let collections = client.list_collections().await?;
    if collections.collections.iter().any(|c| c.name == collection) {
        return match existing_dim(client, collection).await? {
            Some(d) if d != dim => anyhow::bail!(
                "collection '{collection}' holds {d}-dim vectors but the embedder makes {dim}-dim ones; \
                 set QDRANT_COLLECTION to a collection built for this model"
            ),
            _ => {
                tracing::info!("Collection '{}' already exists (dim={})", collection, dim);
                Ok(())
            }
        };
    }
    tracing::info!("Creating collection '{}' with dim={}", collection, dim);
    client
        .create_collection(
            CreateCollectionBuilder::new(collection)
                .hnsw_config(
                    HnswConfigDiffBuilder::default()
                        .m(cfg.hnsw_m)
                        .ef_construct(cfg.hnsw_ef)
                        .build(),
                )
                .vectors_config(VectorsConfig {
                    config: Some(vectors_config::Config::Params(
                        VectorParamsBuilder::new(dim, Distance::Cosine).build(),
                    )),
                }),
        )
        .await?;

    tracing::info!("Creating payload field indices");
    client
        .create_field_index(CreateFieldIndexCollectionBuilder::new(
            collection,
            "type",
            FieldType::Keyword,
        ))
        .await?;
    client
        .create_field_index(CreateFieldIndexCollectionBuilder::new(
            collection,
            "topics",
            FieldType::Keyword,
        ))
        .await?;
    client
        .create_field_index(CreateFieldIndexCollectionBuilder::new(
            collection,
            "people",
            FieldType::Keyword,
        ))
        .await?;
    client
        .create_field_index(CreateFieldIndexCollectionBuilder::new(
            collection,
            "created_at",
            FieldType::Integer,
        ))
        .await?;
    client
        .create_field_index(CreateFieldIndexCollectionBuilder::new(
            collection,
            "importance",
            FieldType::Integer,
        ))
        .await?;

    Ok(())
}

pub struct MemoryPayload {
    pub content: String,
    pub memory_type: String,
    pub topics: Vec<String>,
    pub people: Vec<String>,
    pub source: String,
    pub importance: u8,
    pub created_at: i64,
}

fn build_point(id: Uuid, vector: Vec<f32>, payload: MemoryPayload) -> PointStruct {
    let mut pl: HashMap<String, serde_json::Value> = HashMap::new();
    pl.insert("content".into(), json!(payload.content));
    pl.insert("type".into(), json!(payload.memory_type));
    pl.insert("topics".into(), json!(payload.topics));
    pl.insert("people".into(), json!(payload.people));
    pl.insert("source".into(), json!(payload.source));
    pl.insert("importance".into(), json!(payload.importance));
    pl.insert("created_at".into(), json!(payload.created_at));
    PointStruct::new(id.to_string(), vector, pl)
}

pub async fn store_memory(
    client: &Qdrant,
    collection: &str,
    id: Uuid,
    vector: Vec<f32>,
    payload: MemoryPayload,
) -> Result<()> {
    client
        .upsert_points(UpsertPointsBuilder::new(
            collection,
            vec![build_point(id, vector, payload)],
        ))
        .await?;
    Ok(())
}

pub async fn store_memories_batch(
    client: &Qdrant,
    collection: &str,
    memories: Vec<(Uuid, Vec<f32>, MemoryPayload)>,
) -> Result<()> {
    if memories.is_empty() {
        return Ok(());
    }
    let points: Vec<PointStruct> = memories
        .into_iter()
        .map(|(id, vector, payload)| build_point(id, vector, payload))
        .collect();
    client
        .upsert_points(UpsertPointsBuilder::new(collection, points))
        .await?;
    Ok(())
}
