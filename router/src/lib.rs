//! Spin model router — embed, vector-search Valkey, pick the right-sized model.
//!
//! This is the whole hot path, and it runs entirely inside the Spin component
//! (WebAssembly), so it can sit at the Akamai edge with no runtime and no
//! sidecar. One request does three things:
//!
//!   1. Embed the caller's prompt with Spin's built-in `all-minilm-l6-v2` model.
//!   2. Vector-search Aiven for Valkey for the nearest labeled exemplars
//!      (Valkey Search HNSW KNN).
//!   3. Decide: the winning exemplar names a complexity *tier* (cheap /
//!      frontier), and we map that tier to a Bedrock model id from config.
//!
//! The router is decision-only — it picks the model, it does not call Bedrock.
//! SigV4-signing a Bedrock request inside Wasm is heavy and off-message for an
//! edge classifier, so the actual `Converse` call is made downstream by the
//! boto3 client in `../client/converse.py`, which reads the `model` we return.
//!
//! POST a JSON body to the component:
//!
//!     { "text": "design a zero-downtime database migration" }
//!
//! and get back the routing decision:
//!
//!     {
//!       "tier": "frontier",
//!       "model": "eu.anthropic.claude-opus-4-8",
//!       "label": "Complex — frontier model",
//!       "confidence": 0.74,
//!       "matched_example": "Plan a zero-downtime migration ...",
//!       "alternatives": [ ... ]
//!     }
//!
//! Why the code looks the way it does: Spin's outbound Redis/Valkey interface
//! only returns *scalar* replies — nil / status / int / bytes, with no array
//! case. A normal `FT.SEARCH` returns a nested array, which that interface
//! can't represent. So we run the KNN with `NOCONTENT`, which replies with a
//! flat `[count, key, key, ...]` list, then fetch each winner's fields with
//! `HMGET`. To get a real similarity score (NOCONTENT omits it) we re-rank the
//! small candidate set locally with an exact cosine — HNSW is approximate, so
//! this exact re-rank over a handful of keys also tightens the final ordering.

use anyhow::Result;
use serde::Serialize;
use spin_sdk::http::{IntoResponse, Request, Response};
use spin_sdk::http_component;
use spin_sdk::llm::{self, EmbeddingModel};
use spin_sdk::redis::{Connection, RedisParameter, RedisResult};
use spin_sdk::variables;

const INDEX: &str = "tiers_idx";

/// How many neighbours to pull from HNSW before the exact local re-rank. A
/// small candidate pool keeps the HMGET fan-out and the cosine loop cheap.
const K: usize = 5;

/// The tier to escalate to when the decision is ambiguous (see below).
const ESCALATE_TIER: &str = "frontier";

/// Routing is decided by *which tier wins*, not by an absolute score: the
/// nearest exemplar's tier is the answer. Spin's `all-minilm-l6-v2` produces
/// low absolute cosines even for good matches, so an absolute floor would push
/// most easy prompts to the expensive model — exactly the cost we're avoiding.
///
/// We only second-guess the winner when it's a genuine toss-up: if the best
/// cheap and best frontier candidates score within `AMBIGUOUS_MARGIN` of each
/// other, the prompt sits on the boundary, so we escalate to frontier rather
/// than risk under-serving it. A clear winner (margin above this) is trusted.
const AMBIGUOUS_MARGIN: f32 = 0.05;

/// Map a complexity tier to a Bedrock model id, read from Spin variables. The
/// tier→model mapping lives in spin.toml (model_frontier / model_cheap), so you
/// can swap models without re-seeding Valkey.
fn model_for_tier(tier: &str) -> Result<String> {
    let var = if tier == "cheap" {
        "model_cheap"
    } else {
        "model_frontier"
    };
    Ok(variables::get(var)?)
}

/// Pack a `&[f32]` as little-endian FLOAT32 bytes (the Valkey wire format).
fn floats_to_bytes(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 4);
    for f in vec {
        out.extend_from_slice(&f.to_le_bytes());
    }
    out
}

/// Unpack little-endian FLOAT32 bytes back into a `Vec<f32>`.
fn bytes_to_floats(buf: &[u8]) -> Vec<f32> {
    buf.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Exact cosine similarity in [-1, 1]. Higher is more similar.
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|y| y * y).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

/// Run an HNSW KNN with NOCONTENT and return the matched Hash keys.
///
/// NOCONTENT makes Valkey reply with a flat array `[count, key, key, ...]`,
/// which is the only `FT.SEARCH` reply shape Spin's scalar-only redis interface
/// can read back. We pass the query vector as a bound parameter.
fn knn_keys(conn: &Connection, query_bytes: Vec<u8>) -> Result<Vec<String>> {
    let args = vec![
        RedisParameter::Binary(INDEX.as_bytes().to_vec()),
        RedisParameter::Binary(format!("*=>[KNN {K} @embedding $vec AS score]").into_bytes()),
        RedisParameter::Binary(b"PARAMS".to_vec()),
        RedisParameter::Binary(b"2".to_vec()),
        RedisParameter::Binary(b"vec".to_vec()),
        RedisParameter::Binary(query_bytes),
        RedisParameter::Binary(b"NOCONTENT".to_vec()),
        RedisParameter::Binary(b"DIALECT".to_vec()),
        RedisParameter::Binary(b"2".to_vec()),
    ];
    let raw = conn.execute("FT.SEARCH", &args)?;
    // raw[0] is the total (Int64); the rest are key names as bytes.
    Ok(raw
        .into_iter()
        .skip(1)
        .filter_map(|item| match item {
            RedisResult::Binary(b) => String::from_utf8(b).ok(),
            _ => None,
        })
        .collect())
}

/// HMGET one key for the given fields, returning the raw byte payloads (None
/// for a missing field).
fn hmget(conn: &Connection, key: &str, fields: &[&str]) -> Result<Vec<Option<Vec<u8>>>> {
    let mut args = vec![RedisParameter::Binary(key.as_bytes().to_vec())];
    for f in fields {
        args.push(RedisParameter::Binary(f.as_bytes().to_vec()));
    }
    let raw = conn.execute("HMGET", &args)?;
    Ok(raw
        .into_iter()
        .map(|res| match res {
            RedisResult::Binary(b) => Some(b),
            _ => None,
        })
        .collect())
}

/// One scored candidate after the exact cosine re-rank.
#[derive(Clone, Serialize)]
struct Candidate {
    tier: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    matched_example: Option<String>,
    confidence: f32,
}

/// Embed → KNN → exact re-rank → ranked complexity tiers (no model call).
fn route(text: &str) -> Result<Vec<Candidate>> {
    // 1. Embed the caller's prompt. generate_embeddings takes a slice and
    //    returns a list of vectors; we sent one string, so take the first.
    let embed = llm::generate_embeddings(EmbeddingModel::AllMiniLmL6V2, &[text.to_string()])?;
    let query_vec = embed
        .embeddings
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("no embedding returned"))?;
    let query_bytes = floats_to_bytes(&query_vec);

    // 2. Pull the nearest exemplar Hashes from Valkey Search.
    let conn = Connection::open(&variables::get("valkey_address")?)?;
    let keys = knn_keys(&conn, query_bytes)?;

    // 3. Re-rank the small candidate set with an exact cosine. We need the
    //    stored embedding for that, alongside the tier metadata.
    let mut candidates: Vec<Candidate> = Vec::new();
    for key in &keys {
        let fields = hmget(&conn, key, &["tier", "label", "example", "embedding"])?;
        let (tier, label, example, embedding) = (&fields[0], &fields[1], &fields[2], &fields[3]);
        let (Some(tier), Some(embedding)) = (tier, embedding) else {
            continue;
        };
        let sim = cosine(&query_vec, &bytes_to_floats(embedding));
        candidates.push(Candidate {
            tier: String::from_utf8_lossy(tier).into_owned(),
            label: label
                .as_ref()
                .map(|b| String::from_utf8_lossy(b).into_owned()),
            matched_example: example
                .as_ref()
                .map(|b| String::from_utf8_lossy(b).into_owned()),
            confidence: (sim * 10000.0).round() / 10000.0,
        });
    }

    candidates.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    Ok(candidates)
}

#[derive(serde::Deserialize)]
struct RequestBody {
    text: Option<String>,
}

fn json_response(status: u16, body: &serde_json::Value) -> Response {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(body.to_string())
        .build()
}

/// The component entry point: embed → KNN → re-rank → pick a Bedrock model.
#[http_component]
fn handle(req: Request) -> Result<impl IntoResponse> {
    // Parse the request body: {"text": "..."}.
    let parsed: RequestBody = match serde_json::from_slice(req.body()) {
        Ok(p) => p,
        Err(_) => {
            return Ok(json_response(
                400,
                &serde_json::json!({"error": "body must be JSON"}),
            ))
        }
    };
    let text = parsed.text.unwrap_or_default();
    let text = text.trim();
    if text.is_empty() {
        return Ok(json_response(
            400,
            &serde_json::json!({"error": "field 'text' is required"}),
        ));
    }

    let candidates = route(text)?;
    let Some(best) = candidates.first() else {
        return Ok(json_response(
            200,
            &serde_json::json!({
                "model": null,
                "reason": "no tier vectors found — has the loader run?",
            }),
        ));
    };

    // The winning tier is the decision. But check whether it's a genuine
    // toss-up first: compare the best candidate against the best candidate of a
    // *different* tier. If they're within AMBIGUOUS_MARGIN the prompt sits on
    // the boundary, so we escalate to frontier rather than risk under-serving
    // it; otherwise we trust the clear winner.
    let runner_up_other_tier = candidates.iter().find(|c| c.tier != best.tier);
    let margin = runner_up_other_tier.map(|c| best.confidence - c.confidence);
    let ambiguous = margin.map(|m| m < AMBIGUOUS_MARGIN).unwrap_or(false);

    let (tier, reason) = if ambiguous && best.tier != ESCALATE_TIER {
        (
            ESCALATE_TIER.to_string(),
            format!(
                "top tiers within {AMBIGUOUS_MARGIN} (margin {:.4}); escalating to {ESCALATE_TIER}",
                margin.unwrap_or(0.0)
            ),
        )
    } else {
        (
            best.tier.clone(),
            format!("matched a {}-tier exemplar", best.tier),
        )
    };

    let alternatives: Vec<Candidate> = candidates.iter().skip(1).take(2).cloned().collect();
    Ok(json_response(
        200,
        &serde_json::json!({
            "tier": tier,
            "model": model_for_tier(&tier)?,
            "label": best.label,
            "confidence": best.confidence,
            "reason": reason,
            "matched_example": best.matched_example,
            "alternatives": alternatives,
        }),
    ))
}
