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
//! Every decision is also logged to Valkey so a second route, `GET /analytics`,
//! can report the queries delivered and the estimated savings of right-sizing
//! the model versus sending everything to the frontier model. The router can't
//! see real token counts (those come back downstream from Bedrock), so it costs
//! each call with a fixed assumed token profile against a configurable price
//! table — a consistent yardstick for comparing the two strategies.
//!
//! POST a JSON body to the component:
//!
//!   POST /            decide. Body `{ "text": "..." }` → the routing decision:
//!                     `{ "tier", "model", "label", "confidence", "reason",
//!                        "matched_example", "alternatives" }`. Each decision is
//!                     logged so /analytics can report the savings.
//!   POST /corpus      teach. Body `{ "text", "tier", "label"? }` → embeds the
//!                     prompt and stores it as a new exemplar Hash, so similar
//!                     prompts route to `tier` from now on. The HNSW index
//!                     auto-indexes it; no reseed needed.
//!   GET  /analytics   the queries routed so far and the estimated savings vs.
//!                     sending everything to the frontier model.
//!   GET  /breakdown   the same numbers rolled up per model/tier.
//!
//! Why the KNN code looks the way it does: Spin's outbound Redis/Valkey
//! interface only returns *scalar* replies and *flat* arrays — it can't
//! represent the nested array a normal `FT.SEARCH` returns. So we run the KNN
//! with `NOCONTENT` (a flat `[count, key, key, ...]` list), then fetch each
//! winner's fields with `HMGET`. To get a real similarity score (NOCONTENT
//! omits it) we re-rank the small candidate set locally with an exact cosine —
//! HNSW is approximate, so this exact re-rank also tightens the final ordering.
//! (Flat replies like `HGETALL`'s `[field, val, ...]` are fine — that's how
//! /analytics reads its counters back.)

use anyhow::Result;
use serde::Serialize;
use spin_sdk::http::{IntoResponse, Method, Request, Response};
use spin_sdk::http_component;
use spin_sdk::llm::{self, EmbeddingModel};
use spin_sdk::redis::{Connection, RedisParameter, RedisResult};
use spin_sdk::variables;
use std::collections::HashMap;

const INDEX: &str = "tiers_idx";

/// Key prefix the HNSW index is built over (`FT.CREATE ... PREFIX 1 task:`).
/// Anything written under this prefix with an `embedding` field is indexed
/// automatically, so `POST /corpus` teaches the router just by HSETting a Hash.
const TASK_PREFIX: &str = "task:";

/// INCR sequence handing out ids for exemplars taught at runtime via
/// `POST /corpus`, so they get collision-free keys (`task:taught:{n}`).
const TAUGHT_SEQ_KEY: &str = "corpus:taught:seq";

/// The complexity tiers the router knows about. A forced tier or a taught
/// exemplar must name one of these; anything else is rejected up front rather
/// than silently mapped to the frontier model by `model_for_tier`.
const KNOWN_TIERS: [&str; 2] = ["cheap", "frontier"];

/// How many neighbours to pull from HNSW before the exact local re-rank. A
/// small candidate pool keeps the HMGET fan-out and the cosine loop cheap.
const K: usize = 5;

/// The tier to escalate to when the decision is ambiguous (see below).
const ESCALATE_TIER: &str = "frontier";

/// Assumed tokens per call, used only to *estimate* savings in /analytics and
/// /breakdown — the router never calls Bedrock, so it never sees real usage.
/// These are deliberately round numbers; the savings figure is illustrative.
const EST_INPUT_TOKENS: f64 = 500.0;
const EST_OUTPUT_TOKENS: f64 = 300.0;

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

/// Estimated USD cost of answering one prompt with `model_id`.
///
/// The router is decision-only, so it never sees the real token counts Bedrock
/// returns — those live downstream in the client. For analytics we only need a
/// *consistent* yardstick to compare routing strategies, so we cost every call
/// with the same assumed token profile (assumed_input_tokens /
/// assumed_output_tokens) against the per-1M price table in `pricing`. Returns
/// `None` when the model isn't in the table.
fn estimate_cost(pricing: &HashMap<String, (f64, f64)>, model_id: &str) -> Option<f64> {
    let (in_price, out_price) = pricing.get(model_id)?;
    let in_tok: f64 = variables::get("assumed_input_tokens").ok()?.parse().ok()?;
    let out_tok: f64 = variables::get("assumed_output_tokens").ok()?.parse().ok()?;
    Some((in_tok / 1e6) * in_price + (out_tok / 1e6) * out_price)
}

/// Parse the `pricing` Spin variable: JSON of model id → `[input, output]` USD
/// per 1M tokens. Bad/missing entries just drop out (cost becomes unknown).
fn pricing_table() -> HashMap<String, (f64, f64)> {
    let raw = variables::get("pricing").unwrap_or_default();
    serde_json::from_str(&raw).unwrap_or_default()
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

/// Embed one string with Spin's built-in model and return the 384-dim vector.
fn embed(text: &str) -> Result<Vec<f32>> {
    let embed = llm::generate_embeddings(EmbeddingModel::AllMiniLmL6V2, &[text.to_string()])?;
    embed
        .embeddings
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("no embedding returned"))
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

// --- Analytics storage ---------------------------------------------------
//
// Every routing decision is appended to Valkey so the /analytics endpoint can
// report what's been delivered and the savings vs. always using the frontier
// model. We stay inside the scalar-only redis interface: an INCR sequence hands
// out ids, each decision is one Hash (`analytics:query:{id}`), and a running
// total Hash (`analytics:totals`) is bumped with HINCRBY/HINCRBYFLOAT so the
// summary is O(1) and doesn't depend on replaying every query.

const SEQ_KEY: &str = "analytics:seq";
const TOTALS_KEY: &str = "analytics:totals";

/// `INCR key` → the new value. Hands out monotonic query ids.
fn incr(conn: &Connection, key: &str) -> Result<i64> {
    let raw = conn.execute("INCR", &[RedisParameter::Binary(key.as_bytes().to_vec())])?;
    match raw.into_iter().next() {
        Some(RedisResult::Int64(n)) => Ok(n),
        _ => Err(anyhow::anyhow!("INCR {key} did not return an integer")),
    }
}

/// `HINCRBYFLOAT key field amount` — used for the running cost totals.
fn hincrbyfloat(conn: &Connection, key: &str, field: &str, amount: f64) -> Result<()> {
    conn.execute(
        "HINCRBYFLOAT",
        &[
            RedisParameter::Binary(key.as_bytes().to_vec()),
            RedisParameter::Binary(field.as_bytes().to_vec()),
            RedisParameter::Binary(amount.to_string().into_bytes()),
        ],
    )?;
    Ok(())
}

/// `HINCRBY key field amount` — used for the running call counts.
fn hincrby(conn: &Connection, key: &str, field: &str, amount: i64) -> Result<()> {
    conn.execute(
        "HINCRBY",
        &[
            RedisParameter::Binary(key.as_bytes().to_vec()),
            RedisParameter::Binary(field.as_bytes().to_vec()),
            RedisParameter::Binary(amount.to_string().into_bytes()),
        ],
    )?;
    Ok(())
}

/// `HSET key f v f v ...` from string pairs.
fn hset(conn: &Connection, key: &str, pairs: &[(&str, String)]) -> Result<()> {
    let mut args = vec![RedisParameter::Binary(key.as_bytes().to_vec())];
    for (f, v) in pairs {
        args.push(RedisParameter::Binary(f.as_bytes().to_vec()));
        args.push(RedisParameter::Binary(v.clone().into_bytes()));
    }
    conn.execute("HSET", &args)?;
    Ok(())
}

/// Record one routing decision: store the per-query Hash and bump the running
/// totals. `actual` is the estimated cost of the model we picked; `baseline`
/// is what the same call would have cost on the frontier model (the savings
/// reference). Best-effort — a logging failure must not fail the route, so the
/// caller swallows the error.
fn record_decision(
    conn: &Connection,
    text: &str,
    tier: &str,
    model: &str,
    confidence: f32,
    actual: Option<f64>,
    baseline: Option<f64>,
) -> Result<()> {
    let id = incr(conn, SEQ_KEY)?;
    hset(
        conn,
        &format!("analytics:query:{id}"),
        &[
            ("text", text.to_string()),
            ("tier", tier.to_string()),
            ("model", model.to_string()),
            ("confidence", confidence.to_string()),
            ("cost", actual.map(|c| c.to_string()).unwrap_or_default()),
            (
                "baseline_cost",
                baseline.map(|c| c.to_string()).unwrap_or_default(),
            ),
        ],
    )?;

    hincrby(conn, TOTALS_KEY, "count", 1)?;
    hincrby(conn, TOTALS_KEY, &format!("tier:{tier}"), 1)?;
    if let Some(actual) = actual {
        hincrbyfloat(conn, TOTALS_KEY, "cost_actual", actual)?;
    }
    if let Some(baseline) = baseline {
        hincrbyfloat(conn, TOTALS_KEY, "cost_baseline", baseline)?;
    }
    Ok(())
}

/// One recorded query, as returned by the /analytics endpoint.
#[derive(Serialize)]
struct LoggedQuery {
    id: i64,
    text: String,
    tier: String,
    model: String,
    confidence: f32,
    cost: Option<f64>,
    baseline_cost: Option<f64>,
}

/// Read back every recorded query. The seq counter is the high-water id; we
/// HMGET each `analytics:query:{id}` Hash. Ids are dense (INCR is monotonic,
/// nothing deletes), so a simple 1..=seq walk works.
fn read_queries(conn: &Connection) -> Result<Vec<LoggedQuery>> {
    // GET returns the counter as a string payload (Nil → nothing logged yet).
    let seq_reply = conn.execute("GET", &[RedisParameter::Binary(SEQ_KEY.as_bytes().to_vec())])?;
    let seq = match seq_reply.into_iter().next() {
        Some(RedisResult::Binary(b)) => String::from_utf8_lossy(&b).parse::<i64>().unwrap_or(0),
        Some(RedisResult::Int64(n)) => n,
        _ => 0,
    };

    let mut queries: Vec<LoggedQuery> = Vec::new();
    for id in 1..=seq {
        let key = format!("analytics:query:{id}");
        let fields = hmget(
            conn,
            &key,
            &["text", "tier", "model", "confidence", "cost", "baseline_cost"],
        )?;
        let as_str = |o: &Option<Vec<u8>>| {
            o.as_ref()
                .map(|b| String::from_utf8_lossy(b).into_owned())
        };
        let Some(text) = as_str(&fields[0]) else {
            continue; // gap (shouldn't happen) — skip
        };
        queries.push(LoggedQuery {
            id,
            text,
            tier: as_str(&fields[1]).unwrap_or_default(),
            model: as_str(&fields[2]).unwrap_or_default(),
            confidence: as_str(&fields[3]).and_then(|s| s.parse().ok()).unwrap_or(0.0),
            cost: as_str(&fields[4]).and_then(|s| s.parse().ok()),
            baseline_cost: as_str(&fields[5]).and_then(|s| s.parse().ok()),
        });
    }
    Ok(queries)
}

/// Read back every recorded query and the aggregate savings.
fn analytics(conn: &Connection) -> Result<serde_json::Value> {
    let queries = read_queries(conn)?;

    // Aggregate totals (kept O(1) by the HINCRBY counters on the write path).
    let totals = hmget(
        conn,
        TOTALS_KEY,
        &["count", "cost_actual", "cost_baseline", "tier:cheap", "tier:frontier"],
    )?;
    let num = |o: &Option<Vec<u8>>| -> f64 {
        o.as_ref()
            .and_then(|b| String::from_utf8_lossy(b).parse().ok())
            .unwrap_or(0.0)
    };
    let count = num(&totals[0]);
    let cost_actual = num(&totals[1]);
    let cost_baseline = num(&totals[2]);
    let savings = cost_baseline - cost_actual;
    let savings_pct = if cost_baseline > 0.0 {
        (savings / cost_baseline) * 100.0
    } else {
        0.0
    };

    Ok(serde_json::json!({
        "summary": {
            "queries_delivered": count as i64,
            "by_tier": {
                "cheap": num(&totals[3]) as i64,
                "frontier": num(&totals[4]) as i64,
            },
            "estimated_cost_actual_usd": (cost_actual * 1e6).round() / 1e6,
            "estimated_cost_baseline_usd": (cost_baseline * 1e6).round() / 1e6,
            "estimated_savings_usd": (savings * 1e6).round() / 1e6,
            "estimated_savings_pct": (savings_pct * 100.0).round() / 100.0,
            "baseline": "every query answered by the frontier model",
        },
        "queries": queries,
    }))
}

/// Per-model rollup for the /breakdown endpoint.
#[derive(Default, Serialize)]
struct ModelStat {
    prompts: i64,
    estimated_cost_usd: f64,
    /// What these same prompts would have cost on the frontier model — the
    /// reference for this model's contribution to the savings.
    estimated_baseline_usd: f64,
}

/// `GET /breakdown` — prompts-per-model, total cost per model, and total
/// savings. The write path only keeps tier-level counters, so we roll this up
/// from the per-query records (which carry the model id and both costs). That
/// also sidesteps Spin's scalar-only redis interface: there's no set of "models
/// seen" to SMEMBERS, we just fold over the queries we can already read back.
fn breakdown(conn: &Connection) -> Result<serde_json::Value> {
    let queries = read_queries(conn)?;

    // Fold each query into its model's bucket. BTreeMap keeps the JSON output
    // ordered by model id, so the report is stable across calls.
    let mut by_model: std::collections::BTreeMap<String, ModelStat> = Default::default();
    let mut total_actual = 0.0;
    let mut total_baseline = 0.0;
    for q in &queries {
        let stat = by_model.entry(q.model.clone()).or_default();
        stat.prompts += 1;
        stat.estimated_cost_usd += q.cost.unwrap_or(0.0);
        stat.estimated_baseline_usd += q.baseline_cost.unwrap_or(0.0);
        total_actual += q.cost.unwrap_or(0.0);
        total_baseline += q.baseline_cost.unwrap_or(0.0);
    }

    // Round the accumulated floats to whole micro-dollars for a clean report.
    let round6 = |x: f64| (x * 1e6).round() / 1e6;
    let models: serde_json::Value = by_model
        .into_iter()
        .map(|(model, s)| {
            (
                model,
                serde_json::json!({
                    "prompts": s.prompts,
                    "estimated_cost_usd": round6(s.estimated_cost_usd),
                    "estimated_baseline_usd": round6(s.estimated_baseline_usd),
                    "estimated_savings_usd": round6(s.estimated_baseline_usd - s.estimated_cost_usd),
                }),
            )
        })
        .collect();

    let savings = total_baseline - total_actual;
    let savings_pct = if total_baseline > 0.0 {
        (savings / total_baseline) * 100.0
    } else {
        0.0
    };

    Ok(serde_json::json!({
        "by_model": models,
        "totals": {
            "prompts": queries.len() as i64,
            "estimated_cost_usd": round6(total_actual),
            "estimated_baseline_usd": round6(total_baseline),
            "estimated_savings_usd": round6(savings),
            "estimated_savings_pct": (savings_pct * 100.0).round() / 100.0,
            "baseline": "every query answered by the frontier model",
        },
    }))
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

/// Embed one string with Spin's built-in `all-minilm-l6-v2` (384-dim). The
/// loader embeds the seed exemplars with the same model, so query vectors and
/// stored vectors share one space. `generate_embeddings` takes a slice and
/// returns a list; we send one string, so take the first.
fn embed_one(text: &str) -> Result<Vec<f32>> {
    let embed = llm::generate_embeddings(EmbeddingModel::AllMiniLmL6V2, &[text.to_string()])?;
    embed
        .embeddings
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("no embedding returned"))
}

/// Embed → KNN → exact re-rank → ranked complexity tiers (no model call).
fn route(conn: &Connection, text: &str) -> Result<Vec<Candidate>> {
    // 1. Embed the caller's prompt.
    let query_vec = embed_one(text)?;
    let query_bytes = floats_to_bytes(&query_vec);

    // 2. Pull the nearest exemplar Hashes from Valkey Search.
    let keys = knn_keys(conn, query_bytes)?;

    // 3. Re-rank the small candidate set with an exact cosine. We need the
    //    stored embedding for that, alongside the tier metadata.
    let mut candidates: Vec<Candidate> = Vec::new();
    for key in &keys {
        let fields = hmget(conn, key, &["tier", "label", "example", "embedding"])?;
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

/// Bump the decision counter for `tier`. Best-effort: a logging failure must
/// never fail the routing call, so the caller ignores the result.
fn log_decision(conn: &Connection, tier: &str) -> Result<()> {
    conn.execute(
        "HINCRBY",
        &[
            RedisParameter::Binary(STATS_KEY.as_bytes().to_vec()),
            RedisParameter::Binary(tier.as_bytes().to_vec()),
            RedisParameter::Binary(b"1".to_vec()),
        ],
    )?;
    Ok(())
}

/// Read the per-tier decision counts back from the stats Hash. HGETALL replies
/// with a *flat* `[field, value, ...]` array, which Spin's redis interface can
/// represent (unlike a nested FT.SEARCH reply).
fn read_stats(conn: &Connection) -> Result<BTreeMap<String, i64>> {
    let raw = conn.execute(
        "HGETALL",
        &[RedisParameter::Binary(STATS_KEY.as_bytes().to_vec())],
    )?;
    let mut counts = BTreeMap::new();
    let mut it = raw.into_iter();
    while let (Some(field), Some(value)) = (it.next(), it.next()) {
        let (RedisResult::Binary(field), RedisResult::Binary(value)) = (field, value) else {
            continue;
        };
        let tier = String::from_utf8_lossy(&field).into_owned();
        let count = String::from_utf8_lossy(&value).parse::<i64>().unwrap_or(0);
        counts.insert(tier, count);
    }
    Ok(counts)
}

#[derive(serde::Deserialize)]
struct DecideBody {
    text: Option<String>,
    /// Optional override: pin the answer to this tier's model instead of
    /// trusting the KNN decision. Used to "force an answer in a model" — handy
    /// when you know a borderline prompt deserves the frontier model (or that
    /// an over-escalated one is fine on the cheap one).
    force_tier: Option<String>,
}

/// Body for `POST /corpus`: teach the router a new exemplar.
#[derive(serde::Deserialize)]
struct CorpusBody {
    text: Option<String>,
    tier: Option<String>,
    /// Optional human-readable label stored alongside the exemplar. Defaults to
    /// the tier's stock label if omitted.
    label: Option<String>,
}

/// Embed `text` and store it as a `task:taught:{n}` exemplar under `tier`, so
/// the HNSW index picks it up and future similar prompts route to that tier.
/// This is the write side of the feedback loop: force a model for a prompt,
/// confirm it was right, then teach it so the router gets it on its own.
fn teach_corpus(conn: &Connection, text: &str, tier: &str, label: Option<&str>) -> Result<String> {
    let vec = embed_one(text)?;
    let id = incr(conn, TAUGHT_SEQ_KEY)?;
    let key = format!("{TASK_PREFIX}taught:{id}");
    let label = label
        .map(|s| s.to_string())
        .unwrap_or_else(|| match tier {
            "cheap" => "Simple — small/cheap model".to_string(),
            _ => "Complex — frontier model".to_string(),
        });
    // Same field layout the loader writes, so route()'s HMGET reads it back
    // identically: tier / label / example / embedding (FLOAT32 bytes).
    hset(
        conn,
        &key,
        &[
            ("tier", tier.to_string()),
            ("label", label),
            ("example", text.to_string()),
        ],
    )?;
    // The embedding is raw bytes, not a String, so it goes in its own HSET.
    conn.execute(
        "HSET",
        &[
            RedisParameter::Binary(key.as_bytes().to_vec()),
            RedisParameter::Binary(b"embedding".to_vec()),
            RedisParameter::Binary(floats_to_bytes(&vec)),
        ],
    )?;
    Ok(key)
}

/// Handle `POST /corpus`: validate the tier, embed, and store the exemplar.
fn add_to_corpus(conn: &Connection, req: Request) -> Result<Response> {
    let parsed: CorpusBody = match serde_json::from_slice(req.body()) {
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
    let tier = parsed.tier.unwrap_or_default();
    let tier = tier.trim();
    if text.is_empty() || tier.is_empty() {
        return Ok(json_response(
            400,
            &serde_json::json!({"error": "fields 'text' and 'tier' are required"}),
        ));
    }
    if !KNOWN_TIERS.contains(&tier) {
        return Ok(json_response(
            400,
            &serde_json::json!({
                "error": format!("unknown tier {tier:?}; expected one of {KNOWN_TIERS:?}"),
            }),
        ));
    }

    let key = teach_corpus(conn, text, tier, parsed.label.as_deref())?;
    Ok(json_response(
        200,
        &serde_json::json!({
            "stored": key,
            "tier": tier,
            "text": text,
            "note": "exemplar indexed — similar prompts will now route to this tier",
        }),
    ))
}

fn json_response(status: u16, body: &serde_json::Value) -> Response {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(body.to_string())
        .build()
}

/// The component entry point. Four routes:
///   POST /            → route a prompt (and log the decision for analytics)
///   POST /corpus      → teach the router a new exemplar (text + tier)
///   GET  /analytics   → the queries delivered so far + estimated savings
///   GET  /breakdown   → per-model rollup: prompts, cost, and savings per model
#[http_component]
fn handle(req: Request) -> Result<impl IntoResponse> {
    let conn = Connection::open(&variables::get("valkey_address")?)?;
    let path = req.path().trim_end_matches('/');

    // GET /analytics — report what's been delivered and the savings so far.
    if req.method() == &Method::Get && path == "/analytics" {
        return Ok(json_response(200, &analytics(&conn)?));
    }

    // GET /breakdown — per-model rollup (prompts, cost, savings per model).
    if req.method() == &Method::Get && path == "/breakdown" {
        return Ok(json_response(200, &breakdown(&conn)?));
    }

    // POST /corpus — teach the router: store a new labeled exemplar.
    if req.method() == &Method::Post && path == "/corpus" {
        return add_to_corpus(&conn, req);
    }

    // Anything else is treated as a routing request (the catch-all POST /).
    decide(&conn, req)
}

/// Handle a routing request: embed → KNN → re-rank → pick a Bedrock model,
/// then record the decision for the analytics endpoint.
fn decide(conn: &Connection, req: Request) -> Result<Response> {
    // Parse the request body: {"text": "..."}.
    let parsed: RequestBody = match serde_json::from_slice(req.body()) {
        Ok(p) => p,
        Err(_) => return Ok(json_response(400, &serde_json::json!({"error": "body must be JSON"}))),
    };
    let text = parsed.text.unwrap_or_default();
    let text = text.trim();
    if text.is_empty() {
        return Ok(json_response(
            400,
            &serde_json::json!({"error": "field 'text' is required"}),
        ));
    }

    // A forced tier must name a real tier, or model_for_tier would silently
    // fall through to the frontier model. Reject early instead.
    let force_tier = parsed.force_tier.as_deref().map(str::trim).filter(|s| !s.is_empty());
    if let Some(ft) = force_tier {
        if !KNOWN_TIERS.contains(&ft) {
            return Ok(json_response(
                400,
                &serde_json::json!({
                    "error": format!("unknown force_tier {ft:?}; expected one of {KNOWN_TIERS:?}"),
                }),
            ));
        }
    }

    let candidates = route(conn, text)?;
    let best = candidates.first();

    // No corpus and no override → there's nothing to route by.
    if best.is_none() && force_tier.is_none() {
        return Ok(json_response(
            200,
            &serde_json::json!({
                "model": null,
                "reason": "no tier vectors found — has the loader run?",
            }),
        ));
    }

    // Decide the tier. A forced tier short-circuits the KNN decision entirely
    // (it still embeds + searches above, so `confidence`/`matched_example`
    // below report what the router *would* have done). Otherwise the winning
    // tier is the decision — but check for a genuine toss-up first: compare the
    // best candidate against the best of a *different* tier; if they're within
    // AMBIGUOUS_MARGIN the prompt sits on the boundary, so escalate to frontier
    // rather than risk under-serving it. A clear winner is trusted.
    let (tier, reason) = if let Some(ft) = force_tier {
        (ft.to_string(), format!("forced to {ft} by caller"))
    } else {
        let best = best.expect("checked non-empty above");
        let runner_up_other_tier = candidates.iter().find(|c| c.tier != best.tier);
        let margin = runner_up_other_tier.map(|c| best.confidence - c.confidence);
        let ambiguous = margin.map(|m| m < AMBIGUOUS_MARGIN).unwrap_or(false);

        if ambiguous && best.tier != ESCALATE_TIER {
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
        }
    };

    let model = model_for_tier(&tier)?;

    // Cost the decision two ways for the savings analytics: `actual` is the
    // chosen model; `baseline` is the frontier model the prompt would otherwise
    // have hit if every query used the big model. The difference is the saving.
    let pricing = pricing_table();
    let actual_cost = estimate_cost(&pricing, &model);
    let baseline_cost = estimate_cost(&pricing, &model_for_tier(ESCALATE_TIER)?);

    // `confidence`/`label`/`matched_example` report the nearest exemplar — what
    // the router *would* have matched on its own. With a forced tier they're
    // informational (the route was overridden); with an empty corpus they're
    // absent. Default the confidence to 0.0 when there's nothing to match.
    let nearest_confidence = best.map(|c| c.confidence).unwrap_or(0.0);

    // Log the decision for /analytics. Best-effort: never fail a route because
    // we couldn't write the analytics record.
    let _ = record_decision(
        conn,
        text,
        &tier,
        &model,
        nearest_confidence,
        actual_cost,
        baseline_cost,
    );

    let alternatives: Vec<Candidate> = candidates.iter().skip(1).take(2).cloned().collect();
    Ok(json_response(
        200,
        &serde_json::json!({
            "tier": tier,
            "model": model,
            "label": best.and_then(|c| c.label.clone()),
            "confidence": nearest_confidence,
            "reason": reason,
            "matched_example": best.and_then(|c| c.matched_example.clone()),
            "forced": force_tier.is_some(),
            "estimated_cost_usd": actual_cost,
            "alternatives": alternatives,
        }),
    ))
}

/// POST /corpus — teach the router a new exemplar. Embeds `text` and stores it
/// as a Hash under `task:taught:<tier>:<seq>`; the HNSW index auto-indexes it,
/// so similar prompts route to `tier` on the very next request.
fn teach(req: Request) -> Result<Response> {
    let parsed: TeachBody = match serde_json::from_slice(req.body()) {
        Ok(p) => p,
        Err(_) => return Ok(json_response(400, &serde_json::json!({"error": "body must be JSON"}))),
    };
    let text = parsed.text.unwrap_or_default();
    let text = text.trim();
    let tier = parsed.tier.unwrap_or_default();
    let tier = tier.trim();
    if text.is_empty() || tier.is_empty() {
        return Ok(json_response(
            400,
            &serde_json::json!({"error": "fields 'text' and 'tier' are required"}),
        ));
    }
    let label = parsed
        .label
        .filter(|l| !l.trim().is_empty())
        .unwrap_or_else(|| format!("Taught — {tier}"));

    let conn = open_conn()?;

    // A monotonic sequence gives each taught exemplar a unique, stable key.
    let seq = match conn
        .execute(
            "INCR",
            &[RedisParameter::Binary(TAUGHT_SEQ_KEY.as_bytes().to_vec())],
        )?
        .into_iter()
        .next()
    {
        Some(RedisResult::Int64(n)) => n,
        Some(RedisResult::Binary(b)) => String::from_utf8_lossy(&b).parse().unwrap_or(0),
        _ => 0,
    };
    let key = format!("{PREFIX}taught:{tier}:{seq}");

    let embedding = floats_to_bytes(&embed(text)?);
    conn.execute(
        "HSET",
        &[
            RedisParameter::Binary(key.as_bytes().to_vec()),
            RedisParameter::Binary(b"tier".to_vec()),
            RedisParameter::Binary(tier.as_bytes().to_vec()),
            RedisParameter::Binary(b"label".to_vec()),
            RedisParameter::Binary(label.as_bytes().to_vec()),
            RedisParameter::Binary(b"example".to_vec()),
            RedisParameter::Binary(text.as_bytes().to_vec()),
            RedisParameter::Binary(b"embedding".to_vec()),
            RedisParameter::Binary(embedding),
        ],
    )?;

    Ok(json_response(
        200,
        &serde_json::json!({
            "taught": key,
            "tier": tier,
            "label": label,
            "example": text,
        }),
    ))
}

/// GET /analytics — queries routed so far and the estimated savings vs. sending
/// every query to the frontier model.
fn analytics() -> Result<Response> {
    let conn = open_conn()?;
    let counts = read_stats(&conn)?;
    let total: i64 = counts.values().sum();

    let frontier_per_call = est_cost_per_call(ESCALATE_TIER)?;
    let mut actual = 0.0;
    for (tier, n) in &counts {
        actual += (*n as f64) * est_cost_per_call(tier)?;
    }
    let baseline = (total as f64) * frontier_per_call;
    let savings = baseline - actual;

    Ok(json_response(
        200,
        &serde_json::json!({
            "queries": total,
            "by_tier": counts,
            "est_actual_cost_usd": round_usd(actual),
            "est_frontier_baseline_usd": round_usd(baseline),
            "est_savings_usd": round_usd(savings),
            "assumptions": {
                "input_tokens_per_call": EST_INPUT_TOKENS,
                "output_tokens_per_call": EST_OUTPUT_TOKENS,
                "note": "savings are estimated — the router never sees real token usage",
            },
        }),
    ))
}

/// GET /breakdown — the same numbers rolled up per model/tier.
fn breakdown() -> Result<Response> {
    let conn = open_conn()?;
    let mut counts = read_stats(&conn)?;
    counts.entry("cheap".to_string()).or_insert(0);
    counts.entry(ESCALATE_TIER.to_string()).or_insert(0);
    let frontier_per_call = est_cost_per_call(ESCALATE_TIER)?;
    let total: i64 = counts.values().sum();

    let mut rows = Vec::new();
    for (tier, n) in &counts {
        let per_call = est_cost_per_call(tier)?;
        let cost = (*n as f64) * per_call;
        let savings = (*n as f64) * frontier_per_call - cost;
        rows.push(serde_json::json!({
            "tier": tier,
            "model": model_for_tier(tier)?,
            "prompts": n,
            "est_cost_usd": round_usd(cost),
            "est_savings_vs_frontier_usd": round_usd(savings),
        }));
    }

    Ok(json_response(200, &serde_json::json!({
        "queries": total,
        "models": rows,
    })))
}

/// Round a dollar figure to 6 decimals so the JSON stays readable.
fn round_usd(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

/// The component entry point. The HTTP trigger routes `/...` here, so we
/// dispatch on method + path ourselves.
#[http_component]
fn handle(req: Request) -> Result<impl IntoResponse> {
    let response = match (req.method(), req.path()) {
        (&Method::Post, "/corpus") => teach(req)?,
        (&Method::Get, "/analytics") => analytics()?,
        (&Method::Get, "/breakdown") => breakdown()?,
        (&Method::Post, _) => decide(req)?,
        _ => json_response(
            404,
            &serde_json::json!({
                "error": "not found",
                "routes": ["POST /", "POST /corpus", "GET /analytics", "GET /breakdown"],
            }),
        ),
    };
    Ok(response)
}
