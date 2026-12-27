//! Small loopback service exposing the ported deterministic RAG boundary.

use axum::{
    Router,
    extract::Json,
    http::StatusCode,
    routing::{get, post},
};
use sec_filings_rag_rust_port::{QueryRequest, query_response};
use std::net::SocketAddr;

async fn health() -> Json<serde_json::Value> {
    Json(serde_json::json!({"status": "ok"}))
}

async fn status() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "ready": true,
        "dependencies": {"input_guard": true, "retrieval": false, "generation": false},
        "config": {"implementation": "rust", "port_scope": "deterministic_input_boundary"}
    }))
}

async fn query(Json(request): Json<QueryRequest>) -> (StatusCode, Json<serde_json::Value>) {
    let response = query_response(request, "rust-local".to_owned());
    (
        StatusCode::OK,
        Json(serde_json::to_value(response).expect("query response is serializable")),
    )
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let port = std::env::var("RUST_PORT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(8010_u16);
    let address = SocketAddr::from(([127, 0, 0, 1], port));
    let app = Router::new()
        .route("/health", get(health))
        .route("/status", get(status))
        .route("/query", post(query));
    let listener = tokio::net::TcpListener::bind(address).await?;
    eprintln!("rust-port listening on http://{address}");
    axum::serve(listener, app).await?;
    Ok(())
}
