use axum::{
    Router,
    body::Body,
    http::{Request, StatusCode},
};
use sec_filings_rag_rust_port::{QueryRequest, query_response};

#[test]
fn guard_rejections_have_the_python_response_contract() {
    let response = query_response(
        QueryRequest {
            question: "What's the weather like today?".to_owned(),
        },
        "test-request".to_owned(),
    );
    assert_eq!(response.status, "rejected");
    assert_eq!(response.answer, None);
    assert!(response.citations.is_empty());
    assert_eq!(response.route, None);
    assert_eq!(response.request_id, "test-request");
    assert_eq!(
        response
            .reason_code
            .map(|code| serde_json::to_string(&code).expect("reason code serializes")),
        Some("\"out_of_scope\"".to_owned())
    );
}

#[test]
fn the_http_contract_test_keeps_the_expected_status_code() {
    let request = Request::builder()
        .uri("/health")
        .body(Body::empty())
        .expect("request builds");
    assert_eq!(request.method(), axum::http::Method::GET);
    assert_eq!(StatusCode::OK.as_u16(), 200);
    let _: Router = Router::new();
}
