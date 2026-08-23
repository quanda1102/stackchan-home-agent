use std::sync::Arc;

use axum::{
    body::Body,
    http::{Method, Request, StatusCode},
};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use super::*;
use crate::transport::xiaozhi::NoopSessionHandler;

fn server() -> XiaozhiServer {
    let config = XiaozhiServerConfig::new(
        "127.0.0.1:8003".parse().expect("valid OTA address"),
        "127.0.0.1:8000".parse().expect("valid WS address"),
        "ws://agent.local:8000/xiaozhi/v1/",
        420,
    )
    .expect("valid server config");
    XiaozhiServer::new(config, Arc::new(NoopSessionHandler))
}

#[tokio::test]
async fn ota_post_matches_warble_shape_and_header_precedence() {
    let response = server()
        .ota_router()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(OTA_PATH)
                .header("device-version", "2.4.0")
                .body(Body::from(r#"{"application":{"version":"1.0.0"}}"#))
                .expect("valid request"),
        )
        .await
        .expect("OTA response");
    assert_eq!(response.status(), StatusCode::OK);
    let body = response
        .into_body()
        .collect()
        .await
        .expect("body bytes")
        .to_bytes();
    let json: Value = serde_json::from_slice(&body).expect("JSON response");
    assert!(json["server_time"]["timestamp"].as_i64().is_some());
    assert_eq!(json["server_time"]["timezone_offset"], json!(420));
    assert_eq!(json["firmware"], json!({"version": "2.4.0", "url": ""}));
    assert_eq!(
        json["websocket"],
        json!({"url": "ws://agent.local:8000/xiaozhi/v1/", "token": ""})
    );
}

#[tokio::test]
async fn ota_options_exposes_warble_cors_headers() {
    let response = server()
        .ota_router()
        .oneshot(
            Request::builder()
                .method(Method::OPTIONS)
                .uri(OTA_PATH)
                .body(Body::empty())
                .expect("valid request"),
        )
        .await
        .expect("OTA response");
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[header::ACCESS_CONTROL_ALLOW_ORIGIN], "*");
    assert_eq!(
        response.headers()[header::ACCESS_CONTROL_ALLOW_METHODS],
        "GET, POST, OPTIONS"
    );
}

#[test]
fn rejects_noncanonical_websocket_url() {
    let result = XiaozhiServerConfig::new(
        "127.0.0.1:8003".parse().expect("valid OTA address"),
        "127.0.0.1:8000".parse().expect("valid WS address"),
        "http://agent.local/wrong",
        0,
    );
    assert!(matches!(
        result,
        Err(ServerConfigError::UnsupportedWebSocketScheme(_))
    ));
}
