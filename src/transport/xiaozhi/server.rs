use std::{
    net::SocketAddr,
    sync::Arc,
    time::{Instant, SystemTime},
};

use axum::{
    Json, Router,
    body::Bytes,
    extract::State,
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, options, post},
};
use serde::Deserialize;
use thiserror::Error;
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use url::Url;

use super::{OTA_PATH, OTA_PORT, OtaResponse, SessionHandler, WS_PATH, WS_PORT};
use crate::observability::SERVICE_NAME;
use crate::transport::xiaozhi::websocket::{WebSocketState, websocket_upgrade};

/// Network and OTA values for the Xiaozhi server pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XiaozhiServerConfig {
    pub ota_addr: SocketAddr,
    pub websocket_addr: SocketAddr,
    pub websocket_url: String,
    pub timezone_offset: i32,
}

impl XiaozhiServerConfig {
    /// Validates the externally advertised WebSocket URL.
    pub fn new(
        ota_addr: SocketAddr,
        websocket_addr: SocketAddr,
        websocket_url: impl Into<String>,
        timezone_offset: i32,
    ) -> Result<Self, ServerConfigError> {
        let websocket_url = websocket_url.into();
        let parsed = Url::parse(&websocket_url)
            .map_err(|source| ServerConfigError::InvalidWebSocketUrl { source })?;
        if !matches!(parsed.scheme(), "ws" | "wss") {
            return Err(ServerConfigError::UnsupportedWebSocketScheme(
                parsed.scheme().to_owned(),
            ));
        }
        if parsed.path() != WS_PATH {
            return Err(ServerConfigError::InvalidWebSocketPath(
                parsed.path().to_owned(),
            ));
        }
        Ok(Self {
            ota_addr,
            websocket_addr,
            websocket_url,
            timezone_offset,
        })
    }
}

impl Default for XiaozhiServerConfig {
    fn default() -> Self {
        Self {
            ota_addr: SocketAddr::from(([0, 0, 0, 0], OTA_PORT)),
            websocket_addr: SocketAddr::from(([0, 0, 0, 0], WS_PORT)),
            websocket_url: format!("ws://127.0.0.1:{WS_PORT}{WS_PATH}"),
            timezone_offset: 0,
        }
    }
}

/// OTA HTTP and WebSocket listeners sharing one voice-session handler.
pub struct XiaozhiServer {
    config: XiaozhiServerConfig,
    handler: Arc<dyn SessionHandler>,
}

impl XiaozhiServer {
    /// Creates a server without opening sockets.
    pub fn new(config: XiaozhiServerConfig, handler: Arc<dyn SessionHandler>) -> Self {
        Self { config, handler }
    }

    /// Builds the OTA router for embedding or request-level tests.
    pub fn ota_router(&self) -> Router {
        ota_router(OtaState {
            websocket_url: self.config.websocket_url.clone(),
            timezone_offset: self.config.timezone_offset,
        })
    }

    /// Builds the Xiaozhi WebSocket router.
    pub fn websocket_router(&self) -> Router {
        Router::new()
            .route(WS_PATH, get(websocket_upgrade))
            .with_state(WebSocketState::new(Arc::clone(&self.handler)))
    }

    /// Serves OTA and WebSocket endpoints until shutdown is cancelled.
    pub async fn serve(self, shutdown: CancellationToken) -> Result<(), std::io::Error> {
        let ota_listener = TcpListener::bind(self.config.ota_addr).await?;
        let websocket_listener = TcpListener::bind(self.config.websocket_addr).await?;
        tracing::info!(
            service = SERVICE_NAME,
            component = "transport.xiaozhi",
            event = "xiaozhi.listeners_bound",
            outcome = "ok",
            ota_address = %self.config.ota_addr,
            websocket_address = %self.config.websocket_addr,
            "Xiaozhi listeners bound"
        );
        let ota = axum::serve(ota_listener, self.ota_router())
            .with_graceful_shutdown(shutdown.clone().cancelled_owned());
        let websocket = axum::serve(websocket_listener, self.websocket_router())
            .with_graceful_shutdown(shutdown.cancelled_owned());
        tokio::try_join!(ota, websocket)?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct OtaState {
    websocket_url: String,
    timezone_offset: i32,
}

fn ota_router(state: OtaState) -> Router {
    Router::new()
        .route(
            OTA_PATH,
            get(ota_status)
                .merge(post(ota_bootstrap))
                .merge(options(ota_options)),
        )
        .with_state(state)
}

async fn ota_status(State(state): State<OtaState>) -> String {
    format!("OTA endpoint up. WS={}\n", state.websocket_url)
}

async fn ota_options() -> Response {
    let mut response = StatusCode::OK.into_response();
    let headers = response.headers_mut();
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, OPTIONS"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static("*"),
    );
    response
}

async fn ota_bootstrap(
    State(state): State<OtaState>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<OtaResponse>, StatusCode> {
    let started = Instant::now();
    let timestamp = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
        .as_millis();
    let timestamp = i64::try_from(timestamp).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let device_version = first_header(
        &headers,
        &[
            "device-version",
            "firmware-version",
            "app-version",
            "application-version",
        ],
    )
    .map(str::to_owned)
    .or_else(|| extract_application_version(&body))
    .unwrap_or_else(|| "0.0.0".into());

    let response = OtaResponse::new(
        timestamp,
        state.timezone_offset,
        &device_version,
        state.websocket_url,
    );
    tracing::info!(
        service = SERVICE_NAME,
        component = "transport.ota",
        event = "ota.bootstrap_completed",
        outcome = "ok",
        device_id = first_header(&headers, &["device-id"]).unwrap_or("unknown"),
        client_id = first_header(&headers, &["client-id"]).unwrap_or("unknown"),
        firmware_version = %device_version,
        input_bytes = body.len(),
        duration_ms = started.elapsed().as_millis() as u64,
        "OTA bootstrap completed"
    );
    Ok(Json(response))
}

fn first_header<'a>(headers: &'a HeaderMap, names: &[&str]) -> Option<&'a str> {
    names
        .iter()
        .filter_map(|name| headers.get(*name))
        .find_map(|value| value.to_str().ok().filter(|value| !value.is_empty()))
}

fn extract_application_version(body: &[u8]) -> Option<String> {
    #[derive(Deserialize)]
    struct OtaRequest {
        application: Option<Application>,
    }

    #[derive(Deserialize)]
    struct Application {
        version: Option<String>,
    }

    serde_json::from_slice::<OtaRequest>(body)
        .ok()?
        .application?
        .version
        .filter(|version| !version.is_empty())
}

/// Invalid server configuration.
#[derive(Debug, Error)]
pub enum ServerConfigError {
    #[error("invalid WebSocket URL: {source}")]
    InvalidWebSocketUrl { source: url::ParseError },
    #[error("WebSocket URL must use ws or wss, received {0:?}")]
    UnsupportedWebSocketScheme(String),
    #[error("WebSocket URL must use path {WS_PATH:?}, received {0:?}")]
    InvalidWebSocketPath(String),
}

#[cfg(test)]
mod tests;
