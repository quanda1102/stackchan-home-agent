mod contract;
mod supervisor;

use std::{net::SocketAddr, sync::Arc};

use agentrs::observability::{LogFormat, LoggingConfig};
use anyhow::{Context, Result};
use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Path, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::json;
use tokio::net::TcpListener;
use uuid::Uuid;

use contract::JobResponse;
use supervisor::{SupervisorConfig, SupervisorError, WhisperSupervisor};

const SERVICE_NAME: &str = "agentrs-whisper";
const MAX_INFERENCE_BODY_BYTES: usize = 32 * 1024 * 1024;

#[tokio::main]
async fn main() -> Result<()> {
    agentrs::observability::init(&LoggingConfig {
        format: LogFormat::Json,
        filter: std::env::var("WHISPER_LOG_LEVEL").unwrap_or_else(|_| "info".into()),
    })?;
    let supervisor = WhisperSupervisor::start(SupervisorConfig::from_env()?).await?;
    let router = Router::new()
        .route("/health", get(health))
        .route("/inference", post(inference).options(inference_options))
        .route("/v1/jobs/{*job_id}", get(inspect_job).delete(cancel_job))
        .layer(DefaultBodyLimit::max(MAX_INFERENCE_BODY_BYTES))
        .with_state(Arc::clone(&supervisor));
    let address = std::env::var("WHISPER_BIND_ADDRESS")
        .unwrap_or_else(|_| "0.0.0.0:8082".into())
        .parse::<SocketAddr>()
        .context("parse WHISPER_BIND_ADDRESS")?;
    let listener = TcpListener::bind(address).await?;
    tracing::info!(
        service = SERVICE_NAME,
        component = "asr.supervisor",
        event = "asr.listener_bound",
        outcome = "ok",
        address = %address,
        "Whisper supervisor listener bound"
    );
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    supervisor.shutdown().await;
    Ok(())
}

async fn health(State(supervisor): State<Arc<WhisperSupervisor>>) -> Response {
    let ready = supervisor.ready_count();
    let configured = supervisor.worker_count();
    let status = if ready == configured {
        "ok"
    } else {
        "degraded"
    };
    let code = if ready > 0 {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        code,
        Json(json!({
            "status": status,
            "ready_workers": ready,
            "configured_workers": configured,
        })),
    )
        .into_response()
}

async fn inference_options() -> StatusCode {
    StatusCode::NO_CONTENT
}

async fn inference(
    State(supervisor): State<Arc<WhisperSupervisor>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .cloned()
        .ok_or_else(|| ApiError::bad_request("missing multipart content type"))?;
    let session_id = header_text(&headers, "x-agentrs-session-id").unwrap_or("unknown");
    let turn_id = header_text(&headers, "x-agentrs-turn-id").unwrap_or("unknown");
    let job_id = header_text(&headers, "x-agentrs-job-id")
        .map(str::to_owned)
        .unwrap_or_else(|| format!("asr:compat:{}", Uuid::new_v4()));
    let (status, response_type, response_body) = supervisor
        .transcribe(
            job_id,
            session_id.to_owned(),
            turn_id.to_owned(),
            content_type,
            body,
        )
        .await?;
    Ok((
        status,
        [(header::CONTENT_TYPE, response_type)],
        response_body,
    )
        .into_response())
}

async fn inspect_job(
    State(supervisor): State<Arc<WhisperSupervisor>>,
    Path(job_id): Path<String>,
) -> Result<Json<JobResponse>, ApiError> {
    Ok(Json(supervisor.inspect(&job_id).await?))
}

async fn cancel_job(
    State(supervisor): State<Arc<WhisperSupervisor>>,
    Path(job_id): Path<String>,
) -> Result<Json<JobResponse>, ApiError> {
    Ok(Json(supervisor.cancel(&job_id, "explicit_request").await?))
}

fn header_text<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|value| value.to_str().ok())
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};

        let mut terminate = match signal(SignalKind::terminate()) {
            Ok(signal) => signal,
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
                return;
            }
        };
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = terminate.recv() => {}
        }
    }
    #[cfg(not(unix))]
    let _ = tokio::signal::ctrl_c().await;
}

struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }
}

impl From<SupervisorError> for ApiError {
    fn from(error: SupervisorError) -> Self {
        let status = match error {
            SupervisorError::JobNotFound(_) => StatusCode::NOT_FOUND,
            SupervisorError::DuplicateJob(_) | SupervisorError::Cancelled => StatusCode::CONFLICT,
            SupervisorError::QueueFull => StatusCode::TOO_MANY_REQUESTS,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        };
        Self {
            status,
            message: error.to_string(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({"error": self.message}))).into_response()
    }
}
