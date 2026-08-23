use std::{collections::HashSet, env, net::SocketAddr, path::PathBuf, str::FromStr, sync::Arc};

use agentrs::{
    agent::{Agent, TracingAgentMiddleware},
    mcp::{McpConnection, McpStdioServerConfig},
    model::{GenerationOptions, OpenAiCompatModel, OpenAiCompatOptions},
    observability::{LoggingConfig, SERVICE_NAME},
    tool::{ReadFileTool, RunCommandTool, ToolContext, ToolRegistry, ToolRouter, WriteFileTool},
    transport::xiaozhi::{WS_PATH, XiaozhiServer, XiaozhiServerConfig},
    voice::{
        AgentVoiceBackend, VoiceOrchestrator, VoiceOrchestratorConfig, VoiceServices,
        adapters::{
            LibOpusCodec, PiperSpeechSynthesizer, SileroVadConfig, SileroVadFactory,
            WhisperSpeechRecognizer,
        },
    },
};
use anyhow::{Context, Result};
use tokio_util::sync::CancellationToken;

const DEFAULT_SYSTEM_PROMPT: &str = "You are a friendly desktop robot companion. Keep replies short and natural, at most two or three sentences. Use plain text: no emoji and no markdown. Use tools whenever they are needed. When all tool work and information gathering are complete, call finalize_answer as the only tool; do not write the user-facing answer before that call. In the following tools-disabled response, begin with exactly one of these emotion tags: [neutral], [happy], [laughing], [angry], [sad], [crying], [doubtful].";

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenvy::dotenv();
    let logging = LoggingConfig::from_env()?;
    agentrs::observability::init(&logging)?;
    let config = RuntimeConfig::from_env()?;

    tracing::info!(
        service = SERVICE_NAME,
        component = "runtime",
        event = "runtime.starting",
        outcome = "started",
        log_format = ?logging.format,
        "starting agentrs runtime"
    );

    let mut registry = ToolRegistry::new();
    registry.register(ReadFileTool)?;
    if config.enable_mutating_tools {
        registry.register(WriteFileTool)?;
        registry.register(RunCommandTool)?;
    }
    let mut mcp_connections = Vec::with_capacity(config.mcp_servers.len());
    for server_config in config.mcp_servers.iter().cloned() {
        let server_name = server_config.name.clone();
        let connection = McpConnection::connect(server_config)
            .await
            .with_context(|| format!("connect MCP server `{server_name}`"))?;
        connection
            .register_tools(&mut registry)
            .with_context(|| format!("register tools from MCP server `{server_name}`"))?;
        tracing::info!(
            service = SERVICE_NAME,
            component = "mcp",
            event = "mcp.server_ready",
            outcome = "ok",
            server_name = connection.server_name(),
            tool_count = connection.tool_count(),
            "MCP server ready"
        );
        mcp_connections.push(connection);
    }
    let tool_router = Arc::new(ToolRouter::new(Arc::new(registry)));
    let model = OpenAiCompatModel::with_config(
        &config.model_base_url,
        &config.model_name,
        config.model_api_key.clone(),
    )
    .with_options(OpenAiCompatOptions {
        enable_thinking: Some(false),
        ..OpenAiCompatOptions::default()
    });
    let agent = Arc::new(
        Agent::new(
            "stackchan",
            &config.system_prompt,
            Arc::new(model),
            tool_router,
        )
        .with_middleware(Arc::new(TracingAgentMiddleware))
        .with_generation_options(
            GenerationOptions::new()
                .temperature(config.temperature)
                .top_p(config.top_p)
                .max_tokens(config.max_tokens),
        )
        .with_final_answer_streaming(true),
    );
    let tool_context = ToolContext::new(&config.workspace_root, CancellationToken::new())?;
    let voice_agent = Arc::new(AgentVoiceBackend::new(agent, tool_context));
    let recognizer = Arc::new(WhisperSpeechRecognizer::new(&config.whisper_url)?);
    let synthesizer = Arc::new(PiperSpeechSynthesizer::new(
        &config.piper_url,
        config.piper_voice.clone(),
    )?);
    let mut services =
        VoiceServices::new(Arc::new(LibOpusCodec), recognizer, voice_agent, synthesizer);
    if let Some(vad_url) = &config.vad_url {
        services = services.with_vad(Arc::new(SileroVadFactory::new(
            vad_url,
            SileroVadConfig::default(),
        )?));
    }
    let orchestrator = Arc::new(VoiceOrchestrator::new(
        services,
        VoiceOrchestratorConfig::default(),
    )?);
    let server_config = XiaozhiServerConfig::new(
        config.ota_addr,
        config.websocket_addr,
        &config.websocket_url,
        config.timezone_offset,
    )?;
    let server = XiaozhiServer::new(server_config, orchestrator);

    tracing::info!(
        service = SERVICE_NAME,
        component = "runtime",
        event = "runtime.ready",
        outcome = "ok",
        ota_address = %config.ota_addr,
        websocket_url = %config.websocket_url,
        model = %config.model_name,
        mutating_tools = config.enable_mutating_tools,
        mcp_server_count = mcp_connections.len(),
        "agentrs runtime ready"
    );
    let shutdown = CancellationToken::new();
    let signal_shutdown = shutdown.clone();
    tokio::spawn(async move {
        match tokio::signal::ctrl_c().await {
            Ok(()) => {
                tracing::info!(
                    service = SERVICE_NAME,
                    component = "runtime",
                    event = "runtime.shutdown_requested",
                    outcome = "ok",
                    reason = "ctrl_c",
                    "shutdown requested"
                );
                signal_shutdown.cancel();
            }
            Err(error) => tracing::error!(
                service = SERVICE_NAME,
                component = "runtime",
                event = "runtime.signal_handler_failed",
                outcome = "error",
                error = %error,
                "failed to install Ctrl-C handler"
            ),
        }
    });
    let serve_result = server.serve(shutdown).await;
    for connection in &mut mcp_connections {
        if let Err(error) = connection.close().await {
            tracing::error!(
                service = SERVICE_NAME,
                component = "mcp",
                event = "mcp.shutdown_failed",
                outcome = "error",
                server_name = connection.server_name(),
                error = %error,
                "failed to close MCP server"
            );
        }
    }
    tracing::info!(
        service = SERVICE_NAME,
        component = "runtime",
        event = "runtime.stopped",
        outcome = if serve_result.is_ok() { "ok" } else { "error" },
        "agentrs runtime stopped"
    );
    serve_result.context("serve Xiaozhi endpoints")
}

struct RuntimeConfig {
    ota_addr: SocketAddr,
    websocket_addr: SocketAddr,
    websocket_url: String,
    timezone_offset: i32,
    whisper_url: String,
    piper_url: String,
    piper_voice: Option<String>,
    vad_url: Option<String>,
    model_base_url: String,
    model_name: String,
    model_api_key: Option<String>,
    system_prompt: String,
    temperature: f32,
    top_p: f32,
    max_tokens: u32,
    workspace_root: PathBuf,
    enable_mutating_tools: bool,
    mcp_servers: Vec<McpStdioServerConfig>,
}

impl RuntimeConfig {
    fn from_env() -> Result<Self> {
        let bind_host = env_or("AGENTRS_BIND_HOST", "0.0.0.0");
        let ota_port = parse_env("AGENTRS_OTA_PORT", 8_003_u16)?;
        let websocket_port = parse_env("AGENTRS_WS_PORT", 8_000_u16)?;
        let advertised_host = env_or("AGENTRS_ADVERTISE_HOST", "127.0.0.1");
        let websocket_url = env_or(
            "AGENTRS_WS_URL",
            &format!("ws://{advertised_host}:{websocket_port}{WS_PATH}"),
        );
        let prompt = match env::var("AGENTRS_SYSTEM_PROMPT_FILE") {
            Ok(path) => std::fs::read_to_string(&path)
                .with_context(|| format!("read system prompt from {path}"))?,
            Err(env::VarError::NotPresent) => {
                env_or("AGENTRS_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT)
            }
            Err(error) => return Err(error.into()),
        };
        let workspace_root = env::var_os("AGENTRS_WORKSPACE_ROOT")
            .map(PathBuf::from)
            .map_or_else(env::current_dir, Ok)?;
        Ok(Self {
            ota_addr: format!("{bind_host}:{ota_port}")
                .parse()
                .context("parse AGENTRS OTA bind address")?,
            websocket_addr: format!("{bind_host}:{websocket_port}")
                .parse()
                .context("parse AGENTRS WebSocket bind address")?,
            websocket_url,
            timezone_offset: parse_env("AGENTRS_TIMEZONE_OFFSET", 0_i32)?,
            whisper_url: env_or("AGENTRS_WHISPER_URL", "http://127.0.0.1:8082/inference"),
            piper_url: env_or("AGENTRS_PIPER_URL", "http://127.0.0.1:8001/v1/audio/speech"),
            piper_voice: optional_env("AGENTRS_PIPER_VOICE")
                .or_else(|| Some("en_US-lessac-medium".into())),
            vad_url: vad_url_from_env()?,
            model_base_url: env_or("AGENTRS_MODEL_BASE_URL", "http://127.0.0.1:11434/v1"),
            model_name: env_or("AGENTRS_MODEL_NAME", "gemma3:4b"),
            model_api_key: optional_env("AGENTRS_MODEL_API_KEY"),
            system_prompt: prompt,
            temperature: parse_env("AGENTRS_TEMPERATURE", 0.6_f32)?,
            top_p: parse_env("AGENTRS_TOP_P", 0.9_f32)?,
            max_tokens: parse_env("AGENTRS_MAX_TOKENS", 80_u32)?,
            workspace_root,
            enable_mutating_tools: parse_bool_env("AGENTRS_ENABLE_MUTATING_TOOLS", false)?,
            mcp_servers: mcp_servers_from_env()?,
        })
    }
}

fn env_or(name: &str, default: &str) -> String {
    optional_env(name).unwrap_or_else(|| default.to_owned())
}

fn optional_env(name: &str) -> Option<String> {
    env::var(name).ok().filter(|value| !value.trim().is_empty())
}

fn parse_env<T>(name: &str, default: T) -> Result<T>
where
    T: FromStr,
    T::Err: std::error::Error + Send + Sync + 'static,
{
    match optional_env(name) {
        Some(value) => value
            .parse()
            .with_context(|| format!("parse environment variable {name}")),
        None => Ok(default),
    }
}

fn parse_bool_env(name: &str, default: bool) -> Result<bool> {
    match optional_env(name) {
        None => Ok(default),
        Some(value) => match value.to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Ok(true),
            "0" | "false" | "no" | "off" => Ok(false),
            _ => anyhow::bail!("environment variable {name} must be a boolean"),
        },
    }
}

fn vad_url_from_env() -> Result<Option<String>> {
    match env::var("AGENTRS_VAD_URL") {
        Err(env::VarError::NotPresent) => Ok(Some("ws://127.0.0.1:8005/vad".into())),
        Err(error) => Err(error.into()),
        Ok(value) if value.trim().is_empty() || value.eq_ignore_ascii_case("off") => Ok(None),
        Ok(value) => Ok(Some(value)),
    }
}

fn mcp_servers_from_env() -> Result<Vec<McpStdioServerConfig>> {
    let Some(json) = optional_env("AGENTRS_MCP_SERVERS_JSON") else {
        return Ok(Vec::new());
    };
    let servers: Vec<McpStdioServerConfig> =
        serde_json::from_str(&json).context("parse AGENTRS_MCP_SERVERS_JSON as a JSON array")?;
    let mut names = HashSet::new();
    for server in &servers {
        if !names.insert(server.name.as_str()) {
            anyhow::bail!("duplicate MCP server name `{}`", server.name);
        }
    }
    Ok(servers)
}
