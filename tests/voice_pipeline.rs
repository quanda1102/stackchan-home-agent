mod support;

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use agentrs::{
    agent::Agent,
    model::OpenAiCompatModel,
    tool::{
        Tool, ToolContext, ToolRegistry, ToolRouter, definition::ToolDefinition, error::ToolResult,
        output::ToolOutput,
    },
    transport::xiaozhi::Emotion,
    voice::{
        AgentVoiceBackend, VoiceOrchestrator, VoiceOrchestratorConfig, VoiceServices,
        adapters::{LibOpusCodec, PiperSpeechSynthesizer, WhisperSpeechRecognizer},
    },
};
use anyhow::{Context, Result, ensure};
use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::{sync::mpsc, time};
use tokio_util::sync::CancellationToken;

use support::{
    DeviceEvent, FakeStackChan, MockServiceEvents, MockServices, VoiceServer, encode_upstream_opus,
    has_text_event, next_event, spawn_mock_services_with_delays, text_events,
};

struct EchoProbe {
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl Tool for EchoProbe {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::new(
            "echo_probe",
            "Returns a test probe value",
            json!({
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
                "additionalProperties": false
            }),
        )
        .expect("static integration tool schema is valid")
    }

    async fn execute(&self, _context: &ToolContext, arguments: Value) -> ToolResult<ToolOutput> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(ToolOutput::success(json!({"echo": arguments["value"]})))
    }
}

struct TestPipeline {
    mock_services: MockServices,
    service_events: MockServiceEvents,
    voice_server: VoiceServer,
    stackchan: FakeStackChan,
    tool_calls: Arc<AtomicUsize>,
}

impl TestPipeline {
    async fn start(asr_delay: Duration, first_model_delay: Duration) -> Result<Self> {
        let (mock_services, service_events) =
            spawn_mock_services_with_delays(asr_delay, first_model_delay).await?;
        let tool_calls = Arc::new(AtomicUsize::new(0));
        let mut registry = ToolRegistry::new();
        registry.register(EchoProbe {
            calls: Arc::clone(&tool_calls),
        })?;
        let model = Arc::new(OpenAiCompatModel::new(
            format!("{}/v1", mock_services.base_url),
            "integration-model",
        ));
        let agent = Arc::new(
            Agent::new(
                "integration-agent",
                "Use tools, then finalize the answer.",
                model,
                Arc::new(ToolRouter::new(Arc::new(registry))),
            )
            .with_final_answer_streaming(true),
        );
        let tool_context = ToolContext::new(std::env::current_dir()?, CancellationToken::new())?;
        let voice_agent = Arc::new(AgentVoiceBackend::new(agent, tool_context));
        let recognizer = Arc::new(WhisperSpeechRecognizer::new(format!(
            "{}/inference",
            mock_services.base_url
        ))?);
        let synthesizer = Arc::new(PiperSpeechSynthesizer::new(
            format!("{}/v1/audio/speech", mock_services.base_url),
            Some("integration-voice".into()),
        )?);
        let orchestrator = Arc::new(VoiceOrchestrator::new(
            VoiceServices::new(Arc::new(LibOpusCodec), recognizer, voice_agent, synthesizer),
            VoiceOrchestratorConfig {
                prebuffer_frames: 1,
                tail_drain_frames: 0,
                ..VoiceOrchestratorConfig::default()
            },
        )?);
        let voice_server = VoiceServer::spawn(orchestrator).await?;
        let stackchan = FakeStackChan::bootstrap_and_connect(&voice_server.ota_url).await?;
        Ok(Self {
            mock_services,
            service_events,
            voice_server,
            stackchan,
            tool_calls,
        })
    }

    async fn close(self) -> Result<()> {
        self.stackchan.close().await?;
        self.voice_server.close().await?;
        self.mock_services.close().await
    }
}

#[tokio::test]
async fn stackchan_observes_the_complete_voice_react_pipeline() -> Result<()> {
    let mut pipeline = TestPipeline::start(Duration::ZERO, Duration::ZERO).await?;

    pipeline
        .stackchan
        .send_turn(encode_upstream_opus()?)
        .await?;
    let output = pipeline.stackchan.collect_until_tts_stop().await?;

    let expected_session = pipeline.stackchan.session_id.clone();
    ensure!(
        has_text_event(
            &output,
            &json!({
                "type": "stt",
                "session_id": expected_session,
                "text": "inspect the pipeline"
            })
        ),
        "StackChan did not receive the ASR transcript"
    );
    ensure!(
        has_text_event(
            &output,
            &json!({
                "type": "llm",
                "session_id": pipeline.stackchan.session_id,
                "emotion": Emotion::Happy
            })
        ),
        "StackChan did not receive the final-answer emotion"
    );
    let spoken = text_events(&output)
        .filter(|event| event["type"] == "tts" && event["state"] == "sentence_start")
        .filter_map(|event| event["text"].as_str())
        .collect::<Vec<_>>();
    ensure!(
        spoken == ["Pipeline works."],
        "unexpected TTS text: {spoken:?}"
    );
    ensure!(
        !spoken.iter().any(|text| text.contains("private planning")),
        "an intermediate ReAct planning delta leaked into TTS"
    );
    ensure!(
        output
            .iter()
            .any(|event| matches!(event, DeviceEvent::Audio(packet) if !packet.is_empty())),
        "StackChan received no downstream Opus audio"
    );
    ensure!(
        pipeline.tool_calls.load(Ordering::Relaxed) == 1,
        "tool was not called exactly once"
    );

    let (whisper_headers, whisper_body) =
        next_event(&mut pipeline.service_events.whisper_requests).await?;
    ensure!(
        whisper_body.windows(4).any(|part| part == b"RIFF"),
        "ASR request did not contain PCM WAV"
    );
    let (piper_headers, piper_request) =
        next_event(&mut pipeline.service_events.piper_requests).await?;
    ensure!(
        piper_request == json!({"input": "Pipeline works.", "voice": "integration-voice"}),
        "unexpected Piper request: {piper_request}"
    );
    let asr_turn = speech_header(&whisper_headers, "x-agentrs-turn-id")?;
    let tts_turn = speech_header(&piper_headers, "x-agentrs-turn-id")?;
    ensure!(asr_turn == tts_turn, "ASR and TTS lost turn correlation");
    ensure!(
        speech_header(&whisper_headers, "x-agentrs-session-id")? == pipeline.stackchan.session_id,
        "ASR received the wrong session identity"
    );
    ensure!(
        speech_header(&whisper_headers, "x-agentrs-job-id")? == format!("asr:{asr_turn}"),
        "ASR received the wrong job identity"
    );
    ensure!(
        speech_header(&piper_headers, "x-agentrs-job-id")? == format!("tts:{tts_turn}:1"),
        "TTS received the wrong job identity"
    );
    let first_model = next_event(&mut pipeline.service_events.model_requests).await?;
    let second_model = next_event(&mut pipeline.service_events.model_requests).await?;
    let final_model = next_event(&mut pipeline.service_events.model_requests).await?;
    ensure!(
        first_model["tools"].is_array(),
        "planner did not receive tools"
    );
    ensure!(
        second_model["messages"]
            .as_array()
            .context("second model request messages")?
            .iter()
            .any(|message| message["role"] == "tool" && message["tool_call_id"] == "call_echo"),
        "tool result was not returned to the planner"
    );
    ensure!(
        final_model.get("tools").is_none(),
        "terminal final-answer stream must disable tools"
    );

    pipeline.close().await?;
    Ok(())
}

#[tokio::test]
async fn abort_during_asr_prevents_model_tool_and_tts_work() -> Result<()> {
    let mut pipeline = TestPipeline::start(Duration::from_millis(400), Duration::ZERO).await?;
    pipeline
        .stackchan
        .send_turn(encode_upstream_opus()?)
        .await?;
    let _asr_request = next_event(&mut pipeline.service_events.whisper_requests).await?;

    pipeline.stackchan.abort().await?;
    let output = pipeline.stackchan.collect_until_tts_stop().await?;
    time::sleep(Duration::from_millis(450)).await;

    ensure!(
        text_events(&output).all(|event| event["type"] == "tts" && event["state"] == "stop"),
        "abort emitted stale turn output: {output:?}"
    );
    ensure!(
        !output
            .iter()
            .any(|event| matches!(event, DeviceEvent::Audio(_))),
        "abort emitted stale audio"
    );
    ensure!(
        matches!(
            pipeline.service_events.model_requests.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ),
        "model was called after ASR cancellation"
    );
    ensure!(
        matches!(
            pipeline.service_events.piper_requests.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ),
        "TTS was called after ASR cancellation"
    );
    ensure!(
        pipeline.tool_calls.load(Ordering::Relaxed) == 0,
        "tool was called after ASR cancellation"
    );

    pipeline.close().await?;
    Ok(())
}

fn speech_header<'a>(headers: &'a axum::http::HeaderMap, name: &str) -> Result<&'a str> {
    headers
        .get(name)
        .context("missing speech correlation header")?
        .to_str()
        .context("speech correlation header is not text")
}

#[tokio::test]
async fn interrupt_during_model_generation_is_visible_to_the_next_turn() -> Result<()> {
    let mut pipeline = TestPipeline::start(Duration::ZERO, Duration::from_millis(400)).await?;
    pipeline
        .stackchan
        .send_turn(encode_upstream_opus()?)
        .await?;
    let _interrupted_request = next_event(&mut pipeline.service_events.model_requests).await?;

    pipeline.stackchan.abort().await?;
    let interrupted_output = pipeline.stackchan.collect_until_tts_stop().await?;
    ensure!(
        text_events(&interrupted_output).all(|event| {
            event["type"] == "stt"
                || (event["type"] == "tts"
                    && (event["state"] == "start" || event["state"] == "stop"))
        }),
        "model interrupt emitted a stale final answer: {interrupted_output:?}"
    );
    ensure!(
        !interrupted_output
            .iter()
            .any(|event| matches!(event, DeviceEvent::Audio(_))),
        "model interrupt emitted stale audio"
    );

    pipeline
        .stackchan
        .send_turn(encode_upstream_opus()?)
        .await?;
    let resumed_request = next_event(&mut pipeline.service_events.model_requests).await?;
    let resumed_messages = resumed_request["messages"]
        .as_array()
        .context("resumed model request messages")?;
    ensure!(
        resumed_messages.iter().any(|message| {
            message["role"] == "system"
                && message["name"] == "turn_interruption"
                && message["content"]
                    .as_str()
                    .is_some_and(|text| text.contains("interrupted during planning"))
        }),
        "the next model turn did not receive the interruption marker"
    );
    ensure!(
        resumed_messages
            .iter()
            .filter(|message| {
                message["role"] == "user" && message["content"] == "inspect the pipeline"
            })
            .count()
            == 2,
        "the interrupted user input or resumed input was lost"
    );
    ensure!(
        resumed_messages.iter().all(|message| {
            message["role"] != "assistant"
                || !message["content"]
                    .as_str()
                    .is_some_and(|text| text.contains("private planning"))
        }),
        "partial planning text leaked into resumed model context"
    );

    pipeline.stackchan.abort().await?;
    let _ = pipeline.stackchan.collect_until_tts_stop().await?;
    pipeline.close().await?;
    Ok(())
}
