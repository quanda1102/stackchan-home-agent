use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use bytes::Bytes;
use thiserror::Error;
use tokio::{
    sync::{RwLock, mpsc, oneshot},
    time,
};
use tokio_util::sync::CancellationToken;
use tracing::Instrument;
use uuid::Uuid;

use crate::observability::SERVICE_NAME;
use crate::transport::xiaozhi::{
    AUDIO_FRAME_MS, Alert, DOWNSTREAM_SAMPLE_HZ, DeviceConnection, Llm, ServerMessage,
    SessionCommand, SessionHandler, SessionHandlerError, Stt, Tts, TtsState, UPSTREAM_SAMPLE_HZ,
    XiaozhiOutbound, XiaozhiSessionId,
};

use super::{
    AudioCodecError, AudioCodecFactory, OpusDecoder, SpeechCancellation, SpeechJobContext,
    SpeechRecognizer, SpeechRecognizerError, SpeechSynthesizer, SpeechSynthesizerError, VadError,
    VadEvent, VoiceActivityDetector, VoiceActivityDetectorFactory, VoiceAgent, VoiceAgentError,
    VoiceAgentEvent,
    text::{EmotionAccumulator, SentenceAccumulator},
};

const WARBLE_AUDIO_QUEUE_CAPACITY: usize = 512;
const WARBLE_SPEECH_LOOKBACK_MS: usize = 300;
const WARBLE_PREBUFFER_FRAMES: usize = 5;
const WARBLE_TAIL_DRAIN_FRAMES: usize = WARBLE_PREBUFFER_FRAMES + 2;

/// Replaceable services used by the voice data-flow controller.
pub struct VoiceServices {
    codec: Arc<dyn AudioCodecFactory>,
    vad: Option<Arc<dyn VoiceActivityDetectorFactory>>,
    recognizer: Arc<dyn SpeechRecognizer>,
    agent: Arc<dyn VoiceAgent>,
    synthesizer: Arc<dyn SpeechSynthesizer>,
}

impl VoiceServices {
    /// Creates services with device-side/manual stop and no server VAD.
    pub fn new(
        codec: Arc<dyn AudioCodecFactory>,
        recognizer: Arc<dyn SpeechRecognizer>,
        agent: Arc<dyn VoiceAgent>,
        synthesizer: Arc<dyn SpeechSynthesizer>,
    ) -> Self {
        Self {
            codec,
            vad: None,
            recognizer,
            agent,
            synthesizer,
        }
    }

    /// Enables a fresh streaming VAD instance for every device connection.
    #[must_use]
    pub fn with_vad(mut self, vad: Arc<dyn VoiceActivityDetectorFactory>) -> Self {
        self.vad = Some(vad);
        self
    }
}

/// Warble-compatible buffering and audio pacing policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoiceOrchestratorConfig {
    pub input_queue_capacity: usize,
    pub speech_start_lookback_ms: usize,
    pub prebuffer_frames: usize,
    pub tail_drain_frames: usize,
}

impl Default for VoiceOrchestratorConfig {
    fn default() -> Self {
        Self {
            input_queue_capacity: WARBLE_AUDIO_QUEUE_CAPACITY,
            speech_start_lookback_ms: WARBLE_SPEECH_LOOKBACK_MS,
            prebuffer_frames: WARBLE_PREBUFFER_FRAMES,
            tail_drain_frames: WARBLE_TAIL_DRAIN_FRAMES,
        }
    }
}

/// Per-device actor implementing Opus → VAD/ASR → agent → TTS/Opus.
pub struct VoiceOrchestrator {
    services: Arc<VoiceServices>,
    config: VoiceOrchestratorConfig,
    sessions: RwLock<HashMap<XiaozhiSessionId, SessionHandle>>,
}

impl VoiceOrchestrator {
    /// Creates an orchestrator without opening network connections.
    pub fn new(
        services: VoiceServices,
        config: VoiceOrchestratorConfig,
    ) -> Result<Self, VoiceOrchestratorError> {
        if config.input_queue_capacity == 0 {
            return Err(VoiceOrchestratorError::ZeroQueueCapacity);
        }
        Ok(Self {
            services: Arc::new(services),
            config,
            sessions: RwLock::new(HashMap::new()),
        })
    }

    async fn start_session(
        &self,
        connection: &DeviceConnection,
        output: Arc<dyn VoiceOutput>,
    ) -> Result<(), VoiceOrchestratorError> {
        tracing::info!(
            service = SERVICE_NAME,
            component = "voice.session",
            event = "voice.session_started",
            outcome = "started",
            session_id = connection.session_id.as_str(),
            device_id = %connection.device_id,
            client_id = %connection.client_id,
            vad_enabled = self.services.vad.is_some(),
            "voice session started"
        );
        let decoder = self
            .services
            .codec
            .decoder()
            .map_err(VoiceOrchestratorError::Codec)?;
        let vad = self
            .services
            .vad
            .as_ref()
            .map(|factory| factory.detector())
            .transpose()
            .map_err(VoiceOrchestratorError::Vad)?;
        self.services
            .agent
            .connected(&connection.session_id)
            .await
            .map_err(VoiceOrchestratorError::Agent)?;

        let (sender, receiver) = mpsc::channel(self.config.input_queue_capacity);
        let shutdown = CancellationToken::new();
        let handle = SessionHandle {
            sender,
            shutdown: shutdown.clone(),
        };
        if let Some(previous) = self
            .sessions
            .write()
            .await
            .insert(connection.session_id.clone(), handle)
        {
            previous.shutdown.cancel();
            let _ = previous.sender.send(SessionInput::Shutdown).await;
        }
        tokio::spawn(
            SessionActor {
                connection: connection.clone(),
                input: receiver,
                output,
                decoder,
                vad,
                services: Arc::clone(&self.services),
                config: self.config,
                shutdown,
            }
            .run(),
        );
        Ok(())
    }

    async fn send_input(
        &self,
        session_id: &XiaozhiSessionId,
        input: SessionInput,
    ) -> Result<(), VoiceOrchestratorError> {
        let sender = self
            .sessions
            .read()
            .await
            .get(session_id)
            .map(|handle| handle.sender.clone())
            .ok_or_else(|| {
                VoiceOrchestratorError::UnknownSession(session_id.as_str().to_owned())
            })?;
        sender
            .send(input)
            .await
            .map_err(|_| VoiceOrchestratorError::SessionClosed)
    }

    async fn remove_session(&self, session_id: &XiaozhiSessionId) {
        if let Some(handle) = self.sessions.write().await.remove(session_id) {
            handle.shutdown.cancel();
            let _ = handle.sender.send(SessionInput::Shutdown).await;
            self.services.agent.disconnected(session_id).await;
            tracing::info!(
                service = SERVICE_NAME,
                component = "voice.session",
                event = "voice.session_stopped",
                outcome = "ok",
                session_id = session_id.as_str(),
                "voice session stopped"
            );
        }
    }

    async fn send_command(
        &self,
        session_id: &XiaozhiSessionId,
        command: SessionCommand,
    ) -> Result<(), VoiceOrchestratorError> {
        let (acknowledged, acknowledgement) = oneshot::channel();
        self.send_input(
            session_id,
            SessionInput::Command {
                command,
                acknowledged,
            },
        )
        .await?;
        acknowledgement
            .await
            .map_err(|_| VoiceOrchestratorError::SessionClosed)
    }
}

#[async_trait]
impl SessionHandler for VoiceOrchestrator {
    async fn connected(
        &self,
        connection: &DeviceConnection,
        outbound: XiaozhiOutbound,
    ) -> Result<(), SessionHandlerError> {
        self.start_session(connection, Arc::new(outbound))
            .await
            .map_err(|error| SessionHandlerError::new(error.to_string()))
    }

    async fn command(
        &self,
        connection: &DeviceConnection,
        command: SessionCommand,
    ) -> Result<(), SessionHandlerError> {
        self.send_command(&connection.session_id, command)
            .await
            .map_err(|error| SessionHandlerError::new(error.to_string()))
    }

    async fn audio(
        &self,
        connection: &DeviceConnection,
        packet: Bytes,
    ) -> Result<(), SessionHandlerError> {
        self.send_input(&connection.session_id, SessionInput::Audio(packet))
            .await
            .map_err(|error| SessionHandlerError::new(error.to_string()))
    }

    async fn disconnected(&self, connection: &DeviceConnection) {
        self.remove_session(&connection.session_id).await;
    }
}

struct SessionHandle {
    sender: mpsc::Sender<SessionInput>,
    shutdown: CancellationToken,
}

struct ActiveTurn {
    turn_id: String,
    cancellation: CancellationToken,
    completed: Arc<AtomicBool>,
}

enum SessionInput {
    Command {
        command: SessionCommand,
        acknowledged: oneshot::Sender<()>,
    },
    Audio(Bytes),
    Shutdown,
}

#[async_trait]
trait VoiceOutput: Send + Sync {
    async fn send(&self, message: ServerMessage) -> Result<(), TurnError>;
    async fn send_audio(&self, packet: Bytes) -> Result<(), TurnError>;
}

#[async_trait]
impl VoiceOutput for XiaozhiOutbound {
    async fn send(&self, message: ServerMessage) -> Result<(), TurnError> {
        XiaozhiOutbound::send(self, message)
            .await
            .map_err(|error| TurnError::Output(error.to_string()))
    }

    async fn send_audio(&self, packet: Bytes) -> Result<(), TurnError> {
        XiaozhiOutbound::send_audio(self, packet)
            .await
            .map_err(|error| TurnError::Output(error.to_string()))
    }
}

struct SessionActor {
    connection: DeviceConnection,
    input: mpsc::Receiver<SessionInput>,
    output: Arc<dyn VoiceOutput>,
    decoder: Box<dyn OpusDecoder>,
    vad: Option<Arc<dyn VoiceActivityDetector>>,
    services: Arc<VoiceServices>,
    config: VoiceOrchestratorConfig,
    shutdown: CancellationToken,
}

impl SessionActor {
    async fn run(self) {
        let Self {
            connection,
            mut input,
            output,
            mut decoder,
            mut vad,
            services,
            config,
            shutdown,
        } = self;
        let mut pcm = Vec::new();
        let mut active_turn: Option<ActiveTurn> = None;
        loop {
            let event = tokio::select! {
                () = shutdown.cancelled() => {
                    cancel_turn(&mut active_turn, &connection.session_id, "session_shutdown");
                    return;
                }
            event = input.recv() => {
                let Some(event) = event else {
                        cancel_turn(&mut active_turn, &connection.session_id, "input_closed");
                        return;
                    };
                event
            }
            vad_event = next_vad_event(vad.as_deref()) => {
                match vad_event {
                    Ok(VadEvent::SpeechStart) => {
                        trim_to_lookback(&mut pcm, config.speech_start_lookback_ms);
                    }
                    Ok(VadEvent::SpeechEnd) => dispatch_turn(
                        &connection,
                        &mut pcm,
                        &mut active_turn,
                        Arc::clone(&output),
                        Arc::clone(&services),
                        config,
                        &shutdown,
                    ),
                    Err(_) => vad = None,
                }
                continue;
            }
            };
            match event {
                SessionInput::Shutdown => {
                    cancel_turn(&mut active_turn, &connection.session_id, "session_shutdown");
                    return;
                }
                SessionInput::Command {
                    command,
                    acknowledged,
                } => {
                    match command {
                        SessionCommand::CancelTurn => {
                            cancel_turn(&mut active_turn, &connection.session_id, "client_barge_in")
                        }
                        SessionCommand::ResetAudio => {
                            pcm.clear();
                            let _ = decoder.reset();
                            if let Some(detector) = vad.as_ref()
                                && detector.reset().await.is_err()
                            {
                                tracing::warn!(
                                    service = SERVICE_NAME,
                                    component = "voice.vad",
                                    event = "vad.disabled",
                                    outcome = "error",
                                    session_id = connection.session_id.as_str(),
                                    reason = "reset_failed",
                                    "VAD disabled for session"
                                );
                                vad = None;
                            }
                        }
                        SessionCommand::DispatchAudio => dispatch_turn(
                            &connection,
                            &mut pcm,
                            &mut active_turn,
                            Arc::clone(&output),
                            Arc::clone(&services),
                            config,
                            &shutdown,
                        ),
                        SessionCommand::WakeDetected(text) => {
                            let _ = output
                                .send(ServerMessage::Stt(Stt {
                                    session_id: connection.session_id.as_str().to_owned(),
                                    text,
                                }))
                                .await;
                        }
                        SessionCommand::DropDeviceMcp
                        | SessionCommand::FlushAudio
                        | SessionCommand::Send(_) => {}
                    }
                    let _ = acknowledged.send(());
                }
                SessionInput::Audio(packet) => match decoder.decode(&packet) {
                    Ok(samples) => {
                        pcm.extend_from_slice(&samples);
                        if let Some(detector) = vad.as_ref()
                            && detector.feed(&samples, UPSTREAM_SAMPLE_HZ).await.is_err()
                        {
                            tracing::warn!(
                                service = SERVICE_NAME,
                                component = "voice.vad",
                                event = "vad.disabled",
                                outcome = "error",
                                session_id = connection.session_id.as_str(),
                                reason = "feed_failed",
                                "VAD disabled for session"
                            );
                            vad = None;
                        }
                    }
                    Err(error) => {
                        tracing::warn!(
                            service = SERVICE_NAME,
                            component = "voice.codec",
                            event = "opus.decode_failed",
                            outcome = "error",
                            session_id = connection.session_id.as_str(),
                            input_bytes = packet.len(),
                            error = %error,
                            "upstream Opus decode failed"
                        );
                        let _ = send_alert(&*output, &error.to_string()).await;
                    }
                },
            }
        }
    }
}

async fn next_vad_event(
    detector: Option<&dyn VoiceActivityDetector>,
) -> Result<VadEvent, VadError> {
    match detector {
        Some(detector) => detector.next_event().await,
        None => std::future::pending().await,
    }
}

fn cancel_turn(
    active_turn: &mut Option<ActiveTurn>,
    session_id: &XiaozhiSessionId,
    reason: &'static str,
) {
    if let Some(active) = active_turn.take()
        && !active.completed.load(Ordering::Acquire)
    {
        tracing::info!(
            service = SERVICE_NAME,
            component = "voice.turn",
            event = "voice.turn_cancel_requested",
            outcome = "requested",
            session_id = session_id.as_str(),
            turn_id = %active.turn_id,
            reason,
            "voice turn cancellation requested"
        );
        active.cancellation.cancel();
    }
}

fn trim_to_lookback(pcm: &mut Vec<i16>, lookback_ms: usize) {
    let keep = (UPSTREAM_SAMPLE_HZ as usize).saturating_mul(lookback_ms) / 1_000;
    if pcm.len() > keep {
        let discard = pcm.len() - keep;
        pcm.copy_within(discard.., 0);
        pcm.truncate(keep);
    }
}

fn dispatch_turn(
    connection: &DeviceConnection,
    pcm: &mut Vec<i16>,
    active_turn: &mut Option<ActiveTurn>,
    output: Arc<dyn VoiceOutput>,
    services: Arc<VoiceServices>,
    config: VoiceOrchestratorConfig,
    shutdown: &CancellationToken,
) {
    if pcm.is_empty() {
        return;
    }
    cancel_turn(
        active_turn,
        &connection.session_id,
        "superseded_by_new_turn",
    );
    let cancellation = shutdown.child_token();
    let samples = std::mem::take(pcm);
    let connection = connection.clone();
    let turn_id = Uuid::new_v4().to_string();
    let completed = Arc::new(AtomicBool::new(false));
    *active_turn = Some(ActiveTurn {
        turn_id: turn_id.clone(),
        cancellation: cancellation.clone(),
        completed: Arc::clone(&completed),
    });
    let span = tracing::info_span!(
        "voice_turn",
        service = SERVICE_NAME,
        component = "voice.turn",
        session_id = connection.session_id.as_str(),
        turn_id = %turn_id,
        device_id = %connection.device_id,
    );
    tokio::spawn(
        async move {
            let started = Instant::now();
            tracing::info!(
                event = "voice.turn_started",
                outcome = "started",
                input_samples = samples.len(),
                input_duration_ms =
                    samples.len().saturating_mul(1_000) / UPSTREAM_SAMPLE_HZ as usize,
                "voice turn started"
            );
            if let Err(error) = run_voice_turn(
                &connection,
                &turn_id,
                samples,
                output.as_ref(),
                services.as_ref(),
                config,
                cancellation.clone(),
            )
            .await
                && !cancellation.is_cancelled()
            {
                tracing::error!(
                    event = "voice.turn_completed",
                    outcome = "error",
                    duration_ms = started.elapsed().as_millis() as u64,
                    error = %error,
                    "voice turn failed"
                );
                let _ = send_alert(output.as_ref(), &error.to_string()).await;
                let _ = output
                    .send(ServerMessage::Tts(Tts {
                        session_id: connection.session_id.as_str().to_owned(),
                        state: TtsState::Stop,
                        text: None,
                    }))
                    .await;
            } else {
                tracing::info!(
                    event = "voice.turn_completed",
                    outcome = if cancellation.is_cancelled() {
                        "cancelled"
                    } else {
                        "ok"
                    },
                    duration_ms = started.elapsed().as_millis() as u64,
                    "voice turn completed"
                );
            }
            completed.store(true, Ordering::Release);
        }
        .instrument(span),
    );
}

async fn run_voice_turn(
    connection: &DeviceConnection,
    turn_id: &str,
    samples: Vec<i16>,
    output: &dyn VoiceOutput,
    services: &VoiceServices,
    config: VoiceOrchestratorConfig,
    cancellation: CancellationToken,
) -> Result<(), TurnError> {
    let turn_started = Instant::now();
    let asr_started = Instant::now();
    let asr_context = SpeechJobContext::recognition(connection.session_id.as_str(), turn_id);
    tracing::info!(
        component = "voice.asr",
        event = "asr.started",
        outcome = "started",
        job_id = %asr_context.job_id,
        input_samples = samples.len(),
        sample_rate = UPSTREAM_SAMPLE_HZ,
        "speech recognition started"
    );
    let transcript = tokio::select! {
        () = cancellation.cancelled() => {
            match services.recognizer.cancel(asr_context.clone()).await {
                Ok(reclamation) => tracing::info!(
                    component = "voice.asr",
                    event = "asr.cancel_observed",
                    outcome = "cancelled",
                    job_id = %asr_context.job_id,
                    duration_ms = asr_started.elapsed().as_millis() as u64,
                    resource_reclaimed = reclamation == SpeechCancellation::ResourceReclaimed,
                    "speech recognition cancellation completed"
                ),
                Err(error) => tracing::error!(
                    component = "voice.asr",
                    event = "asr.cancel_failed",
                    outcome = "error",
                    job_id = %asr_context.job_id,
                    duration_ms = asr_started.elapsed().as_millis() as u64,
                    resource_reclaimed = false,
                    error = %error,
                    "speech recognition cancellation could not confirm resource reclamation"
                ),
            }
            return Err(TurnError::Cancelled);
        },
        result = services.recognizer.transcribe(
            asr_context.clone(),
            samples,
            UPSTREAM_SAMPLE_HZ,
            cancellation.clone(),
        ) => result.map_err(TurnError::Recognizer)?,
    };
    let transcript = transcript.trim();
    tracing::info!(
        component = "voice.asr",
        event = "asr.completed",
        outcome = "ok",
        job_id = %asr_context.job_id,
        output_chars = transcript.chars().count(),
        duration_ms = asr_started.elapsed().as_millis() as u64,
        "speech recognition completed"
    );
    if transcript.is_empty() {
        return Ok(());
    }
    send_message(
        output,
        &cancellation,
        ServerMessage::Stt(Stt {
            session_id: connection.session_id.as_str().to_owned(),
            text: transcript.to_owned(),
        }),
    )
    .await?;
    send_message(
        output,
        &cancellation,
        ServerMessage::Tts(Tts {
            session_id: connection.session_id.as_str().to_owned(),
            state: TtsState::Start,
            text: None,
        }),
    )
    .await?;

    let (sentences_tx, sentences_rx) = mpsc::channel(16);
    let produce = produce_final_sentences(
        connection,
        transcript.to_owned(),
        output,
        services.agent.as_ref(),
        sentences_tx,
        cancellation.clone(),
    );
    let synthesize = synthesize_sentences(
        connection,
        output,
        services,
        turn_id,
        sentences_rx,
        config.prebuffer_frames,
        cancellation.clone(),
    );
    tokio::try_join!(produce, synthesize)?;
    tracing::info!(
        component = "voice.turn",
        event = "voice.audio_stream_completed",
        outcome = "ok",
        duration_ms = turn_started.elapsed().as_millis() as u64,
        "voice response audio stream completed"
    );

    let tail = Duration::from_millis(
        u64::from(AUDIO_FRAME_MS).saturating_mul(config.tail_drain_frames as u64),
    );
    tokio::select! {
        () = cancellation.cancelled() => return Err(TurnError::Cancelled),
        () = time::sleep(tail) => {}
    }
    send_message(
        output,
        &cancellation,
        ServerMessage::Tts(Tts {
            session_id: connection.session_id.as_str().to_owned(),
            state: TtsState::Stop,
            text: None,
        }),
    )
    .await
}

async fn produce_final_sentences(
    connection: &DeviceConnection,
    transcript: String,
    output: &dyn VoiceOutput,
    agent: &dyn VoiceAgent,
    sentences: mpsc::Sender<String>,
    cancellation: CancellationToken,
) -> Result<(), TurnError> {
    let started = Instant::now();
    tracing::info!(
        component = "agent",
        event = "agent.turn_started",
        outcome = "started",
        input_chars = transcript.chars().count(),
        "agent turn started"
    );
    let (events_tx, mut events_rx) = mpsc::channel(64);
    let agent_reply = agent.stream_reply(
        &connection.session_id,
        transcript,
        cancellation.clone(),
        events_tx,
    );
    tokio::pin!(agent_reply);
    let mut agent_result = None;
    let mut final_started = false;
    let mut emotion = EmotionAccumulator::default();
    let mut splitter = SentenceAccumulator::default();
    loop {
        tokio::select! {
            () = cancellation.cancelled() => return Err(TurnError::Cancelled),
            result = &mut agent_reply, if agent_result.is_none() => {
                agent_result = Some(result.map_err(TurnError::Agent));
            }
            event = events_rx.recv() => {
                let Some(event) = event else { break; };
                match event {
                    VoiceAgentEvent::FinalAnswerStarted => final_started = true,
                    VoiceAgentEvent::FinalTextDelta(delta) => {
                        if !final_started {
                            return Err(TurnError::FinalDeltaBeforeStart);
                        }
                        let (detected, clean) = emotion.feed(&delta);
                        if let Some(detected) = detected {
                            send_message(
                                output,
                                &cancellation,
                                ServerMessage::Llm(Llm {
                                    session_id: connection.session_id.as_str().to_owned(),
                                    emotion: detected,
                                    text: None,
                                }),
                            ).await?;
                        }
                        for sentence in splitter.feed(&clean) {
                            send_sentence(&sentences, sentence, &cancellation).await?;
                        }
                    }
                }
            }
        }
    }
    agent_result.ok_or(TurnError::MissingAgentResult)??;
    tracing::info!(
        component = "agent",
        event = "agent.turn_completed",
        outcome = "ok",
        duration_ms = started.elapsed().as_millis() as u64,
        "agent turn completed"
    );
    let (detected, clean) = emotion.flush();
    if let Some(detected) = detected {
        send_message(
            output,
            &cancellation,
            ServerMessage::Llm(Llm {
                session_id: connection.session_id.as_str().to_owned(),
                emotion: detected,
                text: None,
            }),
        )
        .await?;
    }
    for sentence in splitter.feed(&clean).into_iter().chain(splitter.flush()) {
        send_sentence(&sentences, sentence, &cancellation).await?;
    }
    Ok(())
}

async fn send_sentence(
    sentences: &mpsc::Sender<String>,
    sentence: String,
    cancellation: &CancellationToken,
) -> Result<(), TurnError> {
    tokio::select! {
        () = cancellation.cancelled() => Err(TurnError::Cancelled),
        result = sentences.send(sentence) => result.map_err(|_| TurnError::SentenceConsumerClosed),
    }
}

async fn synthesize_sentences(
    connection: &DeviceConnection,
    output: &dyn VoiceOutput,
    services: &VoiceServices,
    turn_id: &str,
    mut sentences: mpsc::Receiver<String>,
    prebuffer_frames: usize,
    cancellation: CancellationToken,
) -> Result<(), TurnError> {
    let mut encoder = services.codec.encoder().map_err(TurnError::Codec)?;
    let mut pacer = AudioPacer::new(prebuffer_frames);
    let mut count = 0;
    while let Some(sentence) = sentences.recv().await {
        count += 1;
        let synthesis_started = Instant::now();
        let sentence_chars = sentence.chars().count();
        let context = SpeechJobContext::synthesis(connection.session_id.as_str(), turn_id, count);
        send_message(
            output,
            &cancellation,
            ServerMessage::Tts(Tts {
                session_id: connection.session_id.as_str().to_owned(),
                state: TtsState::SentenceStart,
                text: Some(sentence.clone()),
            }),
        )
        .await?;
        let audio = tokio::select! {
            () = cancellation.cancelled() => {
                let cancellation_result = services.synthesizer.cancel(context.clone()).await;
                let (resource_reclaimed, error) = match cancellation_result {
                    Ok(super::SpeechCancellation::ResourceReclaimed) => (true, None),
                    Ok(super::SpeechCancellation::Unconfirmed) => (false, None),
                    Err(error) => (false, Some(error.to_string())),
                };
                tracing::info!(
                    component = "voice.tts",
                    event = "tts.cancel_observed",
                    outcome = "cancelled",
                job_id = %context.job_id,
                sentence_index = count,
                    duration_ms = synthesis_started.elapsed().as_millis() as u64,
                    resource_reclaimed,
                    error,
                    "TTS cancellation completed by the orchestrator"
                );
                return Err(TurnError::Cancelled);
            },
            result = services.synthesizer.synthesize(
                context.clone(),
                sentence,
                cancellation.clone(),
            ) => {
                result.map_err(TurnError::Synthesizer)?
            }
        };
        let output_samples = audio.samples.len();
        let packets = encoder
            .encode(audio, DOWNSTREAM_SAMPLE_HZ, AUDIO_FRAME_MS)
            .map_err(TurnError::Codec)?;
        tracing::info!(
            component = "voice.tts",
            event = "tts.sentence_synthesized",
            outcome = "ok",
            job_id = %context.job_id,
            sentence_index = count,
            input_chars = sentence_chars,
            output_samples,
            output_packets = packets.len(),
            duration_ms = synthesis_started.elapsed().as_millis() as u64,
            "TTS sentence synthesized"
        );
        for packet in packets {
            pacer.wait(&cancellation).await?;
            send_audio(output, &cancellation, packet).await?;
            pacer.sent();
        }
    }
    if count == 0 {
        return Err(TurnError::EmptyReply);
    }
    Ok(())
}

async fn send_message(
    output: &dyn VoiceOutput,
    cancellation: &CancellationToken,
    message: ServerMessage,
) -> Result<(), TurnError> {
    tokio::select! {
        () = cancellation.cancelled() => Err(TurnError::Cancelled),
        result = output.send(message) => result,
    }
}

async fn send_audio(
    output: &dyn VoiceOutput,
    cancellation: &CancellationToken,
    packet: Bytes,
) -> Result<(), TurnError> {
    tokio::select! {
        () = cancellation.cancelled() => Err(TurnError::Cancelled),
        result = output.send_audio(packet) => result,
    }
}

async fn send_alert(output: &dyn VoiceOutput, message: &str) -> Result<(), TurnError> {
    output
        .send(ServerMessage::Alert(Alert {
            status: "error".into(),
            message: message.to_owned(),
            emotion: "confused".into(),
        }))
        .await
}

struct AudioPacer {
    prebuffer_frames: usize,
    sent: usize,
    pacing_started: Option<Instant>,
}

impl AudioPacer {
    fn new(prebuffer_frames: usize) -> Self {
        Self {
            prebuffer_frames,
            sent: 0,
            pacing_started: None,
        }
    }

    async fn wait(&mut self, cancellation: &CancellationToken) -> Result<(), TurnError> {
        if self.sent < self.prebuffer_frames {
            return Ok(());
        }
        let start = *self.pacing_started.get_or_insert_with(Instant::now);
        let paced_index = self.sent - self.prebuffer_frames;
        let target = start
            + Duration::from_millis(u64::from(AUDIO_FRAME_MS).saturating_mul(paced_index as u64));
        let delay = target.saturating_duration_since(Instant::now());
        tokio::select! {
            () = cancellation.cancelled() => Err(TurnError::Cancelled),
            () = time::sleep(delay) => Ok(()),
        }
    }

    fn sent(&mut self) {
        self.sent += 1;
    }
}

/// Voice session setup or routing failure.
#[derive(Debug, Error)]
pub enum VoiceOrchestratorError {
    #[error("voice input queue capacity must be greater than zero")]
    ZeroQueueCapacity,
    #[error("voice session {0:?} does not exist")]
    UnknownSession(String),
    #[error("voice session actor is closed")]
    SessionClosed,
    #[error(transparent)]
    Codec(#[from] AudioCodecError),
    #[error(transparent)]
    Vad(#[from] VadError),
    #[error(transparent)]
    Agent(#[from] VoiceAgentError),
}

#[derive(Debug, Error)]
enum TurnError {
    #[error("voice turn was cancelled")]
    Cancelled,
    #[error("agent returned no speakable text")]
    EmptyReply,
    #[error("voice agent emitted a final delta before FinalAnswerStarted")]
    FinalDeltaBeforeStart,
    #[error("voice agent completed without returning a result")]
    MissingAgentResult,
    #[error("sentence synthesis consumer is closed")]
    SentenceConsumerClosed,
    #[error("device output failed: {0}")]
    Output(String),
    #[error(transparent)]
    Codec(#[from] AudioCodecError),
    #[error(transparent)]
    Recognizer(#[from] SpeechRecognizerError),
    #[error(transparent)]
    Agent(#[from] VoiceAgentError),
    #[error(transparent)]
    Synthesizer(#[from] SpeechSynthesizerError),
}

#[cfg(test)]
mod tests;
