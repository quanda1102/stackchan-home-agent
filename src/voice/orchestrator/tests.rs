use std::{
    future,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use async_trait::async_trait;
use tokio::sync::Semaphore;

use super::*;
use crate::transport::xiaozhi::Emotion;
use crate::voice::{OpusEncoder, PcmAudio, SpeechCancellation};

struct MockCodec;

struct MockDecoder;

impl OpusDecoder for MockDecoder {
    fn decode(&mut self, packet: &[u8]) -> Result<Vec<i16>, AudioCodecError> {
        Ok(packet.iter().map(|sample| i16::from(*sample)).collect())
    }
}

struct MockEncoder;

impl OpusEncoder for MockEncoder {
    fn encode(
        &mut self,
        audio: PcmAudio,
        output_sample_rate: u32,
        frame_duration_ms: u32,
    ) -> Result<Vec<Bytes>, AudioCodecError> {
        assert_eq!(output_sample_rate, DOWNSTREAM_SAMPLE_HZ);
        assert_eq!(frame_duration_ms, AUDIO_FRAME_MS);
        Ok(vec![Bytes::from(vec![audio.samples.len() as u8])])
    }
}

impl AudioCodecFactory for MockCodec {
    fn decoder(&self) -> Result<Box<dyn OpusDecoder>, AudioCodecError> {
        Ok(Box::new(MockDecoder))
    }

    fn encoder(&self) -> Result<Box<dyn OpusEncoder>, AudioCodecError> {
        Ok(Box::new(MockEncoder))
    }
}

struct MockRecognizer;

#[async_trait]
impl SpeechRecognizer for MockRecognizer {
    async fn transcribe(
        &self,
        context: SpeechJobContext,
        samples: Vec<i16>,
        sample_rate: u32,
        _cancellation: CancellationToken,
    ) -> Result<String, SpeechRecognizerError> {
        assert_eq!(samples, vec![1, 2, 3]);
        assert_eq!(sample_rate, UPSTREAM_SAMPLE_HZ);
        assert!(context.job_id.starts_with("asr:"));
        Ok("hello device".into())
    }
}

struct BlockingRecognizer {
    started: mpsc::UnboundedSender<()>,
    dropped: Arc<AtomicBool>,
    cancel_called: Arc<AtomicBool>,
}

struct DropFlag(Arc<AtomicBool>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[async_trait]
impl SpeechRecognizer for BlockingRecognizer {
    async fn transcribe(
        &self,
        _context: SpeechJobContext,
        _samples: Vec<i16>,
        _sample_rate: u32,
        _cancellation: CancellationToken,
    ) -> Result<String, SpeechRecognizerError> {
        let _guard = DropFlag(Arc::clone(&self.dropped));
        let _ = self.started.send(());
        future::pending().await
    }

    async fn cancel(
        &self,
        _context: SpeechJobContext,
    ) -> Result<SpeechCancellation, SpeechRecognizerError> {
        self.cancel_called.store(true, Ordering::Release);
        Ok(SpeechCancellation::ResourceReclaimed)
    }
}

struct MockAgent {
    first_sentence_synthesized: Option<Arc<Semaphore>>,
}

#[async_trait]
impl VoiceAgent for MockAgent {
    async fn connected(&self, _session_id: &XiaozhiSessionId) -> Result<(), VoiceAgentError> {
        Ok(())
    }

    async fn stream_reply(
        &self,
        _session_id: &XiaozhiSessionId,
        transcript: String,
        _cancellation: CancellationToken,
        events: mpsc::Sender<VoiceAgentEvent>,
    ) -> Result<String, VoiceAgentError> {
        assert_eq!(transcript, "hello device");
        events
            .send(VoiceAgentEvent::FinalAnswerStarted)
            .await
            .map_err(|_| VoiceAgentError::EventConsumerClosed)?;
        events
            .send(VoiceAgentEvent::FinalTextDelta("[happy] Hi there. ".into()))
            .await
            .map_err(|_| VoiceAgentError::EventConsumerClosed)?;
        if let Some(synthesized) = &self.first_sentence_synthesized {
            synthesized
                .acquire()
                .await
                .map_err(|error| VoiceAgentError::Backend(error.to_string()))?
                .forget();
        }
        events
            .send(VoiceAgentEvent::FinalTextDelta("Second answer!".into()))
            .await
            .map_err(|_| VoiceAgentError::EventConsumerClosed)?;
        Ok("[happy] Hi there. Second answer!".into())
    }

    async fn disconnected(&self, _session_id: &XiaozhiSessionId) {}
}

struct MockSynthesizer {
    sentences: Arc<Mutex<Vec<String>>>,
    first_sentence_synthesized: Option<Arc<Semaphore>>,
}

#[async_trait]
impl SpeechSynthesizer for MockSynthesizer {
    async fn synthesize(
        &self,
        context: SpeechJobContext,
        sentence: String,
        _cancellation: CancellationToken,
    ) -> Result<PcmAudio, SpeechSynthesizerError> {
        self.sentences
            .lock()
            .expect("sentence recorder lock")
            .push(sentence);
        assert!(context.job_id.starts_with("tts:"));
        if let Some(synthesized) = &self.first_sentence_synthesized {
            synthesized.add_permits(1);
        }
        PcmAudio::new(vec![10, 20], DOWNSTREAM_SAMPLE_HZ)
            .map_err(|error| SpeechSynthesizerError(error.to_string()))
    }
}

struct BlockingSynthesizer {
    started: mpsc::UnboundedSender<SpeechJobContext>,
    cancel_called: Arc<AtomicBool>,
}

#[async_trait]
impl SpeechSynthesizer for BlockingSynthesizer {
    async fn synthesize(
        &self,
        context: SpeechJobContext,
        _sentence: String,
        _cancellation: CancellationToken,
    ) -> Result<PcmAudio, SpeechSynthesizerError> {
        let _ = self.started.send(context);
        future::pending().await
    }

    async fn cancel(
        &self,
        context: SpeechJobContext,
    ) -> Result<SpeechCancellation, SpeechSynthesizerError> {
        assert!(context.job_id.starts_with("tts:"));
        self.cancel_called.store(true, Ordering::Release);
        Ok(SpeechCancellation::ResourceReclaimed)
    }
}

#[derive(Debug)]
enum OutputEvent {
    Text(ServerMessage),
    Audio(Bytes),
}

struct MockOutput {
    events: mpsc::UnboundedSender<OutputEvent>,
}

#[async_trait]
impl VoiceOutput for MockOutput {
    async fn send(&self, message: ServerMessage) -> Result<(), TurnError> {
        self.events
            .send(OutputEvent::Text(message))
            .map_err(|_| TurnError::Output("test receiver closed".into()))
    }

    async fn send_audio(&self, packet: Bytes) -> Result<(), TurnError> {
        self.events
            .send(OutputEvent::Audio(packet))
            .map_err(|_| TurnError::Output("test receiver closed".into()))
    }
}

fn connection() -> DeviceConnection {
    DeviceConnection {
        session_id: XiaozhiSessionId::new(),
        device_id: "aa:bb:cc:dd:ee:ff".into(),
        client_id: "client-1".into(),
        protocol_version: 1,
    }
}

#[tokio::test]
async fn routes_opus_to_agent_and_tts_in_device_order() {
    let synthesized = Arc::new(Mutex::new(Vec::new()));
    let first_sentence_synthesized = Arc::new(Semaphore::new(0));
    let services = VoiceServices::new(
        Arc::new(MockCodec),
        Arc::new(MockRecognizer),
        Arc::new(MockAgent {
            first_sentence_synthesized: Some(Arc::clone(&first_sentence_synthesized)),
        }),
        Arc::new(MockSynthesizer {
            sentences: Arc::clone(&synthesized),
            first_sentence_synthesized: Some(first_sentence_synthesized),
        }),
    );
    let orchestrator = VoiceOrchestrator::new(
        services,
        VoiceOrchestratorConfig {
            tail_drain_frames: 0,
            ..VoiceOrchestratorConfig::default()
        },
    )
    .expect("valid voice config");
    let connection = connection();
    let (event_tx, mut event_rx) = mpsc::unbounded_channel();
    orchestrator
        .start_session(&connection, Arc::new(MockOutput { events: event_tx }))
        .await
        .expect("start voice session");
    orchestrator
        .audio(&connection, Bytes::from_static(&[1, 2, 3]))
        .await
        .expect("route input audio");
    orchestrator
        .command(&connection, SessionCommand::DispatchAudio)
        .await
        .expect("dispatch utterance");

    let mut output = Vec::new();
    loop {
        let event = time::timeout(Duration::from_secs(1), event_rx.recv())
            .await
            .expect("voice output timeout")
            .expect("voice output channel open");
        let stopped = matches!(
            &event,
            OutputEvent::Text(ServerMessage::Tts(Tts {
                state: TtsState::Stop,
                ..
            }))
        );
        output.push(event);
        if stopped {
            break;
        }
    }

    assert!(matches!(
        &output[0],
        OutputEvent::Text(ServerMessage::Stt(Stt { text, .. })) if text == "hello device"
    ));
    assert!(matches!(
        &output[1],
        OutputEvent::Text(ServerMessage::Tts(Tts {
            state: TtsState::Start,
            ..
        }))
    ));
    assert!(matches!(
        &output[2],
        OutputEvent::Text(ServerMessage::Llm(Llm {
            emotion: Emotion::Happy,
            ..
        }))
    ));
    assert!(matches!(
        &output[3],
        OutputEvent::Text(ServerMessage::Tts(Tts {
            state: TtsState::SentenceStart,
            text: Some(text),
            ..
        })) if text == "Hi there."
    ));
    assert!(matches!(&output[4], OutputEvent::Audio(packet) if packet.as_ref() == [2]));
    assert!(matches!(
        &output[5],
        OutputEvent::Text(ServerMessage::Tts(Tts {
            state: TtsState::SentenceStart,
            text: Some(text),
            ..
        })) if text == "Second answer!"
    ));
    assert!(matches!(&output[6], OutputEvent::Audio(packet) if packet.as_ref() == [2]));
    assert!(matches!(
        &output[7],
        OutputEvent::Text(ServerMessage::Tts(Tts {
            state: TtsState::Stop,
            ..
        }))
    ));
    assert_eq!(
        *synthesized.lock().expect("sentence recorder lock"),
        vec!["Hi there.", "Second answer!"]
    );

    orchestrator.disconnected(&connection).await;
}

#[tokio::test]
async fn cancel_command_waits_until_actor_cancels_the_running_stage() {
    let (started_tx, mut started_rx) = mpsc::unbounded_channel();
    let recognizer_dropped = Arc::new(AtomicBool::new(false));
    let recognizer_cancelled = Arc::new(AtomicBool::new(false));
    let services = VoiceServices::new(
        Arc::new(MockCodec),
        Arc::new(BlockingRecognizer {
            started: started_tx,
            dropped: Arc::clone(&recognizer_dropped),
            cancel_called: Arc::clone(&recognizer_cancelled),
        }),
        Arc::new(MockAgent {
            first_sentence_synthesized: None,
        }),
        Arc::new(MockSynthesizer {
            sentences: Arc::new(Mutex::new(Vec::new())),
            first_sentence_synthesized: None,
        }),
    );
    let orchestrator = VoiceOrchestrator::new(services, VoiceOrchestratorConfig::default())
        .expect("valid voice config");
    let connection = connection();
    let (event_tx, mut event_rx) = mpsc::unbounded_channel();
    orchestrator
        .start_session(&connection, Arc::new(MockOutput { events: event_tx }))
        .await
        .expect("start voice session");
    orchestrator
        .audio(&connection, Bytes::from_static(&[1, 2, 3]))
        .await
        .expect("route input audio");
    orchestrator
        .command(&connection, SessionCommand::DispatchAudio)
        .await
        .expect("dispatch utterance");
    time::timeout(Duration::from_secs(1), started_rx.recv())
        .await
        .expect("recognizer start timeout")
        .expect("recognizer start channel open");

    orchestrator
        .command(&connection, SessionCommand::CancelTurn)
        .await
        .expect("cancel active turn");
    time::timeout(Duration::from_secs(1), async {
        while !recognizer_dropped.load(Ordering::Acquire) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("recognizer future was not cancelled");
    assert!(recognizer_cancelled.load(Ordering::Acquire));
    assert!(event_rx.try_recv().is_err());

    orchestrator.disconnected(&connection).await;
}

#[tokio::test]
async fn cancel_during_tts_invokes_the_service_control_plane() {
    let (started_tx, mut started_rx) = mpsc::unbounded_channel();
    let cancel_called = Arc::new(AtomicBool::new(false));
    let services = VoiceServices::new(
        Arc::new(MockCodec),
        Arc::new(MockRecognizer),
        Arc::new(MockAgent {
            first_sentence_synthesized: None,
        }),
        Arc::new(BlockingSynthesizer {
            started: started_tx,
            cancel_called: Arc::clone(&cancel_called),
        }),
    );
    let orchestrator = VoiceOrchestrator::new(services, VoiceOrchestratorConfig::default())
        .expect("valid voice config");
    let connection = connection();
    let (event_tx, _event_rx) = mpsc::unbounded_channel();
    orchestrator
        .start_session(&connection, Arc::new(MockOutput { events: event_tx }))
        .await
        .expect("start voice session");
    orchestrator
        .audio(&connection, Bytes::from_static(&[1, 2, 3]))
        .await
        .expect("route input audio");
    orchestrator
        .command(&connection, SessionCommand::DispatchAudio)
        .await
        .expect("dispatch utterance");
    let context = time::timeout(Duration::from_secs(1), started_rx.recv())
        .await
        .expect("synthesizer start timeout")
        .expect("synthesizer start channel open");
    assert!(context.job_id.starts_with("tts:"));

    orchestrator
        .command(&connection, SessionCommand::CancelTurn)
        .await
        .expect("cancel active turn");
    time::timeout(Duration::from_secs(1), async {
        while !cancel_called.load(Ordering::Acquire) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("TTS service cancellation was not called");

    orchestrator.disconnected(&connection).await;
}
