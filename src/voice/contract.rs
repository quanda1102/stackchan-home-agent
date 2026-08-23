use async_trait::async_trait;
use bytes::Bytes;
use thiserror::Error;
use tokio_util::sync::CancellationToken;

/// Correlation identity carried across the voice orchestrator and speech services.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeechJobContext {
    pub session_id: String,
    pub turn_id: String,
    pub job_id: String,
}

impl SpeechJobContext {
    /// Creates the single recognition job belonging to a turn.
    pub fn recognition(session_id: impl Into<String>, turn_id: impl Into<String>) -> Self {
        let session_id = session_id.into();
        let turn_id = turn_id.into();
        let job_id = format!("asr:{turn_id}");
        Self {
            session_id,
            turn_id,
            job_id,
        }
    }

    /// Creates one indexed synthesis job belonging to a turn.
    pub fn synthesis(
        session_id: impl Into<String>,
        turn_id: impl Into<String>,
        sentence_index: usize,
    ) -> Self {
        let session_id = session_id.into();
        let turn_id = turn_id.into();
        let job_id = format!("tts:{turn_id}:{sentence_index}");
        Self {
            session_id,
            turn_id,
            job_id,
        }
    }
}

/// Owned mono PCM returned by speech synthesis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcmAudio {
    pub samples: Vec<i16>,
    pub sample_rate: u32,
}

impl PcmAudio {
    /// Creates a mono PCM buffer with an explicit sample rate.
    pub fn new(samples: Vec<i16>, sample_rate: u32) -> Result<Self, AudioCodecError> {
        if sample_rate == 0 {
            return Err(AudioCodecError::InvalidSampleRate);
        }
        Ok(Self {
            samples,
            sample_rate,
        })
    }
}

/// Stateful decoder for raw protocol-v1 Opus packets.
pub trait OpusDecoder: Send {
    /// Decodes one packet into 16 kHz mono PCM.
    fn decode(&mut self, packet: &[u8]) -> Result<Vec<i16>, AudioCodecError>;

    /// Resets codec state at `listen.start`.
    fn reset(&mut self) -> Result<(), AudioCodecError> {
        Ok(())
    }
}

/// Stateful encoder for downstream 24 kHz/60 ms Opus packets.
pub trait OpusEncoder: Send {
    /// Resamples if needed, frames, and encodes an owned PCM utterance.
    fn encode(
        &mut self,
        audio: PcmAudio,
        output_sample_rate: u32,
        frame_duration_ms: u32,
    ) -> Result<Vec<Bytes>, AudioCodecError>;
}

/// Creates independent codec state for each device session and output turn.
pub trait AudioCodecFactory: Send + Sync {
    fn decoder(&self) -> Result<Box<dyn OpusDecoder>, AudioCodecError>;
    fn encoder(&self) -> Result<Box<dyn OpusEncoder>, AudioCodecError>;
}

/// Streaming voice-activity transition observed from decoded upstream PCM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadEvent {
    SpeechStart,
    SpeechEnd,
}

/// Per-session streaming VAD with events independent of input frame timing.
#[async_trait]
pub trait VoiceActivityDetector: Send + Sync {
    /// Queues one PCM frame without waiting for a speech transition.
    async fn feed(&self, samples: &[i16], sample_rate: u32) -> Result<(), VadError>;

    /// Waits for the next transition emitted independently by the detector.
    async fn next_event(&self) -> Result<VadEvent, VadError>;

    /// Starts a fresh utterance and clears prior detector state.
    async fn reset(&self) -> Result<(), VadError> {
        Ok(())
    }
}

/// Creates isolated VAD state for each connected device.
pub trait VoiceActivityDetectorFactory: Send + Sync {
    fn detector(&self) -> Result<std::sync::Arc<dyn VoiceActivityDetector>, VadError>;
}

/// Turns one complete upstream PCM utterance into text.
#[async_trait]
pub trait SpeechRecognizer: Send + Sync {
    async fn transcribe(
        &self,
        context: SpeechJobContext,
        samples: Vec<i16>,
        sample_rate: u32,
        cancellation: CancellationToken,
    ) -> Result<String, SpeechRecognizerError>;

    /// Requests service-side cancellation after the recognition future is dropped.
    async fn cancel(
        &self,
        _context: SpeechJobContext,
    ) -> Result<SpeechCancellation, SpeechRecognizerError> {
        Ok(SpeechCancellation::Unconfirmed)
    }
}

/// Synthesizes one display/TTS sentence into mono PCM.
#[async_trait]
pub trait SpeechSynthesizer: Send + Sync {
    async fn synthesize(
        &self,
        context: SpeechJobContext,
        sentence: String,
        cancellation: CancellationToken,
    ) -> Result<PcmAudio, SpeechSynthesizerError>;

    /// Requests service-side cancellation after the synthesis future is dropped.
    async fn cancel(
        &self,
        _context: SpeechJobContext,
    ) -> Result<SpeechCancellation, SpeechSynthesizerError> {
        Ok(SpeechCancellation::Unconfirmed)
    }
}

/// Evidence returned by a speech service cancellation control plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechCancellation {
    Unconfirmed,
    ResourceReclaimed,
}

/// Codec boundary failure.
#[derive(Debug, Error)]
pub enum AudioCodecError {
    #[error("audio sample rate must be greater than zero")]
    InvalidSampleRate,
    #[error("audio codec failed: {0}")]
    Backend(String),
}

/// Voice-activity detector failure.
#[derive(Debug, Error)]
#[error("voice activity detector failed: {0}")]
pub struct VadError(pub String);

/// Speech recognition failure.
#[derive(Debug, Error)]
#[error("speech recognition failed: {0}")]
pub struct SpeechRecognizerError(pub String);

/// Speech synthesis failure.
#[derive(Debug, Error)]
#[error("speech synthesis failed: {0}")]
pub struct SpeechSynthesizerError(pub String);
