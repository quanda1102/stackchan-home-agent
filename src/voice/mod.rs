//! Voice orchestration between device transport and the agent runtime.

pub mod adapters;
mod agent;
mod contract;
mod orchestrator;
mod text;

pub use agent::{AgentVoiceBackend, VoiceAgent, VoiceAgentError, VoiceAgentEvent};
pub use contract::{
    AudioCodecError, AudioCodecFactory, OpusDecoder, OpusEncoder, PcmAudio, SpeechCancellation,
    SpeechJobContext, SpeechRecognizer, SpeechRecognizerError, SpeechSynthesizer,
    SpeechSynthesizerError, VadError, VadEvent, VoiceActivityDetector,
    VoiceActivityDetectorFactory,
};
pub use orchestrator::{
    VoiceOrchestrator, VoiceOrchestratorConfig, VoiceOrchestratorError, VoiceServices,
};
