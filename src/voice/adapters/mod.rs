//! Concrete local-service adapters matching warble's deployed interfaces.

mod audio;
mod speech;
mod vad;

pub use audio::LibOpusCodec;
pub use speech::{PiperSpeechSynthesizer, WhisperSpeechRecognizer};
pub use vad::{SileroVadConfig, SileroVadFactory};
