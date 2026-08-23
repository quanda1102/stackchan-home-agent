use std::time::Duration;

use async_trait::async_trait;
use reqwest::{Client, Url, header::HeaderValue, multipart};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::{
    observability::SERVICE_NAME,
    voice::{
        PcmAudio, SpeechCancellation, SpeechJobContext, SpeechRecognizer, SpeechRecognizerError,
        SpeechSynthesizer, SpeechSynthesizerError,
    },
};

const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const CANCEL_REQUEST_TIMEOUT: Duration = Duration::from_secs(1);
const CANCEL_NOT_FOUND_RETRIES: usize = 3;
const SESSION_ID_HEADER: &str = "x-agentrs-session-id";
const TURN_ID_HEADER: &str = "x-agentrs-turn-id";
const JOB_ID_HEADER: &str = "x-agentrs-job-id";

/// Whisper.cpp-compatible `/inference` multipart client.
#[derive(Debug, Clone)]
pub struct WhisperSpeechRecognizer {
    endpoint: Url,
    jobs_endpoint: Url,
    client: Client,
}

impl WhisperSpeechRecognizer {
    /// Creates a recognizer with warble's 30-second request timeout.
    pub fn new(endpoint: impl AsRef<str>) -> Result<Self, SpeechRecognizerError> {
        let endpoint = Url::parse(endpoint.as_ref())
            .map_err(|error| SpeechRecognizerError(error.to_string()))?;
        let jobs_endpoint = speech_jobs_endpoint(&endpoint)
            .map_err(|error| SpeechRecognizerError(error.to_string()))?;
        let client = Client::builder()
            .timeout(DEFAULT_REQUEST_TIMEOUT)
            .build()
            .map_err(|error| SpeechRecognizerError(error.to_string()))?;
        Ok(Self {
            endpoint,
            jobs_endpoint,
            client,
        })
    }
}

#[derive(Deserialize)]
struct WhisperResponse {
    text: String,
}

#[async_trait]
impl SpeechRecognizer for WhisperSpeechRecognizer {
    async fn transcribe(
        &self,
        context: SpeechJobContext,
        samples: Vec<i16>,
        sample_rate: u32,
        cancellation: CancellationToken,
    ) -> Result<String, SpeechRecognizerError> {
        let wav = encode_wav_mono16(&samples, sample_rate)
            .map_err(|error| SpeechRecognizerError(error.to_string()))?;
        let file = multipart::Part::bytes(wav)
            .file_name("audio.wav")
            .mime_str("audio/wav")
            .map_err(|error| SpeechRecognizerError(error.to_string()))?;
        let form = multipart::Form::new()
            .part("file", file)
            .text("model", "whisper-1")
            .text("response_format", "json");
        let response = tokio::select! {
            () = cancellation.cancelled() => {
                confirm_remote_cancellation(
                    &self.client,
                    &self.jobs_endpoint,
                    &context,
                    "voice.asr",
                    "asr.remote_cancel_completed",
                )
                .await
                .map_err(SpeechRecognizerError)?;
                return Err(SpeechRecognizerError("request cancelled".into()));
            }
            result = speech_request(self.client.post(self.endpoint.clone()), &context)
                .map_err(SpeechRecognizerError)?
                .multipart(form)
                .send() => {
                result.map_err(|error| SpeechRecognizerError(error.to_string()))?
            }
        };
        let response = response
            .error_for_status()
            .map_err(|error| SpeechRecognizerError(error.to_string()))?;
        let response = tokio::select! {
            biased;
            () = cancellation.cancelled() => {
                confirm_remote_cancellation(
                    &self.client,
                    &self.jobs_endpoint,
                    &context,
                    "voice.asr",
                    "asr.remote_cancel_completed",
                )
                .await
                .map_err(SpeechRecognizerError)?;
                return Err(SpeechRecognizerError("request cancelled".into()));
            }
            result = response.json::<WhisperResponse>() => {
                result.map_err(|error| SpeechRecognizerError(error.to_string()))?
            }
        };
        Ok(response.text.trim().to_owned())
    }

    async fn cancel(
        &self,
        context: SpeechJobContext,
    ) -> Result<SpeechCancellation, SpeechRecognizerError> {
        confirm_remote_cancellation(
            &self.client,
            &self.jobs_endpoint,
            &context,
            "voice.asr",
            "asr.remote_cancel_completed",
        )
        .await
        .map_err(SpeechRecognizerError)?;
        Ok(SpeechCancellation::ResourceReclaimed)
    }
}

/// Piper-shim `/v1/audio/speech` client returning parsed mono PCM.
#[derive(Debug, Clone)]
pub struct PiperSpeechSynthesizer {
    endpoint: Url,
    jobs_endpoint: Url,
    voice: Option<String>,
    client: Client,
}

impl PiperSpeechSynthesizer {
    /// Creates a synthesizer. An empty voice lets the shim select its default.
    pub fn new(
        endpoint: impl AsRef<str>,
        voice: Option<String>,
    ) -> Result<Self, SpeechSynthesizerError> {
        let endpoint = Url::parse(endpoint.as_ref())
            .map_err(|error| SpeechSynthesizerError(error.to_string()))?;
        let jobs_endpoint = speech_jobs_endpoint(&endpoint)
            .map_err(|error| SpeechSynthesizerError(error.to_string()))?;
        let client = Client::builder()
            .timeout(DEFAULT_REQUEST_TIMEOUT)
            .build()
            .map_err(|error| SpeechSynthesizerError(error.to_string()))?;
        Ok(Self {
            endpoint,
            jobs_endpoint,
            voice: voice.filter(|voice| !voice.is_empty()),
            client,
        })
    }
}

#[derive(Deserialize)]
struct SpeechCancellationResponse {
    state: String,
    resource_reclaimed: bool,
    cancel_latency_ms: Option<u64>,
    worker_generation: Option<u64>,
}

#[derive(Serialize)]
struct PiperRequest<'a> {
    input: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    voice: Option<&'a str>,
}

#[async_trait]
impl SpeechSynthesizer for PiperSpeechSynthesizer {
    async fn synthesize(
        &self,
        context: SpeechJobContext,
        sentence: String,
        cancellation: CancellationToken,
    ) -> Result<PcmAudio, SpeechSynthesizerError> {
        if cancellation.is_cancelled() {
            return Err(SpeechSynthesizerError("request cancelled".into()));
        }
        let request = PiperRequest {
            input: &sentence,
            voice: self.voice.as_deref(),
        };
        let response = tokio::select! {
            () = cancellation.cancelled() => {
                self.cancel_job(&context).await?;
                return Err(SpeechSynthesizerError("request cancelled".into()));
            }
            result = speech_request(self.client.post(self.endpoint.clone()), &context)
                .map_err(SpeechSynthesizerError)?
                .json(&request)
                .send() => {
                result.map_err(|error| SpeechSynthesizerError(error.to_string()))?
            }
        };
        let response = response
            .error_for_status()
            .map_err(|error| SpeechSynthesizerError(error.to_string()))?;
        let bytes = tokio::select! {
            biased;
            () = cancellation.cancelled() => {
                self.cancel_job(&context).await?;
                return Err(SpeechSynthesizerError("request cancelled".into()));
            }
            result = response.bytes() => {
                result.map_err(|error| SpeechSynthesizerError(error.to_string()))?
            }
        };
        let (samples, sample_rate) =
            decode_wav_mono16(&bytes).map_err(|error| SpeechSynthesizerError(error.to_string()))?;
        PcmAudio::new(samples, sample_rate)
            .map_err(|error| SpeechSynthesizerError(error.to_string()))
    }

    async fn cancel(
        &self,
        context: SpeechJobContext,
    ) -> Result<SpeechCancellation, SpeechSynthesizerError> {
        self.cancel_job(&context).await?;
        Ok(SpeechCancellation::ResourceReclaimed)
    }
}

impl PiperSpeechSynthesizer {
    async fn cancel_job(&self, context: &SpeechJobContext) -> Result<(), SpeechSynthesizerError> {
        confirm_remote_cancellation(
            &self.client,
            &self.jobs_endpoint,
            context,
            "voice.tts",
            "tts.remote_cancel_completed",
        )
        .await
        .map_err(SpeechSynthesizerError)
    }
}

async fn confirm_remote_cancellation(
    client: &Client,
    jobs_endpoint: &Url,
    context: &SpeechJobContext,
    component: &'static str,
    event: &'static str,
) -> Result<(), String> {
    let mut endpoint = jobs_endpoint.clone();
    endpoint
        .path_segments_mut()
        .map_err(|_| "speech jobs URL cannot be a base".to_owned())?
        .push(&context.job_id);
    let started = std::time::Instant::now();
    let mut last_error = None;
    for attempt in 0..=CANCEL_NOT_FOUND_RETRIES {
        let response = time_limited_delete(client, endpoint.clone()).await;
        match response {
            Ok(response)
                if response.status() == reqwest::StatusCode::NOT_FOUND
                    && attempt < CANCEL_NOT_FOUND_RETRIES =>
            {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            Ok(response) => {
                let response = response
                    .error_for_status()
                    .map_err(|error| error.to_string())?
                    .json::<SpeechCancellationResponse>()
                    .await
                    .map_err(|error| error.to_string())?;
                if response.state != "cancelled" || !response.resource_reclaimed {
                    return Err(format!(
                        "speech cancellation did not reclaim its worker: state={}, reclaimed={}",
                        response.state, response.resource_reclaimed
                    ));
                }
                tracing::info!(
                    service = SERVICE_NAME,
                    component,
                    event,
                    outcome = "cancelled",
                    session_id = %context.session_id,
                    turn_id = %context.turn_id,
                    job_id = %context.job_id,
                    resource_reclaimed = true,
                    cancel_latency_ms = response.cancel_latency_ms,
                    worker_generation = response.worker_generation,
                    acknowledgement_latency_ms = started.elapsed().as_millis() as u64,
                    "speech supervisor confirmed worker reclamation"
                );
                return Ok(());
            }
            Err(error) => last_error = Some(error),
        }
    }
    Err(format!(
        "request cancelled; speech cancellation unconfirmed: {}",
        last_error.unwrap_or_else(|| "job was not registered".into())
    ))
}

async fn time_limited_delete(client: &Client, endpoint: Url) -> Result<reqwest::Response, String> {
    tokio::time::timeout(CANCEL_REQUEST_TIMEOUT, client.delete(endpoint).send())
        .await
        .map_err(|_| "speech cancellation acknowledgement timed out".to_owned())?
        .map_err(|error| error.to_string())
}

fn speech_jobs_endpoint(endpoint: &Url) -> Result<Url, &'static str> {
    let mut jobs = endpoint.clone();
    jobs.set_query(None);
    jobs.set_fragment(None);
    jobs.path_segments_mut()
        .map_err(|_| "speech URL cannot be a base")?
        .clear()
        .extend(["v1", "jobs"]);
    Ok(jobs)
}

fn speech_request(
    request: reqwest::RequestBuilder,
    context: &SpeechJobContext,
) -> Result<reqwest::RequestBuilder, String> {
    let session_id = HeaderValue::from_str(&context.session_id)
        .map_err(|error| format!("invalid speech session ID header: {error}"))?;
    let turn_id = HeaderValue::from_str(&context.turn_id)
        .map_err(|error| format!("invalid speech turn ID header: {error}"))?;
    let job_id = HeaderValue::from_str(&context.job_id)
        .map_err(|error| format!("invalid speech job ID header: {error}"))?;
    Ok(request
        .header(SESSION_ID_HEADER, session_id)
        .header(TURN_ID_HEADER, turn_id)
        .header(JOB_ID_HEADER, job_id))
}

fn encode_wav_mono16(samples: &[i16], sample_rate: u32) -> Result<Vec<u8>, WavError> {
    if sample_rate == 0 {
        return Err(WavError::InvalidFormat("sample rate is zero"));
    }
    let data_len = samples
        .len()
        .checked_mul(2)
        .and_then(|length| u32::try_from(length).ok())
        .ok_or(WavError::TooLarge)?;
    let riff_len = 36_u32.checked_add(data_len).ok_or(WavError::TooLarge)?;
    let byte_rate = sample_rate.checked_mul(2).ok_or(WavError::TooLarge)?;
    let mut wav = Vec::with_capacity(44 + data_len as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_len.to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.extend(samples.iter().flat_map(|sample| sample.to_le_bytes()));
    Ok(wav)
}

fn decode_wav_mono16(wav: &[u8]) -> Result<(Vec<i16>, u32), WavError> {
    if wav.len() < 12 || &wav[..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err(WavError::InvalidFormat("missing RIFF/WAVE header"));
    }
    let mut offset = 12;
    let mut format = None;
    let mut data = None;
    while offset + 8 <= wav.len() {
        let id = &wav[offset..offset + 4];
        let size = read_u32(wav, offset + 4)? as usize;
        let start = offset + 8;
        let end = start.checked_add(size).ok_or(WavError::TooLarge)?;
        if end > wav.len() {
            return Err(WavError::InvalidFormat("truncated WAV chunk"));
        }
        if id == b"fmt " {
            if size < 16 {
                return Err(WavError::InvalidFormat("short fmt chunk"));
            }
            format = Some((
                read_u16(wav, start)?,
                read_u16(wav, start + 2)?,
                read_u32(wav, start + 4)?,
                read_u16(wav, start + 14)?,
            ));
        } else if id == b"data" {
            data = Some(&wav[start..end]);
        }
        offset = end + (size % 2);
    }
    let (encoding, channels, sample_rate, bits) =
        format.ok_or(WavError::InvalidFormat("missing fmt chunk"))?;
    if encoding != 1 || channels != 1 || bits != 16 || sample_rate == 0 {
        return Err(WavError::InvalidFormat("expected mono PCM16 WAV"));
    }
    let data = data.ok_or(WavError::InvalidFormat("missing data chunk"))?;
    if data.len() % 2 != 0 {
        return Err(WavError::InvalidFormat("odd PCM byte count"));
    }
    Ok((
        data.chunks_exact(2)
            .map(|sample| i16::from_le_bytes([sample[0], sample[1]]))
            .collect(),
        sample_rate,
    ))
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, WavError> {
    let value = bytes
        .get(offset..offset + 2)
        .ok_or(WavError::InvalidFormat("truncated integer"))?;
    Ok(u16::from_le_bytes([value[0], value[1]]))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, WavError> {
    let value = bytes
        .get(offset..offset + 4)
        .ok_or(WavError::InvalidFormat("truncated integer"))?;
    Ok(u32::from_le_bytes([value[0], value[1], value[2], value[3]]))
}

#[derive(Debug, thiserror::Error)]
enum WavError {
    #[error("invalid WAV: {0}")]
    InvalidFormat(&'static str),
    #[error("WAV is too large")]
    TooLarge,
}

#[cfg(test)]
mod tests;
