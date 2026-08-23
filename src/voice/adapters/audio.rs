use bytes::Bytes;
use opus::{Application, Bitrate, Channels, Decoder, Encoder};

use crate::{
    transport::xiaozhi::{AUDIO_FRAME_MS, DOWNSTREAM_SAMPLE_HZ, UPSTREAM_SAMPLE_HZ},
    voice::{AudioCodecError, AudioCodecFactory, OpusDecoder, OpusEncoder, PcmAudio},
};

const OPUS_PACKET_BUFFER_BYTES: usize = 4_000;

/// Libopus-backed codec factory for Xiaozhi protocol-v1 audio.
#[derive(Debug, Default)]
pub struct LibOpusCodec;

impl AudioCodecFactory for LibOpusCodec {
    fn decoder(&self) -> Result<Box<dyn OpusDecoder>, AudioCodecError> {
        let decoder = Decoder::new(UPSTREAM_SAMPLE_HZ, Channels::Mono)
            .map_err(|error| AudioCodecError::Backend(error.to_string()))?;
        Ok(Box::new(LibOpusDecoder {
            decoder,
            scratch: vec![0; samples_per_frame(UPSTREAM_SAMPLE_HZ, AUDIO_FRAME_MS) * 4],
        }))
    }

    fn encoder(&self) -> Result<Box<dyn OpusEncoder>, AudioCodecError> {
        let mut encoder = Encoder::new(DOWNSTREAM_SAMPLE_HZ, Channels::Mono, Application::Voip)
            .map_err(|error| AudioCodecError::Backend(error.to_string()))?;
        encoder
            .set_bitrate(Bitrate::Bits(24_000))
            .map_err(|error| AudioCodecError::Backend(error.to_string()))?;
        encoder
            .set_complexity(8)
            .map_err(|error| AudioCodecError::Backend(error.to_string()))?;
        Ok(Box::new(LibOpusEncoder { encoder }))
    }
}

struct LibOpusDecoder {
    decoder: Decoder,
    scratch: Vec<i16>,
}

impl OpusDecoder for LibOpusDecoder {
    fn decode(&mut self, packet: &[u8]) -> Result<Vec<i16>, AudioCodecError> {
        let decoded = self
            .decoder
            .decode(packet, &mut self.scratch, false)
            .map_err(|error| AudioCodecError::Backend(error.to_string()))?;
        Ok(self.scratch[..decoded].to_vec())
    }

    fn reset(&mut self) -> Result<(), AudioCodecError> {
        self.decoder
            .reset_state()
            .map_err(|error| AudioCodecError::Backend(error.to_string()))
    }
}

struct LibOpusEncoder {
    encoder: Encoder,
}

impl OpusEncoder for LibOpusEncoder {
    fn encode(
        &mut self,
        audio: PcmAudio,
        output_sample_rate: u32,
        frame_duration_ms: u32,
    ) -> Result<Vec<Bytes>, AudioCodecError> {
        if output_sample_rate != DOWNSTREAM_SAMPLE_HZ || frame_duration_ms != AUDIO_FRAME_MS {
            return Err(AudioCodecError::Backend(format!(
                "Xiaozhi output must be {DOWNSTREAM_SAMPLE_HZ} Hz/{AUDIO_FRAME_MS} ms"
            )));
        }
        let samples = resample_mono(&audio.samples, audio.sample_rate, output_sample_rate)?;
        let frame_samples = samples_per_frame(output_sample_rate, frame_duration_ms);
        if frame_samples == 0 {
            return Err(AudioCodecError::InvalidSampleRate);
        }
        samples
            .chunks_exact(frame_samples)
            .map(|frame| {
                self.encoder
                    .encode_vec(frame, OPUS_PACKET_BUFFER_BYTES)
                    .map(Bytes::from)
                    .map_err(|error| AudioCodecError::Backend(error.to_string()))
            })
            .collect()
    }
}

fn samples_per_frame(sample_rate: u32, frame_duration_ms: u32) -> usize {
    (sample_rate as usize).saturating_mul(frame_duration_ms as usize) / 1_000
}

fn resample_mono(
    samples: &[i16],
    source_rate: u32,
    target_rate: u32,
) -> Result<Vec<i16>, AudioCodecError> {
    if source_rate == 0 || target_rate == 0 {
        return Err(AudioCodecError::InvalidSampleRate);
    }
    if source_rate == target_rate || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let output_len = samples
        .len()
        .saturating_mul(target_rate as usize)
        .checked_div(source_rate as usize)
        .ok_or(AudioCodecError::InvalidSampleRate)?;
    let ratio = f64::from(source_rate) / f64::from(target_rate);
    Ok((0..output_len)
        .map(|index| {
            let source = index as f64 * ratio;
            let left = source.floor() as usize;
            let fraction = source - left as f64;
            let a = f64::from(samples[left.min(samples.len() - 1)]);
            let b = f64::from(samples[(left + 1).min(samples.len() - 1)]);
            (a + (b - a) * fraction).clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resamples_piper_rate_to_device_rate() {
        let input = (0..22_050).map(|value| value as i16).collect::<Vec<_>>();
        let output = resample_mono(&input, 22_050, 24_000).expect("valid rates");
        assert_eq!(output.len(), 24_000);
    }

    #[test]
    fn opus_round_trip_uses_xiaozhi_frame_sizes() {
        let codec = LibOpusCodec;
        let mut encoder = codec.encoder().expect("libopus encoder");
        let mut decoder = codec.decoder().expect("libopus decoder");
        let audio = PcmAudio::new(vec![100; 1_440], DOWNSTREAM_SAMPLE_HZ).expect("valid PCM");
        let packets = encoder
            .encode(audio, DOWNSTREAM_SAMPLE_HZ, AUDIO_FRAME_MS)
            .expect("encode frame");
        assert_eq!(packets.len(), 1);

        // Upstream and downstream rates differ, so verify decoding with an
        // upstream encoder rather than feeding the 24 kHz packet above.
        let mut upstream = Encoder::new(UPSTREAM_SAMPLE_HZ, Channels::Mono, Application::Voip)
            .expect("upstream test encoder");
        let packet = upstream
            .encode_vec(&vec![100; 960], OPUS_PACKET_BUFFER_BYTES)
            .expect("encode upstream frame");
        let decoded = decoder.decode(&packet).expect("decode upstream frame");
        assert_eq!(decoded.len(), 960);
    }
}
