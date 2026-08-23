use super::*;

#[test]
fn builds_warble_vad_query() {
    let url =
        build_url("ws://127.0.0.1:8005/vad", SileroVadConfig::default()).expect("valid VAD URL");
    assert!(url.contains("threshold=0.50"));
    assert!(url.contains("min_silence_ms=600"));
    assert!(url.contains("speech_pad_ms=30"));
    assert!(url.contains("min_speech_ms=250"));
}

#[test]
fn maps_only_known_silero_events() {
    assert_eq!(
        parse_event(r#"{"event":"speech_start","ms":10}"#),
        Some(VadEvent::SpeechStart)
    );
    assert_eq!(parse_event(r#"{"event":"noise"}"#), None);
}
