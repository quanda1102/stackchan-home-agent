use crate::transport::xiaozhi::Emotion;

const MIN_FIRST_CHUNK_LEN: usize = 4;
const MIN_COMMA_CHUNK_LEN: usize = 8;

pub(crate) fn extract_emotion(text: &str) -> (Emotion, &str) {
    let trimmed = text.trim_start();
    let Some(close) = trimmed.find(']') else {
        return (Emotion::Neutral, text);
    };
    if !trimmed.starts_with('[') {
        return (Emotion::Neutral, text);
    }
    let emotion = match &trimmed[1..close] {
        "neutral" => Emotion::Neutral,
        "happy" => Emotion::Happy,
        "laughing" => Emotion::Laughing,
        "angry" => Emotion::Angry,
        "sad" => Emotion::Sad,
        "crying" => Emotion::Crying,
        "doubtful" => Emotion::Doubtful,
        _ => return (Emotion::Neutral, text),
    };
    (emotion, trimmed[close + 1..].trim_start())
}

#[cfg(test)]
pub(crate) fn split_sentences(text: &str) -> Vec<String> {
    let mut splitter = SentenceAccumulator::default();
    let mut output = splitter.feed(text);
    output.extend(splitter.flush());
    output
}

#[derive(Default)]
pub(crate) struct SentenceAccumulator {
    buffer: String,
}

impl SentenceAccumulator {
    pub(crate) fn feed(&mut self, text: &str) -> Vec<String> {
        self.buffer.push_str(text);
        self.extract(false)
    }

    pub(crate) fn flush(&mut self) -> Vec<String> {
        self.extract(true)
    }

    fn extract(&mut self, flushing: bool) -> Vec<String> {
        let text = self.buffer.as_str();
        let mut output = Vec::new();
        let mut start = 0;
        let chars = text.char_indices().collect::<Vec<_>>();
        let mut index = 0;
        while index < chars.len() {
            let (_, character) = chars[index];
            let strong = matches!(character, '.' | '!' | '?' | ':' | '\n');
            let weak = character == ',';
            if !strong && !weak {
                index += 1;
                continue;
            }
            if character == '.'
                && index > 0
                && index + 1 < chars.len()
                && chars[index - 1].1.is_ascii_digit()
                && chars[index + 1].1.is_ascii_digit()
            {
                index += 1;
                continue;
            }
            let mut end_index = index + 1;
            if strong {
                while end_index < chars.len() && matches!(chars[end_index].1, '.' | '!' | '?') {
                    end_index += 1;
                }
            }
            let end = chars
                .get(end_index)
                .map_or(text.len(), |(position, _)| *position);
            let piece = text[start..end].trim();
            let minimum = if weak {
                MIN_COMMA_CHUNK_LEN
            } else {
                MIN_FIRST_CHUNK_LEN
            };
            if flushing || piece.chars().count() >= minimum {
                output.push(piece.to_owned());
                start = end;
            }
            index = end_index;
        }
        let remaining = text[start..].trim();
        if !remaining.is_empty() && flushing {
            output.push(remaining.to_owned());
            start = text.len();
        }
        if start > 0 {
            self.buffer.drain(..start);
        }
        output
    }
}

#[derive(Default)]
pub(crate) struct EmotionAccumulator {
    buffer: String,
    decided: bool,
}

impl EmotionAccumulator {
    pub(crate) fn feed(&mut self, delta: &str) -> (Option<Emotion>, String) {
        if self.decided {
            return (None, delta.to_owned());
        }
        self.buffer.push_str(delta);
        let trimmed = self.buffer.trim_start();
        if trimmed.is_empty() {
            return (None, String::new());
        }
        if !trimmed.starts_with('[') || trimmed.contains(']') || self.buffer.len() > 80 {
            return self.decide();
        }
        (None, String::new())
    }

    pub(crate) fn flush(&mut self) -> (Option<Emotion>, String) {
        if self.decided {
            (None, String::new())
        } else {
            self.decide()
        }
    }

    fn decide(&mut self) -> (Option<Emotion>, String) {
        self.decided = true;
        let buffered = std::mem::take(&mut self.buffer);
        let (emotion, text) = extract_emotion(&buffered);
        (Some(emotion), text.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_only_firmware_supported_emotions() {
        assert_eq!(extract_emotion(" [happy] Hello"), (Emotion::Happy, "Hello"));
        assert_eq!(
            extract_emotion("[sleepy] Hello"),
            (Emotion::Neutral, "[sleepy] Hello")
        );
    }

    #[test]
    fn splits_punctuation_but_not_decimal_points() {
        assert_eq!(
            split_sentences("Value 3.14 is fine. Next, please!"),
            vec!["Value 3.14 is fine.", "Next, please!"]
        );
    }

    #[test]
    fn incrementally_extracts_emotion_and_complete_sentences() {
        let mut emotion = EmotionAccumulator::default();
        assert_eq!(emotion.feed("[hap"), (None, String::new()));
        assert_eq!(
            emotion.feed("py] Hello. Next"),
            (Some(Emotion::Happy), "Hello. Next".into())
        );
        let mut sentences = SentenceAccumulator::default();
        assert_eq!(sentences.feed("Hello. Next"), vec!["Hello."]);
        assert!(sentences.feed(" answer").is_empty());
        assert_eq!(sentences.flush(), vec!["Next answer"]);
    }
}
