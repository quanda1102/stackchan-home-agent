use serde::{Deserialize, Serialize};

/// Token
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u64,

    pub completion_tokens: u64,

    pub total_tokens: u64,
}

pub(crate) mod estimator {
    use super::Usage;

    pub fn estimate_usage(messages_text: &Option<String>, completion_chars: usize) -> Usage {
        let prompt_tokens = messages_text
            .as_ref()
            .map(|t| (t.len() / 2) as u64)
            .unwrap_or(0);
        let completion_tokens = completion_chars as u64;
        Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        }
    }
}
