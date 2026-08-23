use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
pub struct SpeechRequest {
    #[serde(default)]
    pub input: String,
    pub voice: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Queued,
    Running,
    Cancelling,
    Cancelled,
    Completed,
    Failed,
}

impl JobState {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Cancelled | Self::Completed | Self::Failed)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct JobResponse {
    pub job_id: String,
    pub session_id: String,
    pub turn_id: String,
    pub state: JobState,
    pub resource_reclaimed: bool,
    pub cancel_latency_ms: Option<u64>,
    pub worker_generation: Option<u64>,
    pub error: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct WorkerEvent {
    pub event: String,
    pub output_path: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct WorkerCommand<'a> {
    pub command: &'static str,
    pub text: &'a str,
    pub voice: &'a str,
    pub output_path: &'a str,
}

#[cfg(test)]
mod tests {
    use super::{JobResponse, JobState};

    #[test]
    fn only_terminal_states_are_immutable() {
        assert!(!JobState::Queued.is_terminal());
        assert!(!JobState::Running.is_terminal());
        assert!(!JobState::Cancelling.is_terminal());
        assert!(JobState::Cancelled.is_terminal());
        assert!(JobState::Completed.is_terminal());
        assert!(JobState::Failed.is_terminal());
    }

    #[test]
    fn terminal_response_uses_stable_wire_names() {
        let response = JobResponse {
            job_id: "tts:turn:1".into(),
            session_id: "session".into(),
            turn_id: "turn".into(),
            state: JobState::Cancelled,
            resource_reclaimed: true,
            cancel_latency_ms: Some(12),
            worker_generation: Some(3),
            error: None,
        };
        let json = serde_json::to_value(response).expect("serialize job response");
        assert_eq!(json["state"], "cancelled");
        assert_eq!(json["resource_reclaimed"], true);
        assert_eq!(json["worker_generation"], 3);
    }
}
