use std::{env, str::FromStr};

use thiserror::Error;
use tracing_subscriber::{EnvFilter, layer::SubscriberExt, util::SubscriberInitExt};

pub const SERVICE_NAME: &str = "agentrs";
const DEFAULT_LOG_FILTER: &str = "agentrs=info,rmcp=warn";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogFormat {
    Json,
    Pretty,
}

impl FromStr for LogFormat {
    type Err = LoggingError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "json" => Ok(Self::Json),
            "pretty" => Ok(Self::Pretty),
            _ => Err(LoggingError::InvalidFormat(value.to_owned())),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoggingConfig {
    pub format: LogFormat,
    pub filter: String,
}

impl LoggingConfig {
    pub fn from_env() -> Result<Self, LoggingError> {
        let format = env::var("AGENTRS_LOG_FORMAT")
            .unwrap_or_else(|_| "pretty".into())
            .parse()?;
        let filter = env::var("AGENTRS_LOG_LEVEL")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_LOG_FILTER.into());
        Ok(Self { format, filter })
    }
}

pub fn init(config: &LoggingConfig) -> Result<(), LoggingError> {
    let filter = EnvFilter::try_new(&config.filter)?;
    match config.format {
        LogFormat::Json => tracing_subscriber::registry()
            .with(filter)
            .with(
                tracing_subscriber::fmt::layer()
                    .json()
                    .flatten_event(true)
                    .with_current_span(true)
                    .with_span_list(false),
            )
            .try_init()?,
        LogFormat::Pretty => tracing_subscriber::registry()
            .with(filter)
            .with(tracing_subscriber::fmt::layer().pretty())
            .try_init()?,
    }
    Ok(())
}

#[derive(Debug, Error)]
pub enum LoggingError {
    #[error("AGENTRS_LOG_FORMAT must be `json` or `pretty`, received {0:?}")]
    InvalidFormat(String),
    #[error("invalid AGENTRS_LOG_LEVEL filter: {0}")]
    InvalidFilter(#[from] tracing_subscriber::filter::ParseError),
    #[error("failed to install tracing subscriber: {0}")]
    Install(#[from] tracing_subscriber::util::TryInitError),
}

#[cfg(test)]
mod tests {
    use super::LogFormat;

    #[test]
    fn validates_log_format() {
        assert!(matches!("json".parse(), Ok(LogFormat::Json)));
        assert!(matches!("PRETTY".parse(), Ok(LogFormat::Pretty)));
        assert!("text".parse::<LogFormat>().is_err());
    }
}
