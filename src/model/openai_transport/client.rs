//! OpenAI-compatible HTTP client and configuration builder.

use super::chat::Chat;
use reqwest::Client;
use std::time::Duration;

/// Low-level client for OpenAI-compatible endpoints.
///
/// # Example
///
/// ```rust
/// use agentrs::model::openai_transport::OpenAiTransportClient;
///
/// let client = OpenAiTransportClient::new("http://localhost:8000/v1");
/// let client = OpenAiTransportClient::new("http://localhost:8000/v1").with_api_key("sk-xxx");
/// ```
pub struct OpenAiTransportClient {
    http: Client,
    base_url: String,
    api_key: Option<String>,

    /// Chat Completions API entry point.
    pub chat: Chat,
}

impl OpenAiTransportClient {
    /// Creates a client using the default request timeout.
    ///
    /// `base_url` is an OpenAI-compatible API root such as `http://localhost:8000/v1`.
    pub fn new(base_url: impl Into<String>) -> Self {
        let base_url = base_url.into().trim_end_matches('/').to_string();
        let http = Client::new();

        Self {
            chat: Chat::new(http.clone(), base_url.clone(), None),
            http,
            base_url,
            api_key: None,
        }
    }

    /// Sets the bearer token.
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self.chat = Chat::new(
            self.http.clone(),
            self.base_url.clone(),
            self.api_key.clone(),
        );
        self
    }

    /// Rebuilds the HTTP client with a timeout in seconds.
    pub fn timeout_secs(mut self, secs: u64) -> Self {
        let http = Client::builder()
            .timeout(Duration::from_secs(secs))
            .build()
            .unwrap_or_else(|_| Client::new());

        self.http = http;
        self.chat = Chat::new(
            self.http.clone(),
            self.base_url.clone(),
            self.api_key.clone(),
        );
        self
    }

    /// Returns the normalized base URL.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Returns the configured API key.
    pub fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }

    /// Starts a client builder.
    ///
    /// ```rust
    /// use agentrs::model::openai_transport::OpenAiTransportClient;
    ///
    /// let client = OpenAiTransportClient::builder()
    ///     .base_url("http://localhost:8000/v1")
    ///     .api_key("sk-xxx")
    ///     .timeout_secs(120)
    ///     .build();
    /// ```
    pub fn builder() -> OpenAiTransportClientBuilder {
        OpenAiTransportClientBuilder::default()
    }
}

impl Default for OpenAiTransportClient {
    fn default() -> Self {
        Self::new("http://localhost:8000/v1")
    }
}

// ============================================================================
// Builder
// ============================================================================

/// Builder for [`OpenAiTransportClient`].
pub struct OpenAiTransportClientBuilder {
    base_url: String,
    api_key: Option<String>,
    timeout_secs: Option<u64>,
}

impl Default for OpenAiTransportClientBuilder {
    fn default() -> Self {
        Self {
            base_url: "http://localhost:8000/v1".to_string(),
            api_key: None,
            timeout_secs: None,
        }
    }
}

impl OpenAiTransportClientBuilder {
    /// Sets the API base URL.
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// Sets the bearer token.
    pub fn api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Sets the request timeout in seconds.
    pub fn timeout_secs(mut self, secs: u64) -> Self {
        self.timeout_secs = Some(secs);
        self
    }

    /// Builds the configured client.
    pub fn build(self) -> OpenAiTransportClient {
        let base_url = self.base_url.trim_end_matches('/').to_string();

        let http = if let Some(secs) = self.timeout_secs {
            Client::builder()
                .timeout(Duration::from_secs(secs))
                .build()
                .unwrap_or_else(|_| Client::new())
        } else {
            Client::new()
        };

        OpenAiTransportClient {
            chat: Chat::new(http.clone(), base_url.clone(), self.api_key.clone()),
            http,
            base_url,
            api_key: self.api_key,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_client() {
        let client = OpenAiTransportClient::new("http://localhost:8000/v1");
        assert_eq!(client.base_url(), "http://localhost:8000/v1");
    }

    #[test]
    fn test_new_client_trailing_slash() {
        let client = OpenAiTransportClient::new("http://localhost:8000/v1/");
        assert_eq!(client.base_url(), "http://localhost:8000/v1");
    }

    #[test]
    fn test_api_key() {
        let client = OpenAiTransportClient::new("http://localhost:8000/v1").with_api_key("sk-test");
        assert_eq!(client.api_key(), Some("sk-test"));
    }

    #[test]
    fn test_builder() {
        let client = OpenAiTransportClient::builder()
            .base_url("http://localhost:8000/v1")
            .api_key("sk-test")
            .build();

        assert_eq!(client.base_url(), "http://localhost:8000/v1");
        assert_eq!(client.api_key(), Some("sk-test"));
    }

    #[test]
    fn test_default() {
        let client = OpenAiTransportClient::default();
        assert!(client.base_url().contains("localhost"));
    }
}
