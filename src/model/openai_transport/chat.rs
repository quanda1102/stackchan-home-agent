//! Request builder for the OpenAI `/v1/chat/completions` endpoint.

use super::error::OpenAiTransportError;
use super::request;
use super::types::{ChatCompletionResponse, MessageStream};
use reqwest::Client;
use serde_json::Value;

/// Chat API entry point accessed through `client.chat.completions()`.
pub struct Chat {
    http: Client,
    base_url: String,
    api_key: Option<String>,
}

impl Chat {
    pub(crate) fn new(http: Client, base_url: String, api_key: Option<String>) -> Self {
        Self {
            http,
            base_url,
            api_key,
        }
    }

    /// Returns the Chat Completions request factory.
    pub fn completions(&self) -> ChatCompletions {
        ChatCompletions::new(
            self.http.clone(),
            self.base_url.clone(),
            self.api_key.clone(),
        )
    }
}

/// Factory for Chat Completions request builders.
pub struct ChatCompletions {
    http: Client,
    base_url: String,
    api_key: Option<String>,
}

impl ChatCompletions {
    pub(crate) fn new(http: Client, base_url: String, api_key: Option<String>) -> Self {
        Self {
            http,
            base_url,
            api_key,
        }
    }

    /// Creates a new request builder.
    pub fn create(&self) -> ChatCompletionRequest {
        ChatCompletionRequest {
            http: self.http.clone(),
            base_url: self.base_url.clone(),
            api_key: self.api_key.clone(),
            model: None,
            messages: None,
            temperature: None,
            max_tokens: None,
            top_p: None,
            top_k: None,
            stop: None,
            stream: false,
            tools: None,
            tool_choice: None,
            extra: None,
        }
    }
}

/// One configurable Chat Completions request.
pub struct ChatCompletionRequest {
    http: Client,
    base_url: String,
    api_key: Option<String>,
    model: Option<String>,
    messages: Option<Value>,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    stop: Option<Value>,
    stream: bool,
    tools: Option<Value>,
    tool_choice: Option<Value>,
    extra: Option<Value>,
}

impl Clone for ChatCompletionRequest {
    fn clone(&self) -> Self {
        Self {
            http: self.http.clone(),
            base_url: self.base_url.clone(),
            api_key: self.api_key.clone(),
            model: self.model.clone(),
            messages: self.messages.clone(),
            temperature: self.temperature,
            max_tokens: self.max_tokens,
            top_p: self.top_p,
            top_k: self.top_k,
            stop: self.stop.clone(),
            stream: self.stream,
            tools: self.tools.clone(),
            tool_choice: self.tool_choice.clone(),
            extra: self.extra.clone(),
        }
    }
}

impl ChatCompletionRequest {
    /// Sets the model name.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Sets the wire-format message array.
    ///
    /// # Example
    /// ```ignore
    /// .messages(json!([
    ///     {"role": "system", "content": "You are helpful."},
    ///     {"role": "user", "content": "Hello!"}
    /// ]))
    /// ```
    pub fn messages(mut self, messages: Value) -> Self {
        self.messages = Some(messages);
        self
    }

    /// Sets sampling temperature.
    pub fn temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Sets the completion token limit.
    pub fn max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Sets nucleus sampling probability.
    pub fn top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }

    /// Sets the optional `top_k` compatible-server extension.
    pub fn top_k(mut self, top_k: i32) -> Self {
        self.top_k = Some(top_k);
        self
    }

    /// Sets stop sequences.
    pub fn stop(mut self, stop: Value) -> Self {
        self.stop = Some(stop);
        self
    }

    /// Enables streaming.
    pub fn stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    /// Sets tool definitions in wire format.
    pub fn tools(mut self, tools: Value) -> Self {
        self.tools = Some(tools);
        self
    }

    /// Sets `tool_choice`.
    ///
    /// "auto" | "none" | "required" | {"type":"function","function":{"name":"..."}}
    pub fn tool_choice(mut self, tool_choice: Value) -> Self {
        self.tool_choice = Some(tool_choice);
        self
    }

    /// Sets compatible-server extension fields merged into the request body.
    pub fn extra(mut self, extra: Value) -> Self {
        self.extra = Some(extra);
        self
    }

    // Internal request assembly.

    /// Builds the JSON request body.
    fn build_body(&self) -> Result<Value, OpenAiTransportError> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| OpenAiTransportError::MissingParameter("model is required".into()))?;
        let messages = self
            .messages
            .as_ref()
            .ok_or_else(|| OpenAiTransportError::MissingParameter("messages is required".into()))?;

        let mut body = serde_json::json!({
            "model": model,
            "messages": messages,
            "stream": self.stream,
        });
        let obj = body.as_object_mut().unwrap();

        macro_rules! insert_if_some {
            ($map:expr, $key:expr, $val:expr) => {
                if let Some(v) = $val {
                    $map.insert($key.into(), serde_json::json!(v));
                }
            };
        }
        insert_if_some!(obj, "temperature", self.temperature);
        insert_if_some!(obj, "max_tokens", self.max_tokens);
        insert_if_some!(obj, "top_p", self.top_p);
        insert_if_some!(obj, "top_k", self.top_k);
        if let Some(stop) = &self.stop {
            obj.insert("stop".into(), stop.clone());
        }
        if let Some(tools) = &self.tools {
            obj.insert("tools".into(), tools.clone());
        }
        if let Some(tc) = &self.tool_choice {
            obj.insert("tool_choice".into(), tc.clone());
        }
        // Merge endpoint-specific extension fields.
        if let Some(extra) = &self.extra
            && let Some(extra_obj) = extra.as_object()
        {
            for (k, v) in extra_obj {
                obj.insert(k.clone(), v.clone());
            }
        }

        Ok(body)
    }

    /// Sends a non-streaming request.
    pub async fn send(self) -> Result<ChatCompletionResponse, OpenAiTransportError> {
        let body = self.build_body()?;
        let url = format!("{}/chat/completions", self.base_url);
        let raw = request::send_and_parse(request::with_auth(
            self.http.post(&url).json(&body),
            &self.api_key,
        ))
        .await?;
        ChatCompletionResponse::from_raw(raw)
    }

    /// Sends a streaming request.
    pub async fn send_stream(mut self) -> Result<MessageStream, OpenAiTransportError> {
        self.stream = true;

        // Extract prompt text for fallback token estimation.
        let messages_text = self.messages.as_ref().map(extract_messages_text);

        let body = self.build_body()?;
        let url = format!("{}/chat/completions", self.base_url);
        let response = request::send_for_stream(request::with_auth(
            self.http.post(&url).json(&body),
            &self.api_key,
        ))
        .await?;

        Ok(MessageStream::with_context(response, messages_text))
    }
}

/// Extracts textual message content for fallback token estimation.
fn extract_messages_text(messages: &serde_json::Value) -> String {
    let mut text = String::new();
    if let Some(arr) = messages.as_array() {
        for msg in arr {
            if let Some(content) = msg.get("content") {
                match content {
                    serde_json::Value::String(s) => text.push_str(s),
                    serde_json::Value::Array(parts) => {
                        for part in parts {
                            if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                                text.push_str(t);
                            }
                        }
                    }
                    _ => {}
                }
            }
            text.push(' ');
        }
    }
    text
}
