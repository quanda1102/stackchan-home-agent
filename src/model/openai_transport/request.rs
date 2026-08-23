use super::error::OpenAiTransportError;
use reqwest::RequestBuilder;

pub fn with_auth(request: RequestBuilder, api_key: &Option<String>) -> RequestBuilder {
    if let Some(key) = api_key {
        request.bearer_auth(key)
    } else {
        request
    }
}

pub async fn send_and_parse(
    request: RequestBuilder,
) -> Result<serde_json::Value, OpenAiTransportError> {
    let response = request.send().await?;
    check_status(response).await
}

pub async fn send_for_stream(
    request: RequestBuilder,
) -> Result<reqwest::Response, OpenAiTransportError> {
    let response = request.send().await?;
    let status = response.status();
    if !status.is_success() {
        let error_text = response.text().await.unwrap_or_default();
        return Err(OpenAiTransportError::api(status.as_u16(), error_text));
    }
    Ok(response)
}

async fn check_status(
    response: reqwest::Response,
) -> Result<serde_json::Value, OpenAiTransportError> {
    let status = response.status();
    if !status.is_success() {
        let error_text = response.text().await.unwrap_or_default();
        return Err(OpenAiTransportError::api(status.as_u16(), error_text));
    }
    Ok(response.json().await?)
}
