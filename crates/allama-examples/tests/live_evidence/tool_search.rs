//! Tool search and deferred tools (the evidence ADR 0021 waits on).
//!
//! These run through the adapters, because the questions are about what
//! allama sends and replays, not only about the API:
//!
//! - OpenAI hosted search: what pairs a `tool_search_call` with its
//!   `tool_search_output` (ids, `call_id`, position), whether a call to a
//!   loaded tool names its namespace, whether the turn replays statelessly
//!   (`store: false`), and what the stream carries.
//! - OpenAI client-run search: whether `execution: "client"` tells the call
//!   apart, the finish reason the adapter reports while it waits, and
//!   whether a `tool_search_output` answer is accepted and used.
//! - Anthropic hosted search: the round trip the adapter supports today.
//! - Anthropic client-run search: whether a `tool_result` may mix text with
//!   `tool_reference` blocks (the docs show references alone).
//! - Both: forcing a deferred tool with `tool_choice`, and a history calling
//!   a deferred tool that no search loaded, standalone and after a real
//!   failover from Anthropic to OpenAI.
//!
//! Like the other checks, they assert nothing about the API's answers: a
//! case whose precondition did not happen (no search, no call) records why
//! and stops.

use allama::provider_data::RAW_RESPONSE_KEY;
use allama::{
    ChatProvider, ChatRequest, ChatResponse, ChatStreamExt, ContentBlock, ContentPart, ExtraMap,
    Message, OtherContent, ToolCall, ToolChoice, ToolDefinition, ToolResultContent,
};
use allama_anthropic::RawResponse;
use allama_openai::{ResponsesProvider, ResponsesRequestOptions, TOOL_NAMESPACE_KEY};
use serde_json::{Value, json};

use super::{env_or, record};

const CHECK: &str = "tool_search";

const SHIPPING_ETA: &str = "get_shipping_eta";
const SEARCH_TOOLS: &str = "search_tools";
const QUESTION: &str =
    "When will order A1 arrive? Find and use the right tool, then answer in one sentence.";
const ETA_ANSWER: &str = "Order A1 arrives on Friday.";

fn openai() -> (ResponsesProvider, String) {
    let provider = ResponsesProvider::from_env()
        .expect("OPENAI_API_KEY must be set to run this evidence check");
    // Tool search needs gpt-5.4 or later.
    (provider, env_or("OPENAI_TOOL_SEARCH_MODEL", "gpt-5.4"))
}

fn anthropic() -> (allama_anthropic::Provider, String) {
    let provider = allama_anthropic::Provider::from_env()
        .expect("ANTHROPIC_API_KEY must be set to run this evidence check");
    (
        provider,
        env_or("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001"),
    )
}

fn map(value: Value) -> ExtraMap {
    serde_json::from_value(value).expect("an object")
}

/// Deferred tools for a search to choose from, deferred for every provider
/// in `namespaces` (the provider-data route, until a portable flag exists).
fn deferred_tools(namespaces: &[&str]) -> Vec<ToolDefinition> {
    let eta = json!({"type": "object", "properties": {"order_id": {"type": "string"}},
                     "required": ["order_id"], "additionalProperties": false});
    let city = json!({"type": "object", "properties": {"city": {"type": "string"}},
                      "required": ["city"], "additionalProperties": false});
    let tools = [
        (
            SHIPPING_ETA,
            "Get the estimated delivery date of an order.",
            eta,
        ),
        ("get_weather", "Get the weather in a city.", city.clone()),
        ("get_restaurants", "List restaurants in a city.", city),
    ];
    tools
        .into_iter()
        .map(|(name, description, parameters)| {
            let mut tool = ToolDefinition::new(name, parameters).description(description);
            for namespace in namespaces {
                tool.provider_data
                    .insert_raw(*namespace, "defer_loading", json!(true));
            }
            tool
        })
        .collect()
}

/// A non-deferred tool: the Responses API wants at least one besides the
/// search.
fn get_time() -> ToolDefinition {
    ToolDefinition::new("get_time", json!({"type": "object", "properties": {}}))
        .description("Get the current time.")
}

/// A deferred CRM namespace, sent verbatim: its tool loads only through a
/// search that names the namespace.
fn crm_namespace() -> ExtraMap {
    map(json!({
        "type": "namespace",
        "name": "crm",
        "description": "Customer records: look up customers and their orders.",
        "tools": [{
            "type": "function",
            "name": "lookup_customer",
            "description": "Look up a customer by id.",
            "defer_loading": true,
            "parameters": {"type": "object", "properties": {"id": {"type": "string"}},
                           "required": ["id"], "additionalProperties": false}
        }]
    }))
}

fn openai_options() -> ResponsesRequestOptions {
    ResponsesRequestOptions::new()
        .store(false)
        .raw_response(true)
        .reasoning_effort("low")
}

fn openai_hosted_search() -> ResponsesRequestOptions {
    openai_options()
        .hosted_tool(map(json!({"type": "tool_search"})))
        .client_tool(crm_namespace())
}

fn openai_request(model: &str, options: ResponsesRequestOptions) -> ChatRequest {
    let mut tools = vec![get_time()];
    tools.extend(deferred_tools(&[allama_openai::NAMESPACE]));
    ChatRequest::new(model)
        .tools(tools)
        .user(QUESTION)
        .with_option(options)
}

fn anthropic_options() -> allama_anthropic::ChatRequestOptions {
    allama_anthropic::ChatRequestOptions::new().raw_response(true)
}

fn anthropic_hosted_search() -> allama_anthropic::ChatRequestOptions {
    anthropic_options().server_tool(map(json!({
        "type": "tool_search_tool_regex_20251119",
        "name": "tool_search_tool_regex"
    })))
}

/// What a response holds: its finish reason, decoded content, warnings and
/// the raw body; or the error.
fn observed(outcome: &allama::Result<ChatResponse>, raw: impl Fn(&ChatResponse) -> Value) -> Value {
    match outcome {
        Ok(response) => json!({
            "outcome": "accepted",
            "finish_reason": format!("{:?}", response.finish_reason),
            "content": response.content,
            "warnings": response.warnings.iter().map(ToString::to_string).collect::<Vec<_>>(),
            "raw": raw(response),
        }),
        Err(error) => json!({"outcome": "error", "error": error.to_string()}),
    }
}

fn openai_raw(response: &ChatResponse) -> Value {
    response
        .provider_data
        .get_raw(allama_openai::NAMESPACE, RAW_RESPONSE_KEY)
        .cloned()
        .unwrap_or(Value::Null)
}

fn anthropic_raw(response: &ChatResponse) -> Value {
    response
        .provider_data
        .get::<RawResponse>()
        .ok()
        .flatten()
        .map_or(Value::Null, |raw| raw.0)
}

/// The `Other` blocks of one item type, in order.
fn others<'a>(response: &'a ChatResponse, type_name: &str) -> Vec<&'a OtherContent> {
    response
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Other(other) if other.type_name == type_name => Some(other),
            _ => None,
        })
        .collect()
}

/// Push the turn and an answer to each of its function calls.
fn answer_calls(request: &mut ChatRequest, response: &ChatResponse) {
    request.push_message(response.to_assistant_message());
    for call in response.tool_calls() {
        let answer = match call.name.as_str() {
            SHIPPING_ETA => ETA_ANSWER,
            "lookup_customer" => "Customer A1: Ada Lovelace.",
            _ => "Unknown.",
        };
        request.push_tool_result(call, answer);
    }
}

/// A history that calls the deferred tool without any search having loaded
/// it.
fn never_loaded_history(request: ChatRequest, call_id: &str) -> ChatRequest {
    let call = ToolCall::new(call_id, SHIPPING_ETA, r#"{"order_id":"A1"}"#);
    request
        .message(Message::assistant_blocks(vec![call.into()]))
        .message(Message::tool_result(call_id, SHIPPING_ETA, ETA_ANSWER))
}

#[tokio::test]
#[ignore]
async fn tool_search_openai_hosted() {
    let (provider, model) = openai();
    let mut request = openai_request(&model, openai_hosted_search());
    let first = provider.chat(&request).await;
    record(CHECK, "openai_hosted_first", &observed(&first, openai_raw));
    let Ok(first) = first else { return };

    // What could pair each call with its output.
    let calls = others(&first, "tool_search_call");
    let outputs = others(&first, "tool_search_output");
    let fields = |other: &OtherContent| {
        json!({
            "id": other.data.get("id"),
            "call_id": other.data.get("call_id"),
            "execution": other.data.get("execution"),
            "status": other.data.get("status"),
        })
    };
    let namespaces: Vec<Value> = first
        .tool_calls()
        .map(|call| {
            json!({
                "name": call.name,
                "namespace": call.provider_data.get_raw(allama_openai::NAMESPACE, TOOL_NAMESPACE_KEY),
            })
        })
        .collect();
    record(
        CHECK,
        "openai_hosted_pairing",
        &json!({
            "calls": calls.iter().map(|c| fields(c)).collect::<Vec<_>>(),
            "outputs": outputs.iter().map(|o| fields(o)).collect::<Vec<_>>(),
            "content_order": first.content.iter().map(ContentBlock::type_name).collect::<Vec<_>>(),
            "function_calls": namespaces,
        }),
    );
    if first.tool_calls().next().is_none() {
        record(
            CHECK,
            "openai_hosted_replay",
            &json!({"skipped": "no call to a loaded tool"}),
        );
        return;
    }

    answer_calls(&mut request, &first);
    let replay = provider.chat(&request).await;
    record(
        CHECK,
        "openai_hosted_replay",
        &observed(&replay, openai_raw),
    );
}

#[tokio::test]
#[ignore]
async fn tool_search_openai_hosted_stream() {
    let (provider, model) = openai();
    let request = openai_request(&model, openai_hosted_search());
    let outcome = match provider.chat_stream(&request).await {
        Ok(stream) => stream.collect_response().await,
        Err(error) => Err(error),
    };
    // A collected stream keeps no raw body.
    record(
        CHECK,
        "openai_hosted_stream",
        &observed(&outcome, |_| Value::Null),
    );
}

#[tokio::test]
#[ignore]
async fn tool_search_openai_client() {
    let (provider, model) = openai();
    let search = map(json!({
        "type": "tool_search",
        "execution": "client",
        "description": "Find the tools needed to continue the task.",
        "parameters": {"type": "object", "properties": {"goal": {"type": "string"}},
                       "required": ["goal"], "additionalProperties": false}
    }));
    let mut request = openai_request(&model, openai_options().client_tool(search));
    let first = provider.chat(&request).await;
    record(CHECK, "openai_client_first", &observed(&first, openai_raw));
    let Ok(first) = first else { return };

    let Some(call) = others(&first, "tool_search_call").first().copied() else {
        record(
            CHECK,
            "openai_client_answered",
            &json!({"skipped": "no tool_search_call"}),
        );
        return;
    };
    let Some(call_id) = call.data.get("call_id").and_then(Value::as_str) else {
        record(
            CHECK,
            "openai_client_answered",
            &json!({"skipped": "the tool_search_call has no call_id"}),
        );
        return;
    };
    let mut answer = OtherContent::new(
        "tool_search_output",
        map(json!({
            "call_id": call_id,
            "execution": "client",
            "status": "completed",
            "tools": [{
                "type": "function",
                "name": SHIPPING_ETA,
                "description": "Get the estimated delivery date of an order.",
                "defer_loading": true,
                "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                               "required": ["order_id"], "additionalProperties": false}
            }]
        })),
    );
    answer.origin.clone_from(&call.origin);
    request.push_message(first.to_assistant_message());
    request.push_message(Message::user_parts(vec![ContentPart::Other(answer)]));

    let second = provider.chat(&request).await;
    record(
        CHECK,
        "openai_client_answered",
        &observed(&second, openai_raw),
    );
    let Ok(second) = second else { return };
    if second.tool_calls().next().is_none() {
        return;
    }
    answer_calls(&mut request, &second);
    let third = provider.chat(&request).await;
    record(CHECK, "openai_client_final", &observed(&third, openai_raw));
}

#[tokio::test]
#[ignore]
async fn tool_search_openai_forced_deferred() {
    let (provider, model) = openai();
    let request =
        openai_request(&model, openai_hosted_search()).tool_choice(ToolChoice::Specific {
            name: SHIPPING_ETA.into(),
        });
    let outcome = provider.chat(&request).await;
    record(
        CHECK,
        "openai_forced_deferred",
        &observed(&outcome, openai_raw),
    );
}

#[tokio::test]
#[ignore]
async fn tool_search_openai_never_loaded() {
    let (provider, model) = openai();
    let request = never_loaded_history(openai_request(&model, openai_hosted_search()), "call_1");
    let outcome = provider.chat(&request).await;
    record(
        CHECK,
        "openai_never_loaded",
        &observed(&outcome, openai_raw),
    );
}

#[tokio::test]
#[ignore]
async fn tool_search_anthropic_hosted() {
    let (provider, model) = anthropic();
    let mut request = ChatRequest::new(&model)
        .tools(deferred_tools(&[allama_anthropic::NAMESPACE]))
        .user(QUESTION)
        .with_option(anthropic_hosted_search());
    let first = provider.chat(&request).await;
    record(
        CHECK,
        "anthropic_hosted_first",
        &observed(&first, anthropic_raw),
    );
    let Ok(first) = first else { return };
    if first.tool_calls().next().is_none() {
        return;
    }
    answer_calls(&mut request, &first);
    let replay = provider.chat(&request).await;
    record(
        CHECK,
        "anthropic_hosted_replay",
        &observed(&replay, anthropic_raw),
    );
}

#[tokio::test]
#[ignore]
async fn tool_search_anthropic_client() {
    let (provider, model) = anthropic();
    let search = ToolDefinition::new(
        SEARCH_TOOLS,
        json!({"type": "object", "properties": {"query": {"type": "string"}},
               "required": ["query"]}),
    )
    .description("Search the available tools by keyword; returns the tools that match.");
    let mut tools = vec![search];
    tools.extend(deferred_tools(&[allama_anthropic::NAMESPACE]));
    let mut request = ChatRequest::new(&model)
        .tools(tools)
        .user(QUESTION)
        .with_option(anthropic_options());
    let first = provider.chat(&request).await;
    record(
        CHECK,
        "anthropic_client_first",
        &observed(&first, anthropic_raw),
    );
    let Ok(first) = first else { return };
    let Some(search_call) = first
        .tool_calls()
        .find(|call| call.name == SEARCH_TOOLS)
        .cloned()
    else {
        record(
            CHECK,
            "anthropic_client_mixed",
            &json!({"skipped": "no call to the search tool"}),
        );
        return;
    };
    request.push_message(first.to_assistant_message());

    // Stamped with the provider's origin, so another provider would drop it.
    let reference = || {
        ContentPart::Other(
            OtherContent::new("tool_reference", map(json!({"tool_name": SHIPPING_ETA})))
                .with_origin(allama_anthropic::NAMESPACE),
        )
    };
    for (case, parts) in [
        (
            "anthropic_client_mixed",
            vec![ContentPart::text("One tool matches:"), reference()],
        ),
        ("anthropic_client_references_only", vec![reference()]),
    ] {
        let mut answered = request.clone();
        answered.push_tool_result(&search_call, ToolResultContent::Parts(parts));
        let outcome = provider.chat(&answered).await;
        record(CHECK, case, &observed(&outcome, anthropic_raw));
    }
}

#[tokio::test]
#[ignore]
async fn tool_search_anthropic_forced_deferred() {
    let (provider, model) = anthropic();
    let request = ChatRequest::new(&model)
        .tools(deferred_tools(&[allama_anthropic::NAMESPACE]))
        .user(QUESTION)
        .tool_choice(ToolChoice::Specific {
            name: SHIPPING_ETA.into(),
        })
        .with_option(anthropic_hosted_search());
    let outcome = provider.chat(&request).await;
    record(
        CHECK,
        "anthropic_forced_deferred",
        &observed(&outcome, anthropic_raw),
    );
}

#[tokio::test]
#[ignore]
async fn tool_search_anthropic_never_loaded() {
    let (provider, model) = anthropic();
    let request = never_loaded_history(
        ChatRequest::new(&model)
            .tools(deferred_tools(&[allama_anthropic::NAMESPACE]))
            .user(QUESTION)
            .with_option(anthropic_hosted_search()),
        "toolu_1",
    );
    let outcome = provider.chat(&request).await;
    record(
        CHECK,
        "anthropic_never_loaded",
        &observed(&outcome, anthropic_raw),
    );
}

/// A conversation whose search ran on Anthropic moves to OpenAI: the
/// Anthropic search blocks are dropped as foreign, and the call to the tool
/// they loaded stays.
#[tokio::test]
#[ignore]
async fn tool_search_failover_anthropic_to_openai() {
    let (anthropic, anthropic_model) = anthropic();
    let (openai, openai_model) = openai();
    let namespaces = [allama_anthropic::NAMESPACE, allama_openai::NAMESPACE];
    let mut tools = vec![get_time()];
    tools.extend(deferred_tools(&namespaces));
    let mut request = ChatRequest::new(&anthropic_model)
        .tools(tools)
        .user(QUESTION)
        .with_option(anthropic_hosted_search())
        .with_option(openai_hosted_search());
    let first = anthropic.chat(&request).await;
    record(
        CHECK,
        "failover_anthropic_first",
        &observed(&first, anthropic_raw),
    );
    let Ok(first) = first else { return };
    if first.tool_calls().next().is_none() {
        record(
            CHECK,
            "failover_openai",
            &json!({"skipped": "no call to a loaded tool"}),
        );
        return;
    }
    answer_calls(&mut request, &first);
    request.model = openai_model;
    let outcome = openai.chat(&request).await;
    record(CHECK, "failover_openai", &observed(&outcome, openai_raw));
}
