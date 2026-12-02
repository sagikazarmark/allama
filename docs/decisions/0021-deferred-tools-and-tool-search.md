# ADR 0021: Deferred tools and tool search

- Status: proposed (the open questions below wait on a live capture)

## Context

An application with hundreds of tools pays for every definition on every
turn, and models choose worse among many. Several providers now let a
request declare a tool whose schema stays out of the model's context until
a **tool search** loads it. The definition is still sent on every request,
because the provider needs it to run the search and to resolve calls.

Checked against the providers' documentation and SDK types on 2026-12-02:

| | Anthropic Messages | OpenAI Responses | Gemini |
|---|---|---|---|
| Deferring a tool | `defer_loading: true` on the tool | `defer_loading: true` on a function, also inside a `namespace` group | `defer_loading: true` on a function or `mcp_server` |
| Hosted search | `tool_search_tool_regex_20251119` or `_bm25_20251119`: a `server_tool_use` block, then a `tool_search_tool_result` holding `tool_reference`s (names only) | `{"type": "tool_search"}`: a `tool_search_call` item, then a `tool_search_output` item holding the loaded definitions. Each has an `id`; `call_id` is null on both | `{"type": "tool_search"}`: `tool_search_call` and `tool_search_result` steps with signatures |
| Client-run search | An ordinary function tool, answered by a `tool_result` holding `{"type": "tool_reference", "tool_name": …}` blocks | `tool_search` with `execution: "client"`: a `tool_search_call` with a `call_id`, answered by a `tool_search_output` input item holding full definitions, which may name tools never declared | An ordinary `function_call` to the declared search tool, answered by a `function_result` holding declarations; `defer_loading` does not apply |
| Constraints | At least one tool not deferred; a deferred tool cannot carry `cache_control`; up to 10,000 deferred tools | gpt-5.4 and later; the `tool_search_output` items in the history define which tools are loaded | Interactions API only (preview), not `generateContent`; deferring needs a hosted `tool_search`; one `tool_search` per request |

Azure OpenAI follows OpenAI. OpenRouter emulates hosted search on its
Responses and Messages APIs for any model (regex only) and rejects it on
Chat Completions. Chat Completions, Bedrock Converse and the
OpenAI-compatible servers allama ships presets for have no deferral.

What allama has today:

- **Deferral is provider data.** A caller writes `defer_loading` into the
  tool's provider data once per provider namespace (`anthropic`, `openai`,
  `openai-compat:<name>`, …); Chat Completions drops it with a warning.
- **Hosted search is a provider option.** Anthropic's comes through
  `server_tools`, and its blocks already decode as `ProviderToolCall` and
  `ProviderToolResult` (ADR 0008). OpenAI's comes through `hosted_tools`,
  and its two items decode as `Other` content: `hosted.rs` assumes one item
  holds a call and its outcome.
- **Client-run search answers are hand-built `Other` parts.** An
  Anthropic `tool_reference` part without an origin is sent verbatim to
  every provider (ADR 0002 point 4). OpenAI's `tool_search_call` is not a
  client call allama knows, so a turn waiting for its answer finishes with
  `Stop`.
- **OpenAI namespaces round-trip on calls.** The Responses decoder keeps a
  call's `namespace` under `TOOL_NAMESPACE_KEY` and replay sends it back.

## Decision

1. **Deferral is a portable field on `ToolDefinition`.**
   - `pub deferred: bool`, skipped when `false`, set with `.deferred()`,
     with `#[doc(alias = "defer_loading")]`. It means: send the definition,
     but keep its schema out of the model's context until a search loads
     it.
   - It is a `bool`, not an `Option<bool>` like `strict`: no provider
     defers by default, so there is no "leave it to the provider" state,
     and `Some(false)` would mean nothing.
   - **It is a hint** (ADR 0003). The tool stays callable when it is sent
     eagerly, so an endpoint that cannot defer sends it eagerly with an
     `Unsupported` warning, and refuses it under `UnsupportedPolicy::Error`.
     It is not silent: eager loading costs tokens and can hit tool-count
     limits, so it is not an exactly equivalent encoding.
   - **One way to set it** (ADR 0006 point 10). `defer_loading` becomes a
     reserved key of Anthropic's `TOOL_FIELDS` and Responses'
     `FUNCTION_TOOL_FIELDS`, refused with `InvalidRequest` in a tool's
     provider data. This breaks callers who set it there today, and the
     release notes say so.
   - No adapter gates it on the model id (ADR 0015 point 2). OpenAI's
     gpt-5.4 threshold is model knowledge for the catalog; until then the
     provider's refusal is mapped (ADR 0015 point 4).

2. **Hosted tool search is a portable request setting.**
   - `ChatRequest::tool_search: Option<ToolSearch>`, a non-exhaustive enum
     with one variant, `ToolSearch::Hosted`: the provider searches the
     request's deferred tools itself.
   - Anthropic encodes it as its BM25 tool. Its regex variant is a typed
     Anthropic option that refines the portable setting (ADR 0006 point
     10). Responses encodes `{"type": "tool_search"}`. A future Gemini
     Interactions adapter encodes `{"type": "tool_search"}` too.
   - Where hosted search cannot be encoded, `Hosted` is an unsupported hint
     and the request's deferred tools are sent eagerly, each with the
     warning of decision 1.
   - Its calls and results are provider tool blocks (ADR 0008).
   - **Amendment to ADR 0008.** "Tool definitions stay provider options"
     gains an exception: a hosted tool may be portable when its behaviour
     is fully determined by portable request fields and nothing about it is
     configured beyond a provider's choice of variant. Tool search
     qualifies: it searches `ChatRequest::tools`. Web search, file search
     and code execution do not: their domains, stores, containers and
     limits differ per provider.

3. **Client-run search answers stay provider-specific** (the ADR 0014
   pattern).
   - **Anthropic.** The search is an ordinary `ToolCall`. A helper builds
     the answer, `tool_references(names) -> ToolResultContent`, whose parts
     are `Other` content with origin `anthropic`. Another provider drops
     them as foreign content with a warning instead of receiving them
     verbatim.
   - **OpenAI Responses.** A `ClientToolCall::ToolSearch` view reads a
     `tool_search_call` whose `execution` is `"client"`. Only those are
     pending: a hosted search arrives as the same item type. The view
     builds its answer from `ToolDefinition`s, which the encoder sends
     through its function-tool path at encode time (strict policy, schema
     dialect, the explicit `strict` field, degradations), not as wire JSON
     frozen when the answer is built. A `tool_search_output` part with the
     endpoint's origin is already sent as a top-level input item.
   - **Gemini.** Its client-run search is an ordinary function call and
     result. Nothing is needed beyond decision 1 being an unsupported hint
     there: `defer_loading` applies only to hosted search.

4. **Encoders keep the providers' rules.**
   - **Cache breakpoints.** A deferred tool cannot carry Anthropic's
     `cache_control`. A breakpoint on one is dropped with an `Unsupported`
     warning (refused under `Error`), like any breakpoint (ADR 0003), and
     deferred tools are left out of breakpoint planning, so a breakpoint
     that cannot be sent does not take one of the four slots.
   - **At least one tool is not deferred.** Anthropic's check counts
     hosted and server tools: a request whose function tools are all
     deferred, next to a hosted search tool, is valid. An adapter may
     instead leave the check to the provider and map its refusal.
   - **Loaded tools survive failover.** When a conversation moves to
     another provider, its search results are foreign and dropped (ADR
     0002), but its `ToolCall`s to the tools they loaded remain. An encoder
     sends eagerly any deferred tool that a `ToolCall` in the history
     names, unless a search result of its own origin in the request loaded
     it. Each is a coded approximation (`approximated.deferred_tool_loaded`):
     the history repeats it on every turn, and the model sees the same
     tool either way (ADR 0003 point 5).

5. **Tool names are unique in a request.** Two tools with the same name are
   refused before sending with `InvalidRequest`, whatever their provider
   data says. `ToolCall::name`, `ToolChoice::Specific`, tool messages and
   every provider other than OpenAI need it, and failover would fail
   otherwise.
   - **OpenAI namespaces** are declared in one place,
     `ResponsesRequestOptions::namespaces`: a name, a description and the
     names of member tools, checked against `ChatRequest::tools`. The
     encoder groups those tools into `{"type": "namespace", …}` definitions.
     A call's namespace stays provider data (`TOOL_NAMESPACE_KEY`); with
     unique names, a loop dispatches by name alone.
   - A namespace is not encoded into the tool name (`crm.search`): that
     changes the wire name and must be split back on replay, the faked
     portability ADR 0014 rejected.

6. **OpenAI's hosted search items are provider tool blocks.** The
   `tool_search_call` is a `ProviderToolCall` (its `arguments`), and the
   `tool_search_output` right after it is the `ProviderToolResult` (its
   `tools`). Nothing links the two items but their position, so the
   decoder pairs them by adjacency, giving the result the call's item id as
   its call id; both keep their own item `id` and wire type in provider
   data and are replayed as the original items. An encoder that cannot
   replay one drops both, so the endpoint never receives half a search.

7. **Conformance and capabilities.**
   - The field ships with a field probe (as `Probe::ToolStrict` does for
     `strict`) and an `accounted_fields.txt` entry, so the request-field
     audit checks every adapter sends, warns or refuses it.
   - A `DeferredTools` capability lets a caller choose its own tool
     filtering on endpoints that cannot defer. It is answered per ADR 0015
     point 1: `Unsupported` where the API cannot carry deferral for any
     model (Chat Completions, Gemini `generateContent`), `Supported` for
     models documented to support it, `Unknown` otherwise.
   - Core `chat::preflight` sends deferred tools eagerly, with the warning
     of decision 1, when the adapter answers `Unsupported`. A third-party
     adapter that never reads the field then passes the probe without new
     encoder code.
   - The field, the setting of decision 2, the probe and the capability
     ship together in a minor release (ADR 0017 point 1), with a history
     format bump if any persisted shape changes (ADR 0002 point 10).

8. **Deferring whole MCP servers stays a provider option.** Anthropic's
   `mcp_toolset` `default_config` and `configs`, Gemini's `mcp_server`
   flag and OpenAI's `mcp` tool flag defer tools allama never sees as
   `ToolDefinition`s, so they are set where those servers are declared.
   Anthropic's computer and browser toolsets take `defer_loading` per
   member in their `configs`, which stays part of their `server_tools`
   definition.

## Open questions (pending live capture)

The `tool_search_` live evidence checks
(`crates/allama-examples/tests/live_evidence/tool_search.rs`) record the
answers; they settle these before the ADR is accepted:

- **Hosted pairing and replay.** Is the hosted `tool_search_output` always
  the item right after its `tool_search_call`? Does the endpoint accept
  both replayed with `store: false` (users report server errors)?
- **The client-mode discriminator.** Is `execution` always present, and
  `"client"` exactly for searches the client must answer?
- **Forcing a deferred tool.** What does `ToolChoice::Specific` naming a
  deferred, not yet loaded tool do on each provider? OpenRouter refuses
  any forced choice with tool search; decision 4 may need a rule.
- **Calling a tool that was never loaded.** After failover, does the
  provider accept a `ToolCall` to a deferred tool with no search in the
  history? This decides whether the failover rule of decision 4 is needed
  or only safer.
- **Mixing references and text.** Does Anthropic accept `tool_reference`
  blocks next to text in one `tool_result`? This shapes the helper of
  decision 3.

## Consequences

- A tool is deferred once, with one field, for every provider that can
  defer, and a provider that cannot still gets a working request with a
  warning.
- A request with hosted search moves between Anthropic and OpenAI
  unchanged; the search's blocks are dropped as foreign on the way, and
  the tools they loaded are sent eagerly.
- An agent loop running its own search writes provider-specific answers,
  as for other client-executed tools (ADR 0014).
- Tool names must be unique, which OpenAI alone did not require.
- Callers setting `defer_loading` in provider data must move to the field.
- Gemini support waits on an Interactions adapter; the decisions above
  already fit it.

## Rejected alternatives

- **Deferral as provider data only** (the status quo). The flag is written
  once per namespace, misspelled or forgotten for one provider without a
  warning, and Chat Completions reports it with a `Dropped` warning,
  where a setting that is not sent is an unsupported hint (ADR 0003).
- **A portable deferral flag with every search kept in options.** The
  core field would mean "never callable" unless a provider option the core
  cannot see is set; the encoder could not tell a searchable deferred tool
  from an unreachable one.
- **A portable `ContentPart::ToolReference` for client-run search
  answers.** Anthropic would send names; Responses and Gemini would expand
  them from `ChatRequest::tools`. Anthropic and Gemini fit, since their
  search is an ordinary function call. OpenAI's call is its own item, so it
  would have to become a `ToolCall` with an invented name, the fake ADR
  0014 rejected, and its answer can load tools never declared, which names
  cannot express. Revisit if OpenAI's client search becomes a function
  tool, or once live traffic shows the shapes converge.
- **Refusing a deferred tool with a cache breakpoint.** Breakpoints are
  hints everywhere else; refusing one here would make the same request
  fail on Anthropic and pass elsewhere.
- **Namespaces as a portable tool field, or encoded into the name.** Only
  OpenAI has them; the first fakes portability, the second changes the
  wire name.
