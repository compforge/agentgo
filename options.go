package agentgo

// AgentOption configures an Agent.
type AgentOption func(*Agent)

// ---------------------------------------------------------------------------
// Core — most agents need these
// ---------------------------------------------------------------------------

// WithModel sets the LLM model.
func WithModel(model ChatModel) AgentOption {
	return func(a *Agent) { a.model = model }
}

// WithSystemPrompt sets the system prompt (single-string mode).
func WithSystemPrompt(prompt string) AgentOption {
	return func(a *Agent) { a.systemPrompt = prompt }
}

// WithSystemBlocks sets a multi-block system prompt with per-block cache control.
// Takes precedence over WithSystemPrompt.
func WithSystemBlocks(blocks []SystemBlock) AgentOption {
	return func(a *Agent) { a.systemBlocks = blocks; a.systemPrompt = "" }
}

// WithTools sets the tool list.
func WithTools(tools ...Tool) AgentOption {
	return func(a *Agent) { a.tools = tools }
}

// WithMaxTurns sets the max turns safety limit. n <= 0 falls back to the
// built-in default (100).
//
// Accounting note: a "turn" is one LLM call. Length-recovery (automatic
// resume after a max_tokens truncation) injects extra calls that count
// toward this limit, so budget recoveries into tight limits.
func WithMaxTurns(n int) AgentOption {
	return func(a *Agent) { a.maxTurns = n }
}

// WithMaxLengthRecoveries sets the maximum automatic length recoveries per run.
// Zero or negative disables recovery. Omitting this option preserves the default (3).
func WithMaxLengthRecoveries(n int) AgentOption {
	return func(a *Agent) {
		limit := n
		a.maxLengthRecoveries = &limit
	}
}

// WithLengthRecoveryPrompt overrides the user message injected when output
// is truncated (max_tokens) with no completed tool calls. Empty keeps the
// built-in default prompt.
func WithLengthRecoveryPrompt(prompt string) AgentOption {
	return func(a *Agent) { a.lengthRecoveryPrompt = prompt }
}

// WithAbortMarkerText overrides the marker messages recorded when a run is
// cancelled: inference is used mid-inference, toolUse during tool execution.
// Either empty keeps that built-in default. Lets non-English harnesses
// localize the markers that get written into conversation history.
func WithAbortMarkerText(inference, toolUse string) AgentOption {
	return func(a *Agent) {
		a.abortMarkerText = inference
		a.abortMarkerToolText = toolUse
	}
}

// WithThinkingLevel sets the reasoning depth for models that support it.
func WithThinkingLevel(level ThinkingLevel) AgentOption {
	return func(a *Agent) { a.thinkingLevel = NormalizeThinkingLevel(level) }
}

// WithCacheLastMessage tags the last non-system message with cache_control
// before every LLM call. Providers that support prompt caching (Anthropic,
// Bedrock) place a write breakpoint at that position, covering the entire
// preceding prefix (system blocks + conversation history + tools).
//
// The marker lands on whichever turn is freshest — user input, tool_result,
// or assistant — and skips trailing per-turn system reminders. Inside a tool
// loop this means each LLM call writes a cache entry covering the latest
// tool_use+tool_result, so the next call reads them from cache instead of
// re-uploading.
//
// When the agent uses a plain SystemPrompt (not SystemBlocks), the loop also
// pins the system message with the same cache_control as a stable floor, so
// fresh sessions sharing the prompt reuse the system+tools prefix. SystemBlocks
// users keep explicit control via SystemBlock.CacheControl.
//
// Pass "" (default) to leave messages untouched. Pass "ephemeral" for the
// standard 5-minute TTL, or "ephemeral:1h" for the extended TTL where the
// provider supports it (use for conversations whose turn gaps regularly
// exceed 5 minutes). Use this when the application — not the LLM library —
// owns cache placement.
func WithCacheLastMessage(cacheControl string) AgentOption {
	return func(a *Agent) { a.cacheLastMessage = cacheControl }
}

// WithPromptCacheKey sets the prompt-cache routing identity attached to every
// LLM request of this agent (e.g. OpenAI prompt_cache_key). Keep one key per
// long-lived conversation: requests sharing a key are routed to the same
// provider cache shard, so each turn can read the previous turn's prefix from
// cache. The adapter drops the hint for providers without key-routed caching.
// Empty (default) sends no hint.
func WithPromptCacheKey(key string) AgentOption {
	return func(a *Agent) { a.promptCacheKey = key }
}

// ---------------------------------------------------------------------------
// Reliability — retry / circuit breaker
// ---------------------------------------------------------------------------

// WithMaxRetries sets the LLM call retry limit for retryable errors.
func WithMaxRetries(n int) AgentOption {
	return func(a *Agent) { a.maxRetries = n }
}

// ---------------------------------------------------------------------------
// Context Pipeline — manage context window and message transformation
// ---------------------------------------------------------------------------

// WithProject installs a request-local projection.
func WithProject(project ProjectFunc) AgentOption {
	return func(a *Agent) { a.project = project }
}

// WithCompactor installs a range policy. A zero threshold enables overflow recovery only.
func WithCompactor(at int, policy Compactor) AgentOption {
	return func(a *Agent) { a.compactAt, a.compactor = at, policy }
}

// WithMaxInputTokens sets the estimated conversation input limit after output
// headroom has been reserved. Zero disables the limit.
func WithMaxInputTokens(limit int) AgentOption {
	return func(a *Agent) { a.maxInputTokens = limit }
}

// WithBackgroundCompaction enables non-blocking compaction at a positive soft
// threshold. The background state is owned by this Agent's session.
func WithBackgroundCompaction(at int, background *BackgroundCompaction) AgentOption {
	return func(a *Agent) { a.backgroundCompactAt = at; a.backgroundCompaction = background }
}

// WithContextManager sets the context lifecycle manager.
// When configured, it drives threshold compaction, overflow recovery, and usage
// reporting. The agent auto-wires context-token estimation and the context
// window from the manager when it implements the optional ContextEstimator /
// ContextWindowProvider interfaces.
func WithContextManager(mgr ContextManager) AgentOption {
	return func(a *Agent) { a.contextManager = mgr }
}

// WithToolResultMessageFactory converts raw tool results into application
// AgentMessage values before they enter the transcript. The default keeps the
// built-in model Message representation. The returned message must project to
// a tool Message with the matching tool_call_id.
func WithToolResultMessageFactory(factory func(ToolCall, ToolResult) AgentMessage) AgentOption {
	return func(a *Agent) { a.toolResultFactory = factory }
}

// ---------------------------------------------------------------------------
// Tool Execution — permissions, concurrency, middleware, circuit breaker
// ---------------------------------------------------------------------------

// WithToolGate installs a hook called once per tool call after argument
// validation and the optional Previewer pass. Returning Allowed=false rejects
// the call (Reason becomes the tool result error). The kernel does not
// implement permission reasoning of its own — gates are user-supplied.
func WithToolGate(gate ToolGate) AgentOption {
	return func(a *Agent) { a.toolGate = gate }
}

// WithToolMiddlewares sets tool execution middlewares.
// Each middleware wraps the complete validation, authorization and execution
// pipeline. First middleware is outermost.
func WithToolMiddlewares(mw ...ToolMiddleware) AgentOption {
	return func(a *Agent) { a.toolMiddlewares = mw }
}

// WithModelExecutor sets the executor shared by Loop calls and context summaries.
func WithModelExecutor(executor *ModelExecutor) AgentOption {
	return func(a *Agent) { a.modelExecutor = executor }
}

// WithMaxToolConcurrency sets the maximum number of tools executed in parallel.
// 0 or 1 = sequential (default). >1 enables concurrent tool execution.
func WithMaxToolConcurrency(n int) AgentOption {
	return func(a *Agent) { a.maxToolConcurrency = n }
}

// WithMaxToolErrors sets the consecutive failure threshold per tool.
// After reaching this limit, the tool is disabled for the rest of the loop.
// 0 means unlimited (no circuit breaker).
func WithMaxToolErrors(n int) AgentOption {
	return func(a *Agent) { a.maxToolErrors = n }
}

// ---------------------------------------------------------------------------
// Hooks — message callbacks
// ---------------------------------------------------------------------------

// WithBeforeTurn installs a hook that runs before every model call. Messages
// returned by the hook are committed before that request.
func WithBeforeTurn(hook BeforeTurnHook) AgentOption {
	return func(a *Agent) { a.beforeTurn = hook }
}

// WithAfterTurn installs a hook that runs after every normally completed
// assistant/tool turn and before the loop continues or stops.
func WithAfterTurn(hook AfterTurnHook) AgentOption {
	return func(a *Agent) { a.afterTurn = hook }
}

// WithSnapshotLoader installs recovery before BeforeRun on each stateful-Agent
// run admission. The returned snapshot is staged until initialization succeeds.
func WithSnapshotLoader(loader SnapshotLoader) AgentOption {
	return func(a *Agent) { a.snapshotLoader = loader }
}

// WithBeforeRun installs initialization after snapshot loading and before Prompt,
// Continue, or a resumable Inject starts the Loop. An error discards preparation.
func WithBeforeRun(hook BeforeRunHook) AgentOption {
	return func(a *Agent) { a.beforeRun = hook }
}

// WithAfterRun installs a hook called after each accepted Agent run reaches a
// terminal state and before terminal listeners may start another run.
func WithAfterRun(hook AfterRunHook) AgentOption {
	return func(a *Agent) { a.afterRun = hook }
}

// WithMessageCommitter installs a synchronous durable-message callback.
// Returning an error stops the run before the message enters context or starts
// requested tools.
func WithMessageCommitter(fn func(AgentMessage) error) AgentOption {
	return func(a *Agent) { a.messageCommitter = fn }
}

// WithOnMessage registers a callback invoked after each message is appended
// to the agent's context. Use it for observation; durable persistence should
// use WithMessageCommitter so write errors can stop execution.
func WithOnMessage(fn func(AgentMessage)) AgentOption {
	return func(a *Agent) { a.onMessage = fn }
}

// ---------------------------------------------------------------------------
// StopGuard — long-run stability primitive
// ---------------------------------------------------------------------------

// WithStopGuard installs a guard that decides whether the agent may stop
// when the LLM emits end_turn without tool calls. Nil guard (default) means
// every stop is allowed — legacy behavior.
func WithStopGuard(guard StopGuard) AgentOption {
	return func(a *Agent) { a.stopGuard = guard }
}
