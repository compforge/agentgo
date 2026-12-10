package agentgo

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"time"
)

type llmCallInfo struct {
	Execution             Execution
	HasCompletedToolCalls bool
}

// A failed durable steering commit must stop the run even when its cause
// resembles a retryable provider error; retrying would lose dequeued input.
type steeringCommitError struct{ cause error }

func (e *steeringCommitError) Error() string { return "commit steering: " + e.cause.Error() }
func (e *steeringCommitError) Unwrap() error { return e.cause }

// callLLMWithRetry wraps callLLM with retry logic for retryable errors.
// Context overflow errors trigger automatic compaction and a single retry.
//
// Tool execution is deliberately outside this function and starts only after
// a complete response has been committed, so retrying a failed stream cannot
// replay tool side effects. callOptions are selected once per logical model
// call and reused by every retry attempt.
func callLLMWithRetry(ctx context.Context, agentCtx *AgentContext, config LoopConfig, turnIndex int, sink eventSink, steer func() ([]AgentMessage, error)) (Message, llmCallInfo, error) {
	maxRetries := config.MaxRetries
	if maxRetries < 0 {
		maxRetries = 0
	}

	var lastErr error
	var lastInfo llmCallInfo
	for attempt := 1; attempt <= maxRetries+1; attempt++ {
		msg, info, err := callLLM(ctx, agentCtx, config, turnIndex, attempt, sink, steer)
		if err == nil {
			return msg, info, nil
		}
		lastErr = err
		lastInfo = info

		var commitErr *steeringCommitError
		var preparationErr *contextPreparationError
		if errors.As(err, &commitErr) || errors.As(err, &preparationErr) {
			return Message{}, info, err
		}

		// Local budget rejection and provider overflow share bounded recovery.
		if IsContextOverflow(err) || errors.Is(err, ErrContextBudgetExceeded) {
			return recoverRequestContext(ctx, agentCtx, config, turnIndex, attempt+1, sink, err, steer)
		}

		// User cancellation is never retryable: the next attempt would just
		// rediscover ctx.Done(), and emitting EventRetry in that window surfaces
		// confusing "retry (1/N)" messages to users who already aborted. Aligns
		// with IsFailoverEligible (errors.go), which also treats
		// context.Canceled as terminal.
		if errors.Is(err, context.Canceled) {
			return Message{}, info, err
		}

		// PartialStreamError (stream closed without done) is treated as retryable:
		// it most often signals a transient network/provider stream-format issue
		// that a fresh request can recover from.
		var pse *PartialStreamError
		retryable := isRetryable(err) || errors.As(err, &pse)
		var retryPolicy RetryableError
		if errors.As(err, &retryPolicy) && !retryPolicy.Retryable() {
			retryable = false
		}
		if !retryable || attempt == maxRetries+1 {
			return Message{}, info, err
		}

		delay := retryDelay(err, attempt-1)

		sink.emit(Event{
			Type:      EventRetry,
			Execution: executionRef(info.Execution),
			Err:       err,
			RetryInfo: &RetryInfo{
				MaxRetries: maxRetries,
				Delay:      delay,
				Err:        err,
			},
		})

		if err := waitForRetry(ctx, info.Execution, delay, sink); err != nil {
			return Message{}, lastInfo, err
		}
	}
	return Message{}, lastInfo, lastErr
}

// recoverRequestContext tries a ready checkpoint, then at most one synchronous
// compaction for a locally rejected or provider-overflowing request.
func recoverRequestContext(ctx context.Context, agentCtx *AgentContext, config LoopConfig, turnIndex, attempt int, sink eventSink, originalErr error, steer func() ([]AgentMessage, error)) (Message, llmCallInfo, error) {
	failedExecution := newModelExecution(turnIndex, attempt-1).Execution
	if config.BackgroundCompaction != nil {
		changed, err := acceptBackground(agentCtx, config, sink)
		if err != nil {
			return Message{}, llmCallInfo{Execution: failedExecution}, err
		}
		if changed {
			sink.emit(Event{Type: EventRetry, Execution: executionRef(failedExecution), Err: originalErr, RetryInfo: &RetryInfo{MaxRetries: 1}})
			msg, info, err := callLLMView(ctx, agentCtx, config, turnIndex, attempt, sink, steer, nil)
			if !errors.Is(err, ErrContextBudgetExceeded) && !IsContextOverflow(err) {
				return msg, info, err
			}
			attempt++
			failedExecution = info.Execution
			originalErr = err
		}
	}
	if config.ContextManager == nil && config.Compactor == nil {
		if IsContextOverflow(originalErr) {
			originalErr = &ContextOverflowError{Cause: fmt.Errorf("no compaction configured: %w", originalErr)}
		}
		return Message{}, llmCallInfo{Execution: failedExecution}, originalErr
	}
	config.BackgroundCompaction.cancelPending()

	sink.emit(Event{
		Type:      EventRetry,
		Execution: executionRef(failedExecution),
		Err:       originalErr,
		RetryInfo: &RetryInfo{
			MaxRetries: 1,
			Err:        fmt.Errorf("context budget recovery, compacting and retrying"),
		},
	})

	reason := CompactReasonOverflow
	var budget *ContextBudgetError
	if errors.As(originalErr, &budget) {
		reason = CompactReasonBudget
	}
	compactExecution := newCompactExecution(turnIndex, reason, 1)
	recoveryCtx := ContextWithExecution(ctx, compactExecution)
	staged := stageArtifacts(config.artifacts)
	input := compactionInput(agentCtx, config, staged, sink)
	if budget != nil {
		input.RequestTokens = &budget.InputTokens
	}
	recovery, err := recoverContext(recoveryCtx, config, compactExecution, input, reason, originalErr, sink)
	if err != nil {
		if errors.Is(originalErr, ErrContextBudgetExceeded) {
			return Message{}, llmCallInfo{Execution: failedExecution}, errors.Join(originalErr, fmt.Errorf("compaction failed: %w", err))
		}
		return Message{}, llmCallInfo{Execution: failedExecution}, &ContextOverflowError{Cause: fmt.Errorf("compaction failed: %w", err)}
	}
	if len(recovery.View) == 0 && !recovery.ShouldCommit {
		if errors.Is(originalErr, ErrContextBudgetExceeded) {
			return Message{}, llmCallInfo{Execution: failedExecution}, originalErr
		}
		return Message{}, llmCallInfo{Execution: failedExecution}, &ContextOverflowError{Cause: errors.New("compaction returned empty prompt view")}
	}
	// A transient recovery view belongs only to this retry. It cannot overwrite
	// history, even when steering is accepted before the retried model call.
	retryView := recovery.View
	if recovery.ShouldCommit {
		result := ContextCommitResult{Messages: recovery.CommitMessages, Usage: recovery.Usage, Changed: true, Compaction: recovery.Compaction}
		if err := acceptContext(agentCtx, config, result, staged, compactExecution, sink); err != nil {
			return Message{}, llmCallInfo{Execution: failedExecution}, err
		}
	}
	return callLLMView(ctx, agentCtx, config, turnIndex, attempt, sink, steer, retryView)
}

// retryDelay calculates the wait duration using exponential backoff.
// Respects Retry-After from rate limit errors. Capped at defaultMaxRetryDelay.
func retryDelay(err error, attempt int) time.Duration {
	maxDelay := defaultMaxRetryDelay
	if after := retryAfterHint(err); after > 0 {
		d := after
		if d > maxDelay {
			d = maxDelay
		}
		return d
	}
	// Exponential backoff: 1s, 2s, 4s, 8s...
	d := time.Duration(math.Pow(2, float64(attempt))) * time.Second
	if d > maxDelay {
		d = maxDelay
	}
	return d
}

// callLLM applies the two-stage pipeline and calls the model.
func callLLM(ctx context.Context, agentCtx *AgentContext, config LoopConfig, turnIndex, attempt int, sink eventSink, steer func() ([]AgentMessage, error)) (Message, llmCallInfo, error) {
	return callLLMView(ctx, agentCtx, config, turnIndex, attempt, sink, steer, nil)
}

func callLLMView(ctx context.Context, agentCtx *AgentContext, config LoopConfig, turnIndex, attempt int, sink eventSink, steer func() ([]AgentMessage, error), retryView []AgentMessage) (Message, llmCallInfo, error) {
	execution := newModelExecution(turnIndex, attempt)
	if parent, ok := ExecutionFromContext(ctx); ok && parent.ID != execution.ID {
		execution.ParentID = parent.ID
	}
	info := llmCallInfo{Execution: execution.Execution}
	if attempt == 1 {
		if _, err := acceptBackground(agentCtx, config, sink); err != nil {
			return Message{}, info, err
		}
	}
	messages := copyMessages(agentCtx.Messages)
	if retryView != nil {
		messages = copyMessages(retryView)
	}
	prepare := func(messages []AgentMessage) ([]AgentMessage, LLMRequest, error) {
		return prepareModelRequest(ctx, agentCtx, config, execution.Execution, messages, sink)
	}
	// Recovery may have queued steering before this retry starts.
	if attempt > 1 && steer != nil {
		pending, err := steer()
		if err != nil {
			return Message{}, info, &steeringCommitError{cause: err}
		}
		messages = append(messages, pending...)
	}
	view, request, err := prepare(messages)
	if err != nil {
		return Message{}, info, &contextPreparationError{cause: err}
	}
	changed := false
	if attempt == 1 && config.BackgroundCompaction == nil && (config.Compactor != nil && config.CompactAt > 0 || config.Compactor == nil && config.ContextManager != nil) {
		tokens, err := EstimateRequestTokens(request)
		if err != nil {
			return Message{}, info, &contextPreparationError{cause: err}
		}
		if config.Compactor == nil || (config.CompactAt > 0 && tokens >= config.CompactAt) {
			coordinate := newCompactExecution(turnIndex, CompactReasonThreshold, 1)
			staged := stageArtifacts(config.artifacts)
			input := compactionInput(agentCtx, config, staged, sink)
			input.RequestTokens = &tokens
			result, err := compactContext(ContextWithExecution(ctx, coordinate), config, coordinate, input, sink)
			if err != nil {
				return Message{}, info, &contextPreparationError{cause: err}
			}
			changed = result.Changed || staged.changed
			if err := acceptContext(agentCtx, config, result, staged, coordinate, sink); err != nil {
				return Message{}, info, err
			}
			if changed {
				messages = copyMessages(agentCtx.Messages)
			}
		}
	}
	// Queue entries arriving during compaction belong to the outgoing request.
	if attempt == 1 && steer != nil {
		pending, err := steer()
		if err != nil {
			return Message{}, info, &steeringCommitError{cause: err}
		}
		if len(pending) > 0 {
			messages = append(messages, pending...)
			changed = true
		}
	}
	if changed {
		view, request, err = prepare(messages)
		if err != nil {
			return Message{}, info, &contextPreparationError{cause: err}
		}
	}
	background := attempt == 1 && config.BackgroundCompaction != nil && config.CompactAt > 0
	reportProjected := func() {
		sink.emit(Event{Type: EventContextProjected, Execution: executionRef(execution.Execution), ContextItems: CollectContextItems(view)})
	}
	if !background && config.MaxInputTokens <= 0 {
		reportProjected()
	}

	execution.Request = request
	execution.Artifacts = config.artifacts
	// Only the conversation call projects stream facts into live message events.
	started := false
	runEmit, _ := ctx.Value(modelEventSinkKey{}).(func(Event))
	ctx = context.WithValue(ctx, modelEventSinkKey{}, func(event Event) {
		if runEmit != nil {
			runEmit(event)
		}
		if event.Type == EventModelStream && event.Execution.ID == execution.ID {
			emitConversationProgress(*event.ModelStream, execution.Execution, sink, &started)
		}
	})
	var admit func(LLMRequest) error
	if config.MaxInputTokens > 0 || background {
		admit = func(req LLMRequest) error {
			tokens, err := EstimateRequestTokens(req)
			if err != nil {
				return &contextPreparationError{cause: err}
			}
			if config.MaxInputTokens > 0 && tokens > config.MaxInputTokens {
				return &ContextBudgetError{InputTokens: tokens, MaxInputTokens: config.MaxInputTokens}
			}
			if background && tokens >= config.CompactAt {
				config.BackgroundCompaction.start(agentCtx, config, turnIndex, tokens, request.Tools, sink)
			}
			reportProjected()
			return nil
		}
	}
	result, err := config.ModelExecutor.call(ctx, config.Model, execution, admit)
	if err == nil && !started {
		sink.emit(Event{Type: EventMessageStart, Execution: executionRef(execution.Execution), Message: result.Message})
	}

	info.HasCompletedToolCalls = result.HasCompletedToolCalls
	return result.Message, info, err
}

// modelExecutionID is derived from the turn rather than the physical attempt so a
// retry—or a run reloaded from the preceding turn boundary—addresses the
// same logical call. Hosts that persist calls must scope this opaque ID with
// their own run identity.
func modelExecutionID(turnIndex int) string {
	return fmt.Sprintf("model-%d", turnIndex)
}

func newModelExecution(turnIndex, attempt int) ModelExecution {
	return ModelExecution{Execution: Execution{
		ID:        modelExecutionID(turnIndex),
		Kind:      ExecutionKindModel,
		TurnIndex: turnIndex,
		Attempt:   attempt,
	}}
}

func newCompactExecution(turnIndex int, reason CompactReason, attempt int) Execution {
	return Execution{
		ID:        fmt.Sprintf("compact-%d-%s", turnIndex, reason),
		Kind:      ExecutionKindCompact,
		TurnIndex: turnIndex,
		Attempt:   attempt,
	}
}

// markLastMessageForCache returns a copy of messages with cache_control attached
// to the metadata of the last non-system message. System messages are skipped so
// trailing per-turn reminders (which change every turn) don't end up carrying
// the breakpoint. The caller's slice and the original Message values are left
// untouched.
func markLastMessageForCache(messages []Message, cacheControl string) []Message {
	idx := -1
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role != RoleSystem {
			idx = i
			break
		}
	}
	if idx < 0 {
		return messages
	}
	out := slices.Clone(messages)
	md := maps.Clone(out[idx].Metadata)
	if md == nil {
		md = map[string]any{}
	}
	md["cache_control"] = cacheControl
	out[idx].Metadata = md
	return out
}

func emitConversationProgress(event StreamEvent, execution Execution, sink eventSink, started *bool) {
	switch event.Type {
	case StreamEventTextStart, StreamEventThinkingStart, StreamEventToolCallStart,
		StreamEventTextDelta, StreamEventThinkingDelta, StreamEventToolCallDelta:
		if !*started {
			*started = true
			sink.emit(Event{Type: EventMessageStart, Execution: executionRef(execution), Message: event.Message})
		}
	}
	switch event.Type {
	case StreamEventTextDelta, StreamEventThinkingDelta, StreamEventToolCallDelta:
		var kind DeltaKind
		switch event.Type {
		case StreamEventThinkingDelta:
			kind = DeltaThinking
		case StreamEventToolCallDelta:
			kind = DeltaToolCall
		}
		sink.emit(Event{Type: EventMessageUpdate, Execution: executionRef(execution), Message: event.Message, Delta: event.Delta, DeltaKind: kind, ToolID: event.ToolID})
	}
}

func prepareModelRequest(ctx context.Context, conversation *AgentContext, config LoopConfig, coordinate Execution, messages []AgentMessage, sink eventSink) ([]AgentMessage, LLMRequest, error) {
	if config.Project != nil {
		projected, err := projectContextView(ctx, config.Project, coordinate, ProjectInput{Messages: copyMessages(messages), Artifacts: readOnlyArtifacts{config.artifacts}}, sink)
		if err != nil {
			return nil, LLMRequest{}, err
		}
		messages = projected
	}
	return messages, buildModelRequest(conversation, config, messages), nil
}

func buildModelRequest(agentCtx *AgentContext, config LoopConfig, messages []AgentMessage) LLMRequest {
	return buildRequestWithTools(agentCtx, config, messages, buildToolSpecs(agentCtx.Tools))
}

func buildRequestWithTools(agentCtx *AgentContext, config LoopConfig, messages []AgentMessage, toolSpecs []ToolSpec) LLMRequest {
	// Stage 2: AgentMessage[] → Message[] + repair tool-call / tool-result
	// pairing for provider compatibility.
	llmMessages := RepairMessageSequence(ToMessages(messages))

	// Prepend the static system prompt as first message(s). Keeping it at the
	// head and byte-stable across turns lets providers with prefix-based
	// caching (OpenAI) serve it from cache.
	var prefix []Message
	if len(agentCtx.SystemBlocks) > 0 {
		for _, b := range agentCtx.SystemBlocks {
			m := SystemMsg(b.Text)
			if b.CacheControl != "" {
				m.Metadata = map[string]any{"cache_control": b.CacheControl}
			}
			prefix = append(prefix, m)
		}
	} else if agentCtx.SystemPrompt != "" {
		m := SystemMsg(agentCtx.SystemPrompt)
		if config.CacheLastMessage != "" {
			// Cache floor: pin the static system prompt with its own
			// breakpoint so a fresh session — or a turn whose tail entry was
			// evicted — still reads the system+tools prefix from cache.
			// SystemBlocks users control placement explicitly and are left
			// untouched.
			m.Metadata = map[string]any{"cache_control": config.CacheLastMessage}
		}
		prefix = append(prefix, m)
	}
	if len(prefix) > 0 {
		llmMessages = append(prefix, llmMessages...)
	}

	// Place a single cache write breakpoint on the last non-system message when
	// the application has opted into explicit cache orchestration. The helper
	// scans from the tail and skips system reminders, so the breakpoint lands
	// on the freshest user input / tool_result / assistant turn — whichever is
	// last in this request. Inside a tool loop this means each LLM call writes
	// an entry covering the latest tool_use+tool_result, so the next call in
	// the loop reads them from cache instead of re-uploading.
	if config.CacheLastMessage != "" {
		llmMessages = markLastMessageForCache(llmMessages, config.CacheLastMessage)
	}

	// Build per-call options
	var callOpts []CallOption

	// Thinking level. Forward any explicit level, including ThinkingOff — the
	// litellm adapter translates "off" into an explicit disabled-thinking request
	// so models that think by default can actually be turned off. Empty means
	// "unset": leave it to the provider/model default.
	if config.ThinkingLevel != "" {
		callOpts = append(callOpts, WithThinking(config.ThinkingLevel))
	}

	// Prompt-cache routing identity — forwarded per call so the adapter can
	// gate it on provider capability.
	if config.PromptCacheKey != "" {
		callOpts = append(callOpts, WithCallPromptCacheKey(config.PromptCacheKey))
	}

	callConfig := ResolveCallConfig(callOpts)
	return LLMRequest{Messages: llmMessages, Tools: toolSpecs, Config: &callConfig}
}
func compactionInput(conversation *AgentContext, config LoopConfig, staged *memoryArtifactManager, sink eventSink) CompactInput {
	return CompactInput{Messages: copyMessages(conversation.Messages), Artifacts: staged, ModelExecutor: config.ModelExecutor,
		BuildRequest: func(ctx context.Context, prefix []AgentMessage) (LLMRequest, error) {
			e, _ := ExecutionFromContext(ctx)
			_, req, err := prepareModelRequest(ctx, conversation, config, e, prefix, sink)
			return req, err
		},
	}
}
