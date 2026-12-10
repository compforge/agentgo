package agentgo

import (
	"context"
	"errors"
	"strings"
	"testing"
)

type budgetCompactorFunc func(context.Context, CompactInput, CompactReason) (*HistoryReplacement, error)

func (f budgetCompactorFunc) Compact(ctx context.Context, input CompactInput, reason CompactReason) (*HistoryReplacement, error) {
	return f(ctx, input, reason)
}

func TestInputLimitMeasuresFinalMiddlewareRequest(t *testing.T) {
	toolSpec := ToolSpec{Name: "large", Description: strings.Repeat("schema ", 120)}
	calls := 0
	model := sequentialModel(func(_ int, _ *LLMRequest) (*LLMResponse, error) {
		calls++
		return &LLMResponse{Message: assistantMsg("done", StopReasonStop)}, nil
	})
	events := runTestLoop(t, []AgentMessage{UserMsg("tiny")}, AgentContext{}, LoopConfig{
		Model: model, MaxInputTokens: 80, MaxRetries: 3,
		ModelExecutor: NewModelExecutor(ModelExecutorConfig{Middlewares: []ModelMiddleware{
			func(ctx context.Context, call ModelExecution, next ModelExecuteFunc) (ModelResult, error) {
				call.Request.Tools = append(call.Request.Tools, toolSpec)
				return next(ctx, call)
			},
		}}),
	})
	end, _ := findEvent(events, EventAgentEnd)
	var budget *ContextBudgetError
	if !errors.As(end.Err, &budget) || budget.MaxInputTokens != 80 || budget.InputTokens <= 80 || calls != 0 {
		t.Fatalf("end=%v budget=%+v model_calls=%d", end.Err, budget, calls)
	}
	if _, ok := findEvent(events, EventModelRequest); ok {
		t.Fatal("rejected input was reported as dispatched")
	}
}

func TestInputBudgetRechecksSynchronousReplacement(t *testing.T) {
	for _, test := range []struct {
		name, checkpoint string
		wantCalls        int
	}{
		{"fits", "summary", 1}, {"still too large", strings.Repeat("checkpoint ", 120), 0},
	} {
		t.Run(test.name, func(t *testing.T) {
			modelCalls, compacts := 0, 0
			events := runTestLoop(t, []AgentMessage{UserMsg(strings.Repeat("old history ", 150)), UserMsg("latest")}, AgentContext{}, LoopConfig{
				MaxInputTokens: 80, MaxRetries: 3,
				Model: sequentialModel(func(_ int, req *LLMRequest) (*LLMResponse, error) {
					modelCalls++
					if len(req.Messages) != 2 || req.Messages[1].TextContent() != "latest" {
						t.Errorf("wrong retry history: %v", req.Messages)
					}
					return &LLMResponse{Message: assistantMsg("done", StopReasonStop)}, nil
				}),
				Compactor: budgetCompactorFunc(func(_ context.Context, input CompactInput, reason CompactReason) (*HistoryReplacement, error) {
					compacts++
					if reason != CompactReasonBudget || input.RequestTokens == nil || *input.RequestTokens <= 80 {
						t.Errorf("wrong hard-limit recovery: reason=%s tokens=%v", reason, input.RequestTokens)
					}
					return &HistoryReplacement{End: 1, Messages: []AgentMessage{UserMsg(test.checkpoint)}}, nil
				}),
			})
			end, _ := findEvent(events, EventAgentEnd)
			if compacts != 1 || modelCalls != test.wantCalls || (test.wantCalls == 1 && end.Err != nil) || (test.wantCalls == 0 && !errors.Is(end.Err, ErrContextBudgetExceeded)) {
				t.Fatalf("end=%v compacts=%d model_calls=%d", end.Err, compacts, modelCalls)
			}
		})
	}
}

func TestBackgroundCheckpointKeepsAppendedHistoryAcrossRuns(t *testing.T) {
	history := UserMsg(strings.Repeat("prior evidence ", 60))
	release := make(chan struct{})
	background := NewBackgroundCompaction(t.Context(), budgetCompactorFunc(func(ctx context.Context, input CompactInput, reason CompactReason) (*HistoryReplacement, error) {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-release:
		}
		if reason != CompactReasonThreshold || len(input.Messages) != 1 {
			t.Errorf("unstable background input: %d %s", len(input.Messages), reason)
		}
		return &HistoryReplacement{End: 1, Messages: []AgentMessage{UserMsg("checkpoint")}, Summarized: true}, nil
	}))
	cfg := LoopConfig{Model: mockModel(assistantMsg("answer", StopReasonStop)), CompactAt: 50, MaxInputTokens: 500, BackgroundCompaction: background}
	first := runTestLoop(t, []AgentMessage{history}, AgentContext{}, cfg)
	end, _ := findEvent(first, EventAgentEnd)
	if end.Err != nil || end.State == nil || len(end.State.Messages) != 2 {
		t.Fatalf("first run waited or failed: %+v", end)
	}
	if _, ok := findEvent(first, EventContextCompacted); ok {
		t.Fatal("background task published before ready")
	}
	background.mu.Lock()
	pending := background.pending
	background.mu.Unlock()
	if pending == nil {
		t.Fatal("missing checkpoint task")
	}
	close(release)
	select {
	case <-pending.done:
	case <-t.Context().Done():
		t.Fatal(t.Context().Err())
	}
	cfg.Model = sequentialModel(func(_ int, req *LLMRequest) (*LLMResponse, error) {
		if len(req.Messages) != 3 || req.Messages[0].TextContent() != "checkpoint" || req.Messages[1].TextContent() != "answer" || req.Messages[2].TextContent() != "steering" {
			t.Errorf("retry lost accepted suffix: %v", req.Messages)
		}
		return &LLMResponse{Message: assistantMsg("second answer", StopReasonStop)}, nil
	})
	second := runTestLoop(t, []AgentMessage{UserMsg("steering")}, AgentContext{Messages: end.State.Messages}, cfg)
	compacted, ok := findEvent(second, EventContextCompacted)
	if !ok || compacted.Compaction == nil || !compacted.Compaction.Committed {
		t.Fatal("ready checkpoint did not commit")
	}
}

func TestBackgroundCheckpointRejectsStaleHistory(t *testing.T) {
	background := NewBackgroundCompaction(t.Context(), budgetCompactorFunc(func(context.Context, CompactInput, CompactReason) (*HistoryReplacement, error) {
		return &HistoryReplacement{End: 1, Messages: []AgentMessage{UserMsg("obsolete")}}, nil
	}))
	cfg := LoopConfig{BackgroundCompaction: background, artifacts: newArtifactManager()}
	events := make(chan Event, 8)
	sink := eventSink{ctx: t.Context(), ch: events}
	original := AgentContext{Messages: []AgentMessage{UserMsg("original")}}
	background.start(&original, cfg, 1, 100, nil, sink)
	select {
	case <-background.pending.done:
	case <-t.Context().Done():
		t.Fatal(t.Context().Err())
	}
	current := AgentContext{Messages: []AgentMessage{UserMsg("restored")}}
	changed, err := acceptBackground(&current, cfg, sink)
	close(events)
	if err != nil || changed || current.Messages[0].TextContent() != "restored" {
		t.Fatalf("stale checkpoint changed history: %v %v", changed, err)
	}
	observed, ok := findEvent(collectEvents(events), EventContextPrepareEnd)
	if !ok || observed.Err == nil {
		t.Fatal("stale checkpoint discard is missing from events")
	}
}

func TestHardLimitCancelsInFlightCheckpointAndRecovers(t *testing.T) {
	started := make(chan struct{})
	canceled := make(chan struct{})
	background := NewBackgroundCompaction(t.Context(), budgetCompactorFunc(func(ctx context.Context, _ CompactInput, _ CompactReason) (*HistoryReplacement, error) {
		close(started)
		<-ctx.Done()
		close(canceled)
		return nil, ctx.Err()
	}))
	policy := budgetCompactorFunc(func(_ context.Context, input CompactInput, reason CompactReason) (*HistoryReplacement, error) {
		if reason != CompactReasonBudget || len(input.Messages) != 3 {
			t.Errorf("unexpected recovery: %s %#v", reason, input.Messages)
		}
		return &HistoryReplacement{End: 1, Messages: []AgentMessage{UserMsg("short")}}, nil
	})
	cfg := LoopConfig{
		Model:     mockModel(assistantMsg("first", StopReasonStop)),
		CompactAt: 5, MaxInputTokens: 80, BackgroundCompaction: background, Compactor: policy,
	}
	first := runTestLoop(t, []AgentMessage{UserMsg(strings.Repeat("old ", 40))}, AgentContext{}, cfg)
	end, _ := findEvent(first, EventAgentEnd)
	if end.Err != nil || end.State == nil {
		t.Fatalf("first run failed: %v", end.Err)
	}
	select {
	case <-started:
	case <-t.Context().Done():
		t.Fatal(t.Context().Err())
	}
	cfg.Model = sequentialModel(func(_ int, req *LLMRequest) (*LLMResponse, error) {
		if req.Messages[0].TextContent() != "short" {
			t.Error("hard recovery did not use the replacement")
		}
		return &LLMResponse{Message: assistantMsg("done", StopReasonStop)}, nil
	})
	second := runTestLoop(t, []AgentMessage{UserMsg(strings.Repeat("new ", 50))}, AgentContext{Messages: end.State.Messages}, cfg)
	final, _ := findEvent(second, EventAgentEnd)
	if final.Err != nil {
		t.Fatal(final.Err)
	}
	select {
	case <-canceled:
	case <-t.Context().Done():
		t.Fatal(t.Context().Err())
	}
}
