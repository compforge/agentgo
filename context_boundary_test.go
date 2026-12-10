package agentgo_test

import (
	"context"
	"reflect"
	"strings"
	"testing"

	"github.com/compforge/agentgo"
	agentcontext "github.com/compforge/agentgo/context"
)

func TestTransformDoesNotReplaceAcceptedBaseline(t *testing.T) {
	engine := agentcontext.NewEngine(agentcontext.EngineConfig{ContextWindow: 10000})
	project := func(_ context.Context, input agentgo.ProjectInput) ([]agentgo.AgentMessage, error) {
		out := []agentgo.AgentMessage{}
		for _, m := range input.Messages {
			if m.TextContent() != "omit" {
				out = append(out, m)
			}
		}
		return out, nil
	}
	polls, observed := 0, 0
	var final *agentgo.AgentState
	for event := range agentgo.AgentLoopContinue(t.Context(), agentgo.AgentContext{Messages: []agentgo.AgentMessage{agentgo.UserMsg("omit"), agentgo.UserMsg("keep")}}, agentgo.LoopConfig{
		ContextManager: engine, Project: project, Model: executionTestModel{reply: "done"},
		GetSteeringMessages: func() []agentgo.AgentMessage {
			polls++
			if polls == 2 {
				return []agentgo.AgentMessage{agentgo.UserMsg("late steering")}
			}
			return nil
		},
		ModelExecutor: agentgo.NewModelExecutor(agentgo.ModelExecutorConfig{Middlewares: []agentgo.ModelMiddleware{func(ctx context.Context, execution agentgo.ModelExecution, next agentgo.ModelExecuteFunc) (agentgo.ModelResult, error) {
			observed = engine.Snapshot().TranscriptMessages
			return next(ctx, execution)
		}}}),
	}) {
		if event.Type == agentgo.EventAgentEnd {
			final = event.State
		}
	}
	if final == nil || len(final.Messages) != 4 {
		t.Fatalf("unexpected baseline: %+v", final)
	}
	if observed != 3 {
		t.Fatalf("actual runtime baseline has 3 messages before reply, engine observed baseline has %d", observed)
	}
}

func TestAfterTurnArtifactIncludedInCheckpoint(t *testing.T) {
	var afterCalled bool
	var checkpoint *agentgo.AgentState
	events := agentgo.AgentLoop(t.Context(), []agentgo.AgentMessage{agentgo.UserMsg("go")}, agentgo.AgentContext{}, agentgo.LoopConfig{
		Model: executionTestModel{reply: "done"},
		AfterTurn: func(_ context.Context, turn agentgo.AfterTurnContext) error {
			afterCalled = true
			return turn.Artifacts.AddArtifact(runtimeArtifact{"turn", "complete"}, true)
		},
	})
	for event := range events {
		if event.Type == agentgo.EventTurnEnd {
			checkpoint = event.State
		}
	}
	if !afterCalled || checkpoint == nil {
		t.Fatal("missing boundary")
	}
	replayCalls := 0
	var restored *agentgo.AgentState
	for event := range agentgo.AgentLoopContinue(t.Context(), agentgo.AgentContext{Messages: checkpoint.Messages}, agentgo.LoopConfig{
		InitialState: *checkpoint, Model: executionTestModel{reply: "done"},
		AfterTurn: func(_ context.Context, turn agentgo.AfterTurnContext) error { replayCalls++; return nil },
	}) {
		if event.Type == agentgo.EventAgentEnd {
			restored = event.State
		}
	}
	if restored == nil {
		t.Fatal("missing resumed state")
	}
	if len(restored.Artifacts) != 1 {
		t.Fatalf("completed-turn checkpoint has %d artifacts; after resume %d artifacts, AfterTurn replays=%d", len(checkpoint.Artifacts), len(restored.Artifacts), replayCalls)
	}
}

func TestCompactionUsesAssembledRequestBudget(t *testing.T) {
	original := agentgo.UserMsg(strings.Repeat("large raw artifact ", 1000))
	for _, test := range []struct {
		name, system, tool string
		wantCompact        bool
	}{
		{name: "projected history fits"},
		{name: "system prompt crosses threshold", system: strings.Repeat("system ", 500), wantCompact: true},
		{name: "tool schema crosses threshold", tool: strings.Repeat("schema ", 500), wantCompact: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			projections, compactions, requests := 0, 0, 0
			policy := artifactCompactorFunc(func(_ context.Context, input agentgo.CompactInput, reason agentgo.CompactReason) ([]agentgo.AgentMessage, error) {
				compactions++
				if reason != agentgo.CompactReasonThreshold || input.RequestTokens == nil || *input.RequestTokens < 100 || input.Messages[0].TextContent() != original.TextContent() {
					t.Fatal("wrong budget or baseline")
				}
				return []agentgo.AgentMessage{agentgo.UserMsg("checkpoint")}, nil
			})
			opts := []agentgo.AgentOption{agentgo.WithModel(executionTestModel{reply: "done"}), agentgo.WithSystemPrompt(test.system),
				agentgo.WithProject(func(_ context.Context, input agentgo.ProjectInput) ([]agentgo.AgentMessage, error) {
					projections++
					if input.Messages[0].TextContent() == original.TextContent() {
						return []agentgo.AgentMessage{agentgo.UserMsg("small reference")}, nil
					}
					return input.Messages, nil
				}), agentgo.WithCompactor(100, policy),
				agentgo.WithModelExecutor(agentgo.NewModelExecutor(agentgo.ModelExecutorConfig{Middlewares: []agentgo.ModelMiddleware{
					func(ctx context.Context, e agentgo.ModelExecution, next agentgo.ModelExecuteFunc) (agentgo.ModelResult, error) {
						requests++
						want := "small reference"
						if test.wantCompact {
							want = "checkpoint"
						}
						if e.Request.Messages[len(e.Request.Messages)-1].TextContent() != want {
							t.Fatalf("sent wrong view")
						}
						return next(ctx, e)
					},
				}}))}
			if test.tool != "" {
				opts = append(opts, agentgo.WithTools(agentgo.NewFuncTool("read", "read", map[string]any{"description": test.tool}, nil)))
			}
			agent := agentgo.NewAgent(opts...)
			if err := agent.PromptMessages(t.Context(), original); err != nil {
				t.Fatal(err)
			}
			agent.WaitForIdle()
			want := 0
			if test.wantCompact {
				want = 1
			}
			if requests != 1 || compactions != want || projections != 1+want || agent.State().Error != "" {
				t.Fatalf("requests=%d compactions=%d projections=%d error=%s", requests, compactions, projections, agent.State().Error)
			}
		})
	}
}

func TestHistoryReplacementKeepsClosedToolGroups(t *testing.T) {
	call := agentgo.Message{Role: agentgo.RoleAssistant, Content: []agentgo.ContentBlock{
		agentgo.ToolCallBlock(agentgo.ToolCall{ID: "a", Name: "read"}), agentgo.ToolCallBlock(agentgo.ToolCall{ID: "b", Name: "read"}),
	}}
	h := []agentgo.AgentMessage{agentgo.UserMsg("task"), call, agentgo.ToolResultMsg("a", []byte("1"), false), agentgo.ToolResultMsg("b", []byte("2"), false), agentgo.UserMsg("tail")}
	for _, change := range []agentgo.HistoryReplacement{{Start: 1, End: 3}, {Start: 2, End: 4}, {Start: -1, End: 4}, {Start: 1, End: 4, Messages: []agentgo.AgentMessage{call}}} {
		if _, err := change.Apply(h); err == nil {
			t.Fatalf("accepted invalid range %+v", change)
		}
	}
	change := agentgo.HistoryReplacement{Start: 1, End: 4, Messages: []agentgo.AgentMessage{agentgo.UserMsg("checkpoint")}}
	got, err := change.Apply(h)
	if err != nil || len(got) != 3 || !reflect.DeepEqual(got[0], h[0]) || !reflect.DeepEqual(got[2], h[4]) {
		t.Fatalf("replacement=%v error=%v", got, err)
	}
}
