package codemode_test

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/compforge/agentgo"
	"github.com/compforge/agentgo/tools/codemode"
)

// scriptedModel emits a tool call and retains the actual next model input.
type scriptedModel struct {
	agentgo.ChatModel
	script   string
	requests [][]agentgo.Message
}

func (m *scriptedModel) SupportsTools() bool { return true }
func (m *scriptedModel) GenerateStream(_ context.Context, msgs []agentgo.Message, _ []agentgo.ToolSpec, _ ...agentgo.CallOption) (<-chan agentgo.StreamEvent, error) {
	m.requests = append(m.requests, msgs)
	msg := agentgo.Message{Role: agentgo.RoleAssistant, StopReason: agentgo.StopReasonStop, Content: []agentgo.ContentBlock{agentgo.TextBlock("done")}}
	if len(m.requests) == 1 {
		args, _ := json.Marshal(map[string]string{"script": m.script})
		msg.Content = []agentgo.ContentBlock{agentgo.ToolCallBlock(agentgo.ToolCall{ID: "parent", Name: "codemode", Args: args})}
		msg.StopReason = agentgo.StopReasonToolUse
	}
	out := make(chan agentgo.StreamEvent, 1)
	out <- agentgo.StreamEvent{Type: agentgo.StreamEventDone, Message: msg, StopReason: msg.StopReason}
	close(out)
	return out, nil
}

func TestCodeModeThroughLoop(t *testing.T) {
	search := agentgo.NewFuncTool("search", "Find matching lines", nil, func(context.Context, json.RawMessage) (json.RawMessage, error) {
		return json.RawMessage(`{"line":9,"extra":"private-intermediate"}`), nil
	})
	read := agentgo.NewFuncTool("read", "Read line", nil, func(ctx context.Context, args json.RawMessage) (json.RawMessage, error) {
		if string(args) != `{"line":10}` {
			return nil, errors.New("gate rewrite missing")
		}
		if _, err := agentgo.CallChildTool(ctx, "search", nil); err == nil {
			return nil, errors.New("leaf inherited a grant")
		}
		return json.RawMessage(`"selected"`), nil
	})
	denied := agentgo.NewFuncTool("denied", "Denied tool", nil, func(context.Context, json.RawMessage) (json.RawMessage, error) {
		t.Error("denied tool ran")
		return nil, nil
	})
	tool, err := codemode.New(t.Context(), codemode.Limits{MaxCalls: 3}, search, read, denied)
	if err != nil {
		t.Fatal(err)
	}
	defer tool.Close(context.Background())
	model := &scriptedModel{script: `const hit = await tools.search({});
try { await tools.denied({}); } catch (e) { if (!String(e).includes("denied by test")) throw e; }
const answer = await tools.read({line: hit.line});
try { await tools.read({}); } catch (e) { if (String(e).includes("call limit")) return answer; throw e; }
throw new Error("missing call limit");`}
	var nested []string
	cfg := agentgo.LoopConfig{Model: model, ToolGate: func(_ context.Context, r agentgo.GateRequest) (*agentgo.GateDecision, error) {
		switch r.Call.Name {
		case "denied":
			return &agentgo.GateDecision{Reason: "denied by test"}, nil
		case "read":
			if string(r.Call.Args) != `{"line":9}` {
				t.Errorf("dependent args %s", r.Call.Args)
			}
			return &agentgo.GateDecision{Allowed: true, UpdatedArgs: json.RawMessage(`{"line":10}`)}, nil
		}
		return nil, nil
	}, ToolMiddlewares: []agentgo.ToolMiddleware{func(ctx context.Context, e agentgo.ToolExecution, next agentgo.ToolExecuteFunc) (agentgo.ToolResult, error) {
		if e.ParentID == "parent" {
			nested = append(nested, e.Call.Name)
		}
		return next(ctx, e)
	}}}
	children := map[string]bool{}
	for ev := range agentgo.AgentLoop(t.Context(), []agentgo.AgentMessage{agentgo.UserMsg("investigate")}, agentgo.AgentContext{Tools: []agentgo.Tool{tool}}, cfg) {
		if ev.Type == agentgo.EventToolExecEnd && ev.Execution.ParentID == "parent" {
			children[ev.Tool] = ev.IsError
		}
	}
	if strings.Join(nested, ",") != "search,denied,read" || len(children) != 3 || !children["denied"] || children["read"] {
		t.Fatalf("middleware=%v children=%v", nested, children)
	}
	if len(model.requests) != 2 {
		t.Fatalf("model calls: %d", len(model.requests))
	}
	var toolMessages []agentgo.Message
	for _, msg := range model.requests[1] {
		if msg.Role == agentgo.RoleTool {
			toolMessages = append(toolMessages, msg)
		}
	}
	raw, _ := json.Marshal(toolMessages)
	if len(toolMessages) != 1 || !strings.Contains(string(raw), "selected") || strings.Contains(string(raw), "private-intermediate") {
		t.Fatalf("model-visible tool results: %s", raw)
	}
}

func TestSandboxLimits(t *testing.T) {
	tool, err := codemode.New(t.Context(), codemode.Limits{MaxOutputBytes: 6, Timeout: 200 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	defer tool.Close(context.Background())
	run := func(script string) (json.RawMessage, error) {
		args, _ := json.Marshal(map[string]string{"script": script})
		return tool.Execute(t.Context(), args)
	}
	r, err := run(`globalThis.mark=1; return "文文文";`)
	if err != nil || string(r) != `{"truncated":true,"preview":"\"文"}` {
		t.Fatalf("truncation: %s %v", r, err)
	}
	r, err = run(`return typeof globalThis.mark === "undefined" && typeof host === "undefined";`)
	if err != nil || string(r) != "true" {
		t.Fatalf("isolation: %s %v", r, err)
	}
	if _, err = run("while (true) {}"); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("deadline: %v", err)
	}
}

type parallelRead struct{ *agentgo.FuncTool }

func (parallelRead) ConcurrencySafe(json.RawMessage) bool { return true }

func TestCodeModeCancelsRunningAndQueuedChildren(t *testing.T) {
	var started, finished atomic.Int32
	wait := parallelRead{agentgo.NewFuncTool("wait", "Wait for cancellation", nil,
		func(ctx context.Context, _ json.RawMessage) (json.RawMessage, error) {
			started.Add(1)
			<-ctx.Done()
			finished.Add(1)
			return nil, ctx.Err()
		})}
	tool, err := codemode.New(t.Context(), codemode.Limits{Timeout: 500 * time.Millisecond}, wait)
	if err != nil {
		t.Fatal(err)
	}
	defer tool.Close(context.Background())
	model := &scriptedModel{script: `return await Promise.all([1,2,3].map(n=>tools.wait({n})));`}
	cfg := agentgo.LoopConfig{Model: model, MaxToolConcurrency: 2}
	ends := 0
	parentFailed := false
	for ev := range agentgo.AgentLoop(t.Context(), []agentgo.AgentMessage{agentgo.UserMsg("wait")}, agentgo.AgentContext{Tools: []agentgo.Tool{tool}}, cfg) {
		if ev.Type != agentgo.EventToolExecEnd {
			continue
		}
		if ev.Execution.ParentID == "parent" {
			ends++
		} else if ev.ToolID == "parent" {
			parentFailed = ev.IsError
			if ends != 3 {
				t.Errorf("parent ended after %d of 3 child terminal events", ends)
			}
		}
	}
	if !parentFailed || started.Load() != 2 || finished.Load() != 2 {
		t.Fatalf("failed=%t started=%d finished=%d", parentFailed, started.Load(), finished.Load())
	}
}
