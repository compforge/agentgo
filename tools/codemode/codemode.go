// Package codemode provides an opt-in AgentGo tool for composing host tools in
// JavaScript. One sandbox owns the compiled QuickJS/WASM engine; each Execute
// gets an isolated instance and only the child tools granted by the host.
package codemode

import (
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/compforge/agentgo"
	"github.com/iota-uz/kafig/kafig-go"
)

// Limits apply separately to each script. Zero uses the documented default.
// AgentGo's MaxToolConcurrency and the children's concurrency policies govern scheduling.
type Limits struct {
	Timeout        time.Duration // 30 seconds, including child calls
	MaxCalls       int           // 64 calls, including failed calls
	MaxOutputBytes int           // 32 KiB of serialized result before truncation
}

type Tool struct {
	engine      *kafig.Runtime
	limits      Limits
	children    []agentgo.Tool
	description string
	setup       string
}

var _ agentgo.ToolGroup = (*Tool)(nil)

//go:embed tools.js
var bootstrap string

// New compiles the engine once. Reuse the tool across runs and close it after
// those runs finish. Children are granted explicitly even if hidden at the top level.
func New(ctx context.Context, limits Limits, children ...agentgo.Tool) (*Tool, error) {
	if limits.Timeout < 0 || limits.MaxCalls < 0 || limits.MaxOutputBytes < 0 {
		return nil, errors.New("codemode limits must be non-negative")
	}
	if limits.Timeout == 0 {
		limits.Timeout = 30 * time.Second
	}
	if limits.MaxCalls == 0 {
		limits.MaxCalls = 64
	}
	if limits.MaxOutputBytes == 0 {
		limits.MaxOutputBytes = 32 << 10
	}
	names := make([]string, 0, len(children))
	var desc strings.Builder
	desc.WriteString("Run an async JavaScript function body. Call the listed tools with await tools[name](args), and return only the JSON evidence needed. Only the return value reaches the conversation.\n")
	for _, t := range children {
		if t == nil || t.Name() == "" || slices.Contains(names, t.Name()) {
			return nil, errors.New("codemode children require unique non-empty names")
		}
		params, err := json.Marshal(t.Schema())
		if err != nil {
			return nil, fmt.Errorf("codemode child %q schema: %w", t.Name(), err)
		}
		names = append(names, t.Name())
		fmt.Fprintf(&desc, "\n%q: %s. Arguments: %s", t.Name(), t.Description(), params)
	}
	toolNames, _ := json.Marshal(names)
	engine, err := kafig.New(ctx, kafig.WithWASMMemoryLimitPages(1024))
	if err != nil {
		return nil, err
	}
	return &Tool{
		engine:      engine,
		limits:      limits,
		children:    slices.Clone(children),
		description: desc.String(),
		setup:       fmt.Sprintf("(%s)(%s,%d)", bootstrap, toolNames, limits.MaxCalls),
	}, nil
}

func (t *Tool) Close(ctx context.Context) error { return t.engine.Close(ctx) }
func (t *Tool) Name() string                    { return "codemode" }
func (t *Tool) Description() string             { return t.description }
func (t *Tool) ChildTools() []agentgo.Tool      { return slices.Clone(t.children) }
func (t *Tool) Schema() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"script": map[string]any{"type": "string", "description": "Async JavaScript function body"},
		},
		"required": []string{"script"},
	}
}

func (t *Tool) Execute(ctx context.Context, args json.RawMessage) (json.RawMessage, error) {
	var input struct {
		Script string `json:"script"`
	}
	if err := json.Unmarshal(args, &input); err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(ctx, t.limits.Timeout)
	defer cancel()
	router := kafig.NewRPCRouter()
	for _, child := range t.children {
		name := child.Name()
		router.WithAsync(name, func(ctx context.Context, args json.RawMessage) (json.RawMessage, error) {
			result, err := agentgo.CallChildTool(ctx, name, args)
			if err != nil {
				return nil, err
			}
			if result.IsError {
				var message string
				if json.Unmarshal(result.Content, &message) != nil {
					message = string(result.Content)
				}
				return nil, errors.New(message)
			}
			if len(result.Content) == 0 {
				return nil, nil
			}
			if !json.Valid(result.Content) {
				return json.Marshal(string(result.Content))
			}
			return result.Content, nil
		})
	}
	vm, err := t.engine.Instance(ctx, kafig.WithRouter(router), kafig.WithJSMemoryLimit(16<<20))
	if err != nil {
		return nil, err
	}
	defer vm.Close(context.WithoutCancel(ctx))
	if _, err = vm.Eval(ctx, t.setup); err != nil {
		return nil, err
	}
	out, err := vm.Eval(ctx, "await (async () => {\n"+input.Script+"\n})()", kafig.WithAsync())
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, errors.New(prefix(err.Error(), t.limits.MaxOutputBytes))
	}
	if len(out) == 0 {
		return nil, errors.New("codemode script ended without settling its result")
	}
	if len(out) <= t.limits.MaxOutputBytes {
		return out, nil
	}
	return json.Marshal(struct {
		Truncated bool   `json:"truncated"`
		Preview   string `json:"preview"`
	}{true, prefix(string(out), t.limits.MaxOutputBytes)})
}

func prefix(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return strings.ToValidUTF8(s[:n], "")
}
