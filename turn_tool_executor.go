package agentgo

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
)

type turnToolEntry struct {
	ctx               context.Context
	finished          chan struct{} // used by a nested caller awaiting this entry
	execution         ToolExecution
	safe              bool
	failCount         int
	interruptBehavior InterruptBehavior

	started bool
	done    bool
	result  ToolResult
	cancel  context.CancelFunc
}

// Top-level and nested queues contribute to the same run-level error budget.
type toolFailureCounts struct {
	mu     sync.Mutex
	counts map[string]int
}

// turnToolExecutor is the single scheduling primitive for one assistant turn.
// It supports both "add all calls then wait" and "stream tool calls in as they
// arrive" without changing the underlying execution semantics.
type turnToolExecutor struct {
	ctx    context.Context
	cancel context.CancelFunc
	turn   int
	tools  []Tool
	config LoopConfig
	sink   eventSink

	mu             sync.Mutex
	cond           *sync.Cond
	entries        []*turnToolEntry
	failures       *toolFailureCounts
	running        int
	runningUnsafe  bool
	stopStarting   bool
	steering       []AgentMessage
	maxConcurrency int
}

func newTurnToolExecutor(ctx context.Context, turnIndex int, tools []Tool, config LoopConfig, failures *toolFailureCounts, sink eventSink) *turnToolExecutor {
	execCtx, cancel := context.WithCancel(ctx)
	maxConc := config.MaxToolConcurrency
	if maxConc <= 1 {
		maxConc = 1
	}
	exec := &turnToolExecutor{
		ctx:            execCtx,
		cancel:         cancel,
		turn:           turnIndex,
		tools:          tools,
		config:         config,
		sink:           sink,
		failures:       failures,
		maxConcurrency: maxConc,
	}
	exec.cond = sync.NewCond(&exec.mu)
	return exec
}

func (e *turnToolExecutor) Add(call ToolCall) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.enqueueLocked(e.ctx, newToolExecution(e.turn, call), nil)
}

func (e *turnToolExecutor) enqueueLocked(ctx context.Context, execution ToolExecution, finished chan struct{}) *turnToolEntry {
	call := execution.Call
	tool := findTool(e.tools, call.Name)
	_, group := tool.(ToolGroup)
	entry := &turnToolEntry{
		ctx:               ctx,
		finished:          finished,
		execution:         execution,
		safe:              !group && tool != nil && isToolConcurrencySafe(tool, call.Args),
		interruptBehavior: toolInterruptBehavior(tool, call.Args),
	}
	e.sink.emit(Event{Type: EventToolQueued, Execution: executionRef(execution.Execution), ToolID: call.ID, Tool: call.Name, Args: call.Args})
	e.entries = append(e.entries, entry)
	e.processQueueLocked()
	return entry
}

// A child scope is exclusive among its parent's siblings. Its own queue uses
// the same scheduling, permission, middleware and consecutive-error rules.
func (e *turnToolExecutor) callChild(ctx context.Context, parent Execution, name string, args json.RawMessage) (ToolResult, error) {
	if err := ctx.Err(); err != nil {
		return ToolResult{}, err
	}
	if findTool(e.tools, name) == nil {
		return ToolResult{}, fmt.Errorf("child tool %q is not granted", name)
	}
	e.mu.Lock()
	if e.stopStarting || e.ctx.Err() != nil {
		e.mu.Unlock()
		return ToolResult{}, context.Canceled
	}
	call := ToolCall{ID: fmt.Sprintf("%s/child-%d", parent.ID, len(e.entries)+1), Name: name, Args: args}
	execution := newToolExecution(parent.TurnIndex, call)
	execution.ParentID = parent.ID
	finished := make(chan struct{})
	entry := e.enqueueLocked(ctx, execution, finished)
	e.mu.Unlock()
	select {
	case <-finished:
		return entry.result, nil
	case <-ctx.Done():
		return ToolResult{}, ctx.Err()
	case <-e.ctx.Done():
		return ToolResult{}, e.ctx.Err()
	}
}

func (e *turnToolExecutor) childContext(ctx context.Context, parent Execution, tools []Tool) (context.Context, func()) {
	config := e.config
	// Steering is consumed by the outer turn, which owns the conversation.
	config.GetSteeringMessages = nil
	children := newTurnToolExecutor(ctx, parent.TurnIndex, tools, config, e.failures, e.sink)
	invoke := childCaller(func(ctx context.Context, name string, args json.RawMessage) (ToolResult, error) {
		return children.callChild(ctx, parent, name, args)
	})
	return context.WithValue(ctx, childCallerKey{}, invoke), func() { children.AbortAndWait() }
}

func (e *turnToolExecutor) HasCalls() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return len(e.entries) > 0
}

func (e *turnToolExecutor) Wait() ([]ToolResult, []AgentMessage) {
	defer e.cancel()

	e.mu.Lock()
	for e.running > 0 {
		e.cond.Wait()
	}

	skipMessage := ""
	if e.ctx.Err() != nil {
		skipMessage = "Tool execution cancelled."
	}
	results := make([]ToolResult, 0, len(e.entries))
	for _, entry := range e.entries {
		if entry.done {
			results = append(results, entry.result)
			continue
		}
		if skipMessage != "" {
			results = append(results, skipToolCallWithMessage(entry.execution, e.tools, e.sink, skipMessage))
		} else {
			results = append(results, skipToolCall(entry.execution, e.tools, e.sink))
		}
	}

	steering := append([]AgentMessage(nil), e.steering...)
	e.mu.Unlock()
	return results, steering
}

func (e *turnToolExecutor) Abort() {
	e.mu.Lock()
	e.stopStarting = true
	e.cancel()
	for _, entry := range e.entries {
		if entry.cancel != nil {
			entry.cancel()
		}
	}
	e.cond.Broadcast()
	e.mu.Unlock()
}

func (e *turnToolExecutor) AbortAndWait() ([]ToolResult, []AgentMessage) {
	e.Abort()
	return e.Wait()
}

func (e *turnToolExecutor) processQueueLocked() {
	if e.stopStarting || e.ctx.Err() != nil {
		return
	}

	for _, entry := range e.entries {
		if entry.started || entry.done {
			continue
		}
		if !e.canStartLocked(entry.safe) {
			break
		}
		e.startLocked(entry)
		if !entry.safe {
			break
		}
	}
}

func (e *turnToolExecutor) canStartLocked(safe bool) bool {
	if e.running == 0 {
		return true
	}
	if !safe || e.runningUnsafe {
		return false
	}
	return e.running < e.maxConcurrency
}

func (e *turnToolExecutor) startLocked(entry *turnToolEntry) {
	entry.started = true
	e.running++
	if !entry.safe {
		e.runningUnsafe = true
	}
	e.failures.mu.Lock()
	entry.failCount = e.failures.counts[entry.execution.Call.Name]
	e.failures.mu.Unlock()
	runCtx, cancel := context.WithCancel(entry.ctx)
	entry.cancel = cancel

	go func(ent *turnToolEntry) {
		defer cancel()

		result := e.executeSingleToolCall(runCtx, ent.execution, ent.failCount)

		e.mu.Lock()
		defer e.mu.Unlock()

		ent.done = true
		ent.result = result
		if ent.finished != nil {
			close(ent.finished)
		}
		ent.cancel = nil
		e.running--
		if !ent.safe {
			e.runningUnsafe = false
		}

		if result.ToolName != "" {
			e.failures.mu.Lock()
			if result.IsError {
				e.failures.counts[result.ToolName]++
			} else {
				delete(e.failures.counts, result.ToolName)
			}
			e.failures.mu.Unlock()
		}

		if !e.stopStarting && e.config.GetSteeringMessages != nil {
			if steering := e.config.GetSteeringMessages(); len(steering) > 0 {
				e.stopStarting = true
				e.steering = steering
				e.cancelInterruptibleLocked()
			}
		}

		e.processQueueLocked()
		e.cond.Broadcast()
	}(entry)
}

func (e *turnToolExecutor) cancelInterruptibleLocked() {
	for _, entry := range e.entries {
		if !entry.started || entry.done || entry.cancel == nil {
			continue
		}
		if entry.interruptBehavior == InterruptBehaviorCancel {
			entry.cancel()
		}
	}
}
