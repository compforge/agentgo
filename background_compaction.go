package agentgo

import (
	"context"
	"fmt"
	"reflect"
	"slices"
	"sync"
	"time"
)

// BackgroundCompaction owns a single pending checkpoint for one session.
// Pass a session context and cancel it when the session is closed or reset.
// Reuse the handle across sequential Loop runs of that session. The policy,
// projection and auxiliary model executor must support concurrent calls.
type BackgroundCompaction struct {
	ctx      context.Context
	policy   Compactor
	mu       sync.Mutex
	pending  *backgroundCheckpoint
	sequence uint64
}

// NewBackgroundCompaction creates session-scoped checkpoint preparation.
// The policy may read the frozen artifact snapshot. It must not edit artifacts.
func NewBackgroundCompaction(ctx context.Context, policy Compactor) *BackgroundCompaction {
	return &BackgroundCompaction{ctx: ctx, policy: policy}
}

type backgroundCheckpoint struct {
	execution   Execution
	baseline    AgentContext
	artifacts   []Artifact
	tools       []ToolSpec
	ctx         context.Context
	cancel      context.CancelFunc
	done        chan struct{}
	finished    time.Time
	replacement *HistoryReplacement
	err         error
}

func (b *BackgroundCompaction) start(agentCtx *AgentContext, config LoopConfig, turn, tokens int, tools []ToolSpec, sink eventSink) {
	if b.policy == nil || b.ctx.Err() != nil {
		return
	}
	b.mu.Lock()
	if b.pending != nil {
		b.mu.Unlock()
		return
	}
	b.sequence++
	execution := newCompactExecution(turn, CompactReasonThreshold, 1)
	execution.ID = fmt.Sprintf("%s/background-%d", execution.ID, b.sequence)
	ctx, cancel := context.WithCancel(b.ctx)
	checkpoint := &backgroundCheckpoint{
		execution: execution, ctx: ctx, cancel: cancel, done: make(chan struct{}),
		baseline: AgentContext{
			Messages:     copyMessages(agentCtx.Messages),
			SystemPrompt: agentCtx.SystemPrompt,
			SystemBlocks: slices.Clone(agentCtx.SystemBlocks),
		},
	}
	b.pending = checkpoint
	b.mu.Unlock()
	staged := stageArtifacts(config.artifacts)
	checkpoint.artifacts = staged.ListArtifacts()
	checkpoint.tools = slices.Clone(tools)
	// The session may outlive the run event stream. Executor observers can
	// record the summary call using its own execution identity.
	ctx = context.WithValue(ContextWithExecution(ctx, execution), modelEventSinkKey{}, func(Event) {})
	input := CompactInput{
		Messages: copyMessages(checkpoint.baseline.Messages), RequestTokens: &tokens,
		Artifacts: staged, ModelExecutor: config.ModelExecutor,
		BuildRequest: func(ctx context.Context, prefix []AgentMessage) (LLMRequest, error) {
			if config.Project != nil {
				view, err := config.Project(ctx, ProjectInput{Messages: copyMessages(prefix), Artifacts: readOnlyArtifacts{staged}})
				if err != nil {
					return LLMRequest{}, err
				}
				prefix = view
			}
			return buildRequestWithTools(&checkpoint.baseline, config, prefix, slices.Clone(checkpoint.tools)), nil
		},
	}
	sink.emit(Event{Type: EventContextPrepareStart, Execution: executionRef(execution), ContextOperation: ContextBackgroundCompact})
	go func() {
		defer func() {
			if recovered := recover(); recovered != nil {
				checkpoint.err = fmt.Errorf("background compaction panicked: %v", recovered)
			}
			checkpoint.finished = time.Now()
			close(checkpoint.done)
		}()
		if err := ctx.Err(); err != nil {
			checkpoint.err = err
			return
		}
		checkpoint.replacement, checkpoint.err = b.policy.Compact(ctx, input, CompactReasonThreshold)
		if checkpoint.err == nil && staged.changed {
			checkpoint.err = fmt.Errorf("background compaction modified staged artifacts")
		}
	}()
}

func (b *BackgroundCompaction) cancelPending() {
	if b == nil {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.pending != nil {
		b.pending.cancel()
	}
}

func (b *BackgroundCompaction) takeReady() *backgroundCheckpoint {
	if b == nil {
		return nil
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.pending == nil {
		return nil
	}
	select {
	case <-b.pending.done:
		result := b.pending
		b.pending = nil
		return result
	default:
		return nil
	}
}

// +spec=Background compaction can replace a closed range from its accepted snapshot; any messages appended while it ran remain in the live history.
// +link=component://docs/kernel.md
func acceptBackground(agentCtx *AgentContext, config LoopConfig, sink eventSink) (changed bool, err error) {
	candidate := config.BackgroundCompaction.takeReady()
	if candidate == nil {
		return false, nil
	}
	defer candidate.cancel()
	prepareErr := candidate.err
	if prepareErr == nil {
		prepareErr = candidate.ctx.Err()
	}
	replacement := candidate.replacement
	var view []AgentMessage
	if prepareErr == nil && replacement != nil {
		base := candidate.baseline
		switch {
		case len(agentCtx.Messages) < len(base.Messages) ||
			!reflect.DeepEqual(agentCtx.Messages[:len(base.Messages)], base.Messages) ||
			agentCtx.SystemPrompt != base.SystemPrompt ||
			!slices.Equal(agentCtx.SystemBlocks, base.SystemBlocks) ||
			!reflect.DeepEqual(buildToolSpecs(agentCtx.Tools), candidate.tools):
			prepareErr = fmt.Errorf("background compaction snapshot no longer matches accepted history")
		case replacement.End > len(base.Messages):
			prepareErr = fmt.Errorf("background compaction replacement exceeds its snapshot")
		default:
			for _, value := range candidate.artifacts {
				current, ok := config.artifacts.GetArtifact(value.ID())
				if !ok || !reflect.DeepEqual(value, current) {
					prepareErr = fmt.Errorf("background compaction artifacts changed")
					break
				}
			}
			if prepareErr == nil {
				view, prepareErr = replacement.Apply(agentCtx.Messages)
			}
		}
	}
	sink.emit(Event{Type: EventContextPrepareEnd, Timestamp: candidate.finished, Execution: executionRef(candidate.execution), ContextOperation: ContextBackgroundCompact, Err: prepareErr})
	if prepareErr != nil || replacement == nil {
		return false, nil
	}
	result := replacementResult(agentCtx.Messages, view, replacement, CompactReasonThreshold)
	if err := acceptContext(agentCtx, config, result, stageArtifacts(config.artifacts), candidate.execution, sink); err != nil {
		return false, err
	}
	return true, nil
}
