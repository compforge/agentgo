package agentgo

import (
	"context"
	"fmt"
	"time"
)

// compactContext prepares a candidate; only acceptContext may publish it.
func compactContext(ctx context.Context, config LoopConfig, execution Execution, input CompactInput, sink eventSink) (result ContextCommitResult, err error) {
	sink.emit(Event{Type: EventContextPrepareStart, Execution: executionRef(execution), ContextOperation: ContextCompact})
	defer func() {
		if recovered := recover(); recovered != nil {
			err = fmt.Errorf("compact context panicked: %v", recovered)
		}
		sink.emit(Event{Type: EventContextPrepareEnd, Execution: executionRef(execution), ContextOperation: ContextCompact, Err: err})
	}()
	if config.Compactor != nil {
		return prepareReplacement(ctx, config.Compactor, input, CompactReasonThreshold)
	}
	return config.ContextManager.Compact(ctx, input, CompactReasonThreshold)
}

// projectContextView projects a candidate input and reports preparation errors.
func projectContextView(ctx context.Context, project ProjectFunc, execution Execution, input ProjectInput, sink eventSink) (view []AgentMessage, err error) {
	sink.emit(Event{Type: EventContextPrepareStart, Execution: executionRef(execution), ContextOperation: ContextProject})
	defer func() {
		if recovered := recover(); recovered != nil {
			err = fmt.Errorf("transform context panicked: %v", recovered)
		}
		sink.emit(Event{Type: EventContextPrepareEnd, Execution: executionRef(execution), ContextOperation: ContextProject, Err: err})
	}()
	return project(ContextWithExecution(ctx, execution), input)
}

func recoverContext(ctx context.Context, config LoopConfig, execution Execution, input CompactInput, reason CompactReason, cause error, sink eventSink) (recovery ContextRecoveryResult, err error) {
	sink.emit(Event{Type: EventContextPrepareStart, Execution: executionRef(execution), ContextOperation: ContextRecoverOverflow})
	defer func() {
		if recovered := recover(); recovered != nil {
			err = fmt.Errorf("recover context panicked: %v", recovered)
		}
		sink.emit(Event{Type: EventContextPrepareEnd, Execution: executionRef(execution), ContextOperation: ContextRecoverOverflow, Err: err})
	}()
	if config.Compactor != nil {
		result, err := prepareReplacement(ctx, config.Compactor, input, reason)
		if err != nil {
			return ContextRecoveryResult{}, err
		}
		if !result.Changed {
			return ContextRecoveryResult{}, fmt.Errorf("no complete history range could be compacted: %w", cause)
		}
		return ContextRecoveryResult{View: result.Messages, CommitMessages: result.Messages, ShouldCommit: true, Changed: true, Compaction: result.Compaction}, nil
	}
	return config.ContextManager.RecoverOverflow(ctx, input, cause)
}

func waitForRetry(ctx context.Context, execution Execution, delay time.Duration, sink eventSink) (err error) {
	sink.emit(Event{Type: EventRetryWaitStart, Execution: executionRef(execution), RetryInfo: &RetryInfo{Delay: delay}})
	defer func() {
		sink.emit(Event{Type: EventRetryWaitEnd, Execution: executionRef(execution), Err: err})
	}()
	timer := time.NewTimer(delay)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return ctx.Err()
	}
}

func prepareReplacement(ctx context.Context, policy Compactor, input CompactInput, reason CompactReason) (ContextCommitResult, error) {
	r, err := policy.Compact(ctx, input, reason)
	if err != nil {
		return ContextCommitResult{}, err
	}
	view, err := r.Apply(input.Messages)
	if err != nil {
		return ContextCommitResult{}, err
	}
	return replacementResult(input.Messages, view, r, reason), nil
}

func replacementResult(messages, view []AgentMessage, r *HistoryReplacement, reason CompactReason) ContextCommitResult {
	result := ContextCommitResult{Messages: view, Changed: r != nil}
	if r != nil {
		result.Compaction = &CompactionInfo{Summarized: r.Summarized, Reason: reason, MessagesBefore: len(messages), MessagesAfter: len(view), TokensBefore: EstimateMessages(messages), TokensAfter: EstimateMessages(view)}
	}
	return result
}
