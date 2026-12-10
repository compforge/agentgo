package context

import (
	"context"

	"github.com/compforge/agentgo"
)

// Compactor proposes a replacement of a closed interval of history.
type Compactor = agentgo.Compactor

type compactorChain struct {
	compactors []Compactor
}

type windowAwareCompactor interface {
	setContextWindow(window, reserve int)
}

// Chain tries policies in order until one proposes a rewrite.
func Chain(compactors ...Compactor) Compactor {
	return &compactorChain{compactors: append([]Compactor(nil), compactors...)}
}

func (c *compactorChain) Compact(ctx context.Context, input agentgo.CompactInput, reason agentgo.CompactReason) (*agentgo.HistoryReplacement, error) {
	for _, policy := range c.compactors {
		next, err := policy.Compact(ctx, input, reason)
		if err != nil || next != nil {
			return next, err
		}
	}
	return nil, nil
}

func (c *compactorChain) setContextWindow(window, reserve int) {
	for _, compactor := range c.compactors {
		if aware, ok := compactor.(windowAwareCompactor); ok {
			aware.setContextWindow(window, reserve)
		}
	}
}

// ToolClassifier returns true when a tool result can be aggressively rewritten
// by a tool-result compactor.
type ToolClassifier func(toolName string) bool

// PostSummaryHook injects lightweight reminder messages after a summary
// checkpoint is produced. Hooks must be side-effect free and should not
// perform I/O such as file reads or tool execution.
type PostSummaryHook func(ctx context.Context, info SummaryInfo, kept []agentgo.AgentMessage) ([]agentgo.AgentMessage, error)
