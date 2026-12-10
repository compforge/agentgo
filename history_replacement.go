package agentgo

import (
	"context"
	"fmt"
	"slices"
)

// ProjectInput exposes immutable material and the proposed conversation prefix.
// A projection may run for budgeting or checkpoint construction before any request is sent.
type ProjectInput struct {
	Messages  []AgentMessage
	Artifacts ArtifactReader
}

// ArtifactReader exposes the material available to a request projection.
type ArtifactReader interface {
	GetArtifact(string) (Artifact, bool)
	ListArtifacts() []Artifact
}

// Expose only read methods even when a projection type-asserts the value.
type readOnlyArtifacts struct{ ArtifactReader }

// ProjectFunc derives a deterministic request view from its input. It may run more than once.
type ProjectFunc func(context.Context, ProjectInput) ([]AgentMessage, error)

// Compactor proposes a replacement over raw history. Nil retains the messages.
// Artifact changes are staged independently and accepted with the replacement.
type Compactor interface {
	Compact(context.Context, CompactInput, CompactReason) (*HistoryReplacement, error)
}

// HistoryReplacement changes only [Start, End); all other messages retain their identity.
type HistoryReplacement struct {
	Start, End int
	Summarized bool
	Messages   []AgentMessage
}

// Apply validates tool groups before splicing. A boundary may not cut an assistant
// invocation away from any of its replies. An outstanding call outside the replaced
// span may still be awaiting its tool result.
func (r *HistoryReplacement) Apply(history []AgentMessage) ([]AgentMessage, error) {
	if r == nil {
		return history, nil
	}
	if r.Start < 0 || r.Start >= r.End || r.End > len(history) {
		return nil, fmt.Errorf("invalid history replacement [%d,%d) for %d messages", r.Start, r.End, len(history))
	}
	if beforeToolResult(history[r.Start:]) || beforeToolResult(history[r.End:]) || !closedToolGroups(history[r.Start:r.End]) || !closedToolGroups(r.Messages) {
		return nil, fmt.Errorf("history replacement [%d,%d) splits a tool group", r.Start, r.End)
	}
	return slices.Concat(history[:r.Start], r.Messages, history[r.End:]), nil
}

// A model-invisible domain message may lie between a call and its results.
func beforeToolResult(rest []AgentMessage) bool {
	for _, m := range rest {
		if m == nil {
			return false
		}
		if msg, ok := m.ToMessage(); ok {
			return msg.Role == RoleTool
		}
	}
	return false
}

func closedToolGroups(messages []AgentMessage) bool {
	pending := map[string]bool{}
	for _, m := range messages {
		if m == nil {
			return false
		}
		v, ok := m.ToMessage()
		if !ok {
			continue
		}
		if v.Role == RoleTool {
			id, _ := v.Metadata["tool_call_id"].(string)
			if !pending[id] {
				return false
			}
			delete(pending, id)
			continue
		}
		if len(pending) > 0 {
			return false
		}
		for _, call := range v.ToolCalls() {
			if call.ID == "" || pending[call.ID] {
				return false
			}
			pending[call.ID] = true
		}
	}
	return len(pending) == 0
}
