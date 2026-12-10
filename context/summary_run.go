package context

import (
	"context"
	"encoding/json"
	"slices"
	"strings"
	"time"

	"github.com/compforge/agentgo"
)

const (
	// Bounds for the dynamically sized verbatim tail.
	minKeepRecentTokens = 2000
	maxKeepRecentTokens = 20000
)

// SummaryInfo holds details about a completed compaction for observability.
type SummaryInfo struct {
	TokensBefore   int
	TokensAfter    int
	MessagesBefore int
	MessagesAfter  int
	CompactedCount int // number of messages summarized
	KeptCount      int // number of messages retained verbatim
	IsSplitTurn    bool
	IsIncremental  bool          // updated an existing summary
	SummaryLen     int           // summary length in runes
	Duration       time.Duration // wall time including LLM calls
	ReadFiles      []string      // files read during compacted conversation
	ModifiedFiles  []string      // files modified during compacted conversation
}

// summaryExecution derives a deterministic child coordinate when compaction is
// owned by AgentLoop, while keeping direct ContextEngine use standalone.
func summaryExecution(ctx context.Context, name string) agentgo.Execution {
	execution := agentgo.Execution{ID: name, Kind: agentgo.ExecutionKindModel, Attempt: 1}
	if parent, ok := agentgo.ExecutionFromContext(ctx); ok {
		execution.ID = parent.ID + "/" + name
		execution.ParentID = parent.ID
		execution.TurnIndex = parent.TurnIndex
	}
	return execution
}

// stripImageBlocks returns a copy of msgs with image content blocks removed.
// Text descriptions like "[image: screenshot.png]" are preserved if present.
// This reduces token usage during summarization — images can't be text-summarized.
func stripImageBlocks(msgs []agentgo.AgentMessage) []agentgo.AgentMessage {
	out := make([]agentgo.AgentMessage, 0, len(msgs))
	for _, m := range msgs {
		msg, ok := m.ToMessage()
		if !ok {
			out = append(out, m)
			continue
		}
		hasImage := false
		for _, b := range msg.Content {
			if b.Type == agentgo.ContentImage {
				hasImage = true
				break
			}
		}
		if !hasImage {
			out = append(out, m)
			continue
		}
		// Filter out image blocks, keep everything else.
		filtered := make([]agentgo.ContentBlock, 0, len(msg.Content))
		for _, b := range msg.Content {
			if b.Type == agentgo.ContentImage {
				// Replace with placeholder text so the summary knows an image was here.
				filtered = append(filtered, agentgo.TextBlock("[image content omitted for summarization]"))
				continue
			}
			filtered = append(filtered, b)
		}
		cp := msg
		cp.Content = filtered
		out = append(out, cp)
	}
	return out
}

// cutResult holds the result of findCutPoint, including turn split information.
type cutResult struct {
	// firstKeptIndex is the index of the first message to keep.
	firstKeptIndex int
	// turnStartIndex is the index where the current turn starts, or -1 if
	// the cut is at a turn boundary (user message).
	turnStartIndex int
	// isSplitTurn is true when the cut falls in the middle of a turn.
	// In this case, msgs[turnStartIndex:firstKeptIndex] is the turn prefix
	// that needs a separate summary.
	isSplitTurn bool
}

// findCutPoint keeps a recent suffix, retreating to the assistant call when
// the token boundary lands on a tool result. Advancing instead can skip every
// remaining group in a tool-only conversation and prevent compaction entirely.
func findCutPoint(msgs []agentgo.AgentMessage, keepTokens int) cutResult {
	cutIndex, accumulated := -1, 0
	for i := len(msgs) - 1; i >= 0; i-- {
		accumulated += EstimateTokens(msgs[i])
		if accumulated >= keepTokens {
			cutIndex = i
			break
		}
	}
	for cutIndex > 0 && msgs[cutIndex].GetRole() == agentgo.RoleTool {
		cutIndex--
	}
	if cutIndex <= 0 {
		return cutResult{}
	}
	cut := cutResult{firstKeptIndex: cutIndex, turnStartIndex: -1}
	if msgs[cutIndex].GetRole() == agentgo.RoleUser {
		return cut
	}
	for i := cutIndex - 1; i >= 0; i-- {
		if msgs[i].GetRole() == agentgo.RoleUser {
			cut.turnStartIndex, cut.isSplitTurn = i, true
			break
		}
	}
	return cut
}

// summaryRange protects the fixed prefix and recent tool groups. In a long
// single task the initiating user message remains before the checkpoint.
func summaryRange(messages []agentgo.AgentMessage, recent int) (start, end int, split bool) {
	for i, m := range messages {
		if _, checkpoint := m.(ContextSummary); checkpoint || m.GetRole() == agentgo.RoleSystem {
			start = i + 1
		}
	}
	cut := findCutPoint(messages[start:], recent)
	end = start + cut.firstKeptIndex
	if cut.isSplitTurn {
		if cut.turnStartIndex > 0 {
			end = start + cut.turnStartIndex
		} else {
			start++
		}
	}
	return start, end, cut.isSplitTurn
}

// extractFileOps scans messages for tool calls and extracts file paths.
func extractFileOps(msgs []agentgo.AgentMessage) (readFiles, modifiedFiles []string) {
	readSet := make(map[string]struct{})
	modifiedSet := make(map[string]struct{})

	for _, m := range msgs {
		msg, include := m.ToMessage()
		if !include || msg.Role != agentgo.RoleAssistant {
			continue
		}
		for _, tc := range msg.ToolCalls() {
			path := extractPathArg(tc.Args)
			if path == "" {
				continue
			}
			switch tc.Name {
			case "read":
				readSet[path] = struct{}{}
			case "write":
				modifiedSet[path] = struct{}{}
			case "edit":
				modifiedSet[path] = struct{}{}
			}
		}
	}

	// Read-only files: read but not modified
	for f := range readSet {
		if _, modified := modifiedSet[f]; !modified {
			readFiles = append(readFiles, f)
		}
	}
	for f := range modifiedSet {
		modifiedFiles = append(modifiedFiles, f)
	}

	slices.Sort(readFiles)
	slices.Sort(modifiedFiles)
	return
}

// extractPathArg extracts a file path from JSON tool args. Accepts both
// "file_path" (preferred, matches edit/read/write) and "path" (used by
// glob/grep/ls). file_path wins when both are present.
func extractPathArg(args json.RawMessage) string {
	var obj struct {
		FilePath string `json:"file_path"`
		Path     string `json:"path"`
	}
	if json.Unmarshal(args, &obj) == nil {
		if obj.FilePath != "" {
			return obj.FilePath
		}
		return obj.Path
	}
	return ""
}

// formatFileOps formats file operation lists as XML tags appended to the summary.
func formatFileOps(readFiles, modifiedFiles []string) string {
	if len(readFiles) == 0 && len(modifiedFiles) == 0 {
		return ""
	}
	var s string
	if len(readFiles) > 0 {
		s += "\n\n<read-files>\n" + strings.Join(readFiles, "\n") + "\n</read-files>"
	}
	if len(modifiedFiles) > 0 {
		s += "\n\n<modified-files>\n" + strings.Join(modifiedFiles, "\n") + "\n</modified-files>"
	}
	return s
}
