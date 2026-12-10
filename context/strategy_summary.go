package context

import (
	"context"
	"fmt"
	"reflect"
	"strings"
	"time"

	"github.com/compforge/agentgo"
)

// FullSummaryConfig controls ContextSummary checkpoint generation.
// KeepRecentTokens reserves a recent suffix of messages to keep verbatim.
// PostSummaryHooks may inject lightweight reminder messages after the summary.
type FullSummaryConfig struct {
	// Model performs the actual summary generation.
	Model agentgo.ChatModel
	// ContextWindow and ReserveTokens bound the summarization request. The
	// default engine keeps them aligned with its active model window.
	ContextWindow int
	ReserveTokens int
	// StripImages controls whether images are removed before summarization.
	// Nil defaults to true.
	StripImages *bool
	// KeepRecentTokens reserves a recent suffix to keep verbatim. Zero scales it
	// from the budget instead.
	KeepRecentTokens int
	// PostSummaryHooks inject lightweight reminder messages after the summary.
	PostSummaryHooks []PostSummaryHook

	// Custom summary prompts. Empty strings fall back to the built-in defaults
	// (code-assistant oriented). Set these to override with domain-specific
	// prompts — e.g., novel-writing prompts that preserve narrative continuity.
	SystemPrompt  string
	SummaryPrompt string
}

// SummaryCompactor rewrites older context into a ContextSummary checkpoint
// while keeping a recent suffix of messages verbatim.
type SummaryCompactor struct {
	cfg FullSummaryConfig
}

const minSummaryReserveTokens = 1024

// NewSummaryCompactor constructs a synchronous checkpoint policy.
func NewSummaryCompactor(cfg FullSummaryConfig) *SummaryCompactor {
	return &SummaryCompactor{cfg: cfg}
}

func (s *SummaryCompactor) setContextWindow(window, reserve int) {
	s.cfg.ContextWindow = window
	s.cfg.ReserveTokens = reserve
}

// keepRecentTokens sizes the verbatim tail from the context window.
func (s *SummaryCompactor) keepRecentTokens(target int) int {
	if s.cfg.KeepRecentTokens > 0 {
		return s.cfg.KeepRecentTokens
	}
	return min(maxKeepRecentTokens, max(minKeepRecentTokens, target/4))
}

// SetPostSummaryHooks replaces the hook list used to inject lightweight
// reminder messages after a summary checkpoint is produced.
func (s *SummaryCompactor) SetPostSummaryHooks(hooks ...PostSummaryHook) {
	s.cfg.PostSummaryHooks = hooks
}

// Compact replaces a closed middle range with a synchronous checkpoint.
func (s *SummaryCompactor) Compact(ctx context.Context, input agentgo.CompactInput, _ agentgo.CompactReason) (*agentgo.HistoryReplacement, error) {
	messages := input.Messages
	start, end, split := summaryRange(messages, s.keepRecentTokens(s.cfg.ContextWindow))
	if end <= start || s.cfg.Model == nil {
		return nil, nil
	}
	raw := rawSummaryView(messages[start:end])
	summary, err := s.summarize(ctx, input, end, raw)
	if err != nil {
		return nil, err
	}
	read, modified := extractFileOps(raw)
	checkpoint := ContextSummary{
		Summary: summary + formatFileOps(read, modified), RawMessages: sourceMessages(raw),
		ReadFiles: read, ModifiedFiles: modified, Compacted: end - start, Kept: len(messages) - end,
		SplitTurn: split, Timestamp: time.Now(), TokensBefore: EstimateTotal(messages),
	}
	info := SummaryInfo{
		TokensBefore: checkpoint.TokensBefore, CompactedCount: checkpoint.Compacted, KeptCount: checkpoint.Kept,
		ReadFiles: read, ModifiedFiles: modified, SummaryLen: len([]rune(summary)), MessagesBefore: len(messages), IsSplitTurn: split,
	}
	next := []agentgo.AgentMessage{checkpoint}
	for _, hook := range s.cfg.PostSummaryHooks {
		extra, err := hook(ctx, info, copyMessages(messages[end:]))
		if err != nil {
			return nil, err
		}
		next = append(next, extra...)
	}
	return &agentgo.HistoryReplacement{Start: start, End: end, Messages: next, Summarized: true}, nil
}

func (s *SummaryCompactor) summarize(ctx context.Context, input agentgo.CompactInput, end int, raw []agentgo.AgentMessage) (string, error) {
	reserve := s.cfg.ReserveTokens
	if reserve <= 0 {
		reserve = minSummaryReserveTokens
	}
	if s.cfg.ContextWindow > 0 {
		reserve = min(reserve, max(1, s.cfg.ContextWindow/2))
	}
	maxOutput := max(1, reserve*4/5)
	prompts := summaryPrompts{System: s.cfg.SystemPrompt, Summary: s.cfg.SummaryPrompt}
	execution := summaryExecution(ctx, "summary-history")
	if input.BuildRequest != nil {
		req, err := input.BuildRequest(ctx, input.Messages[:end])
		if err != nil {
			return "", err
		}
		// A projection can omit evidence or leave only a reference. Reuse the
		// prefix only when its suffix still contains the complete source interval.
		if hasSourceSuffix(req.Messages, raw, s.cfg.StripImages == nil || *s.cfg.StripImages) {
			instruction := fmt.Sprintf("%s\nSummarize only the last %d history messages. %s", prompts.system(), len(agentgo.ToMessages(raw)), prompts.summary())
			req.Messages = append(req.Messages, agentgo.UserMsg(instruction))
			var config agentgo.CallConfig
			if req.Config != nil {
				config = *req.Config
			}
			config.MaxTokens = maxOutput
			config.ThinkingLevel = agentgo.ThinkingOff
			req.Config = &config
			result, err := input.ModelExecutor.Call(ctx, s.cfg.Model, agentgo.ModelExecution{Execution: execution, Artifacts: input.Artifacts, Request: req})
			if err != nil && !agentgo.IsContextOverflow(err) {
				return "", err
			}
			if err == nil && !result.Message.HasToolCalls() && result.Message.StopReason != agentgo.StopReasonLength {
				if summary := strings.TrimSpace(extractTaggedBlock(result.Message.TextContent(), "summary")); summary != "" {
					return summary, nil
				}
			}
			execution.ID += "/transcript"
		}
	}
	if s.cfg.StripImages == nil || *s.cfg.StripImages {
		raw = stripImageBlocks(raw)
	}
	transcript := serializeConversation(raw)
	if transcript == "" {
		return "", fmt.Errorf("no conversation content to summarize")
	}
	config := agentgo.ResolveCallConfig([]agentgo.CallOption{agentgo.WithMaxTokens(maxOutput), agentgo.WithThinking(agentgo.ThinkingOff)})
	req := agentgo.LLMRequest{Messages: []agentgo.Message{agentgo.SystemMsg(prompts.system()), agentgo.UserMsg("<conversation>\n" + transcript + "\n</conversation>\n" + prompts.summary())}, Config: &config}
	result, err := input.ModelExecutor.Call(ctx, s.cfg.Model, agentgo.ModelExecution{Execution: execution, Artifacts: input.Artifacts, Request: req})
	if err != nil {
		return "", fmt.Errorf("summarize transcript: %w", err)
	}
	summary := extractStoredSummary(result.Message.TextContent())
	if result.Message.HasToolCalls() || result.Message.StopReason == agentgo.StopReasonLength || summary == "" {
		return "", fmt.Errorf("summary model returned an incomplete checkpoint")
	}
	return summary, nil
}

func hasSourceSuffix(request []agentgo.Message, raw []agentgo.AgentMessage, stripImages bool) bool {
	source := agentgo.ToMessages(raw)
	if len(source) == 0 || len(request) < len(source) {
		return false
	}
	tail := request[len(request)-len(source):]
	for i, m := range source {
		if tail[i].Role != m.Role || !reflect.DeepEqual(tail[i].Content, m.Content) || !reflect.DeepEqual(tail[i].Metadata["tool_call_id"], m.Metadata["tool_call_id"]) {
			return false
		}
		if stripImages {
			for _, block := range m.Content {
				if block.Type == agentgo.ContentImage {
					return false
				}
			}
		}
	}
	return true
}
