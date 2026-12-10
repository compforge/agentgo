package agentgo

import (
	"encoding/json"
	"fmt"
	"unicode/utf8"
)

// estimateTextTokens estimates token count for a text string with CJK awareness.
// For CJK-dominant text (bytes/runes > 2): uses runes * 1.5 (empirical fit for
// Chinese/Japanese/Korean tokenizers). For ASCII-dominant text: uses bytes / 4
// (standard BPE approximation). The dominant script is auto-detected so callers
// do not need to configure it.
func estimateTextTokens(text string) int {
	bytes := len(text)
	if bytes == 0 {
		return 0
	}
	runes := utf8.RuneCountInString(text)
	if runes == 0 {
		return 0
	}
	// Multi-byte dominant (CJK): avg bytes/rune > 2 indicates most chars are 3-byte UTF-8
	if bytes > runes*2 {
		return max(int(float64(runes)*1.5+0.5), 1)
	}
	// ASCII dominant: standard bytes/4 approximation
	return max((bytes+3)/4, 1)
}

// EstimateMessageTokens estimates the token count for a single message.
// Text and thinking blocks use CJK-aware estimation; tool calls and images
// use byte-based heuristics (JSON args are ASCII-dominant).
func EstimateMessageTokens(msg AgentMessage) int {
	if msg == nil {
		return 0
	}
	modelMessage, include := msg.ToMessage()
	if !include {
		return 0
	}

	var tokens int
	for _, b := range modelMessage.Content {
		switch b.Type {
		case ContentText:
			tokens += estimateTextTokens(b.Text)
		case ContentThinking:
			tokens += estimateTextTokens(b.Thinking)
		case ContentToolCall:
			if b.ToolCall != nil {
				// Tool call args are JSON (ASCII-dominant), use byte-based estimation
				tokens += max((len(b.ToolCall.Name)+len(b.ToolCall.Args)+3)/4, 1)
			}
		case ContentImage:
			tokens += 1200
		}
	}

	return max(tokens, 1)
}

// EstimateMessages sums the estimated tokens for model-visible messages.
func EstimateMessages(messages []AgentMessage) int {
	n := 0
	for _, m := range messages {
		n += EstimateMessageTokens(m)
	}
	return n
}

// EstimateRequestTokens estimates the assembled model input including system messages and tool schemas.
func EstimateRequestTokens(req LLMRequest) (int, error) {
	n := 0
	for _, m := range req.Messages {
		n += EstimateMessageTokens(m)
	}
	if len(req.Tools) > 0 {
		tools, err := json.Marshal(req.Tools)
		if err != nil {
			return 0, fmt.Errorf("estimate tool schemas: %w", err)
		}
		n += estimateTextTokens(string(tools))
	}
	return n, nil
}
