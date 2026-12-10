package context

import (
	"context"
	"fmt"

	"github.com/compforge/agentgo"
)

type LightTrimConfig struct {
	KeepRecent    int
	TextThreshold int
	PreserveHead  int
	PreserveTail  int
}

type LightTrimCompactor struct {
	cfg LightTrimConfig
}

func NewLightTrimCompactor(cfg LightTrimConfig) *LightTrimCompactor {
	if cfg.KeepRecent <= 0 {
		cfg.KeepRecent = 4
	}
	if cfg.TextThreshold <= 0 {
		cfg.TextThreshold = 4000
	}
	if cfg.PreserveHead <= 0 {
		cfg.PreserveHead = 1200
	}
	if cfg.PreserveTail <= 0 {
		cfg.PreserveTail = 800
	}
	return &LightTrimCompactor{cfg: cfg}
}

func (s *LightTrimCompactor) Compact(_ context.Context, input agentgo.CompactInput, _ agentgo.CompactReason) (*agentgo.HistoryReplacement, error) {
	messages := input.Messages
	if len(messages) == 0 {
		return nil, nil
	}

	lastEligible := len(messages) - s.cfg.KeepRecent
	if lastEligible <= 0 {
		return nil, nil
	}

	out := copyMessages(messages)
	first, end := len(messages), 0

	for i := 0; i < lastEligible; i++ {
		msg, ok := out[i].ToMessage()
		if !ok {
			continue
		}

		if _, trimmed := msg.Metadata["trimmed_text_blocks"]; trimmed || msg.Role == agentgo.RoleSystem {
			continue
		}
		next, changed := trimLongTextBlocks(msg, s.cfg.TextThreshold, s.cfg.PreserveHead, s.cfg.PreserveTail)
		if !changed {
			continue
		}
		out[i] = newProjectedMessage(out[i], next)
		first = min(first, i)
		end = i + 1
	}

	if end == 0 {
		return nil, nil
	}
	// Carry complete tool groups at both cut points.
	for first > 0 && messages[first].GetRole() == agentgo.RoleTool {
		first--
	}
	for end < len(messages) && messages[end].GetRole() == agentgo.RoleTool {
		end++
	}
	return &agentgo.HistoryReplacement{Start: first, End: end, Messages: out[first:end]}, nil
}

func trimLongTextBlocks(msg agentgo.Message, threshold, preserveHead, preserveTail int) (agentgo.Message, bool) {
	newContent := make([]agentgo.ContentBlock, len(msg.Content))
	changed := false
	trimmedBlocks := 0
	for i, block := range msg.Content {
		if block.Type != agentgo.ContentText {
			newContent[i] = block
			continue
		}
		runes := []rune(block.Text)
		if len(runes) <= threshold {
			newContent[i] = block
			continue
		}
		headCount := min(preserveHead, len(runes))
		tailCount := min(preserveTail, len(runes)-headCount)
		head := string(runes[:headCount])
		tail := string(runes[len(runes)-tailCount:])
		trimmed := len(runes) - headCount - tailCount
		newContent[i] = agentgo.ContentBlock{
			Type: agentgo.ContentText,
			Text: fmt.Sprintf("%s\n%s\n%s", head, formatTrimmedPlaceholder(trimmed), tail),
		}
		changed = true
		trimmedBlocks++
	}
	if !changed {
		return msg, false
	}
	next := msg
	next.Content = newContent
	next.Metadata = cloneMetadata(msg.Metadata)
	if next.Metadata == nil {
		next.Metadata = map[string]any{}
	}
	next.Metadata["trimmed_text_blocks"] = trimmedBlocks
	return next, true
}
