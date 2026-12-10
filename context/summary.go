package context

import (
	"strings"

	"github.com/compforge/agentgo"
)

const summarySystemPrompt = `You are a context summarization assistant. Your task is to read a conversation between a user and an AI coding assistant, then produce a structured summary following the exact format specified.

Do NOT continue the conversation. Do NOT respond to any questions in the conversation.

First think briefly inside <analysis>...</analysis>. Then output the final checkpoint inside <summary>...</summary>.`

const summaryPrompt = `The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or "(none)" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any, or "(none)"]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, file paths, function names, or references needed to continue]

Keep each section concise. Preserve exact file paths, function names, and error messages.`

// summaryPrompts holds the resolved prompt texts for a summarization call.
type summaryPrompts struct {
	System  string
	Summary string
}

func (p summaryPrompts) system() string {
	if p.System != "" {
		return p.System
	}
	return summarySystemPrompt
}
func (p summaryPrompts) summary() string {
	if p.Summary != "" {
		return p.Summary
	}
	return summaryPrompt
}
func extractStoredSummary(text string) string {
	text = stripAnalysisBlock(strings.TrimSpace(text))
	if summary := extractTaggedBlock(text, "summary"); summary != "" {
		return strings.TrimSpace(summary)
	}
	return strings.TrimSpace(text)
}

func stripAnalysisBlock(text string) string {
	start := strings.Index(text, "<analysis>")
	end := strings.Index(text, "</analysis>")
	if start < 0 || end < 0 || end < start {
		return text
	}
	return strings.TrimSpace(text[:start] + text[end+len("</analysis>"):])
}

func extractTaggedBlock(text, tag string) string {
	startTag := "<" + tag + ">"
	endTag := "</" + tag + ">"
	start := strings.Index(text, startTag)
	end := strings.Index(text, endTag)
	if start < 0 || end < 0 || end < start {
		return ""
	}
	start += len(startTag)
	return strings.TrimSpace(text[start:end])
}

// serializeConversation converts messages to readable text for LLM input.
func serializeConversation(msgs []agentgo.AgentMessage) string {
	var parts []string

	for _, message := range agentgo.ToMessages(msgs) {
		switch message.Role {
		case agentgo.RoleUser:
			if text := message.TextContent(); text != "" {
				parts = append(parts, "[User]: "+text)
			}
		case agentgo.RoleAssistant:
			if thinking := message.ThinkingContent(); thinking != "" {
				parts = append(parts, "[Assistant thinking]: "+thinking)
			}
			if text := message.TextContent(); text != "" {
				parts = append(parts, "[Assistant]: "+text)
			}
			if toolCalls := message.ToolCalls(); len(toolCalls) > 0 {
				var calls []string
				for _, tc := range toolCalls {
					calls = append(calls, tc.Name+"("+string(tc.Args)+")")
				}
				parts = append(parts, "[Assistant tool calls]: "+strings.Join(calls, "; "))
			}
		case agentgo.RoleTool:
			content := message.TextContent()
			if content != "" {
				parts = append(parts, "[Tool result]: "+content)
			}
		}
	}

	return strings.Join(parts, "\n\n")
}
