package context

import (
	"context"
	"strings"
	"time"

	"github.com/compforge/agentgo"
)

// SessionMemoryConfig configures a compactor that substitutes a
// harness-maintained, pre-computed summary for an LLM-generated one.
//
// When a project-scoped session memory already exists, compaction can skip
// the synchronous summarization LLM call and reuse the living memory as the
// ContextSummary body. The harness supplies the seed via SeedFn.
type SessionMemoryConfig struct {
	// SeedFn returns the pre-computed session memory text. Called lazily at
	// apply time. Returning ("", nil) makes this compactor a no-op so a
	// downstream compactor can fall through to LLM summarization.
	SeedFn func() (string, error)

	// KeepRecentTokens reserves a recent suffix to keep verbatim. Matches the
	// SummaryCompactor field with the same name; defaults to
	// maxKeepRecentTokens when zero.
	KeepRecentTokens int

	// MaxSeedRunes caps how much of the seed we inject. Oversized memory
	// files can consume the entire post-compact budget. When zero, a
	// conservative default is used; when negative, no cap is enforced.
	MaxSeedRunes int
}

const (
	defaultMaxSeedRunes          = 20000
	sessionMemoryTruncatedNotice = "\n\n[... session memory truncated for compact budget ...]"
)

// SessionMemoryCompactor emits a ContextSummary checkpoint from a caller-
// provided seed without invoking the LLM. When no seed is available it is a
// no-op, so it composes naturally with SummaryCompactor as a fallback.
type SessionMemoryCompactor struct {
	cfg SessionMemoryConfig
}

// NewSessionMemoryCompactor constructs a SessionMemoryCompactor. SeedFn may be nil;
// the compactor will simply no-op until a non-nil function is installed
// via SetSeedFn.
func NewSessionMemoryCompactor(cfg SessionMemoryConfig) *SessionMemoryCompactor {
	if cfg.KeepRecentTokens <= 0 {
		cfg.KeepRecentTokens = maxKeepRecentTokens
	}
	if cfg.MaxSeedRunes == 0 {
		cfg.MaxSeedRunes = defaultMaxSeedRunes
	}
	return &SessionMemoryCompactor{cfg: cfg}
}

// SetSeedFn swaps the seed provider at runtime (e.g. when the harness
// re-resolves the current project after a session switch).
func (s *SessionMemoryCompactor) SetSeedFn(fn func() (string, error)) {
	s.cfg.SeedFn = fn
}

// Compact replaces history older than KeepRecentTokens with a ContextSummary
// whose body is the seed text. When no seed is available it returns the view
// unchanged, allowing a downstream SummaryCompactor to run.
func (s *SessionMemoryCompactor) Compact(ctx context.Context, input agentgo.CompactInput, _ agentgo.CompactReason) (*agentgo.HistoryReplacement, error) {
	messages := input.Messages
	if s.cfg.SeedFn == nil {
		return nil, nil
	}
	seed, err := s.cfg.SeedFn()
	if err != nil {
		// Seed errors are recoverable — let the pipeline fall through to LLM
		// summary rather than aborting compaction entirely.
		return nil, nil
	}
	seed = strings.TrimSpace(seed)
	if seed == "" {
		return nil, nil
	}

	first, keepStart, split := summaryRange(messages, s.cfg.KeepRecentTokens)
	if keepStart <= first {
		return nil, nil
	}
	truncated, wasTruncated := truncateSeed(seed, s.cfg.MaxSeedRunes)
	body := truncated
	if wasTruncated {
		body += sessionMemoryTruncatedNotice
	}

	start := time.Now()
	tokensBefore := EstimateTotal(messages)
	allCompacted := rawSummaryView(messages[first:keepStart])
	readFiles, modifiedFiles := extractFileOps(allCompacted)
	body += formatFileOps(readFiles, modifiedFiles)

	cs := ContextSummary{
		Summary:       body,
		TokensBefore:  tokensBefore,
		ReadFiles:     readFiles,
		ModifiedFiles: modifiedFiles,
		RawMessages:   sourceMessages(allCompacted),
		Compacted:     len(allCompacted),
		Kept:          len(messages) - keepStart,
		SplitTurn:     split,
		Timestamp:     start,
	}

	return &agentgo.HistoryReplacement{Start: first, End: keepStart, Summarized: true, Messages: []agentgo.AgentMessage{cs}}, nil
}

// truncateSeed enforces MaxSeedRunes by trimming at a line boundary. When the
// cap is non-positive or the seed already fits, it is returned unchanged.
func truncateSeed(seed string, maxRunes int) (string, bool) {
	if maxRunes <= 0 {
		return seed, false
	}
	runes := []rune(seed)
	if len(runes) <= maxRunes {
		return seed, false
	}
	clipped := string(runes[:maxRunes])
	// Prefer cutting at the last line boundary to keep markdown structure.
	if idx := strings.LastIndexByte(clipped, '\n'); idx > maxRunes/2 {
		clipped = clipped[:idx]
	}
	return clipped, true
}
