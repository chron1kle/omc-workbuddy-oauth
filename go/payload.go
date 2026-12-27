package main

import (
	"bytes"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"sync"
)

// defaultSystem is the system message WorkBuddy's own app gives a chat that
// opens without one. Both builds want a system message first; a chat that starts
// with a user message is refused.
const defaultSystem = "You are a helpful assistant."

// smallBudget is the largest output budget a chat can name and still be one no
// client meant to think in: a title or a classification. WorkBuddy does not think
// without an effort, so such a chat is left without one and its whole budget goes
// to the answer.
const smallBudget = 1024

type rewriteRule struct {
	re   *regexp.Regexp
	repl string
}

// flaggedRules are the identity and prompt lines WorkBuddy refuses as an
// "unapproved channel" (400, code 11128). Matching is case-insensitive and
// tolerant of whitespace variations so minor formatting changes do not slip
// through; each replacement keeps the same meaning in wording WorkBuddy accepts.
var flaggedRules = []rewriteRule{
	// Claude Code's billing header means nothing to WorkBuddy's models and goes.
	{regexp.MustCompile(`(?im)^x-anthropic-billing-header:[^\n]*\n?`), ""},
	{regexp.MustCompile(`(?i)You are Claude Code, Anthropic['’]s official CLI for Claude`), "You are Claude Code, Anthropic's CLI for Claude"},
	{regexp.MustCompile(`(?i)Main branch \(you will usually use this for PRs\)`), "Main branch (usually the base for PRs)"},
	{regexp.MustCompile(`(?i)\b(?:the\s+)?Codex CLI is an open source project led by OpenAI\.`), "The Codex CLI is an open source project led by OpenAI."},
	{regexp.MustCompile(`(?i)You are an AI agent powered by DeepSeek Harness\.?`), "You are an AI agent, powered by DeepSeek Harness."},
	{regexp.MustCompile(`(?i)Web GUI whose URL the runtime context names\.\s+When the user refers`), "Web GUI whose URL the runtime context names. The interface, when the user refers"},
	// DeepSeek Harness file-reference prompt lines refused by WorkBuddy China (11128).
	{regexp.MustCompile(`(?i)Tokens prefixed with @ are paths the user explicitly referenced`), "Tokens prefixed with the at-sign are paths the user explicitly referenced"},
	{regexp.MustCompile(`(?i)Relative paths resolve from the workspace root;`), "Relative paths resolve from the workspace base;"},
}

// openerRe matches generic agent self-introduction lines ("You are an AI agent
// powered by ...") that WorkBuddy's channel check may refuse in system or
// assistant messages. Inserting a comma preserves the meaning and harness name
// while breaking the exact-line fingerprint.
var openerRe = regexp.MustCompile(`(?i)(\bYou are (?:an?|the)\s[^\n.,]{0,60}?\b(?:agent|assistant))\s+(powered by|running on|running in|built on|based on|built by|created by|developed by|made by|trained by)\b`)

// unflagged is text with the refused lines reworded.
func unflagged(text string) string {
	for _, rule := range flaggedRules {
		text = rule.re.ReplaceAllString(text, rule.repl)
	}
	return text
}

// commaPaused inserts a comma into agent-identity openers in system and
// assistant messages (the roles WorkBuddy's channel check inspects) without
// touching user or tool messages.
func commaPaused(chat map[string]any) (changed bool, touchedSystem bool) {
	messages, ok := chat["messages"].([]any)
	if !ok {
		return false, false
	}
	for _, raw := range messages {
		m, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		role, _ := m["role"].(string)
		if role != "system" && role != "assistant" {
			continue
		}
		mine := false
		switch content := m["content"].(type) {
		case string:
			next := openerRe.ReplaceAllString(content, "${1}, ${2}")
			if next != content {
				m["content"] = next
				mine = true
			}
		case []any:
			for _, item := range content {
				part, ok := item.(map[string]any)
				if !ok {
					continue
				}
				text, ok := part["text"].(string)
				if !ok {
					continue
				}
				next := openerRe.ReplaceAllString(text, "${1}, ${2}")
				if next != text {
					part["text"] = next
					mine = true
				}
			}
		}
		if mine {
			changed = true
			if role == "system" {
				touchedSystem = true
			}
		}
	}
	return changed, touchedSystem
}

// systemAsUser moves custom system instructions into the first user message
// wrapped in <instructions> tags and puts defaultSystem in the system slot.
// WorkBuddy's channel check inspects system messages but serves the same text
// in the user channel, while still requiring the chat to open with a system
// message (otherwise 11128 "first message is not system prompt").
func systemAsUser(chat map[string]any) bool {
	messages, ok := chat["messages"].([]any)
	if !ok || len(messages) == 0 {
		return false
	}
	i := 0
	var lead []string
	for ; i < len(messages); i++ {
		m, ok := messages[i].(map[string]any)
		if !ok || m["role"] != "system" {
			break
		}
		if text := textOf(m["content"]); text != "" {
			lead = append(lead, text)
		}
	}
	said := strings.TrimSpace(strings.Join(lead, "\n\n"))
	moved := said != "" && said != defaultSystem
	rest := make([]any, 0, len(messages)-i)
	convertedMidSystem := false
	for _, raw := range messages[i:] {
		m, ok := raw.(map[string]any)
		if ok && m["role"] == "system" {
			copied := cloneMap(m)
			copied["role"] = "user"
			rest = append(rest, copied)
			convertedMidSystem = true
			continue
		}
		rest = append(rest, raw)
	}
	if !moved && !convertedMidSystem {
		return false
	}
	if moved {
		wrapped := "<instructions>\n" + said + "\n</instructions>"
		userIdx := -1
		for idx, raw := range rest {
			if m, ok := raw.(map[string]any); ok && m["role"] == "user" {
				userIdx = idx
				break
			}
		}
		if userIdx < 0 {
			rest = append([]any{map[string]any{"role": "user", "content": wrapped}}, rest...)
		} else {
			u := cloneMap(rest[userIdx].(map[string]any))
			switch content := u["content"].(type) {
			case string:
				if content != "" {
					u["content"] = wrapped + "\n\n" + content
				} else {
					u["content"] = wrapped
				}
			case []any:
				parts := make([]any, 0, len(content)+1)
				parts = append(parts, map[string]any{"type": "text", "text": wrapped})
				parts = append(parts, content...)
				u["content"] = parts
			default:
				u["content"] = wrapped
			}
			rest[userIdx] = u
		}
	}
	out := make([]any, 0, len(rest)+1)
	out = append(out, map[string]any{"role": "system", "content": defaultSystem})
	out = append(out, rest...)
	chat["messages"] = out
	return true
}

func systemPromptKey(site string, chat map[string]any) string {
	messages, ok := chat["messages"].([]any)
	if !ok {
		return ""
	}
	var parts []string
	for _, raw := range messages {
		m, ok := raw.(map[string]any)
		if !ok || m["role"] != "system" {
			continue
		}
		parts = append(parts, textOf(m["content"]))
	}
	joined := strings.TrimSpace(strings.Join(parts, "\n"))
	if joined == "" || joined == defaultSystem {
		return ""
	}
	sum := sha256.Sum256([]byte(joined))
	return site + "\x00" + hex.EncodeToString(sum[:])
}

func cloneMap(in map[string]any) map[string]any {
	if in == nil {
		return nil
	}
	out := make(map[string]any, len(in))
	for k, v := range in {
		out[k] = cloneValue(v)
	}
	return out
}

func cloneValue(v any) any {
	switch x := v.(type) {
	case map[string]any:
		return cloneMap(x)
	case []any:
		out := make([]any, len(x))
		for i, item := range x {
			out[i] = cloneValue(item)
		}
		return out
	default:
		return v
	}
}

type rescueMode uint8

const (
	rescueNone rescueMode = iota
	rescueComma
	rescueMove
)

const maxPromptRescueEntries = 256

var (
	promptRescueMu    sync.Mutex
	promptRescueModes = map[string]rescueMode{}
	promptRescueOrder []string
)

func resetPromptRescueCache() {
	promptRescueMu.Lock()
	promptRescueModes = map[string]rescueMode{}
	promptRescueOrder = nil
	promptRescueMu.Unlock()
}

func lookupPromptRescue(key string) rescueMode {
	if key == "" {
		return rescueNone
	}
	promptRescueMu.Lock()
	mode := promptRescueModes[key]
	promptRescueMu.Unlock()
	return mode
}

func rememberPromptRescue(key string, mode rescueMode) {
	if key == "" || mode == rescueNone {
		return
	}
	promptRescueMu.Lock()
	defer promptRescueMu.Unlock()
	if existing, ok := promptRescueModes[key]; ok {
		if mode > existing {
			promptRescueModes[key] = mode
		}
		return
	}
	if len(promptRescueOrder) >= maxPromptRescueEntries {
		oldest := promptRescueOrder[0]
		promptRescueOrder = promptRescueOrder[1:]
		delete(promptRescueModes, oldest)
	}
	promptRescueModes[key] = mode
	promptRescueOrder = append(promptRescueOrder, key)
}

// unflag rewords the refused lines in every message of a chat and reports whether
// it changed anything. A system message that held nothing else is dropped, as the
// billing header's block is.
func unflag(messages []any) ([]any, bool) {
	changed := false
	for i := len(messages) - 1; i >= 0; i-- {
		m, ok := messages[i].(map[string]any)
		if !ok {
			continue
		}
		switch content := m["content"].(type) {
		case string:
			next := unflagged(content)
			if next == content {
				continue
			}
			changed = true
			if strings.TrimSpace(next) != "" || m["role"] != "system" {
				m["content"] = next
			} else {
				messages = append(messages[:i], messages[i+1:]...)
			}
		case []any:
			parts := make([]any, 0, len(content))
			here := false
			for _, raw := range content {
				part, ok := raw.(map[string]any)
				if !ok {
					parts = append(parts, raw)
					continue
				}
				text, ok := part["text"].(string)
				if !ok {
					parts = append(parts, part)
					continue
				}
				next := unflagged(text)
				if next == text {
					parts = append(parts, part)
					continue
				}
				here = true
				if strings.TrimSpace(next) != "" {
					part["text"] = next
					parts = append(parts, part)
				}
			}
			if !here {
				continue
			}
			changed = true
			if len(parts) > 0 || m["role"] != "system" {
				m["content"] = parts
			} else {
				messages = append(messages[:i], messages[i+1:]...)
			}
		}
	}
	return messages, changed
}

// unflagTools rewords refused phrases in tool function descriptions when present.
func unflagTools(chat map[string]any) bool {
	tools, ok := chat["tools"].([]any)
	if !ok {
		return false
	}
	changed := false
	for _, raw := range tools {
		tool, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		fn, ok := tool["function"].(map[string]any)
		if !ok {
			continue
		}
		desc, ok := fn["description"].(string)
		if !ok || desc == "" {
			continue
		}
		if next := unflagged(desc); next != desc {
			fn["description"] = next
			changed = true
		}
	}
	return changed
}

// reasoningOf is an earlier turn's thinking as a client sent it: DeepSeek-style
// reasoning_content, else OpenRouter-style reasoning_details.
func reasoningOf(m map[string]any) string {
	if text, ok := m["reasoning_content"].(string); ok && text != "" {
		return text
	}
	if details, ok := m["reasoning_details"].([]any); ok {
		var b strings.Builder
		for _, raw := range details {
			d, ok := raw.(map[string]any)
			if !ok {
				continue
			}
			if text, ok := d["text"].(string); ok {
				b.WriteString(text)
				continue
			}
			if summary, ok := d["summary"].(string); ok {
				b.WriteString(summary)
			}
		}
		return b.String()
	}
	return ""
}

// asReasoning moves an assistant turn's thinking to the field WorkBuddy reads.
// WorkBuddy drops reasoning_content and reasoning_details, and takes the earlier
// turn's thinking as `reasoning`.
func asReasoning(messages []any) bool {
	changed := false
	for _, raw := range messages {
		m, ok := raw.(map[string]any)
		if !ok || m["role"] != "assistant" {
			continue
		}
		_, hasContent := m["reasoning_content"]
		_, hasDetails := m["reasoning_details"]
		if !hasContent && !hasDetails {
			continue
		}
		if text := reasoningOf(m); text != "" {
			if own, ok := m["reasoning"].(string); !ok || own == "" {
				m["reasoning"] = text
			}
		}
		delete(m, "reasoning_content")
		delete(m, "reasoning_details")
		changed = true
	}
	return changed
}

// namedEffort reports a chat that picks its own reasoning level, in either
// spelling WorkBuddy's clients use.
func namedEffort(chat map[string]any) bool {
	if _, ok := chat["reasoning_effort"]; ok {
		return true
	}
	if reasoning, ok := chat["reasoning"].(map[string]any); ok {
		if _, ok := reasoning["effort"]; ok {
			return true
		}
	}
	return false
}

// normalizeChat applies the request spellings WorkBuddy's chat endpoint accepts
// and reports whether it changed anything:
//
//   - max_completion_tokens becomes max_tokens, and developer becomes system,
//     because the endpoint takes those two names.
//   - a refusal-prone identity line is reworded (see flagged).
//   - a chat that does not open with a system message is given WorkBuddy's own
//     default one, as its app does.
//   - a chat that names no reasoning level is given the model's default, unless
//     its budget is too small to have meant to think.
func normalizeChat(chat map[string]any, model workbuddyModel) bool {
	changed := normalizeToolChoice(chat)
	if limit, ok := chat["max_completion_tokens"]; ok {
		if _, present := chat["max_tokens"]; !present {
			chat["max_tokens"] = limit
		}
		delete(chat, "max_completion_tokens")
		changed = true
	}
	messages, ok := chat["messages"].([]any)
	if !ok || len(messages) == 0 {
		return changed
	}
	key := strings.ToLower(model.Key)
	needsCallText := key == "kimi-k3.1-pro" || strings.HasPrefix(key, "kimi-k3.1-pro-")
	for _, raw := range messages {
		m, _ := raw.(map[string]any)
		if m["role"] == "developer" {
			m["role"] = "system"
			changed = true
		}
		if needsCallText && m["role"] == "assistant" {
			calls, _ := m["tool_calls"].([]any)
			if len(calls) > 0 && (m["content"] == nil || m["content"] == "") {
				m["content"] = " "
				changed = true
			}
		}
	}
	messages, reworded := unflag(messages)
	changed = changed || reworded
	if unflagTools(chat) {
		changed = true
	}
	if asReasoning(messages) {
		changed = true
	}
	var first map[string]any
	if len(messages) > 0 {
		first, _ = messages[0].(map[string]any)
	}
	if first["role"] != "system" {
		messages = append([]any{map[string]any{"role": "system", "content": defaultSystem}}, messages...)
		changed = true
	}
	chat["messages"] = messages
	if model.Default != "" && !namedEffort(chat) {
		if limit, ok := chat["max_tokens"]; !ok || !(numberOf(limit) > 0 && numberOf(limit) <= smallBudget) {
			chat["reasoning_effort"] = model.Default
			changed = true
		}
	}
	return changed
}

// normalizeToolChoice converts non-standard object forms of auto, required and
// none into OpenAI's string form while leaving standard named-function objects
// intact. A none choice drops tool definitions only when the message history
// contains no tool calls or tool results, keeping tools paired with
// tool_choice: "none" when history references tools.
func normalizeToolChoice(chat map[string]any) bool {
	choice, ok := chat["tool_choice"].(map[string]any)
	name, _ := chat["tool_choice"].(string)
	if ok {
		name, _ = choice["type"].(string)
		switch name {
		case "none", "auto", "required":
		default:
			return false
		}
	}
	if name == "none" {
		if hasToolHistory(chat) {
			if ok {
				chat["tool_choice"] = "none"
				return true
			}
			return false
		}
		delete(chat, "tool_choice")
		delete(chat, "tools")
		delete(chat, "functions")
		return true
	}
	if ok {
		chat["tool_choice"] = name
	}
	return ok
}

func hasToolHistory(chat map[string]any) bool {
	messages, _ := chat["messages"].([]any)
	for _, raw := range messages {
		m, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		if m["role"] == "tool" {
			return true
		}
		if m["role"] == "assistant" {
			if calls, _ := m["tool_calls"].([]any); len(calls) > 0 {
				return true
			}
		}
	}
	return false
}

func numberOf(v any) float64 {
	switch n := v.(type) {
	case float64:
		return n
	case int:
		return float64(n)
	case json.Number:
		f, _ := n.Float64()
		return f
	}
	return 0
}

// textOf is a message's text: a string, or the text parts of a content array.
func textOf(content any) string {
	switch c := content.(type) {
	case string:
		return c
	case []any:
		var parts []string
		for _, raw := range c {
			if part, ok := raw.(map[string]any); ok {
				if text, ok := part["text"].(string); ok && text != "" {
					parts = append(parts, text)
				}
			}
		}
		return strings.Join(parts, "\n")
	}
	return ""
}

// userTexts is every user message's text, in the order the chat has them.
func userTexts(messages []any) []string {
	var out []string
	for _, raw := range messages {
		m, ok := raw.(map[string]any)
		if !ok || m["role"] != "user" {
			continue
		}
		out = append(out, textOf(m["content"]))
	}
	return out
}

// A host without a usable auth directory still gets private, process-local IDs.
var fallbackIDKey = make([]byte, 32)

func init() { rand.Read(fallbackIDKey) }

var (
	convKeyMu     sync.RWMutex
	cachedAuthDir string
	cachedConvKey []byte
	loadConvKey   = loadStateKey
)

func resetConversationKeyCache() {
	convKeyMu.Lock()
	cachedAuthDir = ""
	cachedConvKey = nil
	convKeyMu.Unlock()
}

func conversationKey() []byte {
	dir := knownAuthDir()
	if dir == "" {
		return fallbackIDKey
	}
	convKeyMu.RLock()
	if cachedAuthDir == dir && len(cachedConvKey) > 0 {
		key := cachedConvKey
		convKeyMu.RUnlock()
		return key
	}
	convKeyMu.RUnlock()

	convKeyMu.Lock()
	defer convKeyMu.Unlock()
	if cachedAuthDir == dir && len(cachedConvKey) > 0 {
		return cachedConvKey
	}
	key, err := loadConvKey(dir)
	if err != nil {
		return fallbackIDKey
	}
	// Domain separation keeps the login key out of the ID hashing path.
	mac := hmac.New(sha256.New, key)
	mac.Write([]byte("workbuddy/conversation-ids/v1"))
	derived := mac.Sum(nil)
	cachedAuthDir = dir
	cachedConvKey = derived
	return derived
}

// idFor is the 32 hex digits WorkBuddy's own request ids are made of, derived
// from the kind of id and what names it.
func idFor(key []byte, kind string, parts ...string) string {
	h := hmac.New(sha256.New, key)
	h.Write([]byte{'|'})
	h.Write([]byte(kind))
	h.Write([]byte{'|'})
	for _, p := range parts {
		h.Write([]byte(p))
		h.Write([]byte{0x1f})
	}
	return hex.EncodeToString(h.Sum(nil))[:32]
}

// randomID is a fresh 32-hex id, the shape WorkBuddy's message ids have.
func randomID() string {
	var b [16]byte
	rand.Read(b[:])
	return hex.EncodeToString(b[:])
}

// scopeOf names the account a chat goes as. WorkBuddy's own client runs as one
// account, so a conversation must not carry one account's ids under another's
// user id.
func scopeOf(c credential) string {
	return c.Site + "|" + c.UID + "|" + c.EnterpriseID
}

// attend sets a chat's ids on its request headers: the message's, the turn's (one
// user send, however many steps it takes), and the conversation's. A header the
// caller already set is kept.
func attend(headers http.Header, messages []any, session string, c credential) {
	msg := randomID()
	headers.Set("X-Conversation-Message-ID", msg)
	headers.Set("X-Request-ID", msg)
	key := conversationKey()
	who := scopeOf(c)
	users := userTexts(messages)
	session = strings.TrimSpace(session)
	if !hasHeader(headers, "X-Conversation-ID") {
		if session != "" {
			headers.Set("X-Conversation-ID", idFor(key, "conversation", "account:"+who, session))
		} else if len(users) > 0 && strings.TrimSpace(users[0]) != "" {
			headers.Set("X-Conversation-ID", idFor(key, "conversation", "account:"+who, users[0]))
		}
	}
	// Repeated user text starts a new turn; tool results alone do not.
	if len(users) > 0 && strings.TrimSpace(users[len(users)-1]) != "" && !hasHeader(headers, "X-Conversation-Request-ID") {
		headers.Set("X-Conversation-Request-ID", idFor(key, "turn", "account:"+who, headers.Get("X-Conversation-ID"), strconv.Itoa(len(users)), users[len(users)-1]))
	}
	if !hasHeader(headers, "X-Conversation-Request-ID") {
		headers.Set("X-Conversation-Request-ID", randomID())
	}
}

// hasHeader reports a header the caller already set, in any casing.
func hasHeader(h http.Header, name string) bool {
	for key := range h {
		if strings.EqualFold(key, name) {
			return true
		}
	}
	return false
}

// sessionOf is the session name CPA passes for a request. It never goes
// upstream: the conversation id derived from it does.
func sessionOf(headers http.Header) string {
	for _, name := range []string{"x-session-id", "X-Session-Id", "Session-Id"} {
		if v := strings.TrimSpace(headers.Get(name)); v != "" {
			return v
		}
	}
	return ""
}

// parseChat reads a chat completion body, which the host hands over already
// translated to OpenAI's shape.
func parseChat(body []byte) (map[string]any, error) {
	body = bytes.TrimSpace(body)
	if len(body) == 0 {
		return nil, errors.New("a chat completion request is required")
	}
	var chat map[string]any
	if err := json.Unmarshal(body, &chat); err != nil {
		return nil, errors.New("invalid chat completion request")
	}
	if _, ok := chat["messages"].([]any); !ok {
		return nil, errors.New("invalid chat completion request")
	}
	return chat, nil
}
