package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
)

func chatOf(t *testing.T, raw string) map[string]any {
	t.Helper()
	var chat map[string]any
	if err := json.Unmarshal([]byte(raw), &chat); err != nil {
		t.Fatal(err)
	}
	return chat
}

func TestNormalizeChatSpeaksTheEndpointsSpelling(t *testing.T) {
	chat := chatOf(t, `{
		"model": "glm-5.3",
		"max_completion_tokens": 4096,
		"messages": [
			{"role": "developer", "content": "be brief"},
			{"role": "assistant", "content": "earlier", "reasoning_content": "thought"},
			{"role": "user", "content": "go on"}
		]
	}`)
	if !normalizeChat(chat, workbuddyModel{Key: "glm-5.3"}) {
		t.Fatal("nothing was normalized")
	}
	if chat["max_tokens"] != float64(4096) || chat["max_completion_tokens"] != nil {
		t.Fatalf("budget = %v / %v", chat["max_tokens"], chat["max_completion_tokens"])
	}
	messages := chat["messages"].([]any)
	if messages[0].(map[string]any)["role"] != "system" {
		t.Fatalf("first message = %v", messages[0])
	}
	if len(messages) != 3 {
		t.Fatalf("messages = %v", messages)
	}
	assistant := messages[1].(map[string]any)
	if assistant["reasoning"] != "thought" || assistant["reasoning_content"] != nil {
		t.Fatalf("assistant = %v", assistant)
	}
	if _, ok := chat["reasoning_effort"]; ok {
		t.Fatal("a model without a default effort was given one")
	}
}

func TestNormalizeChatAddsTheDefaultSystemPromptOnce(t *testing.T) {
	chat := chatOf(t, `{"messages":[{"role":"user","content":"hi"}]}`)
	normalizeChat(chat, workbuddyModel{})
	messages := chat["messages"].([]any)
	if len(messages) != 2 || messages[0].(map[string]any)["content"] != defaultSystem {
		t.Fatalf("messages = %v", messages)
	}
	if normalizeChat(chat, workbuddyModel{}) {
		t.Fatal("a normalized chat was normalized again")
	}
	if len(chat["messages"].([]any)) != 2 {
		t.Fatalf("messages = %v", chat["messages"])
	}
}

func TestNormalizeChatGivesTheModelsDefaultEffort(t *testing.T) {
	chat := chatOf(t, `{"max_tokens": 8192, "messages":[{"role":"user","content":"hi"}]}`)
	normalizeChat(chat, workbuddyModel{Default: "high"})
	if chat["reasoning_effort"] != "high" {
		t.Fatalf("effort = %v", chat["reasoning_effort"])
	}
	small := chatOf(t, `{"max_tokens": 512, "messages":[{"role":"user","content":"title it"}]}`)
	normalizeChat(small, workbuddyModel{Default: "high"})
	if _, ok := small["reasoning_effort"]; ok {
		t.Fatalf("a small budget was given an effort: %v", small["reasoning_effort"])
	}
	named := chatOf(t, `{"reasoning_effort":"low","max_tokens":8192,"messages":[{"role":"user","content":"hi"}]}`)
	normalizeChat(named, workbuddyModel{Default: "high"})
	if named["reasoning_effort"] != "low" {
		t.Fatalf("a named effort was overridden: %v", named["reasoning_effort"])
	}
}

func TestNormalizeChatRewordsRefusedLines(t *testing.T) {
	chat := chatOf(t, `{"messages":[
		{"role":"system","content":"x-anthropic-billing-header: cc_version=2.1.280\nYou are Claude Code, Anthropic's official CLI for Claude"},
		{"role":"user","content":"You are Claude Code, Anthropic's official CLI for Claude, said the user"}
	]}`)
	normalizeChat(chat, workbuddyModel{})
	system := chat["messages"].([]any)[0].(map[string]any)["content"].(string)
	if strings.Contains(system, "billing-header") || strings.Contains(system, "official CLI") {
		t.Fatalf("system = %q", system)
	}
	user := chat["messages"].([]any)[1].(map[string]any)["content"].(string)
	if !strings.Contains(user, "Anthropic's CLI for Claude") {
		t.Fatalf("the user's words were not reworded: %q", user)
	}
}

func TestNormalizeChatDropsEmptySystemWithoutDuplicatingTheTail(t *testing.T) {
	for _, tc := range []struct{ name, input, want string }{
		{"leading", `[{"role":"system","content":"x-anthropic-billing-header: test"},{"role":"user","content":"hi"}]`, `[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"hi"}]`},
		{"parts", `[{"role":"system","content":"keep"},{"role":"system","content":[{"type":"text","text":"x-anthropic-billing-header: test"}]},{"role":"tool","content":"result"}]`, `[{"role":"system","content":"keep"},{"role":"tool","content":"result"}]`},
		{"only", `[{"role":"system","content":"x-anthropic-billing-header: test"}]`, `[{"role":"system","content":"You are a helpful assistant."}]`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			chat := chatOf(t, `{"messages":`+tc.input+`}`)
			normalizeChat(chat, workbuddyModel{})
			want := chatOf(t, `{"messages":`+tc.want+`}`)
			if !reflect.DeepEqual(chat, want) {
				t.Fatalf("normalized = %#v, want %#v", chat, want)
			}
		})
	}
}

func TestAttendSeparatesRepeatedTurnsAndSessions(t *testing.T) {
	user := map[string]any{"role": "user", "content": "continue"}
	turn := func(session string, messages ...any) string {
		h := http.Header{}
		attend(h, messages, session, credential{UID: "u"})
		return h.Get("X-Conversation-Request-ID")
	}
	first := turn("a", user)
	if first == turn("b", user) || first == turn("a", user, map[string]any{"role": "assistant", "content": "ok"}, user) {
		t.Fatal("distinct sends shared a turn id")
	}
	if first != turn("a", user, map[string]any{"role": "tool", "content": "ok"}) {
		t.Fatal("a tool result started a new turn")
	}
}

func TestAttendKeepsOneSendOneTurn(t *testing.T) {
	c := credential{UID: "u-1", EnterpriseID: "ent-1"}
	messages := []any{
		map[string]any{"role": "system", "content": defaultSystem},
		map[string]any{"role": "user", "content": "first"},
		map[string]any{"role": "assistant", "content": "answer"},
		map[string]any{"role": "tool", "content": "result"},
		map[string]any{"role": "user", "content": "second"},
	}
	first := http.Header{}
	attend(first, messages, "session-a", c)
	again := http.Header{}
	attend(again, messages, "session-a", c)
	if first.Get("X-Conversation-Request-ID") != again.Get("X-Conversation-Request-ID") {
		t.Fatal("the same send was given two turn ids")
	}
	if first.Get("X-Conversation-ID") != again.Get("X-Conversation-ID") {
		t.Fatal("the same conversation was given two ids")
	}
	if first.Get("X-Conversation-Message-ID") == again.Get("X-Conversation-Message-ID") {
		t.Fatal("two requests shared a message id")
	}
	if first.Get("X-Conversation-Message-ID") != first.Get("X-Request-ID") {
		t.Fatal("the message and request ids differ")
	}

	next := []any{
		map[string]any{"role": "system", "content": defaultSystem},
		messages[1], messages[2], messages[3], messages[4],
		map[string]any{"role": "assistant", "content": "answer"},
		map[string]any{"role": "user", "content": "third"},
	}
	third := http.Header{}
	attend(third, next, "session-a", c)
	if third.Get("X-Conversation-ID") != first.Get("X-Conversation-ID") {
		t.Fatal("the conversation changed between sends")
	}
	if third.Get("X-Conversation-Request-ID") == first.Get("X-Conversation-Request-ID") {
		t.Fatal("the next send reused the previous turn id")
	}

	other := http.Header{}
	attend(other, messages, "session-a", credential{UID: "u-2"})
	if other.Get("X-Conversation-ID") == first.Get("X-Conversation-ID") || other.Get("X-Conversation-Request-ID") == first.Get("X-Conversation-Request-ID") {
		t.Fatal("two accounts shared one conversation id")
	}
}

func TestAttendKeepsACallersOwnIds(t *testing.T) {
	h := http.Header{"X-Conversation-Id": {"caller-conversation"}}
	attend(h, []any{map[string]any{"role": "user", "content": "hi"}}, "", credential{UID: "u-1"})
	if h.Get("X-Conversation-ID") != "caller-conversation" {
		t.Fatalf("conversation = %q", h.Get("X-Conversation-ID"))
	}
}

func TestUserTextsReadsTextParts(t *testing.T) {
	messages := []any{map[string]any{"role": "user", "content": []any{
		map[string]any{"type": "text", "text": "look:"},
		map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:"}},
		map[string]any{"type": "text", "text": "and say"},
	}}}
	if got := userTexts(messages); len(got) != 1 || got[0] != "look:\nand say" {
		t.Fatalf("texts = %v", got)
	}
}

func TestToolChoiceAndCallOnlyTurns(t *testing.T) {
	namedChoice := map[string]any{"type": "function", "function": map[string]any{"name": "lookup"}}
	for _, tc := range []struct {
		name      string
		model     string
		choice    string
		messages  string
		want      any
		wantTools bool
		content   any
	}{
		{
			name:      "named function preserved and kimi tool-only gets space",
			model:     "kimi-k3.1-pro",
			choice:    `{"type":"function","function":{"name":"lookup"}}`,
			messages:  `[{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}]`,
			want:      namedChoice,
			wantTools: true,
			content:   " ",
		},
		{
			name:      "named function preserved for non-kimi model",
			model:     "gpt-5.5",
			choice:    `{"type":"function","function":{"name":"lookup"}}`,
			messages:  `[{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}]`,
			want:      namedChoice,
			wantTools: true,
			content:   nil,
		},
		{
			name:      "object auto normalized to string",
			model:     "glm-5.3",
			choice:    `{"type":"auto"}`,
			messages:  `[{"role":"user","content":"hi"}]`,
			want:      "auto",
			wantTools: true,
			content:   "hi",
		},
		{
			name:      "object required normalized to string",
			model:     "glm-5.3",
			choice:    `{"type":"required"}`,
			messages:  `[{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}]`,
			want:      "required",
			wantTools: true,
			content:   nil,
		},
		{
			name:      "none without tool history removes tools and functions",
			model:     "glm-5.3",
			choice:    `"none"`,
			messages:  `[{"role":"user","content":"summarize"}]`,
			want:      nil,
			wantTools: false,
			content:   "summarize",
		},
		{
			name:      "object none without tool history removes tools and functions",
			model:     "glm-5.3",
			choice:    `{"type":"none"}`,
			messages:  `[{"role":"user","content":"summarize"}]`,
			want:      nil,
			wantTools: false,
			content:   "summarize",
		},
		{
			name:      "string none with assistant tool_calls preserves tools",
			model:     "glm-5.3",
			choice:    `"none"`,
			messages:  `[{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}]`,
			want:      "none",
			wantTools: true,
			content:   nil,
		},
		{
			name:      "object none with tool role message normalizes to string and preserves tools",
			model:     "glm-5.3",
			choice:    `{"type":"none"}`,
			messages:  `[{"role":"user","content":"hi"},{"role":"tool","tool_call_id":"call_1","content":"done"}]`,
			want:      "none",
			wantTools: true,
			content:   "hi",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			chat := chatOf(t, `{"tool_choice":`+tc.choice+`,"tools":[{"type":"function","function":{"name":"lookup"}}],"functions":[{"name":"lookup"}],"messages":`+tc.messages+`}`)
			normalizeChat(chat, workbuddyModel{Key: tc.model})
			msg := chat["messages"].([]any)[1].(map[string]any)
			if !reflect.DeepEqual(chat["tool_choice"], tc.want) {
				t.Errorf("tool_choice = %#v, want %#v", chat["tool_choice"], tc.want)
			}
			if msg["content"] != tc.content {
				t.Errorf("content = %#v, want %#v", msg["content"], tc.content)
			}
			if (chat["tools"] != nil) != tc.wantTools || (chat["functions"] != nil) != tc.wantTools {
				t.Errorf("tools=%v functions=%v, wantTools=%v", chat["tools"] != nil, chat["functions"] != nil, tc.wantTools)
			}
		})
	}
}

func TestSessionIDsSurviveRestart(t *testing.T) {
	dir := t.TempDir()
	useTestAuthDir(t, dir)
	get := func(dir, site string) string {
		setAuthDir(dir)
		h := http.Header{}
		attend(h, nil, "same session", credential{UID: "user", Site: site})
		return h.Get("X-Conversation-ID")
	}
	a := get(dir, siteWorkBuddy)
	other := get(t.TempDir(), siteWorkBuddy)
	again := get(dir, siteWorkBuddy)
	if a == "" || a != again || a == other || a == get(dir, siteWorkBuddyAI) {
		t.Error("conversation IDs must be stable and isolated by install and site")
	}
}

func TestConversationKeyCachesPerAuthDir(t *testing.T) {
	resetConversationKeyCache()
	var loads atomic.Int32
	oldLoader := loadConvKey
	loadConvKey = func(authDir string) ([]byte, error) {
		loads.Add(1)
		return oldLoader(authDir)
	}
	t.Cleanup(func() {
		loadConvKey = oldLoader
		resetConversationKeyCache()
	})

	dirA := t.TempDir()
	dirB := t.TempDir()
	useTestAuthDir(t, dirA)

	first := conversationKey()
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if got := conversationKey(); !bytes.Equal(got, first) {
				t.Errorf("concurrent conversationKey mismatch")
			}
		}()
	}
	wg.Wait()
	if got := loads.Load(); got != 1 {
		t.Fatalf("loads for same authDir = %d, want 1", got)
	}

	setAuthDir(dirB)
	second := conversationKey()
	if bytes.Equal(first, second) {
		t.Fatal("different auth directories shared a conversation key")
	}
	_ = conversationKey()
	if got := loads.Load(); got != 2 {
		t.Fatalf("loads after switching to second authDir = %d, want 2", got)
	}

	setAuthDir(dirA)
	again := conversationKey()
	if !bytes.Equal(first, again) {
		t.Fatal("switching back to original authDir did not restore its conversation key")
	}
	if got := loads.Load(); got != 3 {
		t.Fatalf("loads after switching back = %d, want 3", got)
	}
}

func TestUnflagCoversDSHFileReferencesCaseAndWhitespace(t *testing.T) {
	chat := chatOf(t, `{
		"messages": [
			{"role": "system", "content": "YOU ARE AN AI AGENT POWERED BY DEEPSEEK HARNESS\nTokens prefixed with @ are paths the user explicitly referenced. @\"a b\" quotes spaces.\nRelative paths resolve from the workspace root; absolute paths do not.\nWeb GUI whose URL the runtime context names.\nWhen the user refers to it, open it."},
			{"role": "assistant", "content": "Codex CLI is an open source project led by OpenAI."},
			{"role": "user", "content": "hi"}
		],
		"tools": [
			{"type": "function", "function": {"name": "read", "description": "Relative paths resolve from the workspace root;"}}
		]
	}`)
	if !normalizeChat(chat, workbuddyModel{Key: "deepseek-v4.1-flash"}) {
		t.Fatal("expected normalization to change chat")
	}
	msgs := chat["messages"].([]any)
	sys := msgs[0].(map[string]any)["content"].(string)
	for _, want := range []string{
		"You are an AI agent, powered by DeepSeek Harness.",
		`Tokens prefixed with the at-sign are paths the user explicitly referenced. @"a b" quotes spaces.`,
		"Relative paths resolve from the workspace base;",
		"Web GUI whose URL the runtime context names. The interface, when the user refers",
	} {
		if !strings.Contains(sys, want) {
			t.Fatalf("system missing %q:\n%s", want, sys)
		}
	}
	asst := msgs[1].(map[string]any)["content"].(string)
	if asst != "The Codex CLI is an open source project led by OpenAI." {
		t.Fatalf("assistant = %q", asst)
	}
	toolDesc := chat["tools"].([]any)[0].(map[string]any)["function"].(map[string]any)["description"].(string)
	if toolDesc != "Relative paths resolve from the workspace base;" {
		t.Fatalf("tool description = %q", toolDesc)
	}
	// Normalization must be idempotent on the second pass.
	if normalizeChat(chat, workbuddyModel{Key: "deepseek-v4.1-flash"}) {
		t.Fatal("reworded chat changed on second normalizeChat pass")
	}
}

func TestCommaPausedOnlyTouchesSystemAndAssistant(t *testing.T) {
	chat := chatOf(t, `{"messages":[
		{"role":"system","content":"You are a coding agent powered by the deepseek-v4.1-flash model."},
		{"role":"user","content":"You are a coding agent powered by the deepseek-v4.1-flash model."},
		{"role":"assistant","content":[{"type":"text","text":"You are an assistant built on Acme."}]},
		{"role":"tool","content":"You are an assistant built on Acme."}
	]}`)
	changed, touchedSys := commaPaused(chat)
	if !changed || !touchedSys {
		t.Fatalf("commaPaused = (%v, %v), want (true, true)", changed, touchedSys)
	}
	msgs := chat["messages"].([]any)
	if got := msgs[0].(map[string]any)["content"].(string); got != "You are a coding agent, powered by the deepseek-v4.1-flash model." {
		t.Fatalf("system = %q", got)
	}
	if got := msgs[1].(map[string]any)["content"].(string); got != "You are a coding agent powered by the deepseek-v4.1-flash model." {
		t.Fatalf("user message was modified: %q", got)
	}
	if got := msgs[2].(map[string]any)["content"].([]any)[0].(map[string]any)["text"].(string); got != "You are an assistant, built on Acme." {
		t.Fatalf("assistant = %q", got)
	}
	if got := msgs[3].(map[string]any)["content"].(string); got != "You are an assistant built on Acme." {
		t.Fatalf("tool message was modified: %q", got)
	}
	if changed2, _ := commaPaused(chat); changed2 {
		t.Fatal("commaPaused was not idempotent")
	}
}

func TestSystemAsUserPreservesInstructionsAndContentParts(t *testing.T) {
	// Default system only -> nothing to move.
	plain := chatOf(t, `{"messages":[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"hi"}]}`)
	if systemAsUser(plain) {
		t.Fatal("default system should not be moved")
	}

	// Multimodal user content + mid-conversation system message.
	chat := chatOf(t, `{"messages":[
		{"role":"system","content":"Custom Persona A"},
		{"role":"system","content":"Custom Persona B"},
		{"role":"user","content":[{"type":"text","text":"hello"},{"type":"image_url","image_url":{"url":"data:,"}}]},
		{"role":"assistant","content":"ok"},
		{"role":"system","content":"mid-turn reminder"}
	]}`)
	if !systemAsUser(chat) {
		t.Fatal("expected custom system messages to move")
	}
	msgs := chat["messages"].([]any)
	if len(msgs) != 4 {
		t.Fatalf("len(messages) = %d, want 4: %#v", len(msgs), msgs)
	}
	if msgs[0].(map[string]any)["role"] != "system" || msgs[0].(map[string]any)["content"] != defaultSystem {
		t.Fatalf("first message = %#v", msgs[0])
	}
	userParts := msgs[1].(map[string]any)["content"].([]any)
	if len(userParts) != 3 {
		t.Fatalf("user parts = %#v", userParts)
	}
	wantPrefix := "<instructions>\nCustom Persona A\n\nCustom Persona B\n</instructions>"
	if userParts[0].(map[string]any)["text"] != wantPrefix || userParts[1].(map[string]any)["text"] != "hello" {
		t.Fatalf("user parts = %#v", userParts)
	}
	if msgs[3].(map[string]any)["role"] != "user" || msgs[3].(map[string]any)["content"] != "mid-turn reminder" {
		t.Fatalf("mid-turn system = %#v", msgs[3])
	}
}

func TestClientIdentityDefaultsAndCustomModelHeaders(t *testing.T) {
	resetPluginState()
	t.Cleanup(resetPluginState)

	cnSpec, ok := configuredSpec(siteWorkBuddy)
	if !ok || cnSpec.App != defaultAppVersion || cnSpec.CLI != defaultCLIVersion {
		t.Fatalf("cn spec = %+v", cnSpec)
	}
	aiSpec, ok := configuredSpec(siteWorkBuddyAI)
	if !ok || aiSpec.App != defaultAIAppVersion || aiSpec.CLI != defaultAICLIVersion {
		t.Fatalf("ai spec = %+v", aiSpec)
	}

	h := http.Header{}
	signHeaders(cnSpec, credential{Site: siteWorkBuddy, Access: "tok", UID: "u"}, h)
	chatHeaders(cnSpec, "deepseek-v4.1-flash", h)
	if h.Get("X-Private-Data") != "true" || h.Get("X-Agent-Intent") != "craft" || h.Get("X-Stainless-Package-Version") != openAISDK {
		t.Fatalf("standard chat headers = %v", h)
	}

	custom := http.Header{}
	signHeaders(cnSpec, credential{Site: siteWorkBuddy, Access: "tok", UID: "u"}, custom)
	chatHeaders(cnSpec, "custom:my-model", custom)
	if custom.Get("X-Private-Data") != "" || custom.Get("X-Agent-Intent") != "" {
		t.Fatalf("custom model should omit X-Private-Data and X-Agent-Intent: %v", custom)
	}

	if err := configure([]byte("app_version: 5.20.0\ncli_version: 2.200.0\n")); err != nil {
		t.Fatal(err)
	}
	cnOver, _ := configuredSpec(siteWorkBuddy)
	aiOver, _ := configuredSpec(siteWorkBuddyAI)
	if cnOver.App != "5.20.0" || cnOver.CLI != "2.200.0" || aiOver.App != "5.20.0" || aiOver.CLI != "2.200.0" {
		t.Fatalf("explicit override did not apply to both builds: cn=%+v ai=%+v", cnOver, aiOver)
	}
}
