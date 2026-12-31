package main

import (
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginabi"
	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
)

func TestCooldownConfigParsing(t *testing.T) {
	resetPluginState()

	if cfg := getConfig(); cfg.CooldownHours != 24 || !reflect.DeepEqual(cfg.CooldownStatusCodes, []int{429}) {
		t.Fatalf("defaults = hours:%d codes:%v", cfg.CooldownHours, cfg.CooldownStatusCodes)
	}

	validCases := []struct {
		name      string
		yaml      string
		wantHours int
		wantCodes []int
	}{
		{
			name:      "empty uses defaults",
			yaml:      "",
			wantHours: 24,
			wantCodes: []int{429},
		},
		{
			name:      "int array and custom hours",
			yaml:      "cooldown_hours: 12\ncooldown_status_codes: [429, 503]\n",
			wantHours: 12,
			wantCodes: []int{429, 503},
		},
		{
			name:      "string array deduplicated",
			yaml:      "cooldown_status_codes:\n  - \"429\"\n  - \"502\"\n  - \"429\"\n  - \"503, 504\"\n",
			wantHours: 24,
			wantCodes: []int{429, 502, 503, 504},
		},
		{
			name:      "mixed int and string array",
			yaml:      "cooldown_status_codes: [429, \"503\"]\n",
			wantHours: 24,
			wantCodes: []int{429, 503},
		},
		{
			name:      "single int scalar",
			yaml:      "cooldown_status_codes: 503\n",
			wantHours: 24,
			wantCodes: []int{503},
		},
		{
			name:      "single string scalar with comma list",
			yaml:      "cooldown_status_codes: \"429, 503\"\n",
			wantHours: 24,
			wantCodes: []int{429, 503},
		},
		{
			name:      "blank scalar falls back to default 429",
			yaml:      "cooldown_status_codes: \"\"\n",
			wantHours: 24,
			wantCodes: []int{429},
		},
		{
			name:      "null falls back to default 429",
			yaml:      "cooldown_status_codes: null\n",
			wantHours: 24,
			wantCodes: []int{429},
		},
		{
			name:      "explicit empty sequence disables cooldown status codes",
			yaml:      "cooldown_status_codes: []\n",
			wantHours: 24,
			wantCodes: []int{},
		},
	}

	for _, tc := range validCases {
		t.Run(tc.name, func(t *testing.T) {
			if err := configure([]byte(tc.yaml)); err != nil {
				t.Fatalf("configure(%q) failed: %v", tc.yaml, err)
			}
			cfg := getConfig()
			if cfg.CooldownHours != tc.wantHours || !reflect.DeepEqual(cfg.CooldownStatusCodes, tc.wantCodes) {
				t.Fatalf("got hours=%d codes=%v, want hours=%d codes=%v", cfg.CooldownHours, cfg.CooldownStatusCodes, tc.wantHours, tc.wantCodes)
			}
		})
	}

	invalidCases := []string{
		"cooldown_hours: 0",
		"cooldown_hours: -5",
		"cooldown_hours: 745",
		"cooldown_status_codes: abc",
		"cooldown_status_codes: 99",
		"cooldown_status_codes: 600",
		"cooldown_status_codes: [429, \"bad\"]",
		"cooldown_status_codes: [\"\"]",
		"cooldown_status_codes: {a: 429}",
	}
	for _, raw := range invalidCases {
		if err := configure([]byte(raw)); err == nil {
			t.Fatalf("configure(%q) unexpectedly succeeded", raw)
		}
	}
	_ = configure(nil)
}

func TestCooldownStateMachineAndQuotaResetBranches(t *testing.T) {
	resetPluginState()
	authDir := t.TempDir()
	useTestAuthDir(t, authDir)

	now := time.Date(2026, 4, 1, 10, 0, 0, 0, time.UTC)
	cooldownNow = func() time.Time { return now }

	// 1. Healthy -> first hit without upstream deadline -> default 24h cooldown.
	rec := recordModelCooldown("acct-1.json", "WorkBuddy/GLM-5.3", siteWorkBuddy, 429, "14018", time.Time{}, false, now)
	if rec.CooldownSource != cooldownSourceDefault24h {
		t.Fatalf("source = %q, want %q", rec.CooldownSource, cooldownSourceDefault24h)
	}
	if !rec.CooldownUntil.Equal(now.Add(24 * time.Hour)) {
		t.Fatalf("cooldown_until = %s, want %s", rec.CooldownUntil, now.Add(24*time.Hour))
	}
	if !rec.AwaitingPostCooldownReset {
		t.Fatal("awaiting_post_cooldown_reset must be true when cooldown is triggered")
	}

	// 2. While already cooled, an earlier upstream deadline must NOT shorten cooldown_until.
	earlier := now.Add(2 * time.Hour)
	rec = recordModelCooldown("acct-1.json", "glm-5.3", siteWorkBuddy, 429, "14018", earlier, true, now.Add(time.Minute))
	if !rec.CooldownUntil.Equal(now.Add(24 * time.Hour)) {
		t.Fatalf("earlier deadline shortened cooldown: got %s, want %s", rec.CooldownUntil, now.Add(24*time.Hour))
	}

	// 3. While already cooled, a LATER upstream deadline MUST extend cooldown_until monotonically.
	later := now.Add(36 * time.Hour)
	rec = recordModelCooldown("acct-1.json", "glm-5.3", siteWorkBuddy, 429, "14018", later, true, now.Add(2*time.Minute))
	if !rec.CooldownUntil.Equal(later) || rec.CooldownSource != cooldownSourceUpstreamRetryAfter {
		t.Fatalf("later deadline did not extend monotonically: %+v", rec)
	}

	// 4. While already cooled, a repeated bare 429 without deadline must NOT shorten or overwrite active deadline.
	rec = recordModelCooldown("acct-1.json", "glm-5.3", siteWorkBuddy, 429, "", time.Time{}, false, now.Add(3*time.Minute))
	if !rec.CooldownUntil.Equal(later) || rec.CooldownSource != cooldownSourceUpstreamRetryAfter {
		t.Fatalf("bare 429 clobbered active deadline: %+v", rec)
	}

	// 5. Concurrent in-flight 2xx success while still actively cooled must NOT clear cooldown or awaiting flag.
	rec = recordModelSuccess("acct-1.json", "glm-5.3", siteWorkBuddy, now.Add(4*time.Minute))
	if !rec.CooldownUntil.Equal(later) || !rec.AwaitingPostCooldownReset || !rec.QuotaResetAt.IsZero() {
		t.Fatalf("in-flight success during active cooldown mutated cooldown state: %+v", rec)
	}

	// 6. Branch A: first success after cooldown expires -> quota_reset_at = now + 24h, clear expired cooldown_until, awaiting=false.
	afterExpiry := later.Add(5 * time.Minute)
	now = afterExpiry
	rec = recordModelSuccess("acct-1.json", "glm-5.3", siteWorkBuddy, afterExpiry)
	wantReset := afterExpiry.Add(24 * time.Hour)
	if !rec.CooldownUntil.IsZero() || rec.CooldownSource != "" {
		t.Fatalf("expired cooldown was not cleared on Branch A success: %+v", rec)
	}
	if rec.AwaitingPostCooldownReset {
		t.Fatal("awaiting_post_cooldown_reset should be false after Branch A")
	}
	if !rec.QuotaResetAt.Equal(wantReset) || !rec.LastSuccessAt.Equal(afterExpiry) {
		t.Fatalf("Branch A quota_reset_at = %s (last_success=%s), want %s", rec.QuotaResetAt, rec.LastSuccessAt, wantReset)
	}

	// 7. Branch C: normal call inside reset window (now < quota_reset_at) keeps quota_reset_at unchanged.
	insideWindow := afterExpiry.Add(3 * time.Hour)
	now = insideWindow
	rec = recordModelSuccess("acct-1.json", "glm-5.3", siteWorkBuddy, insideWindow)
	if !rec.QuotaResetAt.Equal(wantReset) || !rec.LastSuccessAt.Equal(insideWindow) {
		t.Fatalf("Branch C altered quota_reset_at: got %s, want %s", rec.QuotaResetAt, wantReset)
	}

	// 8. Branch B: first success at or after quota_reset_at resets quota_reset_at = now + 24h.
	pastReset := wantReset.Add(10 * time.Minute)
	now = pastReset
	rec = recordModelSuccess("acct-1.json", "glm-5.3", siteWorkBuddy, pastReset)
	wantNextReset := pastReset.Add(24 * time.Hour)
	if !rec.QuotaResetAt.Equal(wantNextReset) || !rec.LastSuccessAt.Equal(pastReset) {
		t.Fatalf("Branch B quota_reset_at = %s, want %s", rec.QuotaResetAt, wantNextReset)
	}

	// 9. Single-model manual clear clears cooldown_until ONLY for target model, preserves awaiting_post_cooldown_reset=true,
	//    and next success enters Branch A!
	otherModelUntil := pastReset.Add(6 * time.Hour)
	recordModelCooldown("acct-1.json", "glm-5.3", siteWorkBuddy, 429, "14018", pastReset.Add(5*time.Hour), true, pastReset)
	recordModelCooldown("acct-1.json", "deepseek-v4.1-flash", siteWorkBuddy, 429, "14018", otherModelUntil, true, pastReset)

	clearedRec, cleared := clearModelCooldown("acct-1.json", "workbuddy/GLM-5.3", pastReset.Add(time.Minute))
	if !cleared {
		t.Fatal("expected clearModelCooldown to report cleared=true")
	}
	if !clearedRec.CooldownUntil.IsZero() || clearedRec.CooldownSource != "" {
		t.Fatalf("manual clear left cooldown active: %+v", clearedRec)
	}
	if !clearedRec.AwaitingPostCooldownReset {
		t.Fatal("manual clear MUST preserve awaiting_post_cooldown_reset=true")
	}
	if until, active := activeCooldownUntil("acct-1.json", "deepseek-v4.1-flash", pastReset.Add(time.Minute)); !active || !until.Equal(otherModelUntil) {
		t.Fatalf("sibling model cooldown was affected: active=%v until=%s", active, until)
	}

	postClearSuccess := pastReset.Add(2 * time.Minute)
	now = postClearSuccess
	rec = recordModelSuccess("acct-1.json", "glm-5.3", siteWorkBuddy, postClearSuccess)
	if rec.AwaitingPostCooldownReset || !rec.QuotaResetAt.Equal(postClearSuccess.Add(24*time.Hour)) {
		t.Fatalf("post-manual-clear success did not enter Branch A: %+v", rec)
	}
}

func TestCooldownPersistenceFileSafetyAndRestartReload(t *testing.T) {
	resetPluginState()
	authDir := t.TempDir()
	useTestAuthDir(t, authDir)

	now := time.Date(2026, 4, 2, 8, 0, 0, 0, time.UTC)
	cooldownNow = func() time.Time { return now }

	// Coexist orthogonally with 12h plan denials.
	acct := testAccount(t)
	denyModel(acct, "gpt-plan-denied", "personal_free_user")
	recordModelCooldown("acct-persist.json", "glm-5.3", siteWorkBuddyAI, 429, "14018", now.Add(4*time.Hour), true, now)
	recordModelCooldown("acct-persist.json", "gpt-5.5", siteWorkBuddyAI, 429, "", time.Time{}, false, now)
	clearModelCooldown("acct-persist.json", "gpt-5.5", now.Add(time.Minute))

	entries, err := os.ReadDir(authDir)
	if err != nil {
		t.Fatal(err)
	}
	foundCooldownFile := false
	foundDenialFile := false
	for _, e := range entries {
		if strings.HasSuffix(strings.ToLower(e.Name()), ".json") {
			t.Fatalf("forbidden .json state file created in authDir: %s", e.Name())
		}
		if e.Name() == cooldownsFileName {
			foundCooldownFile = true
		}
		if e.Name() == denialsFileName {
			foundDenialFile = true
		}
	}
	if !foundCooldownFile || !foundDenialFile {
		t.Fatalf("expected both %s and %s in authDir, got entries=%v", cooldownsFileName, denialsFileName, entries)
	}

	path := filepath.Join(authDir, cooldownsFileName)
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if runtime.GOOS != "windows" && info.Mode().Perm() != 0o600 {
		t.Fatalf("file permissions = %o, want 0600", info.Mode().Perm())
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, secret := range []string{"at-test-token", "rt-test-token", "Bearer", "Cookie"} {
		if strings.Contains(string(raw), secret) {
			t.Fatalf("state file leaked secret substring %q: %s", secret, raw)
		}
	}

	// Simulate full process restart: clear in-memory maps and reload from disk.
	resetCooldownState()
	cooldownNow = func() time.Time { return now.Add(2 * time.Minute) }

	until, active := activeCooldownUntil("acct-persist.json", "glm-5.3", now.Add(2*time.Minute))
	if !active || !until.Equal(now.Add(4*time.Hour)) {
		t.Fatalf("reloaded active cooldown = active:%v until:%s", active, until)
	}
	clearedRec, ok := cooldownRecordFor("acct-persist.json", "gpt-5.5")
	if !ok || !clearedRec.CooldownUntil.IsZero() || !clearedRec.AwaitingPostCooldownReset {
		t.Fatalf("reloaded cleared record did not retain awaiting_post_cooldown_reset: %+v", clearedRec)
	}
}

func TestExecutorCooldownAndSuccessTracking(t *testing.T) {
	resetPluginState()
	useTestAuthDir(t, t.TempDir())

	now := time.Date(2026, 4, 3, 12, 0, 0, 0, time.UTC)
	cooldownNow = func() time.Time { return now }

	if err := configure([]byte("cooldown_hours: 12\ncooldown_status_codes: [429, 503]\n")); err != nil {
		t.Fatal(err)
	}

	modelConfig := jsonReply(200, `{"code":0,"data":{"agents":[{"name":"cli","models":["glm-5.3","gpt-5.5"]}],"models":[{"id":"glm-5.3"},{"id":"gpt-5.5"}]}}`)
	bodyFor := func(model string) []byte {
		b, _ := json.Marshal(map[string]any{"model": model, "messages": []map[string]any{{"role": "user", "content": "hi"}}})
		return b
	}

	// 1. 2xx embedded JSON 14018 refusal must trigger cooldown (NOT success!).
	resetAt := now.Add(3 * time.Hour)
	senderRefusal := &fakeSender{reply: func(req pluginapi.HTTPRequest) (pluginapi.HTTPResponse, error) {
		if strings.HasSuffix(req.URL, modelsPath) {
			return modelConfig, nil
		}
		return jsonReply(200, `{"code":14018,"msg":"usage exceeds frequency limit, your usage will reset at `+resetAt.In(beijingZone).Format("2006-01-02 15:04:05")+` UTC+8"}`), nil
	}}
	_, err := execute(pluginapi.ExecutorRequest{
		AuthID:      "wb-exec-1.json",
		Model:       "workbuddy/glm-5.3",
		Payload:     bodyFor("glm-5.3"),
		StorageJSON: testCredential(siteWorkBuddy),
	}, senderRefusal)
	var perr *pluginabi.Error
	if !errors.As(err, &perr) || perr.Code != pluginabi.ErrorCodeTransientRateLimit || perr.HTTPStatus != http.StatusTooManyRequests || perr.RetryAfterSeconds != 1 || perr.CredentialScoped {
		t.Fatalf("2xx 14018 refusal CPA error = %#v, want transient_rate_limit 429 1s non-credential-scoped", err)
	}
	rec, ok := cooldownRecordFor("wb-exec-1.json", "glm-5.3")
	if !ok || !rec.CooldownUntil.Equal(resetAt.UTC()) || rec.CooldownSource != cooldownSourceUpstreamRetryAfter || !rec.AwaitingPostCooldownReset || !rec.QuotaResetAt.IsZero() || !rec.LastSuccessAt.IsZero() {
		t.Fatalf("2xx 14018 refusal produced unexpected state: %+v", rec)
	}

	// 2. Custom configured 503 without Retry-After triggers default cooldown_hours (12h) and returns transient 429 (1s) to CPA.
	sender503 := &fakeSender{reply: func(req pluginapi.HTTPRequest) (pluginapi.HTTPResponse, error) {
		if strings.HasSuffix(req.URL, modelsPath) {
			return modelConfig, nil
		}
		return jsonReply(503, `{"error":{"type":"overloaded_error","message":"backend busy"}}`), nil
	}}
	_, err = execute(pluginapi.ExecutorRequest{
		AuthID:      "wb-exec-1.json",
		Model:       "gpt-5.5",
		Payload:     bodyFor("gpt-5.5"),
		StorageJSON: testCredential(siteWorkBuddy),
	}, sender503)
	perr = nil
	if !errors.As(err, &perr) || perr.Code != pluginabi.ErrorCodeTransientRateLimit || perr.HTTPStatus != http.StatusTooManyRequests || perr.RetryAfterSeconds != 1 || perr.CredentialScoped {
		t.Fatalf("503 cooldown CPA error = %#v", err)
	}
	rec503, ok := cooldownRecordFor("wb-exec-1.json", "gpt-5.5")
	if !ok || rec503.CooldownSource != cooldownSourceDefault24h || !rec503.CooldownUntil.Equal(now.Add(12*time.Hour)) || rec503.StatusCode != 503 || !rec503.AwaitingPostCooldownReset {
		t.Fatalf("503 cooldown record = %+v", rec503)
	}

	// 3. Manual clear + real 2xx non-streaming success triggers Branch A (quota_reset_at = now + 12h).
	clearModelCooldown("wb-exec-1.json", "glm-5.3", now.Add(time.Minute))
	now = now.Add(2 * time.Minute)
	senderOK := &fakeSender{reply: func(req pluginapi.HTTPRequest) (pluginapi.HTTPResponse, error) {
		if strings.HasSuffix(req.URL, modelsPath) {
			return modelConfig, nil
		}
		return jsonReply(200, "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"},\"finish_reason\":\"stop\"}]}\n\n"), nil
	}}
	if _, err := execute(pluginapi.ExecutorRequest{
		AuthID:      "wb-exec-1.json",
		Model:       "glm-5.3",
		Payload:     bodyFor("glm-5.3"),
		StorageJSON: testCredential(siteWorkBuddy),
	}, senderOK); err != nil {
		t.Fatalf("healthy execute failed: %v", err)
	}
	rec, _ = cooldownRecordFor("wb-exec-1.json", "glm-5.3")
	if rec.AwaitingPostCooldownReset || !rec.QuotaResetAt.Equal(now.Add(12*time.Hour)) || !rec.LastSuccessAt.Equal(now) {
		t.Fatalf("Branch A after execute() failed: %+v", rec)
	}
}

func TestExecuteStreamCooldownAndSuccessTracking(t *testing.T) {
	resetPluginState()
	useTestAuthDir(t, t.TempDir())

	now := time.Date(2026, 4, 4, 15, 0, 0, 0, time.UTC)
	cooldownNow = func() time.Time { return now }

	origOpen, origRead, origEmit, origFinished := openHTTPStream, readStreamChunk, emitStreamFrame, pumpFinished
	t.Cleanup(func() {
		openHTTPStream, readStreamChunk, emitStreamFrame, pumpFinished = origOpen, origRead, origEmit, origFinished
	})

	modelConfig := jsonReply(200, `{"code":0,"data":{"agents":[{"name":"cli","models":["glm-5.3"]}],"models":[{"id":"glm-5.3"}]}}`)
	sender := &fakeSender{reply: func(req pluginapi.HTTPRequest) (pluginapi.HTTPResponse, error) {
		return modelConfig, nil
	}}
	body, _ := json.Marshal(map[string]any{"model": "glm-5.3", "messages": []map[string]any{{"role": "user", "content": "hi"}}})

	// 1. 2xx SSE refusal frame (14018 without reset time) -> triggers default_24h cooldown, NEVER records success.
	finished1 := make(chan struct{})
	pumpFinished = func(string) { close(finished1) }
	openHTTPStream = func(plan requestPlan, callbackID string) (hostStreamResponse, error) {
		return hostStreamResponse{StatusCode: 200, Headers: http.Header{"Content-Type": {"text/event-stream"}}, StreamID: "s-refuse"}, nil
	}
	readStreamChunk = func(id string) (hostReadResponse, error) {
		return hostReadResponse{Payload: []byte("data: {\"code\":14018,\"msg\":\"usage exceeds frequency limit\"}\n\n"), Done: true}, nil
	}
	emitStreamFrame = func(string, []byte, []usageMeasurement) error { return nil }

	_, err := executeStream(pluginapi.ExecutorRequest{
		AuthID: "wb-stream-1.json", Model: "glm-5.3", Stream: true,
		Payload: body, StorageJSON: testCredential(siteWorkBuddy),
	}, "cb", "out-1", sender)
	<-finished1
	var perr *pluginabi.Error
	if !errors.As(err, &perr) || perr.Code != pluginabi.ErrorCodeTransientRateLimit || perr.HTTPStatus != 429 || perr.RetryAfterSeconds != 1 {
		t.Fatalf("stream 14018 refusal err = %#v", err)
	}
	rec, ok := cooldownRecordFor("wb-stream-1.json", "glm-5.3")
	if !ok || rec.CooldownSource != cooldownSourceDefault24h || !rec.CooldownUntil.Equal(now.Add(24*time.Hour)) || !rec.AwaitingPostCooldownReset || !rec.LastSuccessAt.IsZero() {
		t.Fatalf("stream 14018 refusal state = %+v", rec)
	}

	// 2. Manual clear + real 2xx SSE content stream -> records Branch A quota_reset_at = now + 24h!
	clearModelCooldown("wb-stream-1.json", "glm-5.3", now.Add(time.Minute))
	now = now.Add(2 * time.Minute)
	finished2 := make(chan struct{})
	pumpFinished = func(string) { close(finished2) }
	openHTTPStream = func(plan requestPlan, callbackID string) (hostStreamResponse, error) {
		return hostStreamResponse{StatusCode: 200, Headers: http.Header{"Content-Type": {"text/event-stream"}}, StreamID: "s-ok"}, nil
	}
	readStreamChunk = func(id string) (hostReadResponse, error) {
		return hostReadResponse{Payload: []byte("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n"), Done: true}, nil
	}
	if _, err := executeStream(pluginapi.ExecutorRequest{
		AuthID: "wb-stream-1.json", Model: "glm-5.3", Stream: true,
		Payload: body, StorageJSON: testCredential(siteWorkBuddy),
	}, "cb", "out-2", sender); err != nil {
		t.Fatalf("healthy stream failed: %v", err)
	}
	<-finished2

	rec, _ = cooldownRecordFor("wb-stream-1.json", "glm-5.3")
	if rec.AwaitingPostCooldownReset || !rec.QuotaResetAt.Equal(now.Add(24*time.Hour)) || !rec.LastSuccessAt.Equal(now) {
		t.Fatalf("Branch A after executeStream() failed: %+v", rec)
	}
}

func TestSchedulerPickCooldownBypassAndAllCooledReject(t *testing.T) {
	resetPluginState()
	useTestAuthDir(t, t.TempDir())

	now := time.Date(2026, 4, 5, 9, 0, 0, 0, time.UTC)
	cooldownNow = func() time.Time { return now }

	// acct-a cooled for glm-5.3 (30m left); acct-b healthy; acct-a healthy for deepseek-v4.1-flash.
	recordModelCooldown("acct-a.json", "glm-5.3", siteWorkBuddy, 429, "14018", now.Add(30*time.Minute), true, now)

	callPick := func(req pluginapi.SchedulerPickRequest) schedulerPickResponse {
		t.Helper()
		out, err := handleMethod("scheduler.pick", mustJSON(t, req))
		if err != nil {
			t.Fatalf("scheduler.pick error: %v", err)
		}
		return out.(schedulerPickResponse)
	}

	// 1. Model normalization parity: WorkBuddy/GLM-5.3 excludes acct-a, keeps acct-b (Handled=false so CPA picks acct-b).
	resp := callPick(pluginapi.SchedulerPickRequest{
		Model: "WorkBuddy/GLM-5.3",
		Candidates: []pluginapi.SchedulerAuthCandidate{
			{ID: "acct-a.json", Provider: "workbuddy"},
			{ID: "acct-b.json", Provider: "workbuddy"},
		},
	})
	if resp.Handled || resp.Reject || !reflect.DeepEqual(resp.ExcludeCandidates, []string{"acct-a.json"}) {
		t.Fatalf("partial cooldown pick = %+v", resp)
	}

	// 2. Other model on acct-a is NOT affected.
	resp = callPick(pluginapi.SchedulerPickRequest{
		Model: "deepseek-v4.1-flash",
		Candidates: []pluginapi.SchedulerAuthCandidate{
			{ID: "acct-a.json", Provider: "workbuddy"},
		},
	})
	if resp.Handled || resp.Reject || len(resp.ExcludeCandidates) != 0 {
		t.Fatalf("sibling model pick = %+v, want untouched", resp)
	}

	// 3. Cool acct-b too (10m left, shorter than acct-a's 30m).
	recordModelCooldown("acct-b.json", "glm-5.3", siteWorkBuddyAI, 429, "", now.Add(10*time.Minute), true, now)

	// 3a. Mixed providers: all WorkBuddy cooled, but claude candidate exists -> exclude WB, Handled=false (do NOT reject!).
	resp = callPick(pluginapi.SchedulerPickRequest{
		Model: "glm-5.3",
		Candidates: []pluginapi.SchedulerAuthCandidate{
			{ID: "acct-a.json", Provider: "workbuddy"},
			{ID: "acct-b.json", Provider: "workbuddy"},
			{ID: "claude-1.json", Provider: "claude"},
		},
	})
	if resp.Handled || resp.Reject || !reflect.DeepEqual(resp.ExcludeCandidates, []string{"acct-a.json", "acct-b.json"}) {
		t.Fatalf("mixed provider pick = %+v", resp)
	}

	// 3b. Only WorkBuddy candidates and ALL cooled -> Reject=true, HTTP 429, RetryAfter = shortest remaining (600s).
	resp = callPick(pluginapi.SchedulerPickRequest{
		Model: "glm-5.3",
		Candidates: []pluginapi.SchedulerAuthCandidate{
			{ID: "acct-a.json", Provider: "workbuddy"},
			{ID: "acct-b.json", Provider: "workbuddy"},
		},
	})
	if !resp.Handled || !resp.Reject || resp.RejectHTTPStatus != http.StatusTooManyRequests || resp.RejectRetryAfterSeconds != 600 || !strings.Contains(resp.RejectReason, "glm-5.3") {
		t.Fatalf("all-cooled reject = %+v, want Reject=true HTTP 429 RetryAfter=600", resp)
	}

	// 3c. Sub-second remaining cooldown still clamps RejectRetryAfterSeconds to at least 1.
	now = now.Add(10*time.Minute - 200*time.Millisecond)
	resp = callPick(pluginapi.SchedulerPickRequest{
		Model: "glm-5.3",
		Candidates: []pluginapi.SchedulerAuthCandidate{
			{ID: "acct-a.json", Provider: "workbuddy"},
			{ID: "acct-b.json", Provider: "workbuddy"},
		},
	})
	if !resp.Handled || !resp.Reject || resp.RejectRetryAfterSeconds != 1 {
		t.Fatalf("sub-second reject = %+v, want RetryAfter=1", resp)
	}

	// 4. Manual clear of acct-a immediately removes it from exclusion list.
	now = time.Date(2026, 4, 5, 9, 1, 0, 0, time.UTC)
	clearModelCooldown("acct-a.json", "glm-5.3", now)
	resp = callPick(pluginapi.SchedulerPickRequest{
		Model: "glm-5.3",
		Candidates: []pluginapi.SchedulerAuthCandidate{
			{ID: "acct-a.json", Provider: "workbuddy"},
			{ID: "acct-b.json", Provider: "workbuddy"},
		},
	})
	if resp.Handled || resp.Reject || !reflect.DeepEqual(resp.ExcludeCandidates, []string{"acct-b.json"}) {
		t.Fatalf("post-clear pick = %+v, want only acct-b excluded", resp)
	}
}

func TestManagementCooldownsAPIAndWebUI(t *testing.T) {
	resetPluginState()
	useTestAuthDir(t, t.TempDir())

	now := time.Date(2026, 4, 6, 14, 0, 0, 0, time.UTC)
	cooldownNow = func() time.Time { return now }

	// 1. management.register publishes routes and /cooldowns resource menu.
	regOut, err := handleMethod("management.register", mustJSON(t, map[string]any{
		"resource_base_path": "/v8/resource/plugins/omc-workbuddy-oauth",
	}))
	if err != nil {
		t.Fatal(err)
	}
	regMap := regOut.(map[string]any)
	routes := regMap["routes"].([]map[string]any)
	if len(routes) != 2 || routes[0]["path"] != "/workbuddy/cooldowns" || routes[1]["path"] != "/workbuddy/cooldowns/clear" {
		t.Fatalf("routes = %+v", routes)
	}
	resources := regMap["resources"].([]map[string]any)
	foundMenu := false
	for _, r := range resources {
		if r["path"] == "/cooldowns" && r["menu"] == "WorkBuddy Cooldowns" {
			foundMenu = true
		}
	}
	if !foundMenu {
		t.Fatalf("missing /cooldowns resource menu in %+v", resources)
	}

	// 2. Unauthenticated /cooldowns HTML resource: self-contained, no CDN, no secrets, GET-only.
	for _, path := range []string{
		resourcePrefix + "/cooldowns",
		"/v8/resource/plugins/omc-workbuddy-oauth/cooldowns",
		"/cooldowns",
	} {
		rawResp, err := handleMethod("management.handle", mustJSON(t, map[string]any{
			"Method": http.MethodGet,
			"Path":   path,
		}))
		if err != nil {
			t.Fatalf("GET %s error: %v", path, err)
		}
		resp := rawResp.(pluginapi.ManagementResponse)
		if resp.StatusCode != http.StatusOK || !strings.Contains(resp.Headers.Get("Content-Type"), "text/html") {
			t.Fatalf("GET %s = status:%d headers:%v", path, resp.StatusCode, resp.Headers)
		}
		html := string(resp.Body)
		if regexp.MustCompile(`(?i)<(?:script|link)[^>]+(?:src|href)\s*=\s*["']https?://`).MatchString(html) {
			t.Fatalf("HTML at %s must not load external CDN assets", path)
		}
		for _, want := range []string{
			"cli-proxy-auth",
			"managementKey",
			"serverOffsetMs",
			"6000",
			"1000",
			"/workbuddy/cooldowns",
			"/workbuddy/cooldowns/clear",
		} {
			if !strings.Contains(html, want) {
				t.Fatalf("HTML missing expected token %q", want)
			}
		}
		for _, forbidden := range []string{"at-test-token", "rt-test-token", "sk-"} {
			if strings.Contains(html, forbidden) {
				t.Fatalf("HTML leaked forbidden string %q", forbidden)
			}
		}
	}
	nonGetResp, _ := handleMethod("management.handle", mustJSON(t, map[string]any{
		"Method": http.MethodPost,
		"Path":   resourcePrefix + "/cooldowns",
	}))
	if got := nonGetResp.(pluginapi.ManagementResponse); got.StatusCode != http.StatusMethodNotAllowed || got.Headers.Get("Allow") != http.MethodGet {
		t.Fatalf("POST /cooldowns = %+v, want 405", got)
	}

	// 3. Seed state + mock host.auth.list with WorkBuddy & non-WorkBuddy entries.
	recordModelCooldown("wb-cn-1.json", "deepseek-v4.1-flash", siteWorkBuddy, 429, "14018", now.Add(2*time.Hour), true, now)
	recordModelCooldown("wb-ai-2.json", "glm-5.3", siteWorkBuddyAI, 429, "", time.Time{}, false, now)

	listHostAuthFiles = func(callbackID string) ([]pluginapi.HostAuthFileEntry, error) {
		return []pluginapi.HostAuthFileEntry{
			{ID: "wb-cn-1.json", Name: "wb-cn-1.json", Provider: "workbuddy", Label: "Ada CN", Status: "active", Path: "/secret/path/wb-cn-1.json"},
			{ID: "wb-ai-2.json", Name: "wb-ai-2.json", Provider: "workbuddy", AccountType: "workbuddy-ai", Label: "Bob AI", Status: "active"},
			{ID: "claude-1.json", Name: "claude-1.json", Provider: "claude", Label: "Foreign Account"},
		}, nil
	}

	for _, apiPath := range []string{
		"/workbuddy/cooldowns",
		"/v0/management/workbuddy/cooldowns",
		"/v8/management/workbuddy/cooldowns",
		"/v8/management/plugin-routes/omc-workbuddy-oauth/workbuddy/cooldowns",
	} {
		out, err := handleMethod("management.handle", mustJSON(t, map[string]any{
			"Method":           http.MethodGet,
			"Path":             apiPath,
			"host_callback_id": "cb-1",
		}))
		if err != nil {
			t.Fatalf("GET %s error: %v", apiPath, err)
		}
		resp := out.(pluginapi.ManagementResponse)
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("GET %s status = %d body=%s", apiPath, resp.StatusCode, resp.Body)
		}
		if strings.Contains(string(resp.Body), "/secret/path") || strings.Contains(string(resp.Body), "Foreign Account") {
			t.Fatalf("GET %s leaked foreign or host path metadata: %s", apiPath, resp.Body)
		}
		var payload cooldownListResponse
		if err := json.Unmarshal(resp.Body, &payload); err != nil {
			t.Fatalf("decode GET %s: %v", apiPath, err)
		}
		if payload.ServerTime != now.Format(time.RFC3339) {
			t.Fatalf("server_time = %q, want %q", payload.ServerTime, now.Format(time.RFC3339))
		}
		if payload.Config.CooldownHours != 24 || !reflect.DeepEqual(payload.Config.CooldownStatusCodes, []int{429}) {
			t.Fatalf("config = %+v", payload.Config)
		}
		if payload.Summary.ActiveCooldowns != 2 || payload.Summary.KnownAccounts != 2 || len(payload.Items) != 2 {
			t.Fatalf("summary/items = %+v / %+v", payload.Summary, payload.Items)
		}
		// Earliest unfreeze (2h) sorts before 24h.
		if payload.Items[0].AuthID != "wb-cn-1.json" || payload.Items[0].AccountLabel != "Ada CN" || payload.Items[0].CooldownSource != cooldownSourceUpstreamRetryAfter || payload.Items[0].CooldownRemainingSeconds != 7200 {
			t.Fatalf("items[0] = %+v", payload.Items[0])
		}
		if payload.Items[1].AuthID != "wb-ai-2.json" || payload.Items[1].AccountLabel != "Bob AI" || payload.Items[1].Site != siteWorkBuddyAI || payload.Items[1].CooldownSource != cooldownSourceDefault24h {
			t.Fatalf("items[1] = %+v", payload.Items[1])
		}
	}

	// 4. Graceful degradation if host.auth.list fails.
	listHostAuthFiles = func(string) ([]pluginapi.HostAuthFileEntry, error) {
		return nil, errors.New("host callback unavailable")
	}
	degradedOut, _ := handleMethod("management.handle", mustJSON(t, map[string]any{
		"Method": http.MethodGet,
		"Path":   "/v0/management/workbuddy/cooldowns",
	}))
	if degradedResp := degradedOut.(pluginapi.ManagementResponse); degradedResp.StatusCode != http.StatusOK {
		t.Fatalf("degraded GET status = %d", degradedResp.StatusCode)
	}

	// 5. POST /workbuddy/cooldowns/clear (with v8 prefix) clears target model and preserves awaiting_post_cooldown_reset=true.
	clearOut, err := handleMethod("management.handle", mustJSON(t, map[string]any{
		"Method": http.MethodPost,
		"Path":   "/v8/management/workbuddy/cooldowns/clear",
		"Body":   []byte(`{"auth_id":"wb-cn-1.json","model":"WorkBuddy/DeepSeek-V4.1-Flash"}`),
	}))
	if err != nil {
		t.Fatal(err)
	}
	clearResp := clearOut.(pluginapi.ManagementResponse)
	if clearResp.StatusCode != http.StatusOK {
		t.Fatalf("clear status = %d body=%s", clearResp.StatusCode, clearResp.Body)
	}
	var clearBody struct {
		OK                        bool   `json:"ok"`
		Cleared                   bool   `json:"cleared"`
		AuthID                    string `json:"auth_id"`
		Model                     string `json:"model"`
		AwaitingPostCooldownReset bool   `json:"awaiting_post_cooldown_reset"`
	}
	if err := json.Unmarshal(clearResp.Body, &clearBody); err != nil {
		t.Fatal(err)
	}
	if !clearBody.OK || !clearBody.Cleared || clearBody.Model != "deepseek-v4.1-flash" || !clearBody.AwaitingPostCooldownReset {
		t.Fatalf("clearBody = %+v", clearBody)
	}
	if _, active := activeCooldownUntil("wb-cn-1.json", "deepseek-v4.1-flash", now); active {
		t.Fatal("cleared model is still active in cooldown store")
	}

	// 6. Validation & method errors on clear API.
	badOut, _ := handleMethod("management.handle", mustJSON(t, map[string]any{
		"Method": http.MethodPost,
		"Path":   "/v0/management/workbuddy/cooldowns/clear",
		"Body":   []byte(`{"auth_id":"wb-cn-1.json"}`),
	}))
	if badResp := badOut.(pluginapi.ManagementResponse); badResp.StatusCode != http.StatusBadRequest {
		t.Fatalf("missing model status = %d, want 400", badResp.StatusCode)
	}
	wrongMethodOut, _ := handleMethod("management.handle", mustJSON(t, map[string]any{
		"Method": http.MethodGet,
		"Path":   "/v0/management/workbuddy/cooldowns/clear",
	}))
	if got := wrongMethodOut.(pluginapi.ManagementResponse); got.StatusCode != http.StatusMethodNotAllowed || got.Headers.Get("Allow") != http.MethodPost {
		t.Fatalf("GET clear status = %+v, want 405 Allow: POST", got)
	}
}
