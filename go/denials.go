package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// Model denials outlive the process. WorkBuddy's product config lists models an
// account's plan does not include, and the only way to learn that is to be
// refused, so the refusal is worth keeping: a restart that forgot it would send
// the same model upstream again and earn the same refusal, while CPA's own
// per-model cooldown for that credential still remembers it.
//
// The file lives beside the sign-in state key in CPA's auth directory. It holds
// no tokens, only which account was refused which model and until when, so a
// plain document is enough. It must not use a .json suffix: CPA's token stores
// and auth-directory watcher treat every *.json file in the auth directory
// (including dotfiles) as a credential, turning a typeless JSON file into an
// "unknown" credential entry. Every failure here is silent: a denial that
// cannot be persisted still holds in memory for this process, and losing it
// costs one refusal, never a request.

// denialsFileName is the document's name inside the auth directory.
const denialsFileName = ".workbuddy-oauth-denials.state"

// legacyDenialsFileName is the pre-fix filename inside the auth directory.
// Existing deployments that upgraded from an older plugin may still have it on
// disk; loadDenials migrates any unexpired entries and removes the legacy file.
const legacyDenialsFileName = ".workbuddy-oauth-denials.json"

// denialRecord is one persisted refusal.
type denialRecord struct {
	Until    time.Time `json:"until"`
	UserType string    `json:"user_type,omitempty"`
}

// denialStore is the document's shape: account -> model -> record. The account
// key is the build and the uid, the same pair the in-memory map uses.
type denialStore struct {
	Accounts map[string]map[string]denialRecord `json:"accounts"`
}

var denialFileMu sync.Mutex

// denialFilePath is where the denials are kept, or "" when CPA has not told the
// plugin where its auth material lives yet.
func denialFilePath() string {
	dir := knownAuthDir()
	if strings.TrimSpace(dir) == "" {
		return ""
	}
	return filepath.Join(dir, denialsFileName)
}

func legacyDenialFilePath() string {
	dir := knownAuthDir()
	if strings.TrimSpace(dir) == "" {
		return ""
	}
	return filepath.Join(dir, legacyDenialsFileName)
}

// mergeDenialStoreLocked merges unexpired entries from store into the in-memory
// denials map. Caller must hold denialMu.
func mergeDenialStoreLocked(store denialStore, now time.Time) {
	for key, models := range store.Accounts {
		for model, record := range models {
			if !record.Until.After(now) {
				continue
			}
			if denials[key] == nil {
				denials[key] = map[string]modelDenial{}
			}
			if existing, ok := denials[key][model]; ok && existing.until.After(record.Until) {
				continue
			}
			denials[key][model] = modelDenial{until: record.Until, userType: record.UserType}
		}
	}
}

// snapshotDenialsLocked copies all unexpired denials from memory. Caller must
// hold denialFileMu (outer to denialMu) and must not hold denialMu.
func snapshotDenialsLocked(now time.Time) denialStore {
	store := denialStore{Accounts: map[string]map[string]denialRecord{}}
	denialMu.Lock()
	for key, models := range denials {
		for model, record := range models {
			if !record.until.After(now) {
				continue
			}
			if store.Accounts[key] == nil {
				store.Accounts[key] = map[string]denialRecord{}
			}
			store.Accounts[key][model] = denialRecord{Until: record.until, UserType: record.userType}
		}
	}
	denialMu.Unlock()
	return store
}

// writeDenialsLocked atomically replaces path with store, or removes path when
// store holds no active entries. Caller must hold denialFileMu and must not
// hold denialMu.
func writeDenialsLocked(path string, store denialStore) bool {
	if len(store.Accounts) == 0 {
		err := os.Remove(path)
		return err == nil || os.IsNotExist(err)
	}
	raw, err := json.Marshal(store)
	if err != nil {
		return false
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return false
	}
	tmp, err := os.CreateTemp(dir, denialsFileName+".*")
	if err != nil {
		return false
	}
	name := tmp.Name()
	if _, err = tmp.Write(raw); err == nil {
		err = tmp.Sync()
	}
	if closeErr := tmp.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		_ = os.Remove(name)
		return false
	}
	if err = os.Chmod(name, 0o600); err != nil {
		_ = os.Remove(name)
		return false
	}
	if err = os.Rename(name, path); err != nil {
		_ = os.Remove(name)
		return false
	}
	return true
}

// loadDenials reads the persisted refusals into the in-memory map, dropping the
// ones that have lapsed, and migrates any legacy .json denials file to the
// current non-.json path. A missing or unreadable document is not an error.
func loadDenials() {
	path := denialFilePath()
	if path == "" {
		return
	}
	legacyPath := legacyDenialFilePath()
	denialFileMu.Lock()
	defer denialFileMu.Unlock()

	denialMu.Lock()
	alreadyLoaded := denialsLoaded
	denialMu.Unlock()
	if alreadyLoaded {
		return
	}

	now := time.Now()
	var stores []denialStore
	if raw, err := os.ReadFile(path); err == nil {
		var store denialStore
		if json.Unmarshal(raw, &store) == nil {
			stores = append(stores, store)
		}
	}

	legacyExists := false
	if legacyPath != "" {
		if raw, err := os.ReadFile(legacyPath); err == nil {
			legacyExists = true
			var store denialStore
			if json.Unmarshal(raw, &store) == nil {
				stores = append(stores, store)
			}
		}
	}

	denialMu.Lock()
	denialsLoaded = true
	for _, store := range stores {
		mergeDenialStoreLocked(store, now)
	}
	denialMu.Unlock()

	if legacyExists {
		store := snapshotDenialsLocked(now)
		if len(store.Accounts) == 0 {
			_ = os.Remove(legacyPath)
		} else if writeDenialsLocked(path, store) {
			_ = os.Remove(legacyPath)
		}
	}
}

// saveDenials writes the refusals that are still ahead of now. The document is
// replaced atomically so a reader never sees half a file. Snapshotting and
// writing are serialized under denialFileMu (always outer to denialMu, matching
// loadDenials) so concurrent saves cannot overwrite a newer snapshot with an
// older one.
func saveDenials() {
	path := denialFilePath()
	if path == "" {
		return
	}
	legacyPath := legacyDenialFilePath()
	denialFileMu.Lock()
	defer denialFileMu.Unlock()
	store := snapshotDenialsLocked(time.Now())
	if writeDenialsLocked(path, store) && legacyPath != "" {
		_ = os.Remove(legacyPath)
	}
}
