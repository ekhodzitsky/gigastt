package gigastt

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"
)

// The existing 1.4 option must remain incompatible with a 1.5 Ready.
func TestNativeV4RejectsMultilingualReady(t *testing.T) {
	up := websocket.Upgrader{Subprotocols: []string{NativeV4Subprotocol}}
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ws, err := up.Upgrade(w, r, nil)
		if err != nil {
			t.Error(err)
			return
		}
		defer ws.Close()
		expectConfigure(t, ws)
		writeJSON(t, ws, mlReady("raw", 320, mlVector(map[int]float32{1: 1})))
		if _, _, err := ws.ReadMessage(); err == nil {
			t.Error("unexpected frame after mismatched Ready")
		}
	}))
	defer s.Close()
	c, err := Dial(context.Background(), "ws"+strings.TrimPrefix(s.URL, "http")+"/v1/ws", WithNativeV4("raw", 320))
	if c != nil {
		defer c.Close()
	}
	var se *ServerError
	if !errors.As(err, &se) || se.Code != "native_v4_mismatch" {
		t.Fatalf("expected native_v4_mismatch; got %v", err)
	}
}

// Exact slot order and metadata from the released Rust LanguageHint and native
// capability_for, written independently of the client's parser.
var mlTags = []string{"auto", "ru", "en", "kk", "ky", "uz", "be", "fr", "es", "ba", "ka", "hy", "ro", "tk", "az", "tg", "de", "it", "nl", "pl", "pt", "tt"}

func mlVector(weights map[int]float32) []float32 {
	v := make([]float32, 32)
	for i, w := range weights {
		v[i] = w
	}
	return v
}

func mlReady(style string, ms uint16, v []float32) map[string]any {
	return map[string]any{
		"type": "ready", "model": "gigaam-multilingual-v2-rnnt-" + style + "-fp32-streaming",
		"version": "1.5", "min_protocol_version": "1.0", "sample_rate": 16000, "supported_rates": []int{16000},
		"native_v4": map[string]any{
			"model_family": "gigaam_multilingual_v2", "model_head": "rnnt", "model_precision": "fp32",
			"transcript_style": style, "future_context_ms": ms, "supported_future_context_ms": []uint16{160, 320, 640},
			"max_packet_bytes": 6, "endpoint_mode": "manual",
			"language_conditioning": map[string]any{"vector": v, "supported_tags": mlTags, "alias_kz": "kk", "detected_language": false},
		},
	}
}

func TestMultilingualV2Dial(t *testing.T) {
	for _, tc := range []struct {
		name, style string
		ms          uint16
		hint        LanguageHint
		vector      []float32
	}{
		{"weighted_alias", "raw", 160, LanguageHint(" KK-kz-EN-en "), mlVector(map[int]float32{2: 1.0 / 3, 3: 2.0 / 3})},
		{"dedup_before_trim", "e2e", 640, LanguageHint("ru-ru -en"), mlVector(map[int]float32{1: 2.0 / 3, 2: 1.0 / 3})},
		{"auto", "e2e", 320, LanguageHintAuto, mlVector(map[int]float32{0: 1})},
		{"server_default", "raw", 320, LanguageHintServerDefault, mlVector(map[int]float32{1: 0.5, 2: 0.5})},
		{"auto_mixture", "raw", 640, LanguageHint("auto-tt"), mlVector(map[int]float32{0: 0.5, 21: 0.5})},
	} {
		t.Run(tc.name, func(t *testing.T) {
			up := websocket.Upgrader{Subprotocols: []string{NativeV4Subprotocol}}
			final := make(chan Transcript, 1)
			closed := make(chan error, 1)
			seen := make(chan struct{}, 1)
			s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				q := r.URL.Query()
				if q.Get("model_family") != "gigaam_multilingual_v2" || q.Get("model_head") != "rnnt" || q.Get("model_precision") != "fp32" || q.Get("transcript_style") != tc.style {
					t.Errorf("query=%v", q)
				}
				if q.Has("language_hint") != (tc.hint != LanguageHintServerDefault) || q.Get("language_hint") != string(tc.hint) {
					t.Errorf("language query=%v", q)
				}
				ws, err := up.Upgrade(w, r, nil)
				if err != nil {
					t.Error(err)
					return
				}
				defer ws.Close()
				cfg := expectConfigure(t, ws)
				if cfg["protocol_version"] != "1.5" || cfg["sample_rate"] != float64(16000) || cfg["future_context_ms"] != float64(tc.ms) || cfg["transcript_style"] != tc.style {
					t.Errorf("configure=%v", cfg)
				}
				h, ok := cfg["language_hint"]
				if ok != (tc.hint != LanguageHintServerDefault) || (ok && h != string(tc.hint)) {
					t.Errorf("configure hint=%v", cfg)
				}
				ready := mlReady(tc.style, tc.ms, tc.vector)
				if tc.name == "auto" {
					ready["diarization"] = false
				}
				writeJSON(t, ws, ready)
				mt, data, err := ws.ReadMessage()
				if err != nil || mt != websocket.BinaryMessage || !bytes.Equal(data, []byte{1, 2, 3, 4, 5, 6}) {
					t.Errorf("PCM=%v %v", data, err)
					return
				}
				if msg := readJSON(t, ws); msg["type"] != "stop" {
					t.Errorf("stop=%v", msg)
					return
				}
				writeJSON(t, ws, map[string]any{"type": "final", "text": "да", "is_final": true, "timestamp": 1.0, "endpoint_reason": "stop", "native_delta": map[string]any{"text": "да", "packet_one_based": 2}})
				if err := ws.WriteMessage(websocket.CloseMessage, websocket.FormatCloseMessage(websocket.CloseNormalClosure, "")); err != nil {
					t.Error(err)
				}
				seen <- struct{}{}
			}))
			defer s.Close()
			c, err := Dial(context.Background(), "ws"+strings.TrimPrefix(s.URL, "http")+"/v1/ws", WithMultilingualV2(tc.style, tc.ms, tc.hint), WithHandlers(Handlers{OnFinal: func(v Transcript) { final <- v }, OnClose: func(e error) { closed <- e }}))
			if err != nil {
				t.Fatal(err)
			}
			defer c.Close()
			info := c.Ready().NativeV4.LanguageConditioning
			if info == nil || !reflect.DeepEqual(info.Vector, tc.vector) || info.DetectedLanguage {
				t.Fatalf("conditioning=%+v", info)
			}
			for _, invalid := range [][]byte{nil, {1}, make([]byte, 8)} {
				if c.SendPCM(invalid) == nil {
					t.Error("invalid packet accepted")
				}
			}
			if err := c.SendPCM([]byte{1, 2, 3, 4, 5, 6}); err != nil {
				t.Fatal(err)
			}
			if err := c.Stop(); err != nil {
				t.Fatal(err)
			}
			if f := waitFor(t, final, "multilingual final"); f.Text != "да" || f.NativeDelta == nil || f.NativeDelta.Text != "да" || f.EndpointReason == nil || *f.EndpointReason != "stop" {
				t.Errorf("final=%+v", f)
			}
			waitFor(t, seen, "server Stop")
			if err := waitFor(t, closed, "Multilingual-v2 Stop close"); err != nil {
				t.Fatalf("Stop completion: %v", err)
			}
			waitFor(t, c.Done(), "session closed")
		})
	}
}

func TestMultilingualV2InvalidHintsAndQueries(t *testing.T) {
	for _, hint := range []string{"", "-ru", "ru-", "ru--en", "zz", "en-US", "ру", "ru-\v", "ru -\u2003en", strings.Repeat("ru-", 43) + "en"} {
		if _, err := ParseLanguageHint(hint); err == nil {
			t.Errorf("invalid hint %q", hint)
		}
	}
	for i, tag := range mlTags {
		if _, err := ParseLanguageHint(tag); err != nil {
			t.Errorf("rejected %q: %v", tag, err)
		}
		vector, err := languageHintVector(tag)
		var want [32]float32
		want[i] = 1
		if err != nil || vector != want {
			t.Errorf("wrong slot for %q: %v %v", tag, vector, err)
		}
	}
	for _, expression := range []string{"KZ", "\u2003 kk \u2003"} {
		vector, err := languageHintVector(expression)
		var want [32]float32
		want[3] = 1
		if err != nil || vector != want {
			t.Errorf("alias or outer trim %q: %v %v", expression, vector, err)
		}
	}
	var calls atomic.Int32
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { calls.Add(1); http.Error(w, "unexpected network", 500) }))
	defer s.Close()
	endpoint := "ws" + strings.TrimPrefix(s.URL, "http") + "/v1/ws"
	opt := WithMultilingualV2("raw", 320, LanguageHint("kk-kz-en"))
	for _, suffix := range []string{"?model_family=gigaam_v4", "?model_head=ctc", "?model_precision=int8", "?transcript_style=e2e", "?future_context_ms=160", "?language_hint=ru", "?language_hint=kk-kz-en&language_hint=kk-kz-en", "?model_head=rnnt&model_head=rnnt", "?language=ru", "?language_hint=%XX"} {
		if c, err := Dial(context.Background(), endpoint+suffix, opt); err == nil {
			c.Close()
			t.Errorf("accepted %s", suffix)
		}
	}
	if c, err := Dial(context.Background(), endpoint+"?language_hint=auto", WithMultilingualV2("raw", 320, LanguageHintServerDefault)); err == nil {
		c.Close()
		t.Error("query silently replaced default")
	}
	if c, err := Dial(context.Background(), endpoint, WithMultilingualV2("raw", 320, LanguageHint("xx"))); err == nil {
		c.Close()
		t.Error("invalid typed hint")
	}
	for _, opt := range []Option{WithSampleRate(48000), WithDiarization(true), WithEndpointSilenceMS(600)} {
		if c, err := Dial(context.Background(), endpoint, WithMultilingualV2("raw", 320, LanguageHintAuto), opt); err == nil {
			c.Close()
			t.Error("incompatible legacy option accepted")
		}
	}
	if calls.Load() != 0 {
		t.Errorf("invalid selector made %d network requests", calls.Load())
	}
}

func TestMultilingualV2RejectsMismatchedReady(t *testing.T) {
	for name, mutate := range map[string]func(map[string]any, map[string]any, map[string]any){
		"version":              func(r, c, h map[string]any) { r["version"] = "1.4" },
		"min_version":          func(r, c, h map[string]any) { r["min_protocol_version"] = "1.5" },
		"sample_rate":          func(r, c, h map[string]any) { r["sample_rate"] = 48000 },
		"diarization":          func(r, c, h map[string]any) { r["diarization"] = true },
		"diarization_null":     func(r, c, h map[string]any) { r["diarization"] = nil },
		"diarization_nonbool":  func(r, c, h map[string]any) { r["diarization"] = "false" },
		"model":                func(r, c, h map[string]any) { r["model"] = "gigaam-v4-rnnt-raw-fp32-streaming" },
		"rates":                func(r, c, h map[string]any) { r["supported_rates"] = []int{16000, 48000} },
		"family":               func(r, c, h map[string]any) { c["model_family"] = "gigaam_v4" },
		"head":                 func(r, c, h map[string]any) { c["model_head"] = "ctc" },
		"precision":            func(r, c, h map[string]any) { c["model_precision"] = "int8" },
		"style":                func(r, c, h map[string]any) { c["transcript_style"] = "e2e" },
		"context":              func(r, c, h map[string]any) { c["future_context_ms"] = 160 },
		"manual":               func(r, c, h map[string]any) { c["endpoint_mode"] = "auto" },
		"packet":               func(r, c, h map[string]any) { c["max_packet_bytes"] = 32001 },
		"packet_too_small":     func(r, c, h map[string]any) { c["max_packet_bytes"] = 1 },
		"contexts":             func(r, c, h map[string]any) { c["supported_future_context_ms"] = []int{320} },
		"missing_conditioning": func(r, c, h map[string]any) { delete(c, "language_conditioning") },
		"wrong_hint":           func(r, c, h map[string]any) { h["vector"] = mlVector(map[int]float32{1: 1}) },
		"reserved":             func(r, c, h map[string]any) { h["vector"] = mlVector(map[int]float32{2: .5, 31: .5}) },
		"not_normalized":       func(r, c, h map[string]any) { h["vector"] = mlVector(map[int]float32{2: .5}) },
		"short":                func(r, c, h map[string]any) { h["vector"] = []float32{1} },
		"tags":                 func(r, c, h map[string]any) { h["supported_tags"] = []string{"en"} },
		"alias":                func(r, c, h map[string]any) { h["alias_kz"] = "kz" },
		"detection":            func(r, c, h map[string]any) { h["detected_language"] = true },
		"missing_detection":    func(r, c, h map[string]any) { delete(h, "detected_language") },
		"null_vector_item": func(r, c, h map[string]any) {
			v := make([]any, 32)
			for i := range v {
				v[i] = 0
			}
			v[2] = 1
			v[31] = nil
			h["vector"] = v
		},
	} {
		t.Run(name, func(t *testing.T) {
			up := websocket.Upgrader{Subprotocols: []string{NativeV4Subprotocol}}
			var attempts atomic.Int32
			done := make(chan struct{}, 1)
			s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				attempts.Add(1)
				ws, err := up.Upgrade(w, r, nil)
				if err != nil {
					t.Error(err)
					return
				}
				defer ws.Close()
				expectConfigure(t, ws)
				p := mlReady("raw", 320, mlVector(map[int]float32{2: 1}))
				c := p["native_v4"].(map[string]any)
				h := c["language_conditioning"].(map[string]any)
				mutate(p, c, h)
				writeJSON(t, ws, p)
				if _, _, err := ws.ReadMessage(); err == nil {
					t.Error("sent frame after bad Ready")
				}
				done <- struct{}{}
			}))
			defer s.Close()
			c, err := Dial(context.Background(), "ws"+strings.TrimPrefix(s.URL, "http")+"/v1/ws", WithMultilingualV2("raw", 320, LanguageHint("en")), WithReconnect(time.Millisecond, time.Millisecond, 2))
			var se *ServerError
			if !errors.As(err, &se) || se.Code != "native_v4_mismatch" {
				if c != nil {
					c.Close()
				}
				t.Fatalf("expected native_v4_mismatch: %v", err)
			}
			waitFor(t, done, "rejected connection")
			if attempts.Load() != 1 {
				t.Errorf("retried malformed Ready %d", attempts.Load())
			}
		})
	}
}

func TestMultilingualV2ReconnectAndEquivalentQuery(t *testing.T) {
	up := websocket.Upgrader{Subprotocols: []string{NativeV4Subprotocol}}
	var attempts atomic.Int32
	ready := make(chan Ready, 2)
	final := make(chan Transcript, 1)
	closed := make(chan error, 1)
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := attempts.Add(1)
		if r.URL.Query().Get("language_hint") != "kk-kz-en" {
			t.Errorf("query=%v", r.URL.Query())
		}
		ws, err := up.Upgrade(w, r, nil)
		if err != nil {
			t.Error(err)
			return
		}
		defer ws.Close()
		cfg := expectConfigure(t, ws)
		if cfg["language_hint"] != "kk-kz-en" || cfg["protocol_version"] != "1.5" {
			t.Errorf("configure=%v", cfg)
		}
		writeJSON(t, ws, mlReady("raw", 320, mlVector(map[int]float32{2: 1.0 / 3, 3: 2.0 / 3})))
		if n == 1 {
			mt, data, err := ws.ReadMessage()
			if err != nil || mt != websocket.BinaryMessage || !bytes.Equal(data, []byte{1, 2}) {
				t.Errorf("first PCM=%v %v", data, err)
			}
			return
		}
		// The second connection is fresh. Old PCM must not replay.
		if msg := readJSON(t, ws); msg["type"] != "stop" {
			t.Errorf("unexpected replay or missing Stop: %v", msg)
			return
		}
		writeJSON(t, ws, map[string]any{"type": "final", "text": "", "is_final": true, "timestamp": 1.0, "endpoint_reason": "stop"})
		if err := ws.WriteMessage(websocket.CloseMessage, websocket.FormatCloseMessage(websocket.CloseNormalClosure, "")); err != nil {
			t.Error(err)
		}
	}))
	defer s.Close()
	u := "ws" + strings.TrimPrefix(s.URL, "http") + "/v1/ws?language_hint=EN-kk-kz"
	c, err := Dial(context.Background(), u, WithMultilingualV2("raw", 320, LanguageHint("kk-kz-en")), WithReconnect(time.Millisecond, time.Millisecond, 2), WithHandlers(Handlers{OnReady: func(r Ready) { ready <- r }, OnFinal: func(f Transcript) { final <- f }, OnClose: func(e error) { closed <- e }}))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	waitFor(t, ready, "initial ML Ready")
	if err := c.SendPCM([]byte{1, 2}); err != nil {
		t.Fatal(err)
	}
	r := waitFor(t, ready, "reconnected ML Ready")
	if !reflect.DeepEqual(r.NativeV4.LanguageConditioning.Vector, mlVector(map[int]float32{2: 1.0 / 3, 3: 2.0 / 3})) {
		t.Fatal("reconnect changed conditioning")
	}
	if err := c.Stop(); err != nil {
		t.Fatal(err)
	}
	f := waitFor(t, final, "second session final")
	if f.EndpointReason == nil || *f.EndpointReason != "stop" {
		t.Fatalf("nonterminal Final: %+v", f)
	}
	if err := waitFor(t, closed, "reconnected Multilingual-v2 Stop close"); err != nil {
		t.Fatalf("Stop completion: %v", err)
	}
	waitFor(t, c.Done(), "session closed")
	if attempts.Load() != 2 {
		t.Errorf("connections=%d", attempts.Load())
	}
}

func TestMultilingualV2ServerError(t *testing.T) {
	up := websocket.Upgrader{Subprotocols: []string{NativeV4Subprotocol}}
	var calls atomic.Int32
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		ws, err := up.Upgrade(w, r, nil)
		if err != nil {
			t.Error(err)
			return
		}
		defer ws.Close()
		expectConfigure(t, ws)
		writeJSON(t, ws, map[string]any{"type": "error", "message": "unsupported profile", "code": "unsupported_model"})
	}))
	defer s.Close()
	c, err := Dial(context.Background(), "ws"+strings.TrimPrefix(s.URL, "http")+"/v1/ws", WithMultilingualV2("e2e", 640, LanguageHintAuto), WithReconnect(time.Millisecond, time.Millisecond, 2))
	if c != nil {
		defer c.Close()
	}
	var se *ServerError
	if !errors.As(err, &se) || se.Code != "unsupported_model" || calls.Load() != 1 {
		t.Fatalf("error=%v calls=%d", err, calls.Load())
	}
}

func TestMultilingualV2ReferenceReady(t *testing.T) {
	// Captured public Ready metadata from the fixed 2026-11-28 benchmark;
	// no audio, transcript, local path, or machine-specific payload.
	raw, err := os.ReadFile("testdata/multilingual_v2_ready.json")
	if err != nil {
		t.Fatal(err)
	}
	var ready Ready
	if err := json.Unmarshal(raw, &ready); err != nil {
		t.Fatal(err)
	}
	cfg := defaultConfig()
	WithMultilingualV2("raw", 320, LanguageHint("ru"))(&cfg)
	if !matchesNativeV4(ready, *cfg.nativeV4) {
		t.Fatal("archived Ready rejected")
	}
}

func TestMultilingualV2DefaultConditioningValidation(t *testing.T) {
	base := LanguageConditioning{Vector: mlVector(map[int]float32{1: 2.0 / 3, 2: 1.0 / 3}), SupportedTags: mlTags, AliasKZ: "kk"}
	if !matchesLanguageConditioning(&base, LanguageHintServerDefault) {
		t.Fatal("non-auto server default rejected")
	}
	for _, v := range [][]float32{
		mlVector(map[int]float32{1: .5}),
		mlVector(map[int]float32{1: 1.5, 2: -.5}),
		mlVector(map[int]float32{1: 1, 22: float32(math.Copysign(0, -1))}),
		mlVector(map[int]float32{1: float32(math.NaN())}),
		mlVector(map[int]float32{1: float32(math.Inf(1))}),
		mlVector(map[int]float32{1: .5, 31: .5}),
	} {
		c := base
		c.Vector = v
		if matchesLanguageConditioning(&c, LanguageHintServerDefault) {
			t.Errorf("invalid default vector %v", v)
		}
	}
}

// Numbers must be checked before float32 conversion, which can hide tiny
// nonzero weights, out-of-range values and a negative zero in an unused slot.
func TestMultilingualV2RejectsMalformedRawWeights(t *testing.T) {
	for _, tc := range []struct {
		name   string
		slot   int
		number json.Number
	}{
		{"underflow_to_zero", 1, "1e-100"},
		{"reserved_underflow_to_zero", 31, "1e-100"},
		{"round_to_one", 2, "1.000000001"},
		{"negative_zero", 1, "-0"},
		{"negative_underflow_to_zero", 1, "-1e-100"},
	} {
		for _, hint := range []LanguageHint{LanguageHint("en"), LanguageHintServerDefault} {
			name := tc.name + "/explicit"
			if hint == LanguageHintServerDefault {
				name = tc.name + "/default"
			}
			t.Run(name, func(t *testing.T) {
				up := websocket.Upgrader{Subprotocols: []string{NativeV4Subprotocol}}
				s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					ws, err := up.Upgrade(w, r, nil)
					if err != nil {
						t.Error(err)
						return
					}
					defer ws.Close()
					expectConfigure(t, ws)
					p := mlReady("raw", 320, mlVector(map[int]float32{2: 1}))
					v := make([]any, 32)
					for i := range v {
						v[i] = 0
					}
					v[2] = 1
					v[tc.slot] = tc.number
					p["native_v4"].(map[string]any)["language_conditioning"].(map[string]any)["vector"] = v
					writeJSON(t, ws, p)
					if _, _, err := ws.ReadMessage(); err == nil {
						t.Error("frame after malformed Ready")
					}
				}))
				defer s.Close()
				c, err := Dial(context.Background(), "ws"+strings.TrimPrefix(s.URL, "http")+"/v1/ws", WithMultilingualV2("raw", 320, hint))
				if c != nil {
					c.Close()
				}
				var se *ServerError
				if !errors.As(err, &se) || se.Code != "native_v4_mismatch" {
					t.Errorf("invalid raw weight accepted or wrong error: %v", err)
				}
			})
		}
	}
}

// Exercise the Stop completion policy with the actual ML selection, not just
// a legacy option connected to a mock advertising version 1.5.
func TestMultilingualV2StopRejectsIncompleteSession(t *testing.T) {
	for _, reason := range []string{"missing_final", "wrong_reason", "abnormal_close"} {
		t.Run(reason, func(t *testing.T) {
			up := websocket.Upgrader{Subprotocols: []string{NativeV4Subprotocol}}
			var attempts atomic.Int32
			closed := make(chan error, 1)
			s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				attempts.Add(1)
				ws, err := up.Upgrade(w, r, nil)
				if err != nil {
					t.Error(err)
					return
				}
				defer ws.Close()
				expectConfigure(t, ws)
				writeJSON(t, ws, mlReady("raw", 320, mlVector(map[int]float32{0: 1})))
				if msg := readJSON(t, ws); msg["type"] != "stop" {
					t.Errorf("Stop=%v", msg)
					return
				}
				if reason == "abnormal_close" {
					writeJSON(t, ws, map[string]any{"type": "final", "text": "", "is_final": true, "timestamp": 1.0, "endpoint_reason": "stop"})
					return
				}
				if reason == "wrong_reason" {
					writeJSON(t, ws, map[string]any{"type": "final", "text": "", "is_final": true, "timestamp": 1.0, "endpoint_reason": "silence"})
				}
				if err := ws.WriteMessage(websocket.CloseMessage, websocket.FormatCloseMessage(websocket.CloseNormalClosure, "")); err != nil {
					t.Error(err)
				}
			}))
			defer s.Close()
			c, err := Dial(context.Background(), "ws"+strings.TrimPrefix(s.URL, "http")+"/v1/ws", WithMultilingualV2("raw", 320, LanguageHintAuto), WithReconnect(time.Millisecond, time.Millisecond, 2), WithHandlers(Handlers{OnClose: func(e error) { closed <- e }}))
			if err != nil {
				t.Fatal(err)
			}
			defer c.Close()
			if err := c.Stop(); err != nil {
				t.Fatal(err)
			}
			if err := waitFor(t, closed, "incomplete Stop"); err == nil {
				t.Fatal("incomplete native Stop reported success")
			}
			waitFor(t, c.Done(), "closed")
			if attempts.Load() != 1 {
				t.Errorf("reconnected after Stop %d", attempts.Load())
			}
		})
	}
}

// Malformed pre-Ready Error messages must not become transient retry hints.
func TestMultilingualV2MalformedHandshakeError(t *testing.T) {
	for name, fields := range map[string]map[string]any{
		"missing_code_retry":    {"message": "invalid", "retry_after_ms": 0},
		"missing_message_retry": {"code": "invalid", "retry_after_ms": 0},
		"null_code":             {"code": nil, "message": "invalid", "retry_after_ms": 0},
		"null_message":          {"code": "invalid", "message": nil, "retry_after_ms": 0},
		"null_retry":            {"code": "invalid", "message": "invalid", "retry_after_ms": nil},
		"wrong_type_retry":      {"code": "invalid", "message": "invalid", "retry_after_ms": "0"},
		"negative_retry":        {"code": "invalid", "message": "invalid", "retry_after_ms": -1},
		"fractional_retry":      {"code": "invalid", "message": "invalid", "retry_after_ms": 1.5},
		"overflow_retry":        {"code": "invalid", "message": "invalid", "retry_after_ms": uint64(1) << 32},
	} {
		t.Run(name, func(t *testing.T) {
			up := websocket.Upgrader{Subprotocols: []string{NativeV4Subprotocol}}
			var attempts atomic.Int32
			s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				attempts.Add(1)
				ws, err := up.Upgrade(w, r, nil)
				if err != nil {
					t.Error(err)
					return
				}
				defer ws.Close()
				expectConfigure(t, ws)
				payload := map[string]any{"type": "error"}
				for k, v := range fields {
					payload[k] = v
				}
				writeJSON(t, ws, payload)
			}))
			defer s.Close()
			c, err := Dial(context.Background(), "ws"+strings.TrimPrefix(s.URL, "http")+"/v1/ws", WithMultilingualV2("raw", 320, LanguageHintAuto), WithReconnect(time.Millisecond, time.Millisecond, 1))
			if c != nil {
				c.Close()
			}
			var se *ServerError
			if !errors.As(err, &se) || se.Code != "native_v4_mismatch" || attempts.Load() != 1 {
				t.Errorf("error=%v attempts=%d", err, attempts.Load())
			}
		})
	}
}

func TestMultilingualV2ValidHandshakeRetry(t *testing.T) {
	up := websocket.Upgrader{Subprotocols: []string{NativeV4Subprotocol}}
	var attempts atomic.Int32
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := attempts.Add(1)
		ws, err := up.Upgrade(w, r, nil)
		if err != nil {
			t.Error(err)
			return
		}
		defer ws.Close()
		expectConfigure(t, ws)
		if n == 1 {
			writeJSON(t, ws, map[string]any{"type": "error", "code": "timeout", "message": "busy", "retry_after_ms": 0})
			return
		}
		writeJSON(t, ws, mlReady("raw", 320, mlVector(map[int]float32{0: 1})))
		_, _, _ = ws.ReadMessage()
	}))
	defer s.Close()
	c, err := Dial(context.Background(), "ws"+strings.TrimPrefix(s.URL, "http")+"/v1/ws", WithMultilingualV2("raw", 320, LanguageHintAuto), WithReconnect(time.Millisecond, time.Millisecond, 1))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if attempts.Load() != 2 {
		t.Errorf("expected backpressure retry, got %d connections", attempts.Load())
	}
}
