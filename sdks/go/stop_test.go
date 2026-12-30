package gigastt

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"
)

func stopFinal(reason string) map[string]any {
	m := map[string]any{"type": "final", "text": "done", "is_final": true, "timestamp": 1.0, "words": []any{}}
	if reason != "" {
		m["endpoint_reason"] = reason
	}
	return m
}

func TestStopCompletion(t *testing.T) {
	withTruncated := func(reason string, value any) map[string]any {
		final := stopFinal(reason)
		final["truncated"] = value
		return final
	}
	capError := map[string]any{"type": "error", "code": ErrCodeMaxSessionDurationExceeded, "message": "session limit"}
	for _, tc := range []struct {
		name, version string
		before        bool
		messages      []map[string]any
		code          int
		success       bool
	}{
		{"missing_final", "1.3", false, nil, 1000, false},
		{"truncated", "1.3", false, []map[string]any{withTruncated("stop", true)}, 1000, false},
		{"truncated_lost_error", "1.3", false, []map[string]any{withTruncated("stop", true)}, 1006, false},
		{"truncated_legacy", "1.0", false, []map[string]any{withTruncated("", true)}, 1006, false},
		{"truncated_cap", "1.3", false, []map[string]any{withTruncated("stop", true), capError}, 1008, false},
		{"truncated_false", "1.3", false, []map[string]any{withTruncated("stop", false)}, 1000, true},
		{"truncated_null", "1.3", false, []map[string]any{withTruncated("stop", nil)}, 1000, false},
		{"truncated_string", "1.3", false, []map[string]any{withTruncated("stop", "false")}, 1000, false},
		{"server_error", "1.3", false, []map[string]any{stopFinal("stop"), {"type": "error", "code": "inference_error", "message": "failed"}}, 1000, false},
		{"prior_auto_final", "1.3", true, nil, 1000, false},
		{"late_auto_final", "1.3", false, []map[string]any{stopFinal("blank")}, 1000, false},
		{"malformed_final", "1.3", false, []map[string]any{{"type": "final", "is_final": true, "endpoint_reason": "stop"}}, 1000, false},
		{"nonfinal", "1.3", false, []map[string]any{{"type": "final", "text": "not final", "is_final": false, "timestamp": 1, "endpoint_reason": "stop"}}, 1000, false},
		{"malformed_error", "1.3", false, []map[string]any{{"type": "error", "message": 123}, stopFinal("stop")}, 1000, false},
		{"null_reason_legacy", "1.0", false, []map[string]any{{"type": "final", "text": "done", "timestamp": 1, "is_final": true, "endpoint_reason": nil}}, 1000, false},
		{"missing_reason_modern", "1.3", false, []map[string]any{stopFinal("")}, 1000, false},
		{"modern", "1.3", false, []map[string]any{stopFinal("stop")}, 1000, true},
		{"native", "1.4", false, []map[string]any{stopFinal("stop")}, 1000, true},
		{"conditioned", "1.5", false, []map[string]any{stopFinal("stop")}, 1000, true},
		{"old_close_after_ack", "1.3", false, []map[string]any{stopFinal("stop")}, 1006, true},
		{"native_abnormal", "1.4", false, []map[string]any{stopFinal("stop")}, 1006, false},
		{"old_compat", "1.0", false, []map[string]any{stopFinal("")}, 1006, true},
		{"old_compat_1_1", "1.1", false, []map[string]any{stopFinal("")}, 1000, true},
		{"old_compat_1_2", "1.2", false, []map[string]any{stopFinal("")}, 1000, true},
		{"unknown_dialect", "1.9", false, []map[string]any{stopFinal("")}, 1000, false},
		{"old_explicit_auto", "1.2", false, []map[string]any{stopFinal("vad")}, 1000, false},
		{"duplicate_final", "1.3", false, []map[string]any{stopFinal("stop"), stopFinal("stop")}, 1000, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := newMockServer(t, func(conn *websocket.Conn, n int) {
				expectConfigure(t, conn)
				ready := readyPayload()
				ready["version"] = tc.version
				writeJSON(t, conn, ready)
				if tc.before {
					writeJSON(t, conn, stopFinal("blank"))
				}
				if got := readJSON(t, conn); got["type"] != "stop" {
					t.Errorf("expected stop: %v", got)
				}
				for _, msg := range tc.messages {
					writeJSON(t, conn, msg)
				}
				if tc.code != 1006 {
					_ = conn.WriteControl(websocket.CloseMessage, websocket.FormatCloseMessage(tc.code, "finished"), time.Now().Add(time.Second))
				}
			})
			finals := make(chan Transcript, 8)
			closed := make(chan error, 4)
			c, err := Dial(context.Background(), m.url, WithReconnect(time.Millisecond, time.Millisecond, 2), WithHandlers(Handlers{OnFinal: func(v Transcript) { finals <- v }, OnClose: func(e error) { closed <- e }}))
			if err != nil {
				t.Fatal(err)
			}
			defer c.Close()
			if tc.before {
				waitFor(t, finals, "prior final")
			}
			if err := c.Stop(); err != nil {
				t.Fatal(err)
			}
			e := waitFor(t, closed, "close")
			if (e == nil) != tc.success {
				t.Errorf("OnClose = %v; success want %v", e, tc.success)
			}
			waitFor(t, c.Done(), "done")
			switch tc.name {
			case "truncated_cap":
				var serverErr *ServerError
				if !errors.As(e, &serverErr) || serverErr.Code != ErrCodeMaxSessionDurationExceeded {
					t.Errorf("expected session limit error, got %v", e)
				}
				fallthrough
			case "truncated", "truncated_lost_error", "truncated_legacy", "truncated_false":
				final := waitFor(t, finals, "final")
				if final.Text != "done" || final.Truncated != (tc.name != "truncated_false") {
					t.Errorf("unexpected final: %+v", final)
				}
			case "truncated_null", "truncated_string":
				if len(finals) != 0 {
					t.Error("malformed final reached OnFinal")
				}
			}
			if tc.name == "duplicate_final" && len(finals) != 2 {
				t.Error("valid Final callbacks must remain per wire message")
			}
			if m.conns.Load() != 1 {
				t.Errorf("reconnected after Stop")
			}
			select {
			case <-closed:
				t.Error("duplicate OnClose")
			default:
			}
		})
	}
}

func TestStopWriteFailureTerminatesWithoutReconnect(t *testing.T) {
	release := make(chan struct{})
	defer close(release)
	m := newMockServer(t, func(conn *websocket.Conn, _ int) {
		expectConfigure(t, conn)
		writeJSON(t, conn, readyPayload())
		<-release
	})
	closed := make(chan error, 2)
	c, err := Dial(context.Background(), m.url, WithReconnect(time.Millisecond, time.Millisecond, 2), WithHandlers(Handlers{OnClose: func(e error) { closed <- e }}))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	c.stateMu.Lock()
	conn := c.conn
	c.stateMu.Unlock()
	if err := conn.SetWriteDeadline(time.Now().Add(-time.Second)); err != nil {
		t.Fatal(err)
	}
	if err := c.Stop(); err == nil {
		t.Fatal("expected failed Stop write")
	}
	select {
	case e := <-closed:
		if e == nil {
			t.Error("failed write reported successful close")
		}
	case <-time.After(500 * time.Millisecond):
		t.Fatal("failed Stop write never completed")
	}
	if m.conns.Load() != 1 {
		t.Error("reconnected after failed Stop")
	}
}

func TestStopDuplicateRequestAndManualTermination(t *testing.T) {
	for _, cancelContext := range []bool{false, true} {
		t.Run(map[bool]string{false: "close", true: "context"}[cancelContext], func(t *testing.T) {
			first := make(chan struct{}, 1)
			extra := make(chan bool, 1)
			m := newMockServer(t, func(conn *websocket.Conn, _ int) {
				expectConfigure(t, conn)
				writeJSON(t, conn, readyPayload())
				if readJSON(t, conn)["type"] != "stop" {
					t.Error("no Stop")
				}
				first <- struct{}{}
				_ = conn.SetReadDeadline(time.Now().Add(time.Second))
				mt, data, err := conn.ReadMessage()
				extra <- err == nil && mt == websocket.TextMessage && string(data) == `{"type":"stop"}`
			})
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			closed := make(chan error, 2)
			var onclose atomic.Int32
			c, err := Dial(ctx, m.url, WithHandlers(Handlers{OnClose: func(e error) { onclose.Add(1); closed <- e }}))
			if err != nil {
				t.Fatal(err)
			}
			defer c.Close()
			if err = c.Stop(); err != nil {
				t.Fatal(err)
			}
			waitFor(t, first, "first stop")
			if err = c.Stop(); err != nil {
				t.Fatal(err)
			}
			if cancelContext {
				cancel()
			} else {
				_ = c.Close()
			}
			if err = waitFor(t, closed, "manual completion"); err != nil {
				t.Errorf("manual close: %v", err)
			}
			if waitFor(t, extra, "wire duplicate check") {
				t.Error("duplicate Stop sent")
			}
			if onclose.Load() != 1 {
				t.Error("duplicate OnClose")
			}
		})
	}
}

func TestStopRejectsLateDisconnectFromOldConnection(t *testing.T) {
	release := make(chan struct{})
	second := make(chan struct{}, 1)
	defer close(second)
	m := newMockServer(t, func(conn *websocket.Conn, n int) {
		expectConfigure(t, conn)
		ready := readyPayload()
		ready["version"] = "1.3"
		writeJSON(t, conn, ready)
		if n == 1 {
			<-release
			return
		}
		if n != 2 {
			t.Errorf("unexpected connection %d", n)
			return
		}
		if readJSON(t, conn)["type"] != "stop" {
			t.Error("no Stop")
		}
		<-second
		writeJSON(t, conn, stopFinal("stop"))
		_ = conn.WriteControl(websocket.CloseMessage, websocket.FormatCloseMessage(1000, "finished"), time.Now().Add(time.Second))
	})
	ready := make(chan Ready, 3)
	closed := make(chan error, 2)
	finals := make(chan Transcript, 2)
	c, err := Dial(context.Background(), m.url, WithReconnect(time.Millisecond, time.Millisecond, 2), WithHandlers(Handlers{OnReady: func(r Ready) { ready <- r }, OnClose: func(e error) { closed <- e }, OnFinal: func(f Transcript) { finals <- f }}))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	waitFor(t, ready, "initial ready")
	c.stateMu.Lock()
	old := c.conn
	c.stateMu.Unlock()
	close(release)
	waitFor(t, ready, "reconnect")
	if err = c.Stop(); err != nil {
		t.Fatal(err)
	}
	c.dispatch(old, []byte(`{"type":"Final"}`))
	c.dispatch(old, []byte(`{"type":"final","text":"stale","is_final":true,"timestamp":1,"endpoint_reason":"stop"}`))
	c.handleDisconnect(old, errors.New("late old socket error"))
	select {
	case <-finals:
		t.Fatal("stale Final delivered to current session")
	default:
	}
	select {
	case <-closed:
		t.Fatal("stale close completed current Stop")
	default:
	}
	second <- struct{}{}
	if e := waitFor(t, closed, "close after real final"); e != nil {
		t.Fatal(e)
	}
	if m.conns.Load() != 2 {
		t.Error("unexpected reconnect")
	}
}

// A close may be observed by the read loop before the Stop writer reports its
// outcome. Even an observed terminal Final cannot turn a failed write into success.
func TestStopWriteOutcomePrecedesCloseClassification(t *testing.T) {
	release := make(chan struct{})
	defer close(release)
	m := newMockServer(t, func(conn *websocket.Conn, _ int) {
		expectConfigure(t, conn)
		writeJSON(t, conn, readyPayload())
		<-release
	})
	closed := make(chan error, 2)
	c, err := Dial(context.Background(), m.url, WithHandlers(Handlers{OnClose: func(e error) { closed <- e }}))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	c.stateMu.Lock()
	conn := c.conn
	attempt := &stopAttempt{conn: conn, version: "1.3", written: make(chan struct{}), acknowledged: true}
	c.stop = attempt
	c.stateMu.Unlock()
	returned := make(chan struct{})
	go func() { c.handleDisconnect(conn, &websocket.CloseError{Code: 1000}); close(returned) }()
	// Publish a failure through the exact writer result channel.
	attempt.writeErr = errors.New("test Stop write failed")
	close(attempt.written)
	if e := waitFor(t, closed, "failed write outcome"); !errors.Is(e, attempt.writeErr) {
		t.Fatalf("OnClose=%v", e)
	}
	waitFor(t, returned, "terminal handler")
}
func TestContextCancellationFollowsReady(t *testing.T) {
	release := make(chan struct{})
	defer close(release)
	m := newMockServer(t, func(conn *websocket.Conn, _ int) {
		expectConfigure(t, conn)
		writeJSON(t, conn, readyPayload())
		<-release
	})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	events := make(chan string, 2)
	c, err := Dial(ctx, m.url, WithHandlers(Handlers{OnReady: func(Ready) { events <- "ready"; cancel() }, OnClose: func(e error) {
		if e != nil {
			t.Errorf("cancel: %v", e)
		}
		events <- "close"
	}}))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if waitFor(t, events, "ready") != "ready" || waitFor(t, events, "close") != "close" {
		t.Error("callback order")
	}
}
func TestStopRejectedDuringReconnectDoesNotPoisonNextSession(t *testing.T) {
	release := make(chan struct{})
	entered := make(chan struct{}, 1)
	readySecond := make(chan struct{}, 1)
	defer close(readySecond)
	m := newMockServer(t, func(conn *websocket.Conn, n int) {
		expectConfigure(t, conn)
		if n == 1 {
			writeJSON(t, conn, readyPayload())
			<-release
			return
		}
		entered <- struct{}{}
		<-readySecond
		writeJSON(t, conn, readyPayload())
		if readJSON(t, conn)["type"] != "stop" {
			t.Error("expected Stop on replacement")
		}
		writeJSON(t, conn, stopFinal(""))
	})
	ready := make(chan Ready, 2)
	closed := make(chan error, 1)
	c, err := Dial(context.Background(), m.url, WithReconnect(time.Millisecond, time.Millisecond, 2), WithHandlers(Handlers{OnReady: func(r Ready) { ready <- r }, OnClose: func(e error) { closed <- e }}))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	waitFor(t, ready, "first Ready")
	close(release)
	waitFor(t, entered, "reconnect")
	if e := c.Stop(); !errors.Is(e, ErrReconnecting) {
		t.Fatalf("Stop while reconnecting=%v", e)
	}
	// Signal without closing twice; server awaits channel receive.
	readySecond <- struct{}{}
	waitFor(t, ready, "second Ready")
	if e := c.Stop(); e != nil {
		t.Fatal(e)
	}
	if e := waitFor(t, closed, "legitimate old completion"); e != nil {
		t.Fatal(e)
	}
	if m.conns.Load() != 2 {
		t.Error("unexpected reconnect")
	}
}
