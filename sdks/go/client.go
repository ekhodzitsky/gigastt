package gigastt

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"slices"
	"strconv"
	"sync"
	"time"

	"github.com/gorilla/websocket"
)

// ErrClosed is returned by SendPCM and Stop after the client was closed.
var ErrClosed = errors.New("gigastt: client is closed")

// ErrReconnecting is returned by SendPCM and Stop while the client is between
// connections during an automatic reconnect. The SDK does not buffer audio
// across reconnects; callers must retry or drop the frame explicitly.
var ErrReconnecting = errors.New("gigastt: reconnecting, not connected")

// Handlers holds the event callbacks invoked by the client.
//
// Transcript/error callbacks run on the client's internal read goroutine.
// OnReady runs during connection setup and OnClose on the terminal path,
// which may be a caller's Close or failed Stop write. Callbacks must return
// quickly and must not call Stop/Close synchronously from within a callback.
type Handlers struct {
	// OnReady is called after each successful handshake, including reconnects.
	OnReady func(Ready)
	// OnPartial is called for every partial (interim) transcript.
	OnPartial func(Transcript)
	// OnFinal receives every valid final, including interrupted ones.
	OnFinal func(Transcript)
	// OnError is called for every server error message.
	OnError func(*ServerError)
	// OnClose is called exactly once when the client is permanently done:
	// after Close, after a session ended by Stop, or when a connection
	// failure could not be recovered. err is nil for a completed Stop or an
	// explicit Close/context cancellation, not merely a requested Stop.
	OnClose func(err error)
}

type nativeV4Selection struct {
	head            string
	style           string
	futureContextMS uint16
	multilingual    bool
	languageHint    LanguageHint
}

type config struct {
	nativeV4          *nativeV4Selection
	sampleRate        uint32
	diarization       *bool
	endpointSilenceMS *uint32
	dialTimeout       time.Duration

	reconnect   bool
	minBackoff  time.Duration
	maxBackoff  time.Duration
	maxAttempts int // 0 = unlimited

	handlers Handlers
}

func defaultConfig() config {
	return config{
		dialTimeout: 10 * time.Second,
	}
}

// Option configures a Client.
type Option func(*config)

// WithSampleRate requests PCM input in Hz. Zero uses the server default.
// If a nonempty supported_rates list excludes the requested rate, Dial or
// reconnect fails with invalid_sample_rate before OnReady.
func WithSampleRate(hz uint32) Option {
	return func(c *config) { c.sampleRate = hz }
}

// WithNativeV4 requires the explicit native cached RNNT FP32 subprotocol,
// 16 kHz mono PCM16, and matching Ready style/context. It never falls back.
func WithNativeV4(style string, futureContextMS uint16) Option {
	return WithNativeV4Head("rnnt", style, futureContextMS)
}

// WithNativeV4Head requires the selected native cached RNNT or CTC profile.
func WithNativeV4Head(head, style string, futureContextMS uint16) Option {
	return func(c *config) {
		c.nativeV4 = &nativeV4Selection{head: head, style: style, futureContextMS: futureContextMS}
	}
}

// WithMultilingualV2 requires an explicit Multilingual-v2 RNNT FP32 native
// connection (protocol 1.5), 16 kHz mono PCM16, matching style, context and
// language conditioning. It never falls back. LanguageHintServerDefault
// omits the hint; LanguageHintAuto explicitly selects auto. Reconnect with
// a new selection to change the hint.
func WithMultilingualV2(style string, futureContextMS uint16, hint LanguageHint) Option {
	return func(c *config) {
		c.nativeV4 = &nativeV4Selection{head: "rnnt", style: style, futureContextMS: futureContextMS, multilingual: true, languageHint: hint}
	}
}

func (n nativeV4Selection) family() string {
	if n.multilingual {
		return "gigaam_multilingual_v2"
	}
	return "gigaam_v4"
}

func (n nativeV4Selection) version() string {
	if n.multilingual {
		return MultilingualV2ProtocolVersion
	}
	return NativeV4ProtocolVersion
}

// WithEndpointSilenceMS sets the decoder blank-run duration (40–2000 ms).
// Requires protocol 1.3. Dial rejects out-of-range values before connecting.
func WithEndpointSilenceMS(ms uint32) Option {
	return func(c *config) { c.endpointSilenceMS = &ms }
}

// WithDiarization enables speaker diarization for the session (if the server
// was built and started with diarization support).
func WithDiarization(enabled bool) Option {
	return func(c *config) { c.diarization = &enabled }
}

// WithDialTimeout sets the timeout for the WebSocket handshake and for
// waiting for the server's ready message. Default: 10s.
func WithDialTimeout(d time.Duration) Option {
	return func(c *config) { c.dialTimeout = d }
}

// WithReconnect enables automatic reconnect. Transient failures (network
// errors, dropped connections) are retried with exponential backoff from
// minBackoff, doubling up to maxBackoff. When the server asks for a specific
// delay via retry_after_ms (pool saturation backpressure), that delay is
// honored exactly instead of the exponential value. maxAttempts bounds the
// number of retries per outage; 0 retries until the context is cancelled or
// Close is called.
func WithReconnect(minBackoff, maxBackoff time.Duration, maxAttempts int) Option {
	return func(c *config) {
		c.reconnect = true
		c.minBackoff = minBackoff
		c.maxBackoff = maxBackoff
		c.maxAttempts = maxAttempts
	}
}

// WithHandlers registers the event callbacks.
func WithHandlers(h Handlers) Option {
	return func(c *config) { c.handlers = h }
}

// Client is a typed WebSocket client for one gigastt transcription session.
//
// A Client is safe for concurrent use: SendPCM, Stop and Close may be called
// from any goroutine. All writes to the socket are serialized through a
// single internal writer path.
type Client struct {
	url string
	cfg config

	ctx    context.Context
	cancel context.CancelFunc

	// stateMu guards conn, ready, stop, closed and the Stop observation.
	stateMu sync.Mutex
	conn    *websocket.Conn
	ready   Ready
	stop    *stopAttempt
	closed  bool

	// writeMu serializes all frame writes (single writer).
	writeMu sync.Mutex

	// onCloseOnce guarantees OnClose fires exactly once.
	onCloseOnce sync.Once
	// done is closed when the client is permanently done.
	done chan struct{}
}

// A Stop attempt belongs to one connection. The write result is published by
// closing written, so a rapid Final/close cannot race a failed Stop write.
type stopAttempt struct {
	conn         *websocket.Conn
	version      string
	written      chan struct{}
	writeErr     error
	acknowledged bool
	serverErr    error
}

func legacyStopDialect(version string) bool {
	return version == "1.0" || version == "1.1" || version == "1.2"
}

func stopFinalAcknowledges(version string, final Transcript) bool {
	if final.Truncated {
		return false
	}
	if final.EndpointReason != nil {
		return *final.EndpointReason == "stop"
	}
	// Older dialects cannot distinguish a queued automatic Final from a Stop
	// Final. Accept this only as documented legacy compatibility.
	return legacyStopDialect(version)
}

func completedStopClose(version string, err error) bool {
	var closeErr *websocket.CloseError
	if !errors.As(err, &closeErr) {
		return false
	}
	return closeErr.Code == websocket.CloseNormalClosure ||
		(closeErr.Code == websocket.CloseAbnormalClosure &&
			(legacyStopDialect(version) || version == "1.3"))
}

// Dial connects to url (pass DefaultURL for a default local server), performs
// the handshake, sends the configure message (protocol version pinning plus
// any negotiated options), and waits for the server's ready message.
//
// The passed context governs the whole client lifetime: cancelling it shuts
// the client down, including any in-flight reconnect backoff.
//
// On failure Dial returns an error; a *ServerError (check with errors.As) is
// returned when the server rejected the session. With WithReconnect enabled,
// transient failures are retried before Dial gives up.
func Dial(ctx context.Context, endpoint string, opts ...Option) (*Client, error) {
	cfg := defaultConfig()
	for _, o := range opts {
		o(&cfg)
	}
	preparedURL, err := nativeV4URL(endpoint, cfg)
	if err != nil {
		return nil, err
	}
	if ms := cfg.endpointSilenceMS; ms != nil && (*ms < 40 || *ms > 2000) {
		return nil, &ServerError{
			Code:    ErrCodeInvalidEndpointSilenceMS,
			Message: fmt.Sprintf("endpoint_silence_ms must be between 40 and 2000, got %d", *ms),
		}
	}
	ctx, cancel := context.WithCancel(ctx)
	c := &Client{
		url:    preparedURL,
		cfg:    cfg,
		ctx:    ctx,
		cancel: cancel,
		done:   make(chan struct{}),
	}
	conn, ready, err := c.connectWithRetry(ctx)
	if err != nil {
		cancel()
		close(c.done)
		return nil, err
	}
	c.conn = conn
	c.ready = ready
	if h := cfg.handlers.OnReady; h != nil {
		h(ready)
	}
	go c.readLoop(conn)
	go func() {
		<-c.ctx.Done()
		// Unblock the owning read loop, which reports intentional cancellation
		// after Ready. Do not race delivery of OnReady with OnClose.
		c.stateMu.Lock()
		conn := c.conn
		c.stateMu.Unlock()
		if conn != nil {
			_ = conn.Close()
		}
	}()
	return c, nil
}

// Ready returns the ready message from the current connection.
func (c *Client) Ready() Ready {
	c.stateMu.Lock()
	defer c.stateMu.Unlock()
	return c.ready
}

// Done returns a channel that is closed when the client is permanently done
// (after Close, after a Stop-finalized session ends, or after an
// unrecoverable failure).
func (c *Client) Done() <-chan struct{} {
	return c.done
}

// SendPCM sends one binary frame of raw PCM16 signed little-endian mono audio
// at the negotiated sample rate. Frames may be up to the server's
// --ws-frame-max-bytes (default 512 KiB). While a reconnect is in flight,
// SendPCM fails fast with ErrReconnecting; after Close, with ErrClosed.
func (c *Client) SendPCM(pcm []byte) error {
	if c.cfg.nativeV4 != nil {
		if cap := c.Ready().NativeV4; cap != nil && (len(pcm) == 0 || len(pcm)%2 != 0 || len(pcm) > cap.MaxPacketBytes) {
			return errors.New("gigastt: invalid native v4 PCM16 packet size")
		}
	}
	return c.write(websocket.BinaryMessage, pcm)
}

// Stop requests terminal finalization without allowing reconnect. A successful
// write is not a completion acknowledgement: OnClose reports the outcome.
// Duplicate requests on the same active connection share the first write.
func (c *Client) Stop() error {
	c.stateMu.Lock()
	if c.closed {
		c.stateMu.Unlock()
		return ErrClosed
	}
	if attempt := c.stop; attempt != nil {
		c.stateMu.Unlock()
		<-attempt.written
		return attempt.writeErr
	}
	conn := c.conn
	if conn == nil {
		c.stateMu.Unlock()
		return ErrReconnecting
	}
	attempt := &stopAttempt{conn: conn, version: c.ready.Version, written: make(chan struct{})}
	c.stop = attempt
	c.stateMu.Unlock()

	if err := c.writeFrame(conn, websocket.TextMessage, []byte(`{"type":"stop"}`)); err != nil {
		attempt.writeErr = fmt.Errorf("gigastt: send stop: %w", err)
	}
	close(attempt.written)
	if attempt.writeErr != nil {
		if c.ctx.Err() != nil {
			c.finish(nil) // Explicit caller cancellation wins over a failed write.
		} else {
			c.finish(attempt.writeErr)
		}
	}
	return attempt.writeErr
}

// Close terminates the client intentionally, even if an outstanding Stop was
// not acknowledged. It cancels reconnect and sends a best-effort close frame.
func (c *Client) Close() error {
	c.terminate(nil, true)
	return nil
}

// write sends a frame on the current connection through the single writer path.
func (c *Client) write(messageType int, data []byte) error {
	c.stateMu.Lock()
	if c.closed {
		c.stateMu.Unlock()
		return ErrClosed
	}
	conn := c.conn
	c.stateMu.Unlock()
	if conn == nil {
		return ErrReconnecting
	}
	return c.writeFrame(conn, messageType, data)
}

// writeFrame is the single write path to the socket. gorilla/websocket
// requires one concurrent writer; writeMu serializes all callers.
func (c *Client) writeFrame(conn *websocket.Conn, messageType int, data []byte) error {
	c.writeMu.Lock()
	defer c.writeMu.Unlock()
	return conn.WriteMessage(messageType, data)
}

// connectWithRetry dials until success, a non-transient error, the attempt
// budget is exhausted, or ctx is cancelled.
func (c *Client) connectWithRetry(ctx context.Context) (*websocket.Conn, Ready, error) {
	backoff := c.cfg.minBackoff
	for attempt := 0; ; {
		conn, ready, err := c.dialAndHandshake(ctx)
		// Cancellation wins over a late Ready and any retryable socket error.
		if cancelled := ctx.Err(); cancelled != nil {
			if conn != nil {
				_ = conn.Close()
			}
			return nil, Ready{}, cancelled
		}
		if err == nil {
			return conn, ready, nil
		}
		if !c.cfg.reconnect || !isTransient(err) {
			return nil, Ready{}, err
		}
		attempt++
		if c.cfg.maxAttempts > 0 && attempt > c.cfg.maxAttempts {
			return nil, Ready{}, fmt.Errorf("gigastt: giving up after %d attempts: %w", attempt, err)
		}
		wait := backoff
		var se *ServerError
		if errors.As(err, &se) && se.RetryAfterMs != nil {
			// Honor the server's explicit retry hint exactly.
			wait = time.Duration(*se.RetryAfterMs) * time.Millisecond
		}
		select {
		case <-ctx.Done():
			return nil, Ready{}, ctx.Err()
		case <-time.After(wait):
		}
		backoff *= 2
		if c.cfg.maxBackoff > 0 && backoff > c.cfg.maxBackoff {
			backoff = c.cfg.maxBackoff
		}
	}
}

// isTransient reports whether a dial/handshake failure is worth retrying.
// Network-level failures are transient; server errors are transient only when
// the server attached a retry_after_ms hint (backpressure).
func isTransient(err error) bool {
	var se *ServerError
	if errors.As(err, &se) {
		return se.RetryAfterMs != nil
	}
	return true
}

// dialAndHandshake establishes one WebSocket connection, sends the configure
// message, and waits for the server's ready message. A server error received
// before ready (e.g. pool saturation) is returned as a *ServerError.
func (c *Client) dialAndHandshake(ctx context.Context) (*websocket.Conn, Ready, error) {
	dialer := websocket.Dialer{HandshakeTimeout: c.cfg.dialTimeout}
	if c.cfg.nativeV4 != nil {
		dialer.Subprotocols = []string{NativeV4Subprotocol}
	}
	conn, _, err := dialer.DialContext(ctx, c.url, nil)
	if err != nil {
		return nil, Ready{}, fmt.Errorf("gigastt: dial %s: %w", c.url, err)
	}
	// After the upgrade DialContext no longer interrupts socket I/O. The
	// session read loop takes ownership only after Ready.
	stopClose := context.AfterFunc(ctx, func() { _ = conn.Close() })
	defer stopClose()
	fail := func(err error) (*websocket.Conn, Ready, error) {
		_ = conn.Close()
		return nil, Ready{}, err
	}
	if c.cfg.nativeV4 != nil && conn.Subprotocol() != NativeV4Subprotocol {
		return fail(nativeV4Mismatch())
	}
	if err := c.writeFrame(conn, websocket.TextMessage, c.configureMessage()); err != nil {
		return fail(fmt.Errorf("gigastt: send configure: %w", err))
	}
	if err := conn.SetReadDeadline(time.Now().Add(c.cfg.dialTimeout)); err != nil {
		return fail(fmt.Errorf("gigastt: set read deadline: %w", err))
	}
	for {
		_, raw, err := conn.ReadMessage()
		if err != nil {
			return fail(fmt.Errorf("gigastt: waiting for ready: %w", err))
		}
		var env envelope
		if err := json.Unmarshal(raw, &env); err != nil {
			continue // not JSON or no type tag: ignore, keep waiting
		}
		switch env.Type {
		case "ready":
			var r Ready
			if err := json.Unmarshal(raw, &r); err != nil {
				if c.cfg.nativeV4 != nil && c.cfg.nativeV4.multilingual {
					return fail(fmt.Errorf("%w: %v", nativeV4Mismatch(), err))
				}
				return fail(fmt.Errorf("gigastt: decode ready: %w", err))
			}
			if native := c.cfg.nativeV4; native != nil && (!matchesNativeV4(r, *native) || (native.multilingual && !validMultilingualReadyWire(raw))) {
				return fail(nativeV4Mismatch())
			}
			if hz := c.cfg.sampleRate; c.cfg.nativeV4 == nil && hz != 0 &&
				len(r.SupportedRates) > 0 && !slices.Contains(r.SupportedRates, hz) {
				return fail(&ServerError{
					Code:    ErrCodeInvalidSampleRate,
					Message: fmt.Sprintf("requested %d Hz, server supports %v Hz", hz, r.SupportedRates),
				})
			}
			// Clear the handshake deadline; the session has no read deadline.
			if err := conn.SetReadDeadline(time.Time{}); err != nil {
				return fail(fmt.Errorf("gigastt: clear read deadline: %w", err))
			}
			return conn, r, nil
		case "error":
			if native := c.cfg.nativeV4; native != nil && native.multilingual {
				if se, ok := decodeMultilingualHandshakeError(raw); ok {
					return fail(se)
				}
				return fail(nativeV4Mismatch())
			}
			var se ServerError
			if err := json.Unmarshal(raw, &se); err != nil {
				return fail(fmt.Errorf("gigastt: decode error message: %w", err))
			}
			return fail(&se)
		default:
			// Unexpected pre-ready message type: ignore (forward compatibility).
		}
	}
}

// configureMessage builds the configure frame. It is always sent: it pins the
// protocol version so a version mismatch fails loudly instead of silently.
func (c *Client) configureMessage() []byte {
	msg := map[string]any{
		"type":             "configure",
		"protocol_version": ProtocolVersion,
	}
	if c.cfg.sampleRate != 0 {
		msg["sample_rate"] = c.cfg.sampleRate
	}
	if c.cfg.endpointSilenceMS != nil {
		msg["protocol_version"] = "1.3"
		msg["endpoint_silence_ms"] = *c.cfg.endpointSilenceMS
	}
	if c.cfg.diarization != nil {
		msg["diarization"] = *c.cfg.diarization
	}
	if native := c.cfg.nativeV4; native != nil {
		msg["protocol_version"] = native.version()
		msg["sample_rate"] = uint32(16000)
		msg["transcript_style"] = native.style
		msg["future_context_ms"] = native.futureContextMS
		if native.multilingual && native.languageHint != LanguageHintServerDefault {
			msg["language_hint"] = string(native.languageHint)
		}
	}
	// The map is fully controlled above; marshaling cannot fail.
	data, _ := json.Marshal(msg)
	return data
}

func nativeV4URL(endpoint string, cfg config) (string, error) {
	native := cfg.nativeV4
	if native == nil {
		return endpoint, nil
	}
	ctx := native.futureContextMS
	if (ctx != 160 && ctx != 320 && ctx != 640) || (native.style != "raw" && native.style != "e2e") || (native.head != "rnnt" && native.head != "ctc") ||
		(cfg.sampleRate != 0 && cfg.sampleRate != 16000) || (cfg.diarization != nil && *cfg.diarization) || cfg.endpointSilenceMS != nil {
		return "", errors.New("gigastt: incompatible native v4 configuration")
	}
	parsed, err := url.Parse(endpoint)
	if err != nil {
		return "", err
	}
	q, err := url.ParseQuery(parsed.RawQuery)
	if err != nil {
		return "", err
	}
	for key, want := range map[string]string{"model_family": native.family(), "model_head": native.head, "model_precision": "fp32", "transcript_style": native.style, "future_context_ms": strconv.Itoa(int(ctx))} {
		if prev := q[key]; len(prev) > 1 || (len(prev) == 1 && prev[0] != want) {
			return "", fmt.Errorf("gigastt: conflicting native v4 query field %s", key)
		}
		q.Set(key, want)
	}
	if native.multilingual {
		for key := range q {
			switch key {
			case "model_family", "model_head", "model_precision", "transcript_style", "future_context_ms", "language_hint":
			default:
				return "", fmt.Errorf("gigastt: unsupported Multilingual-v2 query field %s", key)
			}
		}
		hints := q["language_hint"]
		if native.languageHint == LanguageHintServerDefault {
			if len(hints) != 0 {
				return "", errors.New("gigastt: conflicting Multilingual-v2 language hint")
			}
		} else {
			expected, err := languageHintVector(string(native.languageHint))
			if err != nil {
				return "", err
			}
			if len(hints) > 1 {
				return "", errors.New("gigastt: duplicate Multilingual-v2 language hint")
			}
			if len(hints) == 1 {
				actual, err := languageHintVector(hints[0])
				if err != nil || actual != expected {
					return "", errors.New("gigastt: conflicting Multilingual-v2 language hint")
				}
			}
			q.Set("language_hint", string(native.languageHint))
		}
	}
	parsed.RawQuery = q.Encode()
	return parsed.String(), nil
}

func matchesNativeV4(r Ready, want nativeV4Selection) bool {
	got := r.NativeV4
	matched := got != nil && r.Version == want.version() && r.SampleRate == 16000 && len(r.SupportedRates) == 1 && r.SupportedRates[0] == 16000 &&
		got.ModelFamily == want.family() && got.ModelHead == want.head && got.ModelPrecision == "fp32" && got.TranscriptStyle == want.style &&
		got.FutureContextMS == want.futureContextMS && got.EndpointMode == "manual" && got.MaxPacketBytes >= 2 && got.MaxPacketBytes <= 32000 &&
		len(got.SupportedFutureContextMS) == 3 && got.SupportedFutureContextMS[0] == 160 && got.SupportedFutureContextMS[1] == 320 && got.SupportedFutureContextMS[2] == 640
	if !matched || !want.multilingual {
		return matched
	}
	return r.Model == "gigaam-multilingual-v2-rnnt-"+want.style+"-fp32-streaming" &&
		r.MinProtocolVersion == ProtocolVersion && !r.Diarization &&
		matchesLanguageConditioning(got.LanguageConditioning, want.languageHint)
}

func nativeV4Mismatch() *ServerError {
	return &ServerError{Code: "native_v4_mismatch", Message: "Server did not negotiate the requested native v4 stream"}
}

// envelope is the type tag shared by all server messages.
type envelope struct {
	Type string `json:"type"`
}

// readLoop dispatches server messages until the connection fails or closes.
func (c *Client) readLoop(conn *websocket.Conn) {
	for {
		_, raw, err := conn.ReadMessage()
		if err != nil {
			c.handleDisconnect(conn, err)
			return
		}
		c.dispatch(conn, raw)
	}
}

// validFinal decodes the required Final envelope and typed transcript. Missing
// endpoint_reason is accepted only by the legacy Stop policy, never inferred
// for a newer dialect. A malformed Final is ignored rather than acknowledged.
func validFinal(raw []byte) (Transcript, bool) {
	var t Transcript
	var fields map[string]json.RawMessage
	if json.Unmarshal(raw, &t) != nil || json.Unmarshal(raw, &fields) != nil || !t.IsFinal {
		return Transcript{}, false
	}
	var text *string
	var timestamp *float64
	if json.Unmarshal(fields["text"], &text) != nil || text == nil ||
		json.Unmarshal(fields["timestamp"], &timestamp) != nil || timestamp == nil {
		return Transcript{}, false
	}
	if _, present := fields["endpoint_reason"]; present && t.EndpointReason == nil {
		return Transcript{}, false
	}
	// encoding/json silently accepts null for a bool, leaving it false.
	if string(fields["truncated"]) == "null" {
		return Transcript{}, false
	}
	return t, true
}

// dispatch parses one server message and invokes the matching handler. Only
// the current connection may observe Stop completion or deliver callbacks.
func (c *Client) dispatch(conn *websocket.Conn, raw []byte) {
	var env envelope
	if err := json.Unmarshal(raw, &env); err != nil {
		return
	}
	c.stateMu.Lock()
	if c.closed || c.conn != conn {
		c.stateMu.Unlock()
		return
	}
	switch env.Type {
	case "final":
		t, valid := validFinal(raw)
		if valid && c.stop != nil && c.stop.conn == conn && stopFinalAcknowledges(c.stop.version, t) {
			c.stop.acknowledged = true
		}
		c.stateMu.Unlock()
		if valid && c.cfg.handlers.OnFinal != nil {
			c.cfg.handlers.OnFinal(t)
		}
	case "error":
		var se ServerError
		valid := json.Unmarshal(raw, &se) == nil
		if c.stop != nil && c.stop.conn == conn && c.stop.serverErr == nil {
			if valid {
				recorded := se
				c.stop.serverErr = &recorded
			} else {
				c.stop.serverErr = errors.New("gigastt: malformed server error during Stop")
			}
		}
		c.stateMu.Unlock()
		if valid && c.cfg.handlers.OnError != nil {
			c.cfg.handlers.OnError(&se)
		}
	case "partial":
		c.stateMu.Unlock()
		var t Transcript
		if err := json.Unmarshal(raw, &t); err == nil && c.cfg.handlers.OnPartial != nil {
			c.cfg.handlers.OnPartial(t)
		}
	default:
		// Duplicate Ready and unknown message types: ignore.
		c.stateMu.Unlock()
	}
}

// handleDisconnect decides whether a read failure ends the client or triggers
// a reconnect. conn is the connection whose read loop failed.
func (c *Client) handleDisconnect(conn *websocket.Conn, readErr error) {
	c.stateMu.Lock()
	if c.closed || c.conn != conn {
		c.stateMu.Unlock()
		return
	}
	if c.ctx.Err() != nil {
		c.stateMu.Unlock()
		c.finish(nil)
		return
	}
	if attempt := c.stop; attempt != nil && attempt.conn == conn {
		acknowledged, serverErr, version := attempt.acknowledged, attempt.serverErr, attempt.version
		c.stateMu.Unlock()
		// The terminal wire events can arrive before WriteMessage returns.
		select {
		case <-attempt.written:
		case <-c.ctx.Done():
			c.finish(nil)
			return
		}
		if c.ctx.Err() != nil {
			c.finish(nil)
			return
		}
		switch {
		case attempt.writeErr != nil:
			c.finish(attempt.writeErr)
		case serverErr != nil:
			c.finish(serverErr)
		case !acknowledged:
			c.finish(fmt.Errorf("gigastt: Stop ended without a terminal Final: %w", normalizeCloseError(readErr)))
		case !completedStopClose(version, readErr):
			c.finish(normalizeCloseError(readErr))
		default:
			c.finish(nil)
		}
		return
	}
	c.conn = nil
	reconnect := c.cfg.reconnect
	c.stateMu.Unlock()
	_ = conn.Close()
	if !reconnect {
		c.finish(normalizeCloseError(readErr))
		return
	}

	newConn, ready, err := c.connectWithRetry(c.ctx)
	if err != nil {
		if c.ctx.Err() != nil {
			c.finish(nil)
		} else {
			c.finish(err)
		}
		return
	}
	c.stateMu.Lock()
	if c.closed || c.ctx.Err() != nil {
		c.stateMu.Unlock()
		_ = newConn.Close()
		c.finish(nil)
		return
	}
	c.conn = newConn
	c.ready = ready
	c.stateMu.Unlock()
	if h := c.cfg.handlers.OnReady; h != nil {
		h(ready)
	}
	go c.readLoop(newConn)
}

// finish terminates the client permanently and fires OnClose exactly once.
func (c *Client) finish(err error) {
	c.terminate(err, false)
}

// Claim the terminal outcome before cancelling context or closing the socket,
// so late read/write failures cannot replace an explicit Close (or vice versa).
func (c *Client) terminate(err error, graceful bool) {
	c.stateMu.Lock()
	if c.closed {
		c.stateMu.Unlock()
		return
	}
	c.closed = true
	conn := c.conn
	c.conn = nil
	c.stateMu.Unlock()

	c.cancel()
	if conn != nil {
		if graceful {
			// WriteControl permits concurrent application writes and has a
			// deadline, so manual Close can interrupt a pending Stop write.
			_ = conn.WriteControl(websocket.CloseMessage,
				websocket.FormatCloseMessage(websocket.CloseNormalClosure, ""), time.Now().Add(time.Second))
		}
		_ = conn.Close()
	}
	c.onCloseOnce.Do(func() {
		if h := c.cfg.handlers.OnClose; h != nil {
			h(err)
		}
		close(c.done)
	})
}

// normalizeCloseError converts WebSocket close frames into a compact error.
func normalizeCloseError(err error) error {
	var closeErr *websocket.CloseError
	if errors.As(err, &closeErr) {
		return fmt.Errorf("gigastt: connection closed by server (code %d: %s)", closeErr.Code, closeErr.Text)
	}
	return fmt.Errorf("gigastt: connection lost: %w", err)
}
