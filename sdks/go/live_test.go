package gigastt

import (
	"context"
	"encoding/binary"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
	"time"
)

// TestLiveServer exercises the full wire protocol against a live gigastt
// server. It is skipped unless GIGASTT_TEST_WS_URL points at a running server
// (which requires the INT8 model, ~225 MB):
//
//	cargo run --release -- serve   # in the repository root
//	GIGASTT_TEST_WS_URL=ws://127.0.0.1:9876/v1/ws go test -run Live -v
func TestLiveServer(t *testing.T) {
	url := os.Getenv("GIGASTT_TEST_WS_URL")
	if url == "" {
		t.Skip("GIGASTT_TEST_WS_URL not set; skipping live-server integration test")
	}

	finals := make(chan Transcript, 1)
	c, err := Dial(context.Background(), url,
		WithSampleRate(16000),
		WithHandlers(Handlers{
			OnFinal: func(tr Transcript) { finals <- tr },
			OnError: func(se *ServerError) { t.Errorf("server error: %v", se) },
		}),
	)
	if err != nil {
		t.Fatalf("Dial: %v", err)
	}
	defer c.Close()

	if c.Ready().Model == "" {
		t.Error("ready.model is empty")
	}

	// Stream 2 seconds of a 440 Hz sine tone as 16 kHz PCM16 in 20ms frames.
	const (
		rate       = 16000
		frameSamps = rate / 50
		duration   = 2 * time.Second
	)
	frame := make([]byte, frameSamps*2)
	totalFrames := int(duration.Seconds() * 50)
	for i := 0; i < totalFrames; i++ {
		for j := 0; j < frameSamps; j++ {
			sample := int16(12000 * math.Sin(2*math.Pi*440*float64(i*frameSamps+j)/rate))
			binary.LittleEndian.PutUint16(frame[j*2:], uint16(sample))
		}
		if err := c.SendPCM(frame); err != nil {
			t.Fatalf("SendPCM: %v", err)
		}
		time.Sleep(10 * time.Millisecond)
	}

	if err := c.Stop(); err != nil {
		t.Fatalf("Stop: %v", err)
	}

	select {
	case f := <-finals:
		if !f.IsFinal {
			t.Error("final transcript has is_final=false")
		}
		t.Logf("live final transcript: %q (%d words)", f.Text, len(f.Words))
	case <-time.After(30 * time.Second):
		t.Fatal("no final transcript within 30s")
	}
}

func TestLiveMultilingualV2(t *testing.T) {
	url := os.Getenv("GIGASTT_TEST_MULTILINGUAL_V2_WS_URL")
	path := os.Getenv("GIGASTT_TEST_MULTILINGUAL_V2_PCM")
	if url == "" && path == "" {
		t.Skip("live Multilingual-v2 server and PCM not configured")
	}
	if url == "" || path == "" {
		t.Fatal("set both GIGASTT_TEST_MULTILINGUAL_V2_WS_URL and GIGASTT_TEST_MULTILINGUAL_V2_PCM")
	}
	pcm, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(pcm) == 0 || len(pcm)%2 != 0 {
		t.Fatal("expected nonempty headerless mono PCM16LE speech at 16000 Hz (whole samples)")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	closed := make(chan error, 1)
	finals := make(chan Transcript, 1)
	c, err := Dial(ctx, url, WithSampleRate(16000), WithMultilingualV2("raw", 320, "ru"), WithHandlers(Handlers{
		OnFinal: func(f Transcript) {
			select {
			case finals <- f:
			default:
				t.Error("received multiple Finals")
			}
		},
		OnError: func(e *ServerError) { t.Errorf("server error: %v", e) },
		OnClose: func(err error) { closed <- err },
	}))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	ready := c.Ready()
	native := ready.NativeV4
	want := [32]float32{1: 1}
	if ready.Version != "1.5" || native == nil || native.ModelFamily != "gigaam_multilingual_v2" ||
		native.LanguageConditioning == nil || !slices.Equal(native.LanguageConditioning.Vector, want[:]) {
		t.Fatalf("unexpected Multilingual-v2 Ready: %+v", ready)
	}
	packetBytes := min(6400, native.MaxPacketBytes) &^ 1
	for i := 0; i < len(pcm); i += packetBytes {
		if err := c.SendPCM(pcm[i:min(i+packetBytes, len(pcm))]); err != nil {
			t.Fatal(err)
		}
	}
	if err := c.Stop(); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-closed:
		if err != nil || ctx.Err() != nil {
			t.Fatalf("Stop failed: close=%v context=%v", err, ctx.Err())
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	select {
	case f := <-finals:
		if !f.IsFinal || f.EndpointReason == nil || *f.EndpointReason != "stop" || strings.TrimSpace(f.Text) == "" {
			t.Fatalf("unexpected Stop Final: %+v", f)
		}
		t.Logf("Multilingual-v2 Stop Final: %q", f.Text)
	default:
		t.Fatal("closed without a Final")
	}
}
