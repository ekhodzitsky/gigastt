#!/usr/bin/env python3
"""One bounded v4 REST and native WebSocket smoke on the pinned Golos fixture."""
import argparse
import hashlib
import json
import math
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

EXPECTED = "шестьдесят тысяч тенге сколько будет стоить"
WAV_SHA256 = "500d2e88a1634ee766fec46f83cb903f3a1c276b2cedb36f11db800a1c4c14d0"
SAMPLES = 64000
RATE = 16000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_text_and_words(result):
    require(result["text"].split() == EXPECTED.split(), "unexpected lexical sequence")
    words = result["words"]
    require([word["word"] for word in words] == EXPECTED.split(), "word alignment differs")
    previous = 0.0
    for word in words:
        start, end = word["start"], word["end"]
        require(math.isfinite(start) and math.isfinite(end), "non-finite word timing")
        require(previous <= start <= end <= SAMPLES / RATE + 2 / RATE, "invalid word timing")
        previous = end


def profile_contract(profile):
    if profile == "rnnt":
        return "1.4", "gigaam_v4", "rnnt", "", ""
    if profile == "ctc":
        return "1.4", "gigaam_v4", "ctc", "", "&model_family=gigaam_v4&model_head=ctc"
    if profile == "mlv2":
        return "1.5", "gigaam_multilingual_v2", "rnnt", "?language_hint=ru", "&model_family=gigaam_multilingual_v2&language_hint=ru"
    raise ValueError("unknown qualification profile")


def check_ready(ready, profile):
    version, family, head, _, _ = profile_contract(profile)
    capability = ready["native_v4"]
    require(ready["type"] == "ready" and ready["version"] == version and
            ready["sample_rate"] == RATE and ready["supported_rates"] == [RATE], "wrong Ready")
    require(all(capability[key] == value for key, value in {
        "model_family": family, "model_head": head, "model_precision": "fp32",
        "transcript_style": "raw", "future_context_ms": 320, "endpoint_mode": "manual",
    }.items()), "wrong native capability")
    if profile == "mlv2":
        language = capability["language_conditioning"]
        require(language["vector"] == [0.0, 1.0] + [0.0] * 30 and
                language["alias_kz"] == "kk" and language["detected_language"] is False,
                "wrong Russian language conditioning")
    return capability


def run(base, fixture, profile="rnnt"):
    from websockets.exceptions import ConnectionClosedOK
    from websockets.sync.client import connect

    _, _, _, http_query, ws_query = profile_contract(profile)
    wav = fixture.read_bytes()
    require(hashlib.sha256(wav).hexdigest() == WAV_SHA256, "Golos fixture checksum differs")
    with wave.open(str(fixture), "rb") as file:
        require((file.getnchannels(), file.getsampwidth(), file.getframerate(), file.getnframes()) ==
                (1, 2, RATE, SAMPLES), "unexpected fixture format")
        pcm = file.readframes(SAMPLES)

    deadline = time.monotonic() + 120
    while True:
        try:
            with urllib.request.urlopen(base + "/ready", timeout=3) as response:
                if response.status == 200:
                    break
        except (OSError, urllib.error.HTTPError):
            pass
        require(time.monotonic() < deadline, "server did not become ready")
        time.sleep(1)

    if profile == "mlv2":
        # Use deliberately invalid audio to prove hint validation precedes decode.
        invalid = urllib.request.Request(base + "/v1/transcribe?language_hint=invalid", data=b"not audio",
                                         headers={"Content-Type": "application/octet-stream"})
        try:
            with urllib.request.urlopen(invalid, timeout=10):
                raise ValueError("invalid language hint unexpectedly accepted")
        except urllib.error.HTTPError as error:
            body = json.load(error)
            print("Invalid hint", error.code, json.dumps(body, ensure_ascii=False), flush=True)
            require(error.code == 400 and body.get("code") == "invalid_language_hint",
                    "wrong invalid hint rejection")
    request = urllib.request.Request(base + "/v1/transcribe" + http_query, data=wav,
                                     headers={"Content-Type": "application/octet-stream"})
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)
    print("REST", json.dumps(result, ensure_ascii=False), flush=True)
    check_text_and_words(result)
    require(abs(result["duration"] - SAMPLES / RATE) <= 2 / RATE, "incorrect REST duration")

    url = base.replace("http://", "ws://", 1) + "/v1/ws?transcript_style=raw&future_context_ms=320" + ws_query
    with connect(url, subprotocols=["gigastt-native-v4"], open_timeout=10, close_timeout=5,
                 proxy=None) as ws:
        require(ws.subprotocol == "gigastt-native-v4", "wrong WebSocket subprotocol")
        ready = json.loads(ws.recv(timeout=10))
        print("Ready", json.dumps(ready, ensure_ascii=False), flush=True)
        capability = check_ready(ready, profile)
        # Fixed 160 ms packets, aligned with the 16 kHz sample rate.
        packet_bytes = RATE * 2 * 160 // 1000
        require(capability["max_packet_bytes"] >= packet_bytes, "packet cap too low")
        for offset in range(0, len(pcm), packet_bytes):
            ws.send(pcm[offset:offset + packet_bytes])
        ws.send(json.dumps({"type": "stop"}))
        deadline = time.monotonic() + 120
        final = None
        while True:
            remaining = deadline - time.monotonic()
            require(remaining > 0, "native Stop timed out")
            try:
                message = json.loads(ws.recv(timeout=remaining))
            except ConnectionClosedOK as closed:
                require(closed.rcvd is not None and closed.rcvd.code == 1000, "unexpected close code")
                require(final is not None, "closed without terminal Final")
                break
            print("WS", json.dumps(message, ensure_ascii=False), flush=True)
            require(message["type"] in ("partial", "final"), "unexpected native message")
            require(final is None, "message after terminal Final")
            if message["type"] == "final":
                final = message
                require(final["is_final"] and final["endpoint_reason"] == "stop", "wrong terminal reason")
                require(final["native_delta"]["samples"] == SAMPLES, "native sample count differs")
                check_text_and_words(final)
    print("Verified exact REST/WS lexical text, duration/sample count, and normal terminal Stop")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="HTTP loopback URL")
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--profile", choices=("rnnt", "ctc", "mlv2"), default="rnnt")
    args = parser.parse_args()
    require(args.base.startswith("http://127.0.0.1:"), "loopback HTTP URL required")
    run(args.base, args.fixture, args.profile)
