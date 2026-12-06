"""Model-free, input-derived native-rate PCM geometry for sealed ADTS controls.

Not an acceptance gate; the failed original paired result stays failed.
No inference, decoding, or modification of the original qualification harness.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess

MAIN = "648122b47ffc5cb29c142c621b8619bd66174357"
CORE_RATE = 24000
DEST_RATE = 16000
STAGING = 48000
SINC_LEN = 256
SAMPLES_PER_BLOCK = 1024
FIXTURE_HASHES = {
    "golos_00-he1.adts": "dfe15a9342569209d3ca3a8fef24b06641aa1f70b907636da1bcc73ebedd3807",
    "golos_00-he2.adts": "fdfa216ca35ea7dd7d9417714fa22b4bc69bfe33b8dcdd3fbb27488dc852cb46",
}
SOURCE_HASHES = {
    "Cargo.lock": "082686628545335df42d8d6d3c2fb689ca4026a5915b6db75bf7058d7bafd61b",
    "crates/gigastt-core/src/inference/audio/resample.rs": "aed9dce69efc65ee4fae0c8644e38aedff031f68f788fb5c9a5cc3573359e1c3",
    "crates/gigastt-core/src/inference/audio/pcm_source/fill.rs": "76a2dc260b7de1e99092be472ded7e43a17518430f019ce395d9bf4c31fa8cdf",
}
DEPENDENCY_HASHES = {
    "rubato-5.1.0/src/asynchro.rs": "96544d82dabb4c83a0889fc60120eb55995c85dd284ffdc992e0201dce05e73a",
    "rubato-5.1.0/src/asynchro_sinc.rs": "b0030f5164e45a60d1657a32223dce8f893828a5f6aa97db978044e00fc04bbd",
    "symphonia-codec-aac-0.6.1/src/aac/mod.rs": "41ed2399e1ea3e2b5d7f671bfb35d36d1f14fc50a0f3e752d202e1efe12ff0e1",
}
RATE_TABLE = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050,
              16000, 12000, 11025, 8000, 7350]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(data, expected):
    actual = sha(data)
    if actual != expected:
        raise ValueError(f"source/input identity mismatch: {actual} != {expected}")
    return actual


def scan_adts(data):
    """Strict envelope scan restricted to the actual sealed format contract.

    This establishes packet/sample-count geometry only. It does not validate
    AAC spectral data or assert that arbitrary ADTS payloads decode correctly.
    """
    cursor, packets, channels = 0, 0, None
    while cursor < len(data):
        h = data[cursor:cursor+7]
        if len(h) != 7:
            raise ValueError("truncated ADTS header")
        # MPEG-4, syncword 0xfff, layer 0, protection_absent=1.
        if h[0] != 0xff or h[1] != 0xf1:
            raise ValueError("unsupported ADTS sync/layer/MPEG-version/CRC")
        if h[2] >> 6 != 1:
            raise ValueError("expected LC core profile")
        rate_idx = (h[2] >> 2) & 0xf
        if rate_idx >= len(RATE_TABLE) or RATE_TABLE[rate_idx] != CORE_RATE:
            raise ValueError("unsupported or changing ADTS core rate")
        ch = ((h[2] & 1) << 2) | (h[3] >> 6)
        if ch not in (1, 2) or channels is not None and ch != channels:
            raise ValueError("unsupported or changing channel configuration")
        channels = ch
        frame_size = ((h[3] & 3) << 11) | (h[4] << 3) | (h[5] >> 5)
        if frame_size <= 7 or cursor + frame_size > len(data):
            raise ValueError("empty or incomplete ADTS frame")
        if h[6] & 3:
            raise ValueError("multiple raw blocks unsupported")
        packets += 1
        cursor += frame_size
    if cursor != len(data) or packets == 0:
        raise ValueError("empty or incomplete ADTS envelope")
    return {"core_rate_hz": CORE_RATE, "core_channels": channels,
            "packets": packets, "samples_per_block": SAMPLES_PER_BLOCK,
            "native_samples": packets * SAMPLES_PER_BLOCK,
            "bytes_consumed": cursor}


def block_chunks(packets):
    """Reproduce packet-wise staging / EOF flush boundaries, not audio."""
    chunks, pending = [], 0
    for _ in range(packets):
        pending += SAMPLES_PER_BLOCK
        if pending >= STAGING:
            chunks.append(pending)
            pending = 0
    if pending:
        chunks.append(pending)
    return chunks


def resample_counts(chunks):
    """Exact rational fixed-ratio Rubato geometry on positive input chunks."""
    if not chunks or any(n <= 2 for n in chunks):
        raise ValueError("witness requires nontrivial positive chunks")
    t = Fraction(CORE_RATE, DEST_RATE)
    last = Fraction(-(SINC_LEN - 1))
    counts = []
    for chunk in chunks:
        n = (chunk - (SINC_LEN + 1) - last) // t
        if n < 0:
            raise ValueError("negative output length")
        counts.append(n)
        last += n*t - chunk
    total = sum(counts)
    closed_form = Fraction((sum(chunks)-2)*DEST_RATE, CORE_RATE).__floor__()
    if total != closed_form:
        raise AssertionError("phase and closed-form geometry disagree")
    return {"chunks": chunks, "output_samples_per_chunk": counts,
            "output_samples": total, "closed_form_samples": closed_form,
            "terminal_index": str(last), "step": str(t),
            "unrounded_media_samples": str(Fraction(sum(chunks)*DEST_RATE, CORE_RATE))}


def within_one_sample(actual_samples, expected_samples):
    """Demonstration only; existing qualification gate remains unchanged."""
    return abs(Fraction(actual_samples)-Fraction(expected_samples)) <= 1


def report(repo, registry, fixtures):
    sources = {}
    if subprocess.check_output(["git", "-C", str(repo), "rev-parse", MAIN],
                               text=True).strip() != MAIN:
        raise ValueError("wrong main commit")
    for name, expected in SOURCE_HASHES.items():
        blob = subprocess.check_output(["git", "-C", str(repo), "show", f"{MAIN}:{name}"])
        sources[name] = checked(blob, expected)
    for name, expected in DEPENDENCY_HASHES.items():
        sources[name] = checked((registry/name).read_bytes(), expected)
    results = {}
    for name, expected in FIXTURE_HASHES.items():
        data = (fixtures/name).read_bytes()
        input_sha = checked(data, expected)
        geom = scan_adts(data)
        results[name] = {"sha256": input_sha, **geom}
        results[name].update(resample_counts(block_chunks(geom["packets"])))
    return {"purpose": "independent model-free baseline-native geometry witness; not historical acceptance",
            "source_commit": MAIN, "source_sha256": sources, "fixtures": results,
            "model_calls": 0, "original_acceptance_changed": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.repo,args.registry,args.fixtures),indent=2,sort_keys=True))
