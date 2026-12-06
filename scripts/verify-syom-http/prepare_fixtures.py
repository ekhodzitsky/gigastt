"""Reconstruct the frozen public speech fixtures without inference."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import wave

PIN_FILE = Path(__file__).with_name("fixture-pins.json")
MANIFEST_SHA = "4702fc7d57adf609a0fdd5f7b8f964a2ad1dc638bfacc712f5bca654a5eff395"
HUMAN_SHA = "c10bf6a8c6b5617cb74519857d0cd48ec2e23850daed751f9164a8413afb9015"
FFMPEG_SHA = "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99"
FFPROBE_SHA = "4f231a1960d83e403d08f7971e271707bec278a9ae18e21b8b5b03186668450d"
LONG_WAV_SHA = "789216e52416f9fd218ecb76359399707c2aa1ceb0d62a3150269bd8d39498bd"
LONG_M4A_SHA = "63255246e9c0aa29a57eb30ae6fd23f7013f7a0c51c8e64403813406db778f96"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError("pinned fixture/tool identity differs")
    return expected


def run(*args, cwd=None):
    return subprocess.check_output(list(map(str, args)), cwd=cwd, timeout=60)


def prepare(source, out, ffmpeg, ffprobe, fdk):
    verify(PIN_FILE, MANIFEST_SHA)
    verify(ffmpeg, FFMPEG_SHA)
    verify(ffprobe, FFPROBE_SHA)
    if run(fdk, "id").decode().strip() != "fdk-aac-2.0.3 ADTS AOT=2 afterburner=0":
        raise ValueError("unexpected FDK driver identity")
    pins = {row["id"]: row["sha256"] for row in json.loads(PIN_FILE.read_text())}
    inputs = out / "inputs"
    inputs.mkdir(parents=True)  # Existing directories are not admissible.
    shutil.copyfile(source / "manifest.json", inputs / "human-manifest.json")
    verify(inputs / "human-manifest.json", HUMAN_SHA)
    for i in range(15):
        stem = f"golos_{i:02d}"
        wav, aac = inputs / f"{stem}.wav", inputs / f"{stem}.m4a"
        shutil.copyfile(source / wav.name, wav)
        verify(wav, pins[stem + "-wav"])
        run(ffmpeg, "-nostdin", "-v", "error", "-n", "-i", wav,
            "-map", "0:a:0", "-map_metadata", "-1", "-map_chapters", "-1",
            "-ar", 16000, "-ac", 1, "-c:a", "aac", "-profile:a", "aac_low",
            "-b:a", "64k", "-threads", 1, "-fflags", "+bitexact",
            "-flags:a", "+bitexact", "-movflags", "+faststart", "-f", "mp4", aac)
        verify(aac, pins[stem + "-aac"])
    mono = inputs / "golos_00-48k-mono.f32"
    run(ffmpeg, "-nostdin", "-v", "error", "-n", "-i", inputs / "golos_00.wav",
        "-map", "0:a:0", "-ar", 48000, "-ac", 1, "-c:a", "pcm_f32le", "-f", "f32le", mono)
    raw = mono.read_bytes()
    if len(raw) != 4 * 48000 * 4:
        raise ValueError("unexpected HE source geometry")
    planar = inputs / "golos_00-48k-stereo-planar.f32"
    planar.write_bytes(raw + raw)
    for name, aot, bps, profile in (("he1", 5, 48000, "HE-AAC"), ("he2", 29, 32000, "HE-AACv2")):
        dst = inputs / f"golos_00-{name}.adts"
        result = json.loads(run(fdk, "encode-pcm", 48000, 2, bps, aot, planar, dst))
        if not result["ok"] or result["aot"] != aot or result["afterburner"] != 0:
            raise ValueError("unexpected FDK encoder parameters")
        verify(dst, pins[f"golos_00-{name}"])
        stream = json.loads(run(ffprobe, "-v", "error", "-select_streams", "a:0",
                                "-show_entries", "stream=codec_name,profile,sample_rate,channels",
                                "-of", "json", dst))["streams"][0]
        if (stream["codec_name"], stream["profile"], stream["sample_rate"], stream["channels"]) != ("aac", profile, "48000", 2):
            raise ValueError("unexpected HE transport profile")
    with wave.open(str(inputs / "golos_00.wav"), "rb") as stream:
        params = stream.getparams()
        raw = stream.readframes(stream.getnframes())
    with wave.open(str(inputs / "load-180s.wav"), "wb") as stream:
        stream.setparams(params)
        stream.writeframes(raw * 45)
    verify(inputs / "load-180s.wav", LONG_WAV_SHA)
    run(ffmpeg, "-v", "error", "-y", "-i", "load-180s.wav",
        "-c:a", "aac", "-b:a", "64k", "load-180s.m4a", cwd=inputs)
    verify(inputs / "load-180s.m4a", LONG_M4A_SHA)
    shutil.copyfile(PIN_FILE, out / "http-manifest.json")
    for row in json.loads(PIN_FILE.read_text()):
        verify(out / row["path"], row["sha256"])
    return {"fixture_count": len(pins), "manifest_sha256": MANIFEST_SHA,
            "long_input_sha256": LONG_M4A_SHA, "ffmpeg_sha256": FFMPEG_SHA,
            "ffprobe_sha256": FFPROBE_SHA, "fdk_binary_sha256": digest(fdk)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "out", "ffmpeg", "ffprobe", "fdk"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(**{k: v.resolve() for k, v in vars(args).items()}), indent=2))


if __name__ == "__main__":
    main()
