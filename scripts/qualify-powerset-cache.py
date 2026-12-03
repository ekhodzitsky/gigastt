#!/usr/bin/env python3
"""Measure one lane of the isolated restored-cache Feature Powerset experiment."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import time

BASE = "49b3dda8957855dff9020c6b84a5dcbd40592e37"
BASE_TREE = "f69b50e1a2843ac073fe8ffe696fd749ec132e11"
RUSTC = "20ddd01716a87c0fcf06ae4752d85a4abc15bcdf"
IMAGE = "20261122.9.1"
# The pinned installer verifies the x86_64 Linux MUSL v0.6.46 archive,
# SHA-256 82875b396319288894d4c213389a107039756e37f0f7eb299ed15f5d4ad269cf.
HACK_SHA256 = "ae0159a529136b3bd2cc1b5ec7c91d847498c64297d58fc5bf48ee262fb6723e"
CACHE = {
    "id": 11254230734,
    "key": "v0-rust-ci-Linux-x64-0c0b627b-eb980dbb",
    "version": "6f9656f3311d7977ed78a7bbfecef004539bf4c522d23f9916447de45a1684a3",
    "bytes": 134760525,
}
MAX_TARGET_GROWTH = 12 * 1024**3
COMMAND = ("cargo", "hack", "check", "--feature-powerset", "--workspace",
           "--exclude-features", "coreml,cuda,nnapi,ane", "--locked")
LANES = {
    "full": (1, 857, None, "bf2dd8e13c07f8df7551179c449b0fbb7c6df8d0bf77742e8dc8598d77f16bfe"),
    "first": (1, 429, "1/2", "5b3346585b327bd911850bb6bcf4a735c13a805feec87fadd75a76e5844ad493"),
    "second": (430, 857, "2/2", "c2d42ac3560cb58ba2dacb5d0639fae15981930df0032eb1d5277194b8da1679"),
}
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
PROGRESS = re.compile(r"(?:info: |##\[group\]|::group::)running \x60(cargo check [^\x60]+)\x60 on ([\w-]+) \((\d+)/857\)")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity():
    require(output("git", "rev-parse", "HEAD") == BASE
            and output("git", "rev-parse", "HEAD^{tree}") == BASE_TREE
            and not output("git", "status", "--porcelain"), "wrong source")
    require(os.environ.get("RUNNER_OS") == "Linux"
            and os.environ.get("ImageVersion") == IMAGE, "wrong hosted runner image version")
    with Path("/etc/os-release").open() as stream:
        release = dict(line.rstrip("\n").split("=", 1) for line in stream if "=" in line)
    require(release.get("ID") == "ubuntu" and release.get("VERSION_ID") == '"26.04"', "wrong hosted operating system")
    rustc = output("rustc", "-vV").splitlines()
    require(rustc[0].startswith("rustc 1.100.1 ")
            and f"commit-hash: {RUSTC}" in rustc
            and "host: x86_64-unknown-linux-gnu" in rustc, "wrong unqualified Rust compiler")
    cargo_hack = shutil.which("cargo-hack")
    require(cargo_hack is not None and digest(Path(cargo_hack)) == HACK_SHA256
            and output("cargo", "hack", "--version") == "cargo-hack 0.6.46", "wrong cargo-hack binary")
    cpu = json.loads(output("lscpu", "--json"))["lscpu"]
    fields = {"Architecture:", "CPU(s):", "Vendor ID:", "Model name:", "CPU family:", "Model:",
              "Thread(s) per core:", "Core(s) per socket:", "Socket(s):", "Stepping:", "Flags:"}
    topology = {row["field"]: row["data"] for row in cpu if row["field"] in fields}
    require(fields <= topology.keys(), "incomplete hosted CPU identity")
    return {
        "source": BASE, "tree": BASE_TREE, "image": IMAGE, "rustc": RUSTC, "cargo": output("cargo", "--version"),
        "cargo_hack": HACK_SHA256, "protoc": output("protoc", "--version"), "cpu": topology,
        "cc": output("cc", "--version").splitlines()[0], "ld": output("ld", "--version").splitlines()[0],
        "openssl": output("pkg-config", "--modversion", "openssl"),
    }


def cache_manifest(target, required=False):
    if not target.exists() and not required:
        return None
    require(target.is_dir() and not target.is_symlink(), "restored cache path missing")
    fingerprint = hashlib.sha256()
    count = 0
    for path in sorted(target.rglob("*")):
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            continue
        require(stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode), "unsupported restored target entry")
        content = digest(path) if stat.S_ISREG(info.st_mode) else os.readlink(path)
        row = [path.relative_to(target).as_posix(), info.st_mode, info.st_size, info.st_mtime_ns, content]
        fingerprint.update(json.dumps(row, ensure_ascii=True, separators=(",", ":")).encode() + b"\n")
        count += 1
    require(not required or count > 0, "restored cache path empty")
    return {"files": count, "sha256": fingerprint.hexdigest()}


def commands(log, lane):
    start, stop, _, expected_digest = LANES[lane]
    count = 0
    progress = []
    signature = hashlib.sha256()
    for line in log:
        match = PROGRESS.fullmatch(ANSI.sub("", line).strip())
        if not match:
            continue
        raw, package, index = match.groups()
        require(int(index) == start + count <= stop, "wrong command order")
        args = raw.split()
        require(args[:3] == ["cargo", "check", "--locked"], "wrong command prefix")
        args[3:3] = ["--manifest-path", f"crates/{package}/Cargo.toml"]
        signature.update((" ".join(args) + "\n").encode())
        progress.append(f"info: running {chr(96)}{raw}{chr(96)} on {package} ({index}/857)")
        count += 1
    digest_value = signature.hexdigest()
    require(count == stop - start + 1 and digest_value == expected_digest, "wrong command coverage")
    print("\n".join(progress))
    return {"count": count, "sha256": digest_value}


def allocated(path):
    blocks = path.lstat().st_blocks
    hardlinks = set()
    for root, directories, files in os.walk(path):
        for name in (*directories, *files):
            try:
                entry = (Path(root) / name).lstat()
            except FileNotFoundError:
                # Cargo may remove a temporary entry while the scan is in progress.
                continue
            if not stat.S_ISDIR(entry.st_mode) and entry.st_nlink > 1:
                key = entry.st_dev, entry.st_ino
                if key in hardlinks:
                    continue
                hardlinks.add(key)
            blocks += entry.st_blocks
    return blocks * 512


def qualify(lane):
    source = identity()
    require(os.environ.get("CACHE_FULL_HIT") == "false", "expected a partial cache restore")
    require(Path.cwd() == Path("/home/runner/work/gigastt/gigastt")
            and Path(os.environ.get("CARGO_HOME", "")) == Path("/home/runner/.cargo")
            and not os.environ.get("CARGO_TARGET_DIR"), "wrong cache paths")
    target = Path("target")
    cargo_home = Path(os.environ["CARGO_HOME"])
    caches = {
        "target": cache_manifest(target, required=True),
        "registry": cache_manifest(cargo_home / "registry", required=True),
        "git": cache_manifest(cargo_home / "git"),
        "config": {name: digest(cargo_home / name) if (cargo_home / name).is_file() else None
                   for name in ("config", "config.toml")},
    }
    initial = allocated(target)
    print(json.dumps({"lane": lane, "identity": source, "expected_partial_cache": CACHE,
                      "precompile_caches": caches, "initial_bytes": initial}, sort_keys=True), flush=True)
    _, _, partition, _ = LANES[lane]
    command = [*COMMAND, "--partition", partition] if partition else list(COMMAND)
    peak = initial
    samples = 0
    started = time.monotonic()
    with tempfile.TemporaryFile() as raw, subprocess.Popen(
        command, stdout=raw, stderr=subprocess.STDOUT, start_new_session=True,
    ) as process:
        try:
            while True:
                peak = max(peak, allocated(target))
                samples += 1
                require(peak - initial <= MAX_TARGET_GROWTH, "lane target growth limit exceeded")
                try:
                    status = process.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        elapsed = time.monotonic() - started
        peak = max(peak, allocated(target))
        require(peak - initial <= MAX_TARGET_GROWTH, "lane target growth limit exceeded")
        require(status == 0, f"cargo-hack failed with exit {status}")
        raw.seek(0)
        coverage = commands((row.decode(errors="replace") for row in raw), lane)
    print(json.dumps({"lane": lane, "elapsed_s": round(elapsed, 3), "coverage": coverage,
                      "peak_bytes": peak, "samples": samples}, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane", choices=("preflight", *LANES))
    lane = parser.parse_args().lane
    try:
        if lane == "preflight":
            print(json.dumps(identity(), sort_keys=True), flush=True)
        else:
            qualify(lane)
    except ValueError as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
