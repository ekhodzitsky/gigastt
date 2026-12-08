#!/usr/bin/env python3
"""Measure one lane of the operational restored-cache Feature Powerset trial."""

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
import sys
import time

BASE = "9836d025f8354c2121cf1e758916d61a4f4d1ed9"
BASE_TREE = "9fe4938fffecc0a623ad4227cbac66ec9bdba1ba"
RUSTC = "20ddd01716a87c0fcf06ae4752d85a4abc15bcdf"
IMAGE = "20261129.15.1"
# The pinned installer verifies the x86_64 Linux MUSL v0.6.47 archive,
# SHA-256 9381f6449ed0d331e1089aed2a171a16368631b4c91340f3426b0e648bfd0892.
HACK_SHA256 = "5e57b016a53e466b275104132b647fa02474dd90f1fb92c68702c2e4e7d5aeab"
CACHE = {
    "id": 11568706469,
    "key": "v0-rust-ci-Linux-x64-0c0b627b-fddacb7d",
    "version": "6f9656f3311d7977ed78a7bbfecef004539bf4c522d23f9916447de45a1684a3",
    "bytes": 148450135,
}
# Exact nonempty environment entries considered by the accepted ordinary
# Swatinem action. The former explicit RUSTUP_TOOLCHAIN changed its key.
CACHE_ENV = {"CARGO_HOME": "/home/runner/.cargo", "CARGO_INCREMENTAL": "0",
             "CARGO_TERM_COLOR": "always"}
CACHE_ENV_PREFIXES = ("CARGO", "CC", "CFLAGS", "CXX", "CMAKE", "RUST")
MAX_TARGET_GROWTH = 12 * 1024**3
COMMAND = ("cargo", "hack", "check", "--feature-powerset", "--workspace",
           "--exclude-features", "coreml,cuda,nnapi,ane,unlace,extended-aac", "--locked")
LANES = {
    "full": (1, 873, None, "f531ce89aaf529968690cd7ab1da1a9e7f7899c8c19e132535262397751e252e"),
    "first": (1, 291, "1/3", "a1fdf50a57d8cd46f2ddd494f0a05097e6c65e716d9e4e728e0643c014bd6250"),
    "second": (292, 582, "2/3", "ed6108a5a3a4d286f1a88df384d27305ce35a97f01900df81b41100fa304702f"),
    "third": (583, 873, "3/3", "381f9dd72ac4c04c95dc6ac088b797e943773d110778e855f7a90f8631a11214"),
}
PROOF_MARKER = "Verified native coverage: 2625 original commands -> 873 reduced commands; 873 effective classes"
WITNESS_PREFIX = "POWERSET_WITNESS_OK "

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
PROGRESS = re.compile(r"(?:info: |##\[group\]|::group::)running \x60(cargo check [^\x60]+)\x60 on ([\w-]+) \((\d+)/873\)")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cache_environment(env):
    relevant = {key: value for key, value in env.items()
                if key.startswith(CACHE_ENV_PREFIXES) and value}
    require("RUSTUP_TOOLCHAIN" not in env and relevant == CACHE_ENV,
            "ordinary cache environment differs")
    return relevant


def identity():
    require(output("git", "rev-parse", "HEAD") == BASE
            and output("git", "rev-parse", "HEAD^{tree}") == BASE_TREE
            and not output("git", "status", "--porcelain"), "wrong source")
    require(os.environ.get("RUNNER_OS") == "Linux"
            and os.environ.get("ImageVersion") == IMAGE, "wrong hosted runner image version")
    with Path("/etc/os-release").open() as stream:
        release = dict(line.rstrip("\n").split("=", 1) for line in stream if "=" in line)
    require(release.get("ID") == "ubuntu" and release.get("VERSION_ID") == '"26.04"', "wrong hosted operating system")
    cache_env = cache_environment(os.environ)
    active = output("rustup", "show", "active-toolchain").split()[0]
    require(active == "stable-x86_64-unknown-linux-gnu"
            and all(Path(output("rustup", "which", tool)).parent.parent.name == active
                    for tool in ("rustc", "cargo")), "ordinary active toolchain path differs")
    rustc = output("rustc", "-vV").splitlines()
    require(rustc[0].startswith("rustc 1.100.1 ")
            and f"commit-hash: {RUSTC}" in rustc
            and "host: x86_64-unknown-linux-gnu" in rustc
            and output("cargo", "-V") == "cargo 1.100.1 (3acc79c0c 2026-11-05)", "wrong unqualified Rust compiler")
    cargo_hack = shutil.which("cargo-hack")
    require(cargo_hack is not None and digest(Path(cargo_hack)) == HACK_SHA256
            and output("cargo", "hack", "--version") == "cargo-hack 0.6.47", "wrong cargo-hack binary")
    cpu = json.loads(output("lscpu", "--json"))["lscpu"]
    fields = {"Architecture:", "CPU(s):", "Vendor ID:", "Model name:", "CPU family:", "Model:",
              "Thread(s) per core:", "Core(s) per socket:", "Socket(s):", "Stepping:", "Flags:"}
    topology = {row["field"]: row["data"] for row in cpu if row["field"] in fields}
    require(fields <= topology.keys(), "incomplete hosted CPU identity")
    affinity = sorted(os.sched_getaffinity(0))
    require(len(affinity) == 4, "unexpected runner CPU affinity")
    cgroup = Path("/sys/fs/cgroup")
    membership = [line.removeprefix("0::") for line in Path("/proc/self/cgroup").read_text().splitlines()
                  if line.startswith("0::")]
    require(len(membership) == 1, "unexpected runner cgroup membership")
    leaf = (cgroup / membership[0].lstrip("/")).resolve(strict=True)
    require(leaf.is_relative_to(cgroup), "unexpected runner cgroup path")
    quotas = [(directory / "cpu.max").read_text().strip()
              for directory in (leaf, *leaf.parents) if directory.is_relative_to(cgroup)
              and (directory / "cpu.max").is_file()]
    require(quotas and all(re.fullmatch(r"(?:max|[0-9]+) [0-9]+", q) for q in quotas),
            "invalid visible CPU quotas")
    return {
        "cpu_affinity": affinity, "cpu_quotas": quotas,
        "source": BASE, "tree": BASE_TREE, "image": IMAGE, "rustc": RUSTC, "cargo": output("cargo", "--version"),
        "cargo_hack": HACK_SHA256, "cache_environment": cache_env, "protoc": output("protoc", "--version"), "cpu": topology,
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
    proof = 0
    witnesses = []
    signature = hashlib.sha256()
    for line in log:
        line = ANSI.sub("", line).strip()
        if line == PROOF_MARKER:
            proof += 1
        if line.startswith(WITNESS_PREFIX):
            witnesses.append(json.loads(line.removeprefix(WITNESS_PREFIX)))
        match = PROGRESS.fullmatch(line)
        if not match:
            continue
        raw, package, index = match.groups()
        require(int(index) == start + count <= stop, "wrong command order")
        args = raw.split()
        require(args[:3] == ["cargo", "check", "--locked"], "wrong command prefix")
        args[3:3] = ["--manifest-path", f"crates/{package}/Cargo.toml"]
        signature.update((" ".join(args) + "\n").encode())
        progress.append(f"info: running {chr(96)}{raw}{chr(96)} on {package} ({index}/873)")
        count += 1
    digest_value = signature.hexdigest()
    require(count == stop - start + 1 and digest_value == expected_digest, "wrong command coverage")
    expected_witnesses = witness_commands(lane)
    require(proof == 1 and witnesses == expected_witnesses, "wrong alias proof or witness coverage")
    print(PROOF_MARKER)
    for witness in witnesses:
        print(WITNESS_PREFIX + json.dumps(witness))
    print("\n".join(progress))
    return {"count": count, "sha256": digest_value, "witnesses": len(witnesses)}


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


def cached_file(path):
    if not path.exists() and not path.is_symlink():
        return None
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode), "unexpected cached metadata file")
    return {"mode": info.st_mode, "size": info.st_size, "mtime_ns": info.st_mtime_ns,
            "sha256": digest(path)}


def cache_state():
    source = identity()
    require(Path.cwd() == Path("/home/runner/work/gigastt/gigastt")
            and Path(os.environ.get("CARGO_HOME", "")) == Path("/home/runner/.cargo")
            and not os.environ.get("CARGO_TARGET_DIR"), "wrong cache paths")
    target = Path("target")
    cargo_home = Path(os.environ["CARGO_HOME"])
    caches = {
        "target": cache_manifest(target, required=True),
        "bin": cache_manifest(cargo_home / "bin", required=True),
        "crate_metadata": {name: cached_file(cargo_home / name)
                           for name in (".crates.toml", ".crates2.json")},
        "registry": cache_manifest(cargo_home / "registry", required=True),
        "git": cache_manifest(cargo_home / "git"),
        "config": {name: digest(cargo_home / name) if (cargo_home / name).is_file() else None
                   for name in ("config", "config.toml")},
    }
    initial = allocated(target)
    return {"identity": source, "precompile_caches": caches, "initial_bytes": initial}


def feature_module():
    sys.path.insert(0, str(Path.cwd() / "scripts"))
    import feature_powerset
    require(tuple(feature_powerset.REDUCED) == COMMAND, "unexpected accepted reduced command")
    return feature_powerset


def witness_commands(lane):
    if lane not in ("full", "first"):
        return []
    return [["cargo", "check", "--locked", "--manifest-path", str(manifest),
             "--no-default-features", "--features", aliases]
            for manifest, aliases, _ in feature_module().WITNESSES]


def workload(lane):
    feature = feature_module()
    subprocess.run([sys.executable, "-B", "scripts/test_feature_powerset.py"], check=True)
    # Research never uses the production full-matrix fallback on proof failure.
    feature.prove()
    for command in witness_commands(lane):
        subprocess.run(command, check=True)
        print(WITNESS_PREFIX + json.dumps(command), flush=True)
    partition = LANES[lane][2]
    subprocess.run([*COMMAND, "--partition", partition] if partition else COMMAND, check=True)


def qualify(lane, state):
    target = Path("target")
    initial = state["initial_bytes"]
    print(json.dumps({"lane": lane, "expected_partial_cache": CACHE, **state}, sort_keys=True), flush=True)
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "workload", lane]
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
    parser.add_argument("mode", choices=("preflight", "workload"))
    parser.add_argument("lane", nargs="?", choices=tuple(LANES))
    args = parser.parse_args()
    try:
        if args.mode == "preflight" and args.lane is None:
            print(json.dumps(identity(), sort_keys=True), flush=True)
        elif args.mode == "workload" and args.lane is not None:
            workload(args.lane)
        else:
            raise ValueError("invalid qualification mode")

    except ValueError as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
