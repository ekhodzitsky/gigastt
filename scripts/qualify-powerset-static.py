#!/usr/bin/env python3
"""Run and aggregate independent static Feature Powerset qualification lanes."""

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

BASE = "894eacea00edc8449043eb491d0f695b7b7ee9fc"
BASE_TREE = "8d854d67d0d0b2883801833da8988e075a3cdae1"
RUSTC = "20ddd01716a87c0fcf06ae4752d85a4abc15bcdf"
REPO = "ekhodzitsky/gigastt"
REPO_ID = 1206012161
BRANCH = "research/feature-powerset-static"
WORKFLOW_ID = 258497568
FULL_DIGEST = "f531ce89aaf529968690cd7ab1da1a9e7f7899c8c19e132535262397751e252e"
MAX_RECEIPT = 12 * 1024
PATHS = [f"/home/runner/.cargo/{name}" for name in ("bin", ".crates.toml", ".crates2.json", "registry", "git")]
PATHS.append("/home/runner/work/gigastt/gigastt/target")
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
            and re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", os.environ.get("ImageVersion", "")) is not None,
            "wrong hosted runner image identity")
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
        "source": BASE, "tree": BASE_TREE, "image": os.environ["ImageVersion"], "rustc": RUSTC, "cargo": output("cargo", "--version"),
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
    if lane != "first":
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
    subprocess.run([*COMMAND, "--partition", partition], check=True)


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
    return {"elapsed_ms": int(elapsed * 1000), "coverage": coverage, "peak_bytes": peak, "samples": samples}



def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def decode(body):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "duplicate receipt key")
            result[key] = value
        return result

    require(0 < len(body) <= MAX_RECEIPT, "unexpected receipt size")
    value = json.loads(body, object_pairs_hook=unique)
    require(canonical(value) == body, "non-canonical receipt")
    return value


def scope():
    env = os.environ
    require(env.get("GITHUB_REPOSITORY") == REPO and env.get("GITHUB_REPOSITORY_ID") == str(REPO_ID)
            and env.get("GITHUB_REF") == f"refs/heads/{BRANCH}"
            and env.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
            and env.get("GITHUB_RUN_ATTEMPT") == "1"
            and re.fullmatch("[0-9a-f]{40}", env.get("GITHUB_SHA", "")) is not None
            and re.fullmatch("[1-9][0-9]*", env.get("GITHUB_RUN_ID", "")) is not None,
            "wrong research attempt")
    return {"repo_id": REPO_ID, "head": env["GITHUB_SHA"], "run": int(env["GITHUB_RUN_ID"]), "attempt": 1}


def receipt_name(lane, binding):
    return f"powerset-static-{binding['run']}-attempt-{binding['attempt']}-{lane}"


def restore_proof():
    # The reviewed action derivative emits the actual key and paths only
    # after extraction. Its archive size and pinned API row are verified from
    # the terminal GitHub evidence, never guessed from a cache-hit boolean.
    require(os.environ.get("CACHE_FULL_HIT") == "false"
            and os.environ.get("RESTORED_CACHE_KEY") == CACHE["key"], "wrong actual cache restore")
    paths = json.loads(os.environ.get("RESTORED_CACHE_PATHS", "null"))
    require(paths == PATHS, "wrong exact restore paths")
    return {"key": CACHE["key"], "paths": paths, "full_hit": False}


def positive(value):
    return type(value) is int and value > 0


def sha256_hex(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def validate_receipt(value, lane, binding):
    require(isinstance(value, dict) and set(value) == {
        *binding, "lane", "runner_name", "restore", "state", "result",
    }, "wrong receipt fields")
    require(all(type(value[k]) is type(v) and value[k] == v for k, v in binding.items())
            and value["lane"] == lane, "wrong receipt scope or lane")
    require(isinstance(value["runner_name"], str) and 0 < len(value["runner_name"]) <= 200,
            "missing runner identity")
    require(value["restore"] == {"key": CACHE["key"], "paths": PATHS, "full_hit": False}
            and value["restore"]["full_hit"] is False, "wrong receipt restore proof")
    state = value["state"]
    require(set(state) == {"identity", "precompile_caches", "initial_bytes"}
            and positive(state["initial_bytes"]), "wrong cache state")
    identity = state["identity"]
    require(set(identity) == {"cpu_affinity", "cpu_quotas", "source", "tree", "image", "rustc",
                              "cargo", "cargo_hack", "cache_environment", "protoc", "cpu", "cc",
                              "ld", "openssl"}, "wrong input identity fields")
    require((identity["source"], identity["tree"], identity["rustc"], identity["cargo_hack"],
             identity["cargo"], identity["cache_environment"]) ==
            (BASE, BASE_TREE, RUSTC, HACK_SHA256, "cargo 1.100.1 (3acc79c0c 2026-11-05)", CACHE_ENV),
            "unexpected compiler or source identity")
    require(isinstance(identity["image"], str) and
            re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", identity["image"]) is not None,
            "missing runner image")
    affinity = identity["cpu_affinity"]
    require(isinstance(affinity, list) and len(affinity) == 4
            and all(type(cpu) is int and cpu >= 0 for cpu in affinity)
            and sorted(set(affinity)) == affinity, "wrong CPU affinity")
    require(isinstance(identity["cpu_quotas"], list) and identity["cpu_quotas"]
            and all(isinstance(q, str) and re.fullmatch(r"(?:max|[0-9]+) [0-9]+", q)
                    for q in identity["cpu_quotas"]), "missing CPU quota")
    fields = {"Architecture:", "CPU(s):", "Vendor ID:", "Model name:", "CPU family:", "Model:",
              "Thread(s) per core:", "Core(s) per socket:", "Socket(s):", "Stepping:", "Flags:"}
    require(isinstance(identity["cpu"], dict) and set(identity["cpu"]) == fields
            and identity["cpu"]["Architecture:"] == "x86_64"
            and all(isinstance(v, str) and v for v in identity["cpu"].values()), "missing CPU identity")
    require(all(isinstance(identity[k], str) and identity[k] for k in ("protoc", "cc", "ld", "openssl")),
            "missing native software identity")
    caches = state["precompile_caches"]
    require(set(caches) == {"target", "bin", "registry", "git", "crate_metadata", "config"},
            "wrong cache manifest fields")
    for path in ("target", "bin", "registry", "git"):
        entry = caches[path]
        if entry is None and path == "git":
            continue
        require(set(entry) == {"files", "sha256"} and
                ((type(entry["files"]) is int and entry["files"] >= 0) if path == "git"
                 else positive(entry["files"])) and sha256_hex(entry["sha256"]),
                "invalid cache manifest")
    require(set(caches["crate_metadata"]) == {".crates.toml", ".crates2.json"}
            and set(caches["config"]) == {"config", "config.toml"}, "wrong cache metadata")
    for entry in caches["crate_metadata"].values():
        if entry is not None:
            require(set(entry) == {"mode", "size", "mtime_ns", "sha256"}
                    and all(type(entry[k]) is int and entry[k] >= 0 for k in ("mode", "size", "mtime_ns"))
                    and sha256_hex(entry["sha256"]), "wrong cached metadata record")
    require(all(x is None or sha256_hex(x) for x in caches["config"].values()), "wrong cached config digest")
    first, last, _, expected_hash = LANES[lane]
    result = value["result"]
    expected_coverage = {"count": last-first+1, "sha256": expected_hash,
                         "witnesses": 5 if lane == "first" else 0}
    require(set(result) == {"elapsed_ms", "coverage", "peak_bytes", "samples"}
            and result["coverage"] == expected_coverage
            and all(type(result["coverage"][k]) is int for k in ("count", "witnesses"))
            and all(positive(result[k]) for k in ("elapsed_ms", "peak_bytes", "samples"))
            and result["elapsed_ms"] <= 1_200_000
            and 0 <= result["peak_bytes"]-state["initial_bytes"] <= MAX_TARGET_GROWTH,
            "wrong coverage or resource result")
    return value


def aggregate(receipts, binding, matrix_result):
    require(matrix_result == "success", "unsuccessful matrix")
    require(set(receipts) == set(LANES), "missing or extra lane receipts")
    values = {lane: validate_receipt(decode(body), lane, binding)
              for lane, body in receipts.items()}
    require(len({body["runner_name"] for body in values.values()}) == len(LANES),
            "aliased independent runners")
    require(sum(b["result"]["coverage"]["count"] for b in values.values()) == 873
            and sum(b["result"]["coverage"]["witnesses"] for b in values.values()) == 5,
            "incomplete coverage")
    return {"receipt_sha256": {lane: hashlib.sha256(body).hexdigest()
                               for lane, body in receipts.items()}, **binding,
            "full_native_sha256": FULL_DIGEST, "count": 873, "witnesses": 5}


def aggregate_directory(path, binding, matrix_result):
    require(path.is_dir() and not path.is_symlink(), "receipt directory missing")
    names = {receipt_name(lane, binding): lane for lane in LANES}
    require({entry.name for entry in path.iterdir()} == set(names), "unexpected receipt directories")
    receipts = {}
    for name, lane in names.items():
        directory = path / name
        require(directory.is_dir() and not directory.is_symlink()
                and {entry.name for entry in directory.iterdir()} == {"receipt.json"}, "unexpected receipt files")
        receipt = directory / "receipt.json"
        require(receipt.is_file() and not receipt.is_symlink() and
                receipt.stat().st_size <= MAX_RECEIPT, "invalid receipt file")
        receipts[lane] = receipt.read_bytes()
    return aggregate(receipts, binding, matrix_result)


def run_lane(lane, output_path):
    binding = scope()
    require(os.environ.get("GITHUB_JOB") == "qualify", "wrong shard job")
    restored = restore_proof()
    state = cache_state()
    result = qualify(lane, state)
    require(identity() == state["identity"], "local source or runtime changed during compile")
    body = {**binding, "lane": lane, "runner_name": os.environ["RUNNER_NAME"],
            "restore": restored, "state": state, "result": result}
    validate_receipt(body, lane, binding)
    encoded = canonical(body)
    decode(encoded)
    with output_path.open("xb") as stream:
        stream.write(encoded)
    print("POWERSET_STATIC_RECEIPT " + encoded.decode().strip(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("preflight")
    for mode in ("run", "workload"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("lane", choices=tuple(LANES))
        if mode == "run":
            cmd.add_argument("output", type=Path)
    cmd = sub.add_parser("aggregate")
    cmd.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "preflight":
            scope()
            print(json.dumps(identity(), sort_keys=True), flush=True)
        elif args.mode == "workload":
            workload(args.lane)
        elif args.mode == "run":
            run_lane(args.lane, args.output)
        elif args.mode == "aggregate":
            require(os.environ.get("GITHUB_JOB") == "aggregate", "wrong aggregate job")
            result = aggregate_directory(args.directory, scope(), os.environ.get("MATRIX_RESULT"))
            print("POWERSET_STATIC_AGGREGATE " + canonical(result).decode().strip(), flush=True)
        else:
            raise ValueError("invalid mode")
    except (ValueError, TypeError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
