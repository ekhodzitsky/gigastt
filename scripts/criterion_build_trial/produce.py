"""Compile the admitted Criterion executables and tokenizer library without running them."""
from datetime import timedelta
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import barrier
from prepare import JOBS, LIB, LOCK, digest, seed_digest, require

BENCHES = {"ctc_beam", "decode", "file_scheduling", "mel", "raw_telephony", "resample",
           "tokenizer", "transcript_snapshot"}
LIMITS = {"serial": 8 * 2**30, "base-lane": 6 * 2**30, "candidate-lane": 6 * 2**30}
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(3)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def frozen(args):
    if args[0] != "cargo" or args == ["cargo", "-V"]:
        return args
    require(args.count("--locked") == 1, "unapproved Cargo invocation")
    return ["--frozen" if value == "--locked" else value for value in args]


class Guard:
    def __init__(self, lane, created, baseline_free):
        self.deadline = created + timedelta(minutes=54)
        self.baseline = baseline_free
        self.limit = LIMITS[lane]
        self.peak = 0

    def check(self):
        free = shutil.disk_usage(ROOT).free
        self.peak = max(self.peak, self.baseline - free)
        require(barrier.now() < self.deadline, "build-only deadline exceeded")
        require(self.peak < self.limit and free >= 2**30, "build allocation limit reached")


def compile_benches(source, target, output, guard):
    cmd = ["cargo", "bench", "--frozen", "-p", "gigastt-core", "--features", "__internals",
           "--no-run", "--manifest-path", str(source / "Cargo.toml"), "--target-dir", str(target),
           "--message-format=json"]
    log = output / "bench.jsonl"
    with log.open("xb") as records, (output / "bench.stderr").open("xb") as errors:
        process = subprocess.Popen(cmd, cwd=source, stdout=records, stderr=errors, start_new_session=True)
        try:
            while process.poll() is None:
                guard.check()
                time.sleep(2)
            require(process.returncode == 0, "Criterion compile failed")
        finally:
            stop(process)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    require([r["success"] for r in rows if r["reason"] == "build-finished"] == [True],
            "missing actual Criterion compiler success")
    binaries = {}
    for row in rows:
        if row["reason"] != "compiler-artifact" or row["target"]["kind"] != ["bench"]:
            continue
        name = row["target"]["name"]
        binary = Path(row["executable"])
        require(name in BENCHES and name not in binaries
                and row["manifest_path"] == str(source / "crates/gigastt-core/Cargo.toml")
                and row["target"]["src_path"] == str(source / f"crates/gigastt-core/benches/{name}.rs")
                and row["fresh"] is False and binary.resolve() == binary and binary.is_file()
                and binary.is_relative_to(target / "release/deps"), "wrong actual Criterion compiler artifact")
        binaries[name] = binary
    require(set(binaries) == BENCHES, "wrong Criterion executable inventory")
    return binaries


def validate_ort(log, native):
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    matches = [row for row in rows if row["reason"] == "build-script-executed"
               and row["package_id"].endswith("#ort-sys@2.0.0-rc.15")]
    require(matches and all(row["cfgs"] == ["pyke"]
                            and row["linked_libs"] == ["stdc++", "static=onnxruntime"]
                            and row["linked_paths"] == [f"native={native.parent}"] for row in matches),
            "build did not attest the prefilled default ORT input")
    return {"archive": LIB, "search_path": str(native.parent), "cfg": ["pyke"],
            "libs": ["stdc++", "static=onnxruntime"]}


def role_env(details, preparation):
    source, target, cargo_home, home = (Path(details["paths"][key])
                                       for key in ("source", "target", "cargo_home", "home"))
    path = f"{Path(preparation['tools']['rustc']['path']).parent}:/usr/bin:/bin:{Path.home()}/.cargo/bin"
    env = {"HOME": str(home), "CARGO_HOME": str(cargo_home), "RUSTUP_HOME": "/home/runner/.rustup",
           "RUSTUP_TOOLCHAIN": "1.100.1-x86_64-unknown-linux-gnu", "PATH": path,
           "LANG": "C", "TZ": "UTC", **preparation["build_env"]}
    env["PROTOC"] = preparation["tools"]["protoc"]["path"]
    if "RUNNER_TRACKING_ID" in os.environ:
        env["RUNNER_TRACKING_ID"] = os.environ["RUNNER_TRACKING_ID"]
    return source, target, env


def compile_role(details, preparation, output, guard, *, first_deadline=None):
    source, target, env = role_env(details, preparation)
    cargo_home = Path(env["CARGO_HOME"])
    native = Path(details["native"]["path"])
    require(not any(target.iterdir()) and seed_digest(cargo_home) == details["seed"]
            and digest(native) == LIB and digest(source / "Cargo.lock") == LOCK,
            "admitted input drift after readiness")
    started = barrier.now()
    require(first_deadline is None or started <= first_deadline, "first compiler start exceeded precompile deadline")
    with patch.dict(os.environ, env, clear=True):
        binaries = compile_benches(source, target, output, guard)
    return started, binaries


def build_role(role, details, preparation, launch, output, guard, benches):
    import tokenizer_comparison as tok

    source, target, env = role_env(details, preparation)
    revision = details["source_pin"]["revision"]
    native = Path(details["native"]["path"])
    started, binaries = benches
    processes = SimpleNamespace(**vars(subprocess))
    actual_cargo = []
    original_command = tok.command

    def command(args, *, cwd=None):
        actual = frozen(args)
        if args[0] == "cargo" and "--frozen" in actual:
            actual_cargo.append(actual)
        return original_command(actual, cwd=cwd)

    def popen(args, **kwargs):
        actual = frozen(args)
        if args[0] == "cargo" and "--frozen" in actual:
            actual_cargo.append(actual)
        return subprocess.Popen(actual, **kwargs)

    processes.Popen = popen
    with patch.dict(os.environ, env, clear=True):
        source_pin = tok.validate_owned_source(source, revision)
        compiler = tok.compiler_identity()
        wrapper = (ROOT / "scripts/tokenizer_measurement/tokenizer_wrapper.rs").read_bytes()
        require(tok.digest(wrapper) == tok.WRAPPER_SHA, "tokenizer wrapper does not match source")
        runner = {"GITHUB_RUN_ID": str(launch["run_id"]), "GITHUB_RUN_ATTEMPT": str(launch["attempt"])}
        with patch.object(tok, "subprocess", processes), patch.object(tok, "command", command):
            dso = tok.build_library(role, source, revision, target, output, guard, wrapper, compiler, runner)
        require(dso["cargo_artifact"]["fresh"] is False and len(actual_cargo) == 2
                and [(argv[1], argv[2]) for argv in actual_cargo] ==
                [("metadata", "--frozen"), ("build", "--frozen")]
                and tok.validate_owned_source(source, revision) == source_pin,
                "unexpected tokenizer build or restoration")
        binaries["tokenizer_crossover.so"] = Path(dso["library"]["path"])
        native_link = [validate_ort(output / name, native) for name in ("bench.jsonl", f"{role}-build.jsonl")]
        files = {}
        for name, binary in sorted(binaries.items()):
            guard.check()
            require(binary.resolve() == binary and binary.is_relative_to(target), "physical artifact escaped role")
            with binary.open("rb") as file:
                header = file.read(20)
            require(header[:7] == b"\x7fELF\x02\x01\x01" and header[18:20] == b"\x3e\x00",
                    "non-Linux-x86_64 build bytes")
            _, libraries = tok.native_dependencies(binary)
            mode = binary.stat().st_mode & 0o777
            require(mode in (0o644, 0o755), "unexpected artifact permissions")
            fixture_names = {"ctc_beam", "file_scheduling", "raw_telephony"}
            embedded = name in fixture_names
            if embedded:
                require(os.fsencode(source / "crates/gigastt-core") in binary.read_bytes(),
                        "expected canonical fixture source path is absent")
            files[name] = {"sha256": digest(binary), "bytes": binary.stat().st_size,
                           "mode": mode, "path": str(binary.relative_to(target)),
                           "dynamic_sha256": barrier.sha(barrier.encode(libraries)),
                           "embedded_fixture_root": embedded}
        require(digest(native) == LIB and files["tokenizer_crossover.so"]["sha256"] == dso["library"]["sha256"],
                "native input or tokenizer artifact changed")
    comparable = barrier.make_preparation(preparation)
    host_sha = barrier.sha(barrier.encode(comparable["host"]))
    preparation_sha = barrier.sha(barrier.encode(comparable["roles"][role]))
    begin = launch["preparations"][launch["lane"]]
    require(begin["host_sha256"] == host_sha and begin["roles"][role] == preparation_sha,
            "compiled role differs from acknowledged readiness")
    receipt = {"host_sha256": host_sha, "preparation_sha256": preparation_sha,
               "role": role, "scope": {key: launch[key] for key in ("repository_id","run_id","attempt","head_sha")},
               "lane": launch["lane"], "job_id": launch["job_id"], "preparation": details,
               "native_link": native_link, "files": files,
               "started_at": started.isoformat().replace("+00:00", "Z"),
               "verified_at": barrier.now().isoformat().replace("+00:00", "Z"), "runtime_calls": 0}
    return receipt, binaries


def main():
    from transport import encrypt, package

    lane = os.environ["LANE"]
    private = Path(os.environ["RUNNER_TEMP"]) / "criterion-build-private"
    barrier_local = private.parent / "criterion-build-receipts"
    launch = barrier.decode((barrier_local / "launch.json").read_bytes())
    require(launch["lane"] == lane and launch["head_sha"] == os.environ["GITHUB_SHA"]
            and launch["run_id"] == int(os.environ["GITHUB_RUN_ID"]) and launch["attempt"] == 1
            and set(launch["ready"]) == set(launch["acks"]) == set(JOBS), "launch witness is not this run/lane")
    created = barrier.stamp(launch["created"])
    require(barrier.now() <= created + timedelta(seconds=barrier.ACK_SECONDS + 10), "late build launch")
    preparation = barrier.decode((private / "preparation.json").read_bytes())
    guard = Guard(lane, created, int((private.parent / "criterion-free-bytes").read_text()))
    outputs = private / "producer"
    outputs.mkdir(mode=0o700)
    completed, benches = {}, {}
    for index, role in enumerate(JOBS[lane]):
        role_dir = outputs / role
        role_dir.mkdir()
        benches[role] = compile_role(preparation["roles"][role], preparation, role_dir, guard,
                                     first_deadline=created + timedelta(minutes=8) if index == 0 else None)
    for role in JOBS[lane]:
        manifest, binaries = build_role(role, preparation["roles"][role], preparation, launch,
                                        outputs / role, guard, benches[role])
        completed[role] = manifest
    if lane == "serial":
        payload = outputs / "resident.json"
        payload.write_bytes(barrier.encode({"roles": completed, "peak_allocated_bytes": guard.peak,
                                            "host": barrier.make_preparation(preparation)["host"]}))
        payload = encrypt(payload, os.environ["EVIDENCE_RECIPIENT"])
    else:
        role = JOBS[lane][0]
        recipient = (barrier_local / "recipient.txt").read_text()
        payload = encrypt(package(outputs, completed[role], binaries), recipient)
    guard.check()
    (private / "producer-peak.txt").write_text(str(guard.peak))
    print(f"CRITERION_BUILD_PRODUCER_V1 lane={lane} peak_bytes={guard.peak} runtime_calls=0")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
        out.write(f"build_name={barrier.artifact_name(launch,'build',lane)}\nbuild_path={payload}\n")


def terminate(_signal, _frame):
    raise SystemExit("build-only trial received cancellation")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    main()
