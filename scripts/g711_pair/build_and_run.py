"""Build exact release-source diagnostic DSOs and admit both paired sessions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from measure import DiagnosticError, ORDERS, require, sha

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR.parent))
from revision_build import target_directory  # noqa: E402

ROLES = {
    "base": ("827e8a8cf8f0ca884ac902f3d9d13c91488d299a",
             "a1b56aaead584a2b10f6d95168557594cc6984da",
             "825a23e86ca54f733ba29be6c757010c837a1c9d810d6d786552e9f42a9d9ad9"),
    "candidate": ("978256762fb043c933ed63f14ea3be9c22d1de57",
                  "10b2a104ee5eb449cda6758bed2adf84fbfbc61b",
                  "082686628545335df42d8d6d3c2fb689ca4026a5915b6db75bf7058d7bafd61b"),
}
FIXTURE = "crates/gigastt-core/tests/fixtures/telephony/g711_mulaw_benchmark.ulaw"
FIXTURE_SHA = "68fadc2b4b48b500b5b24f1125b1d0e0b0e4ba9efb8e0ccd2163bdd066b5404f"
TOOLCHAIN = "1.100.1-x86_64-unknown-linux-gnu"
COMPILER = "20ddd01716a87c0fcf06ae4752d85a4abc15bcdf"
OVERLAY = b'\n[[example]]\nname = "g711_pair"\ncrate-type = ["cdylib"]\nrequired-features = ["file-decode"]\n'
PROTOC = "libprotoc 3.21.12"
GIB = 1024**3
BUILD_OVERRIDES = {
    "RUSTFLAGS", "RUSTDOCFLAGS", "RUSTC", "RUSTDOC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER",
    "CARGO_ENCODED_RUSTFLAGS", "CARGO_ENCODED_RUSTDOCFLAGS", "CARGO_TARGET_DIR",
    "CARGO_BUILD_TARGET", "CARGO_BUILD_RUSTFLAGS", "CARGO_BUILD_RUSTDOCFLAGS",
    "CARGO_BUILD_RUSTC", "CARGO_BUILD_RUSTDOC", "CARGO_BUILD_RUSTC_WRAPPER",
    "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER", "CARGO_BUILD_TARGET_DIR", "LD_PRELOAD", "LD_LIBRARY_PATH",
}


def verify_environment():
    require(not any(name in BUILD_OVERRIDES or name.startswith(("CARGO_PROFILE_", "CARGO_TARGET_", "ORT_"))
                    for name in os.environ), "unexpected compiler, profile, target or loader override")
    require(os.getenv("CARGO_BUILD_JOBS") == "4" and os.getenv("CARGO_INCREMENTAL") == "0",
            "unexpected Cargo jobs or incremental state")
    cargo_home = Path(os.getenv("CARGO_HOME", Path.home() / ".cargo"))
    require(not any((cargo_home / name).exists() for name in ("config", "config.toml")),
            "unexpected user Cargo configuration")



def output(*args, cwd=ROOT):
    return subprocess.check_output(args, cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def native_closure(binary):
    dependencies = {}
    for line in output("ldd", str(binary.resolve(strict=True))).splitlines():
        parts = line.split()
        require(parts, "empty loader receipt")
        if parts[0] == "linux-vdso.so.1":
            continue
        if len(parts) == 2 and parts[0].startswith("/"):
            key, path = "loader", parts[0]
        else:
            require(len(parts) == 4 and parts[1] == "=>" and parts[2].startswith("/"),
                    "unresolved native dependency")
            key, path = parts[0], parts[2]
        require(key not in dependencies, "duplicate loader record")
        dependencies[key] = sha(Path(path).resolve(strict=True))
    require("loader" in dependencies and "libc.so.6" in dependencies,
            "incomplete native dependency identity")
    return dependencies


def cargo_product(log, target, source):
    products = []
    for row in log.read_text().splitlines():
        if not row.startswith("{"):
            continue
        artifact = json.loads(row)
        spec = artifact.get("target", {})
        if artifact.get("reason") != "compiler-artifact" or spec.get("name") != "g711_pair":
            continue
        require(spec["crate_types"] == ["cdylib"] and spec["kind"] == ["example"],
                "unexpected Cargo witness target")
        require(Path(spec["src_path"]).resolve() ==
                source / "crates/gigastt-core/examples/g711_pair.rs", "wrong Cargo source file")
        require(artifact["profile"]["opt_level"] == "3" and not artifact["profile"]["test"]
                and not artifact["fresh"], "unexpected Cargo profile or cache")
        products.extend(Path(path).resolve(strict=True) for path in artifact["filenames"]
                        if Path(path).suffix == ".so")
    require(len(products) == 1 and products[0].is_relative_to(target),
            "wrong number or origin of shared libraries")
    return products[0]


def check_budget(scratch):
    def on_walk_error(error):
        if not isinstance(error, FileNotFoundError):
            raise error

    used = scratch.lstat().st_size
    for directory, subdirectories, files in os.walk(scratch, onerror=on_walk_error):
        for name in (*subdirectories, *files):
            try:
                used += (Path(directory) / name).lstat().st_size
            except FileNotFoundError:
                # Cargo may remove a temporary entry between walk and stat.
                pass
    require(used <= 14 * GIB, "diagnostic scratch exceeds 14 GiB")
    require(shutil.disk_usage(scratch).free >= 4 * GIB, "less than 4 GiB remain")
    return used


def ort_cache(scratch):
    cache = scratch / "ort-cache"
    files = sorted(path for path in cache.rglob("*") if path.is_file())
    require(files and all(path.resolve(strict=True).is_relative_to(cache) for path in files),
            "ORT cache is missing or points outside diagnostic scratch")
    hashes = {str(path.relative_to(cache)): sha(path) for path in files}
    return {"files": len(files), "bytes": sum(path.stat().st_size for path in files),
            "sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}


def run_cargo(command, source, scratch, log):
    deadline = time.monotonic() + 1200
    with log.open("x") as stream, log.with_suffix(".stderr").open("x") as errors:
        process = subprocess.Popen(
            command, cwd=source, stdout=stream, stderr=errors, start_new_session=True,
            env={**os.environ, "ORT_CACHE_DIR": str(scratch / "ort-cache")},
        )
        try:
            while process.poll() is None:
                remaining = deadline - time.monotonic()
                require(remaining > 0, "Cargo build exceeded 20 minutes")
                check_budget(scratch)
                try:
                    process.wait(timeout=min(5, remaining))
                except subprocess.TimeoutExpired:
                    pass
            require(process.returncode == 0, "Cargo diagnostic build failed")
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)


def build(role, scratch, receipt):
    revision, tree, lock = ROLES[role]
    source = scratch / role
    target = target_directory(scratch / "targets", role, revision)
    subprocess.run(["git", "worktree", "add", "--detach", str(source), revision],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        require(output("git", "rev-parse", "HEAD", cwd=source) == revision
                and output("git", "rev-parse", "HEAD^{tree}", cwd=source) == tree
                and not output("git", "status", "--porcelain=v1", cwd=source),
                f"unexpected {role} tree or worktree state")
        lockfile = source / "Cargo.lock"
        fixture = source / FIXTURE
        require(sha(lockfile) == lock and sha(fixture) == FIXTURE_SHA and fixture.stat().st_size == 24000,
                f"unexpected {role} lock or fixture")
        manifest = source / "crates/gigastt-core/Cargo.toml"
        example = source / "crates/gigastt-core/examples/g711_pair.rs"
        original = manifest.read_bytes()
        wrapper = (SCRIPT_DIR / "wrapper.rs").read_bytes()
        require(not example.exists() and not target.exists() and b'g711_pair' not in original,
                "diagnostic overlay collides with existing files")
        manifest.write_bytes(original + OVERLAY)
        example.write_bytes(wrapper)
        status = (" M crates/gigastt-core/Cargo.toml\n"
                  "?? crates/gigastt-core/examples/g711_pair.rs\n")
        command = ["cargo", "build", "--release", "--locked", "-p", "gigastt-core",
                   "--example", "g711_pair", "--target-dir", str(target), "--message-format=json"]
        for stage in ("before", "after"):
            observed = subprocess.check_output(
                ["git", "status", "--porcelain=v1", "--untracked-files=all"], cwd=source, text=True)
            require(observed == status and manifest.read_bytes() == original + OVERLAY
                    and example.read_bytes() == wrapper and sha(lockfile) == lock and sha(fixture) == FIXTURE_SHA,
                    f"{role} diagnostic overlay invalid {stage} build")
            if stage == "before":
                cargo_log = scratch / f"{role}-cargo.jsonl"
                run_cargo(command, source, scratch, cargo_log)
        product = cargo_product(cargo_log, target, source)
        library = scratch / f"{role}.so"
        duplicate = scratch / f"{role}-copy.so"
        for file in (library, duplicate):
            shutil.copyfile(product, file)
            require(sha(file) == sha(product), "copied library identity changed")
        manifest_sha = sha(manifest)
        manifest.write_bytes(original)
        example.unlink()
        require(not output("git", "status", "--porcelain=v1", cwd=source), "dirty restored role source")
        receipt["roles"][role] = {
            "commit": revision, "tree": tree, "lock_sha256": lock,
            "overlay_manifest_sha256": manifest_sha, "library_sha256": sha(library),
            "native": native_closure(library), "ort_cache": ort_cache(scratch),
            "scratch_bytes_after_build": check_budget(scratch),
        }
        return tuple({"path": str(file), "sha256": sha(file)} for file in (library, duplicate))
    finally:
        # This invocation owns the disposable worktree and the only untracked file.
        subprocess.run(["git", "worktree", "remove", "--force", str(source)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wait_event(process, log, event, order):
    for line in process.stdout:
        message = json.loads(line)
        require(message["session"] == order, "unexpected session identity")
        log.write(line)
        log.flush()
        if message["kind"] == event:
            return
    raise DiagnosticError(f"{order} stopped before {event}")


def pair_sessions(library_map, scratch, public, cpu):
    input_manifest = scratch / "libraries.json"
    save(input_manifest, library_map)
    workers = {}
    try:
        with (public / "samples.jsonl").open("x") as log:
            for order in ORDERS:
                with (scratch / f"{order}.stderr").open("x") as errors:
                    process = subprocess.Popen(
                        [sys.executable, "-B", str(SCRIPT_DIR / "measure.py"), "--libraries",
                         str(input_manifest), "--cpu", str(cpu), "--order", order],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, text=True,
                    )
                workers[order] = process
                wait_event(process, log, "controls_passed", order)
            # The first worker blocks on its private pipe while the other
            # controls are measured. No timed work ever runs in parallel.
            for order, process in workers.items():
                process.stdin.write("treatment\n")
                process.stdin.flush()
                wait_event(process, log, "complete", order)
                require(process.wait(timeout=5) == 0, f"{order} exited unsuccessfully")
    finally:
        for process in workers.values():
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            process.stdin.close()
            process.stdout.close()


def run(public, scratch_parent):
    public.mkdir(exist_ok=False)
    receipt = {"roles": {}, "status": "incomplete", "diagnostic_sha": output("git", "rev-parse", "HEAD"),
               "fixture_sha256": FIXTURE_SHA, "wrapper_sha256": sha(SCRIPT_DIR / "wrapper.rs")}
    try:
        require(os.getenv("RUSTUP_TOOLCHAIN") == TOOLCHAIN, "wrong Rust toolchain selector")
        rust = output("rustc", "-Vv")
        require(re.search(rf"^commit-hash: {COMPILER}$", rust, re.M)
                and "host: x86_64-unknown-linux-gnu" in rust, "wrong Rust compiler")
        verify_environment()
        receipt["rustc"] = rust
        receipt["protoc"] = output("protoc", "--version")
        require(receipt["protoc"] == PROTOC, "wrong Protobuf compiler")
        receipt["image"] = os.getenv("ImageVersion", "unknown")
        receipt["jobs_available"] = len(os.sched_getaffinity(0))
        receipt["cpu"] = min(os.sched_getaffinity(0))
        require(shutil.disk_usage(scratch_parent).free >= 12 * GIB, "less than 12 GiB free")
        with tempfile.TemporaryDirectory(prefix="g711-pair-", dir=scratch_parent) as tmp:
            scratch = Path(tmp).resolve()
            library_map = {}
            for role, aliases in (("base", ("a", "aa")), ("candidate", ("b", "bb"))):
                receipt["stage"] = f"build_{role}"
                save(public / "receipt.json", receipt)
                role_libraries = build(role, scratch, receipt)
                library_map.update(zip(aliases, role_libraries, strict=True))
            require(receipt["roles"]["base"]["native"] == receipt["roles"]["candidate"]["native"],
                    "native dependency closure differs across roles")
            require(receipt["roles"]["base"]["ort_cache"] == receipt["roles"]["candidate"]["ort_cache"],
                    "ORT build cache changed between exact roles")
            receipt["role_libraries_identical"] = (
                receipt["roles"]["base"]["library_sha256"] == receipt["roles"]["candidate"]["library_sha256"]
            )
            receipt["stage"] = "paired_sessions"
            save(public / "receipt.json", receipt)
            pair_sessions(library_map, scratch, public, receipt["cpu"])
        receipt["status"] = "complete"
    except Exception as error:
        receipt["status"] = "failed"
        receipt["failure"] = str(error) if isinstance(error, DiagnosticError) else type(error).__name__
        raise DiagnosticError(receipt["failure"]) from None
    finally:
        save(public / "receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scratch-parent", required=True, type=Path)
    args = parser.parse_args()
    try:
        run(args.output, args.scratch_parent)
    except DiagnosticError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
